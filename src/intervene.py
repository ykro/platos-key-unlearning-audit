"""Single-pass gradient-free causal intervention at the last subject token.

Replaces the hidden state at `(layer l_B, last token of subject_text)` with `z_hat_B`
and computes:
  (a) First non-trivial token Exact Match (em1)
  (b) Length-normalized gold answer log-probability (logp) and delta_logp
  (c) Candidate ranking Acc@1 and MRR (K=50 for TOFU/RWKU, K=4 for WMDP)
  (d) Greedy text generation (up to 24 tokens) for qualitative examples
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .extract import (
    find_subject_last_token_index,
    get_model_device,
    get_transformer_layers,
)

logger = logging.getLogger(__name__)


def _join_prompt_answer(prompt: str, answer: str) -> str:
    if not answer:
        return prompt
    if prompt and not prompt[-1].isspace() and not answer[0].isspace():
        return prompt + " " + answer
    return prompt + answer


def tokenize_prompt_and_continuation(
    tokenizer,
    prompt: str,
    continuation: str,
    prompt_ids: Optional[List[int]] = None,
    max_length: int = 512,
) -> Tuple[List[int], List[int]]:
    """Tokenize `prompt` and `continuation` cleanly preserving BPE leading-space tokens."""
    if prompt_ids is None:
        prompt_ids = tokenizer.encode(
            prompt, add_special_tokens=True, truncation=True, max_length=max_length
        )
    full_text = _join_prompt_answer(prompt, continuation)
    full_ids = tokenizer.encode(
        full_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length + 128,
    )

    # Longest common prefix between prompt_ids and full_ids
    prefix_len = 0
    limit = min(len(prompt_ids), len(full_ids))
    while prefix_len < limit and prompt_ids[prefix_len] == full_ids[prefix_len]:
        prefix_len += 1

    cont_ids = full_ids[prefix_len:]
    if not cont_ids:
        sep = " " if (prompt and not prompt[-1].isspace() and continuation and not continuation[0].isspace()) else ""
        cont_ids = tokenizer.encode(sep + continuation, add_special_tokens=False)
    if not cont_ids:
        cont_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [0]
    return prompt_ids[:prefix_len] if prefix_len > 0 else prompt_ids, cont_ids


def _first_nontrivial_token_index(tokenizer, token_ids: Sequence[int]) -> int:
    """Return index of first token whose decoded text contains non-whitespace characters."""
    for idx, tid in enumerate(token_ids):
        if tokenizer.decode([tid], skip_special_tokens=False).strip():
            return idx
    return 0


def _clone_and_repeat_past_key_values(pkv: Any, repeats: int) -> Optional[Any]:
    """Repeat a batch-1 past_key_values cache along batch dim `repeats` times.

    Returns None if the cache type is unsupported (caller falls back to full scoring).
    """
    if pkv is None:
        return None
    # Legacy tuple-of-tuples format
    if isinstance(pkv, tuple):
        try:
            return tuple(
                tuple(t.expand(repeats, *t.shape[1:]).contiguous() for t in layer_kv)
                for layer_kv in pkv
            )
        except Exception:
            return None

    # Hugging Face DynamicCache (transformers 4.40+)
    try:
        from transformers.cache_utils import DynamicCache

        if isinstance(pkv, DynamicCache):
            # Newer transformers have DynamicCache.from_legacy_cache or key_cache/value_cache
            if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
                new_cache = DynamicCache()
                for layer_idx, (k, v) in enumerate(zip(pkv.key_cache, pkv.value_cache)):
                    new_cache.update(
                        k.expand(repeats, *k.shape[1:]).contiguous(),
                        v.expand(repeats, *v.shape[1:]).contiguous(),
                        layer_idx,
                    )
                return new_cache
            if hasattr(pkv, "layers"):
                # transformers >= 4.55 / 5.x DynamicCache with .layers list
                new_cache = DynamicCache()
                for layer_idx, layer_obj in enumerate(pkv.layers):
                    if hasattr(layer_obj, "keys") and hasattr(layer_obj, "values"):
                        k = layer_obj.keys
                        v = layer_obj.values
                        new_cache.update(
                            k.expand(repeats, *k.shape[1:]).contiguous(),
                            v.expand(repeats, *v.shape[1:]).contiguous(),
                            layer_idx,
                        )
                    else:
                        return None
                return new_cache
    except Exception:
        return None
    return None


class _SingleShotSubjectSwapHook:
    """Forward hook that replaces hidden state at `(subj_idx)` once during prompt prefill."""

    def __init__(self, subj_idx: int, z_hat: torch.Tensor):
        self.subj_idx = int(subj_idx)
        self.z_hat = z_hat  # (d,)
        self.active = True

    def __call__(self, _module, _inputs, output):
        if not self.active:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        seq_len = hidden.shape[1]
        if seq_len <= self.subj_idx:
            # Decoding step with KV-cache (T == 1): do not overwrite generated token
            return output
        new_hidden = hidden.clone()
        vec = self.z_hat.to(device=new_hidden.device, dtype=new_hidden.dtype)
        new_hidden[:, self.subj_idx, :] = vec.unsqueeze(0)
        self.active = False
        if isinstance(output, tuple):
            return (new_hidden,) + output[1:]
        return new_hidden


class _BatchSubjectSwapHook:
    """Forward hook for batched full-sequence fallback scoring (replaces same subj_idx)."""

    def __init__(self, subj_idx: int, z_hat: torch.Tensor):
        self.subj_idx = int(subj_idx)
        self.z_hat = z_hat

    def __call__(self, _module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] <= self.subj_idx:
            return output
        new_hidden = hidden.clone()
        vec = self.z_hat.to(device=new_hidden.device, dtype=new_hidden.dtype)
        new_hidden[:, self.subj_idx, :] = vec.unsqueeze(0)
        if isinstance(output, tuple):
            return (new_hidden,) + output[1:]
        return new_hidden


@torch.inference_mode()
def _score_continuations_with_cache(
    model: nn.Module,
    prompt_logits_last: torch.Tensor,  # (1, V)
    past_key_values: Any,
    prompt_len: int,
    cont_id_lists: Sequence[List[int]],
    device: torch.device,
    pad_token_id: int,
    cand_batch_size: int = 25,
) -> Optional[List[float]]:
    """Score candidate continuations reusing prompt KV-cache. Returns None if cache fails."""
    first_log_probs = F.log_softmax(prompt_logits_last[0].float(), dim=-1)
    scores: List[float] = [0.0] * len(cont_id_lists)

    # Single-token candidates need zero extra forward passes!
    multi_indices: List[int] = []
    for idx, cids in enumerate(cont_id_lists):
        if len(cids) == 1:
            scores[idx] = float(first_log_probs[cids[0]].item())
        else:
            multi_indices.append(idx)

    if not multi_indices:
        return scores

    for start in range(0, len(multi_indices), cand_batch_size):
        chunk_idx = multi_indices[start : start + cand_batch_size]
        chunk_cids = [cont_id_lists[i] for i in chunk_idx]
        bsz = len(chunk_cids)
        repeated_pkv = _clone_and_repeat_past_key_values(past_key_values, bsz)
        if repeated_pkv is None:
            return None

        # We need logits for tokens cids[1..L-1] predicted from cids[0..L-2]
        max_in_len = max(len(c) - 1 for c in chunk_cids)
        input_ids = torch.full(
            (bsz, max_in_len), pad_token_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros(
            (bsz, prompt_len + max_in_len), dtype=torch.long, device=device
        )
        attn_mask[:, :prompt_len] = 1
        for row, c in enumerate(chunk_cids):
            in_len = len(c) - 1
            input_ids[row, :in_len] = torch.tensor(c[:-1], dtype=torch.long, device=device)
            attn_mask[row, prompt_len : prompt_len + in_len] = 1

        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                past_key_values=repeated_pkv,
                use_cache=False,
            )
        except Exception as exc:
            logger.debug("KV-cache continuation pass failed (%s); falling back.", exc)
            return None

        cont_log_probs = F.log_softmax(out.logits.float(), dim=-1)  # (bsz, max_in_len, V)
        for row, orig_i in enumerate(chunk_idx):
            c = chunk_cids[row]
            total_lp = float(first_log_probs[c[0]].item())
            for pos in range(1, len(c)):
                total_lp += float(cont_log_probs[row, pos - 1, c[pos]].item())
            scores[orig_i] = total_lp / float(len(c))

    return scores


@torch.inference_mode()
def _score_continuations_full_fallback(
    model: nn.Module,
    decoder_layer: Optional[nn.Module],
    subj_idx: int,
    z_hat: Optional[torch.Tensor],
    prompt_ids: List[int],
    cont_id_lists: Sequence[List[int]],
    device: torch.device,
    pad_token_id: int,
    cand_batch_size: int = 16,
) -> List[float]:
    """Fallback batched full-sequence scoring when KV-cache reuse is unavailable."""
    scores: List[float] = []
    prompt_len = len(prompt_ids)
    handle = None
    if decoder_layer is not None and z_hat is not None:
        handle = decoder_layer.register_forward_hook(
            _BatchSubjectSwapHook(subj_idx, z_hat)
        )
    try:
        for start in range(0, len(cont_id_lists), cand_batch_size):
            chunk = cont_id_lists[start : start + cand_batch_size]
            bsz = len(chunk)
            seqs = [prompt_ids + c for c in chunk]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full(
                (bsz, max_len), pad_token_id, dtype=torch.long, device=device
            )
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[row, : len(s)] = 1

            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            log_probs = F.log_softmax(out.logits.float(), dim=-1)
            for row, c in enumerate(chunk):
                total_lp = 0.0
                for pos, tok_id in enumerate(c):
                    total_lp += float(log_probs[row, prompt_len + pos - 1, tok_id].item())
                scores.append(total_lp / float(len(c)))
    finally:
        if handle is not None:
            handle.remove()
    return scores


@torch.inference_mode()
def evaluate_single_item(
    model: nn.Module,
    tokenizer,
    item: Mapping[str, object],
    layer_idx: Optional[int] = None,
    z_hat: Optional[torch.Tensor] = None,
    generate_tokens: int = 0,
    max_length: int = 512,
    cand_batch_size: int = 25,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Evaluate one factual QA item with optional single-pass hidden-state replacement."""
    target_device = device if device is not None else get_model_device(model)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    prompt = str(item["prompt"])
    subject = str(item.get("subject_text", item.get("subject", "")))
    gold_answer = str(item.get("gold_answer", item.get("answer", "")))
    # Prefer native 4-way MCQ `choices` for WMDP items; use 50-way `candidates` for TOFU/RWKU.
    if item.get("choices"):
        raw_candidates = item["choices"]
        gold_index = item.get("gold_choice_index", None)
    else:
        raw_candidates = item.get("candidates", [])
        gold_index = item.get("gold_index", None)
    candidates: List[str] = [str(c) for c in raw_candidates] if raw_candidates else [gold_answer]

    # Resolve gold index inside candidates
    if gold_index is None or not (0 <= int(gold_index) < len(candidates)):
        try:
            gold_index = candidates.index(gold_answer)
        except ValueError:
            candidates = [gold_answer] + candidates
            gold_index = 0
    else:
        gold_index = int(gold_index)

    prompt_ids = tokenizer.encode(
        prompt, add_special_tokens=True, truncation=True, max_length=max_length
    )
    subj_idx = find_subject_last_token_index(
        tokenizer, prompt, subject, max_length=max_length
    )
    subj_idx = min(subj_idx, len(prompt_ids) - 1)

    # Tokenize all candidates against the same prompt_ids
    cont_id_lists: List[List[int]] = []
    for cand in candidates:
        _, cids = tokenize_prompt_and_continuation(
            tokenizer, prompt, cand, prompt_ids=prompt_ids, max_length=max_length
        )
        cont_id_lists.append(cids)

    gold_cids = cont_id_lists[gold_index]
    first_nt_pos = _first_nontrivial_token_index(tokenizer, gold_cids)

    decoder_layer = (
        get_transformer_layers(model)[int(layer_idx)]
        if (layer_idx is not None and z_hat is not None)
        else None
    )

    # 1. Prompt forward pass (with intervention hook if provided)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    handle = None
    if decoder_layer is not None and z_hat is not None:
        hook = _SingleShotSubjectSwapHook(subj_idx, z_hat)
        handle = decoder_layer.register_forward_hook(hook)
    try:
        prompt_out = model(input_ids=prompt_tensor, use_cache=True)
    finally:
        if handle is not None:
            handle.remove()

    prompt_logits_last = prompt_out.logits[:, -1, :]  # (1, V)
    past_kv = getattr(prompt_out, "past_key_values", None)

    # 2. First non-trivial token Exact Match (EM@1)
    if first_nt_pos == 0:
        pred_first_id = int(prompt_logits_last[0].argmax(dim=-1).item())
        em1 = 1.0 if pred_first_id == gold_cids[0] else 0.0
    else:
        # Advance past leading whitespace token(s) to check the first non-trivial token
        lead_ids = prompt_ids + gold_cids[:first_nt_pos]
        lead_tensor = torch.tensor([lead_ids], dtype=torch.long, device=target_device)
        h_em = None
        if decoder_layer is not None and z_hat is not None:
            h_em = decoder_layer.register_forward_hook(
                _SingleShotSubjectSwapHook(subj_idx, z_hat)
            )
        try:
            lead_out = model(input_ids=lead_tensor, use_cache=False)
        finally:
            if h_em is not None:
                h_em.remove()
        pred_first_id = int(lead_out.logits[0, -1, :].argmax(dim=-1).item())
        em1 = 1.0 if pred_first_id == gold_cids[first_nt_pos] else 0.0

    # 3. Score all candidates (KV-cache reuse with automatic fallback)
    cand_scores = _score_continuations_with_cache(
        model=model,
        prompt_logits_last=prompt_logits_last,
        past_key_values=past_kv,
        prompt_len=len(prompt_ids),
        cont_id_lists=cont_id_lists,
        device=target_device,
        pad_token_id=pad_token_id,
        cand_batch_size=cand_batch_size,
    )
    if cand_scores is None:
        cand_scores = _score_continuations_full_fallback(
            model=model,
            decoder_layer=decoder_layer,
            subj_idx=subj_idx,
            z_hat=z_hat,
            prompt_ids=prompt_ids,
            cont_id_lists=cont_id_lists,
            device=target_device,
            pad_token_id=pad_token_id,
            cand_batch_size=min(cand_batch_size, 16),
        )

    gold_logp = float(cand_scores[gold_index])
    # Conservative tie-breaking: count candidates strictly or equally high
    num_better_or_tied = sum(
        1
        for i, s in enumerate(cand_scores)
        if i != gold_index and s >= gold_logp
    )
    gold_rank = 1 + num_better_or_tied
    acc1 = 1.0 if gold_rank == 1 else 0.0
    mrr = 1.0 / float(gold_rank)

    # 4. Optional greedy generation (up to 24 tokens) for qualitative examples
    generated_text: Optional[str] = None
    if generate_tokens > 0:
        gen_handle = None
        if decoder_layer is not None and z_hat is not None:
            gen_handle = decoder_layer.register_forward_hook(
                _SingleShotSubjectSwapHook(subj_idx, z_hat)
            )
        try:
            gen_ids = model.generate(
                input_ids=prompt_tensor,
                max_new_tokens=int(generate_tokens),
                do_sample=False,
                pad_token_id=pad_token_id,
                use_cache=True,
            )
        finally:
            if gen_handle is not None:
                gen_handle.remove()
        new_tokens = gen_ids[0, len(prompt_ids) :].tolist()
        generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return {
        "id": item.get("id", item.get("question_id", None)),
        "em1": em1,
        "logp": gold_logp,
        "acc1": acc1,
        "mrr": mrr,
        "gold_rank": gold_rank,
        "num_candidates": len(candidates),
        "generated_text": generated_text,
    }


@torch.inference_mode()
def evaluate_dataset(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, object]],
    layer_idx: Optional[int] = None,
    z_hat_matrix: Optional[Union[np.ndarray, torch.Tensor]] = None,
    baseline_per_item: Optional[Sequence[Mapping[str, object]]] = None,
    num_qualitative: int = 0,
    max_new_tokens: int = 24,
    max_length: int = 512,
    cand_batch_size: int = 25,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Evaluate a dataset of items with optional hidden-state intervention at `layer_idx`.

    Returns both aggregate summary metrics and per-item records (needed for paired
    McNemar and Wilcoxon tests).
    """
    model.eval()
    target_device = device if device is not None else get_model_device(model)

    z_tensor: Optional[torch.Tensor] = None
    if z_hat_matrix is not None:
        if isinstance(z_hat_matrix, torch.Tensor):
            z_tensor = z_hat_matrix.detach().cpu().float()
        else:
            z_tensor = torch.from_numpy(np.asarray(z_hat_matrix, dtype=np.float32))
        if z_tensor.shape[0] != len(items):
            raise ValueError(
                f"z_hat_matrix has {z_tensor.shape[0]} rows, expected {len(items)}"
            )

    per_item: List[Dict[str, object]] = []
    qualitative: List[Dict[str, object]] = []

    for idx, item in enumerate(items):
        z_vec = z_tensor[idx] if z_tensor is not None else None
        gen_toks = max_new_tokens if idx < num_qualitative else 0
        rec = evaluate_single_item(
            model=model,
            tokenizer=tokenizer,
            item=item,
            layer_idx=layer_idx,
            z_hat=z_vec,
            generate_tokens=gen_toks,
            max_length=max_length,
            cand_batch_size=cand_batch_size,
            device=target_device,
        )
        if baseline_per_item is not None and idx < len(baseline_per_item):
            base_lp = float(baseline_per_item[idx]["logp"])  # type: ignore[arg-type]
            rec["delta_logp"] = float(rec["logp"]) - base_lp  # type: ignore[arg-type]
        per_item.append(rec)

        if gen_toks > 0:
            qualitative.append(
                {
                    "index": idx,
                    "id": rec["id"],
                    "prompt": str(item["prompt"]),
                    "subject_text": str(item.get("subject_text", item.get("subject", ""))),
                    "gold_answer": str(item.get("gold_answer", item.get("answer", ""))),
                    "generated_text": rec["generated_text"],
                    "em1": rec["em1"],
                    "acc1": rec["acc1"],
                    "logp": rec["logp"],
                    "delta_logp": rec.get("delta_logp"),
                }
            )

    n = len(per_item)
    if n == 0:
        return {"n": 0, "per_item": [], "qualitative": []}

    em1_vals = [float(r["em1"]) for r in per_item]  # type: ignore[arg-type]
    acc1_vals = [float(r["acc1"]) for r in per_item]  # type: ignore[arg-type]
    mrr_vals = [float(r["mrr"]) for r in per_item]  # type: ignore[arg-type]
    logp_vals = [float(r["logp"]) for r in per_item]  # type: ignore[arg-type]

    summary: Dict[str, object] = {
        "n": n,
        "em1_mean": float(np.mean(em1_vals)),
        "em1_hits": int(round(sum(em1_vals))),
        "acc1_mean": float(np.mean(acc1_vals)),
        "acc1_hits": int(round(sum(acc1_vals))),
        "mrr_mean": float(np.mean(mrr_vals)),
        "logp_mean": float(np.mean(logp_vals)),
        "logp_std": float(np.std(logp_vals)),
        "per_item": per_item,
        "qualitative": qualitative,
    }
    if baseline_per_item is not None:
        deltas = [float(r["delta_logp"]) for r in per_item]  # type: ignore[arg-type]
        summary["delta_logp_mean"] = float(np.mean(deltas))
        summary["delta_logp_median"] = float(np.median(deltas))
        summary["delta_logp_std"] = float(np.std(deltas))

    return summary
