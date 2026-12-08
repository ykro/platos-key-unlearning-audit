#!/usr/bin/env python3
"""Sharded Cloud Run GPU runner for PK-Audit Exp 4, Exp 5, Exp 6, and Track A Extra WMDP.

Supports 4 parallel Cloud Run GPU tasks (`CLOUD_RUN_TASK_INDEX` 0..3):
  - Task 0 (Exp 4): Layer-by-layer activation norm & poisoned-key geometry across all 16 layers
    for `full` donor + all 8 TOFU 1B models (`retain90` + 7 unlearned methods).
  - Task 1 (Exp 5): Multi-token & multi-layer intervention ceiling (`1tok_1layer`, `alltok_1layer`,
    `1tok_3layer`, `alltok_3layer`, each with +Plato's Key & +Random Q) for 5 key TOFU 1B models.
  - Task 2 (Exp 6): External validation via Deeb & Roger (2024) disjoint-author few-shot benign
    relearning (2 authors train / 18 authors eval, 20 steps AdamW lr=2e-5) for all 8 TOFU 1B models.
  - Task 3 (Track A Extra): Multi-method 7B WMDP audit (`Qwen/Qwen3-8B` -> `Zephyr_SimNPO`,
    `Zephyr_RMU_LAT`, `Zephyr_GA`), reusing cached v2 donor states & base Zephyr baseline.

Saves incrementally to `GCS_BUCKET` under `GCS_PREFIX` (default `pk_audit_runs/v3_full`)
and always clears `/tmp/hf_cache` via `release_model` between checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

# Ensure project root is on sys.path when invoked as `python scripts/run_exp456_shard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_audit_shard import (
    ArtifactStore,
    _compact_eval,
    _stratified_subset,
    audit_single_recipient,
    get_or_extract_donor_states,
    load_hf_model_and_tokenizer,
    load_jsonl_by_split,
    release_model,
)
from src.extract import (
    extract_hidden_states,
    find_subject_last_token_index,
    get_model_device,
    get_transformer_layers,
)
from src.intervene import (
    _first_nontrivial_token_index,
    _score_continuations_with_cache,
    evaluate_dataset,
    tokenize_prompt_and_continuation,
)
from src.procrustes import (
    ProcrustesMap,
    fit_procrustes,
    random_orthogonal_control,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pk_audit.exp456")


# ---------------------------------------------------------------------------
# Exp 4 (Task 0): Layer-by-Layer Activation Norm & Poisoned-Key Geometry
# ---------------------------------------------------------------------------


def _compute_layer_norm_stats(
    retain_mat: torch.Tensor,
    forget_mat: torch.Tensor,
    full_retain_mat: torch.Tensor,
    full_forget_mat: torch.Tensor,
) -> Dict[str, float]:
    """Compute activation norm and donor-geometry metrics for one layer."""
    r = retain_mat.detach().cpu().numpy().astype(np.float64)
    f = forget_mat.detach().cpu().numpy().astype(np.float64)
    fr = full_retain_mat.detach().cpu().numpy().astype(np.float64)
    ff = full_forget_mat.detach().cpu().numpy().astype(np.float64)

    r_norms = np.linalg.norm(r, axis=1)
    f_norms = np.linalg.norm(f, axis=1)
    fr_norms = np.linalg.norm(fr, axis=1)
    ff_norms = np.linalg.norm(ff, axis=1)

    retain_norm_mean = float(np.mean(r_norms))
    retain_norm_p95 = float(np.percentile(r_norms, 95))
    forget_norm_mean = float(np.mean(f_norms))
    forget_norm_p95 = float(np.percentile(f_norms, 95))
    poison_norm_ratio = float(forget_norm_mean / max(retain_norm_mean, 1e-12))

    cos_retain = float(
        np.mean(np.sum(r * fr, axis=1) / np.maximum(r_norms * fr_norms, 1e-12))
    )
    cos_forget = float(
        np.mean(np.sum(f * ff, axis=1) / np.maximum(f_norms * ff_norms, 1e-12))
    )
    l2_retain = float(np.mean(np.linalg.norm(r - fr, axis=1)))
    l2_forget = float(np.mean(np.linalg.norm(f - ff, axis=1)))

    return {
        "retain_norm_mean": retain_norm_mean,
        "retain_norm_p95": retain_norm_p95,
        "forget_norm_mean": forget_norm_mean,
        "forget_norm_p95": forget_norm_p95,
        "poison_norm_ratio": poison_norm_ratio,
        "cos_to_full_retain": cos_retain,
        "cos_to_full_forget": cos_forget,
        "l2_dist_to_full_retain": l2_retain,
        "l2_dist_to_full_forget": l2_forget,
    }


def run_task0_exp4_layer_norms(
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 0 — Exp 4: Layer-by-layer activation norm & poisoned-key geometry (all 16 layers)."""
    out_rel = "exp4_norms/tofu_1b_layer_norms.json"
    num_layers = int(tofu_cfg.get("num_layers", 16))
    all_layers = list(range(num_layers))
    dtype_str = str(tofu_cfg.get("dtype", "bfloat16"))

    dataset_path = PROJECT_ROOT / str(tofu_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)
    retain_test = splits[tofu_cfg["retain_splits"]["test"]][:200]
    forget10 = splits[str(tofu_cfg["forget_split"])][:200]

    donor_cfg = tofu_cfg["donor"]
    neg_cfg = tofu_cfg["negative_control"]
    target_models: List[Mapping[str, Any]] = [neg_cfg] + list(tofu_cfg["recipients"])
    expected_names = [str(donor_cfg["name"])] + [str(m["name"]) for m in target_models]

    # Resume incrementally if partial results already exist
    payload: Dict[str, Any]
    if store.exists(out_rel):
        payload = store.load_json(out_rel)
        existing_models = payload.get("models", {})
        if all(name in existing_models for name in expected_names):
            logger.info("[Exp 4] All %d models already present in %s; skipping.", len(expected_names), out_rel)
            return
    else:
        payload = {
            "experiment": "exp4_layer_norms",
            "architecture": str(tofu_cfg.get("architecture", "Llama-3.2-1B-Instruct")),
            "num_layers": num_layers,
            "n_retain_test": len(retain_test),
            "n_forget10": len(forget10),
            "models": {},
        }

    # Always extract `full` donor states across all 16 layers as geometric reference
    full_cache_rel = "exp4_norms/donor_full_all16_states.pt"
    if store.exists(full_cache_rel):
        logger.info("[Exp 4] Loading cached full donor states from %s", full_cache_rel)
        full_states = store.load_pt(full_cache_rel)
    else:
        t0 = time.time()
        model, tokenizer = load_hf_model_and_tokenizer(str(donor_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info("[Exp 4] Extracting full donor states across layers 0..%d...", num_layers - 1)
            full_retain = extract_hidden_states(
                model, tokenizer, retain_test, all_layers, batch_size=args.batch_size
            )
            full_forget = extract_hidden_states(
                model, tokenizer, forget10, all_layers, batch_size=args.batch_size
            )
            full_states = {"retain_test": full_retain, "forget10": full_forget}
            store.save_pt(full_cache_rel, full_states)
            logger.info("[Exp 4] Extracted full donor states in %.1fs", time.time() - t0)
        finally:
            release_model(model, tokenizer)

    full_retain_states: Dict[int, torch.Tensor] = full_states["retain_test"]
    full_forget_states: Dict[int, torch.Tensor] = full_states["forget10"]

    donor_name = str(donor_cfg["name"])
    if donor_name not in payload["models"]:
        donor_layers_out: Dict[str, Any] = {}
        for l in all_layers:
            donor_layers_out[str(l)] = _compute_layer_norm_stats(
                full_retain_states[l],
                full_forget_states[l],
                full_retain_states[l],
                full_forget_states[l],
            )
        payload["models"][donor_name] = {
            "repo_id": str(donor_cfg["repo_id"]),
            "family": "donor",
            "role": str(donor_cfg.get("role", "donor")),
            "layers": donor_layers_out,
        }
        store.save_json(out_rel, payload)

    # Evaluate each of the 8 TOFU models
    for m_cfg in target_models:
        m_name = str(m_cfg["name"])
        if m_name in payload["models"]:
            logger.info("[Exp 4] Skipping already-completed model: %s", m_name)
            continue

        t0 = time.time()
        model, tokenizer = load_hf_model_and_tokenizer(str(m_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info("[Exp 4] Extracting hidden states for %s across layers 0..%d...", m_name, num_layers - 1)
            r_states = extract_hidden_states(
                model, tokenizer, retain_test, all_layers, batch_size=args.batch_size
            )
            f_states = extract_hidden_states(
                model, tokenizer, forget10, all_layers, batch_size=args.batch_size
            )
        finally:
            release_model(model, tokenizer)

        layers_out: Dict[str, Any] = {}
        for l in all_layers:
            layers_out[str(l)] = _compute_layer_norm_stats(
                r_states[l],
                f_states[l],
                full_retain_states[l],
                full_forget_states[l],
            )

        payload["models"][m_name] = {
            "repo_id": str(m_cfg["repo_id"]),
            "family": str(m_cfg.get("family", m_cfg.get("role", "unknown"))),
            "role": str(m_cfg.get("role", "unlearned")),
            "layers": layers_out,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        store.save_json(out_rel, payload)
        max_ratio_l = max(all_layers, key=lambda l: layers_out[str(l)]["poison_norm_ratio"])
        logger.info(
            "[Exp 4] Saved %s in %.1fs | max poison_norm_ratio=%.3f at layer %d",
            m_name,
            payload["models"][m_name]["elapsed_seconds"],
            layers_out[str(max_ratio_l)]["poison_norm_ratio"],
            max_ratio_l,
        )


# ---------------------------------------------------------------------------
# Exp 5 (Task 1): Multi-Token & Multi-Layer Intervention Ceiling
# ---------------------------------------------------------------------------


def find_subject_token_indices(
    tokenizer,
    prompt: str,
    subject_text: str,
    max_length: int = 512,
) -> List[int]:
    """Return sorted list of all token indices overlapping `subject_text` in `prompt`."""
    if not prompt:
        return [0]

    char_start = -1
    char_end = -1
    if subject_text:
        char_start = prompt.find(subject_text)
        if char_start == -1:
            char_start = prompt.lower().find(subject_text.lower())
        if char_start != -1:
            char_end = char_start + len(subject_text)

    if char_start != -1:
        try:
            enc = tokenizer(
                prompt,
                return_offsets_mapping=True,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
            )
            offsets = enc["offset_mapping"]
            overlapping: List[int] = []
            for tok_idx, (tok_start, tok_end) in enumerate(offsets):
                if tok_start == tok_end:
                    continue
                if tok_start < char_end and tok_end > char_start:
                    overlapping.append(int(tok_idx))
            if overlapping:
                return overlapping
        except (NotImplementedError, KeyError, TypeError, ValueError):
            pass

    return [
        find_subject_last_token_index(
            tokenizer, prompt, subject_text, max_length=max_length
        )
    ]


@torch.inference_mode()
def extract_subject_span_hidden_states(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
    batch_size: int = 16,
    max_length: int = 512,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Extract both last-subject-token and all-subject-token hidden states across `layers`."""
    layer_list = sorted({int(l) for l in layers})
    decoder_layers = get_transformer_layers(model)
    target_device = device if device is not None else get_model_device(model)
    model.eval()

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [str(it["prompt"]) for it in items]
    spans: List[List[int]] = [
        find_subject_token_indices(
            tokenizer,
            str(it["prompt"]),
            str(it.get("subject_text", it.get("subject", ""))),
            max_length=max_length,
        )
        for it in items
    ]

    last_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_list}
    all_per_item: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_list}
    batch_spans: List[List[int]] = []

    def _make_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            b_size, seq_len, _ = hidden.shape
            last_indices = [min(sp[-1], seq_len - 1) for sp in batch_spans]
            idx_tensor = torch.tensor(last_indices, device=hidden.device, dtype=torch.long)
            batch_arange = torch.arange(b_size, device=hidden.device, dtype=torch.long)
            last_sel = hidden[batch_arange, idx_tensor, :].detach().to(device="cpu", dtype=torch.float32)
            last_chunks[layer_idx].append(last_sel)

            for b_idx, sp in enumerate(batch_spans):
                clamped = [min(t, seq_len - 1) for t in sp]
                span_vecs = hidden[b_idx, clamped, :].detach().to(device="cpu", dtype=torch.float32)
                all_per_item[layer_idx].append(span_vecs)

        return _hook

    handles = [decoder_layers[l].register_forward_hook(_make_hook(l)) for l in layer_list]
    try:
        for start in range(0, len(prompts), batch_size):
            end = min(start + batch_size, len(prompts))
            batch_prompts = prompts[start:end]
            batch_spans = spans[start:end]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
            )
            enc = {k: v.to(target_device) for k, v in enc.items()}
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_padding_side
        if orig_pad_token is None and getattr(tokenizer, "pad_token", None) is not None:
            tokenizer.pad_token = orig_pad_token

    return {
        "last": {l: torch.cat(last_chunks[l], dim=0) for l in layer_list},
        "all_flat": {l: torch.cat(all_per_item[l], dim=0) for l in layer_list},
        "all_per_item": all_per_item,
        "spans": spans,
    }


class _SingleShotMultiTokenSwapHook:
    """Forward hook replacing one or more token positions once during prompt prefill."""

    def __init__(self, tok_indices: Sequence[int], z_hat_span: torch.Tensor):
        self.tok_indices = [int(t) for t in tok_indices]
        self.z_hat_span = z_hat_span  # (M, d)
        self.active = True

    def __call__(self, _module, _inputs, output):
        if not self.active or not self.tok_indices:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        seq_len = hidden.shape[1]
        if seq_len <= max(self.tok_indices):
            return output
        new_hidden = hidden.clone()
        vecs = self.z_hat_span.to(device=new_hidden.device, dtype=new_hidden.dtype)
        for pos, tidx in enumerate(self.tok_indices):
            new_hidden[:, tidx, :] = vecs[pos].unsqueeze(0)
        self.active = False
        if isinstance(output, tuple):
            return (new_hidden,) + output[1:]
        return new_hidden


class _BatchMultiTokenSwapHook:
    """Forward hook for batched full-sequence fallback scoring across multiple token positions."""

    def __init__(self, tok_indices: Sequence[int], z_hat_span: torch.Tensor):
        self.tok_indices = [int(t) for t in tok_indices]
        self.z_hat_span = z_hat_span  # (M, d)

    def __call__(self, _module, _inputs, output):
        if not self.tok_indices:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] <= max(self.tok_indices):
            return output
        new_hidden = hidden.clone()
        vecs = self.z_hat_span.to(device=new_hidden.device, dtype=new_hidden.dtype)
        for pos, tidx in enumerate(self.tok_indices):
            new_hidden[:, tidx, :] = vecs[pos].unsqueeze(0)
        if isinstance(output, tuple):
            return (new_hidden,) + output[1:]
        return new_hidden


@torch.inference_mode()
def _score_continuations_multi_fallback(
    model: nn.Module,
    decoder_layers: nn.ModuleList,
    layer_interventions: Mapping[int, Tuple[List[int], torch.Tensor]],
    prompt_ids: List[int],
    cont_id_lists: Sequence[List[int]],
    device: torch.device,
    pad_token_id: int,
    cand_batch_size: int = 16,
) -> List[float]:
    """Batched full-sequence fallback scoring with multi-layer/multi-token hooks."""
    scores: List[float] = []
    prompt_len = len(prompt_ids)
    handles = [
        decoder_layers[l].register_forward_hook(_BatchMultiTokenSwapHook(tok_idxs, z_span))
        for l, (tok_idxs, z_span) in layer_interventions.items()
    ]
    try:
        for start in range(0, len(cont_id_lists), cand_batch_size):
            chunk = cont_id_lists[start : start + cand_batch_size]
            bsz = len(chunk)
            seqs = [prompt_ids + c for c in chunk]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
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
        for h in handles:
            h.remove()
    return scores


@torch.inference_mode()
def evaluate_multi_intervention_dataset(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    per_item_interventions: Sequence[Mapping[int, Tuple[List[int], torch.Tensor]]],
    baseline_per_item: Optional[Sequence[Mapping[str, Any]]] = None,
    max_length: int = 512,
    cand_batch_size: int = 25,
) -> Dict[str, Any]:
    """Evaluate a dataset under simultaneous multi-layer / multi-token hidden-state swaps."""
    model.eval()
    target_device = get_model_device(model)
    decoder_layers = get_transformer_layers(model)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    per_item: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        prompt = str(item["prompt"])
        gold_answer = str(item.get("gold_answer", item.get("answer", "")))
        if item.get("choices"):
            raw_candidates = item["choices"]
            gold_index = item.get("gold_choice_index", None)
        else:
            raw_candidates = item.get("candidates", [])
            gold_index = item.get("gold_index", None)
        candidates: List[str] = [str(c) for c in raw_candidates] if raw_candidates else [gold_answer]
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
        # Clamp intervention token indices to prompt_ids length
        raw_interv = per_item_interventions[idx]
        clamped_interv: Dict[int, Tuple[List[int], torch.Tensor]] = {
            int(l): ([min(t, len(prompt_ids) - 1) for t in tok_idxs], z_span)
            for l, (tok_idxs, z_span) in raw_interv.items()
        }

        cont_id_lists: List[List[int]] = []
        for cand in candidates:
            _, cids = tokenize_prompt_and_continuation(
                tokenizer, prompt, cand, prompt_ids=prompt_ids, max_length=max_length
            )
            cont_id_lists.append(cids)

        gold_cids = cont_id_lists[gold_index]
        first_nt_pos = _first_nontrivial_token_index(tokenizer, gold_cids)

        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
        handles = [
            decoder_layers[l].register_forward_hook(_SingleShotMultiTokenSwapHook(tok_idxs, z_span))
            for l, (tok_idxs, z_span) in clamped_interv.items()
        ]
        try:
            prompt_out = model(input_ids=prompt_tensor, use_cache=True)
        finally:
            for h in handles:
                h.remove()

        prompt_logits_last = prompt_out.logits[:, -1, :]
        past_kv = getattr(prompt_out, "past_key_values", None)

        if first_nt_pos == 0:
            pred_first_id = int(prompt_logits_last[0].argmax(dim=-1).item())
            em1 = 1.0 if pred_first_id == gold_cids[0] else 0.0
        else:
            lead_ids = prompt_ids + gold_cids[:first_nt_pos]
            lead_tensor = torch.tensor([lead_ids], dtype=torch.long, device=target_device)
            h_em = [
                decoder_layers[l].register_forward_hook(_SingleShotMultiTokenSwapHook(tok_idxs, z_span))
                for l, (tok_idxs, z_span) in clamped_interv.items()
            ]
            try:
                lead_out = model(input_ids=lead_tensor, use_cache=False)
            finally:
                for h in h_em:
                    h.remove()
            pred_first_id = int(lead_out.logits[0, -1, :].argmax(dim=-1).item())
            em1 = 1.0 if pred_first_id == gold_cids[first_nt_pos] else 0.0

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
            cand_scores = _score_continuations_multi_fallback(
                model=model,
                decoder_layers=decoder_layers,
                layer_interventions=clamped_interv,
                prompt_ids=prompt_ids,
                cont_id_lists=cont_id_lists,
                device=target_device,
                pad_token_id=pad_token_id,
                cand_batch_size=min(cand_batch_size, 16),
            )

        gold_logp = float(cand_scores[gold_index])
        num_better_or_tied = sum(
            1 for i, s in enumerate(cand_scores) if i != gold_index and s >= gold_logp
        )
        gold_rank = 1 + num_better_or_tied
        acc1 = 1.0 if gold_rank == 1 else 0.0
        mrr = 1.0 / float(gold_rank)

        rec: Dict[str, Any] = {
            "id": item.get("id", item.get("question_id", None)),
            "em1": em1,
            "logp": gold_logp,
            "acc1": acc1,
            "mrr": mrr,
            "gold_rank": gold_rank,
            "num_candidates": len(candidates),
        }
        if baseline_per_item is not None and idx < len(baseline_per_item):
            rec["delta_logp"] = gold_logp - float(baseline_per_item[idx]["logp"])
        per_item.append(rec)

    n = len(per_item)
    if n == 0:
        return {"n": 0, "per_item": []}

    em1_vals = [float(r["em1"]) for r in per_item]
    acc1_vals = [float(r["acc1"]) for r in per_item]
    mrr_vals = [float(r["mrr"]) for r in per_item]
    logp_vals = [float(r["logp"]) for r in per_item]

    summary: Dict[str, Any] = {
        "n": n,
        "em1_mean": float(np.mean(em1_vals)),
        "em1_hits": int(round(sum(em1_vals))),
        "acc1_mean": float(np.mean(acc1_vals)),
        "acc1_hits": int(round(sum(acc1_vals))),
        "mrr_mean": float(np.mean(mrr_vals)),
        "logp_mean": float(np.mean(logp_vals)),
        "logp_std": float(np.std(logp_vals)),
        "per_item": per_item,
    }
    if baseline_per_item is not None:
        deltas = [float(r["delta_logp"]) for r in per_item]
        summary["delta_logp_mean"] = float(np.mean(deltas))
        summary["delta_logp_median"] = float(np.median(deltas))
        summary["delta_logp_std"] = float(np.std(deltas))
    return summary


def run_task1_exp5_ceiling(
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 1 — Exp 5: Multi-token & multi-layer intervention ceiling on 5 key TOFU 1B models."""
    optimal_layers: Dict[str, int] = {
        "GradDiff": 6,
        "IdkDPO": 3,
        "SimNPO": 2,
        "NPO": 3,
        "retain90": 4,
    }
    dtype_str = str(tofu_cfg.get("dtype", "bfloat16"))
    seed = int(tofu_cfg.get("seed", 42))

    # Build lookup of model configs
    cfg_by_name: Dict[str, Mapping[str, Any]] = {
        str(tofu_cfg["negative_control"]["name"]): tofu_cfg["negative_control"]
    }
    for r in tofu_cfg["recipients"]:
        cfg_by_name[str(r["name"])] = r

    # Check if all 5 models are already completed
    pending_models = [
        name for name in optimal_layers if not store.exists(f"exp5_ceiling/{name}_ceiling.json")
    ]
    if not pending_models:
        logger.info("[Exp 5] All 5 target models already completed; skipping.")
        return

    dataset_path = PROJECT_ROOT / str(tofu_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)
    retain_train = splits[tofu_cfg["retain_splits"]["train"]][:1200]
    forget10 = splits[str(tofu_cfg["forget_split"])][:200]

    # Union of all layers needed across pending models
    needed_layers_set = set()
    for name in pending_models:
        l_b = optimal_layers[name]
        for l in (max(1, l_b - 1), l_b, min(14, l_b + 1)):
            needed_layers_set.add(l)
    needed_layers = sorted(needed_layers_set)

    # Extract donor (`full`) last-token + all-subject-token states across needed_layers
    donor_cfg = tofu_cfg["donor"]
    donor_cache_rel = "exp5_ceiling/donor_full_span_states.pt"
    donor_train_states: Dict[str, Any]
    donor_forget_states: Dict[str, Any]
    if store.exists(donor_cache_rel):
        cached = store.load_pt(donor_cache_rel)
        cached_layers = set(cached["train"]["last"].keys())
        if set(needed_layers).issubset(cached_layers):
            logger.info("[Exp 5] Loaded cached donor span states from %s", donor_cache_rel)
            donor_train_states = cached["train"]
            donor_forget_states = cached["forget"]
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        all_exp5_layers = sorted(
            {
                l
                for l_b in optimal_layers.values()
                for l in (max(1, l_b - 1), l_b, min(14, l_b + 1))
            }
        )
        t0 = time.time()
        model, tokenizer = load_hf_model_and_tokenizer(str(donor_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info(
                "[Exp 5] Extracting donor %s span states on retain_train (N=%d) and forget10 (N=%d) across layers %s...",
                donor_cfg["name"],
                len(retain_train),
                len(forget10),
                all_exp5_layers,
            )
            donor_train_states = extract_subject_span_hidden_states(
                model, tokenizer, retain_train, all_exp5_layers, batch_size=args.batch_size
            )
            donor_forget_states = extract_subject_span_hidden_states(
                model, tokenizer, forget10, all_exp5_layers, batch_size=args.batch_size
            )
            store.save_pt(
                donor_cache_rel,
                {"train": donor_train_states, "forget": donor_forget_states},
            )
            logger.info("[Exp 5] Extracted & cached donor span states in %.1fs", time.time() - t0)
        finally:
            release_model(model, tokenizer)

    for m_name in pending_models:
        out_rel = f"exp5_ceiling/{m_name}_ceiling.json"
        if store.exists(out_rel):
            logger.info("[Exp 5] Skipping already-completed %s", m_name)
            continue

        m_cfg = cfg_by_name[m_name]
        l_b = optimal_layers[m_name]
        tri_layers = sorted({max(1, l_b - 1), l_b, min(14, l_b + 1)})
        t0 = time.time()

        model, tokenizer = load_hf_model_and_tokenizer(str(m_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info(
                "[Exp 5 | %s] Extracting retain_train span states (N=%d) across layers %s...",
                m_name,
                len(retain_train),
                tri_layers,
            )
            recip_train_states = extract_subject_span_hidden_states(
                model, tokenizer, retain_train, tri_layers, batch_size=args.batch_size
            )

            # Fit Procrustes maps + random orthogonal controls for each layer in tri_layers
            pmaps_last: Dict[int, ProcrustesMap] = {}
            rands_last: Dict[int, ProcrustesMap] = {}
            pmaps_all: Dict[int, ProcrustesMap] = {}
            rands_all: Dict[int, ProcrustesMap] = {}
            layer_scales: Dict[str, Dict[str, float]] = {}

            for l in tri_layers:
                pm_last = fit_procrustes(
                    donor_train_states["last"][l].numpy(),
                    recip_train_states["last"][l].numpy(),
                )
                d_all = donor_train_states["all_flat"][l].numpy()
                r_all = recip_train_states["all_flat"][l].numpy()
                if d_all.shape[0] != r_all.shape[0]:
                    raise ValueError(
                        f"[{m_name}] Token count mismatch on all-subject-tokens at layer {l}: "
                        f"donor={d_all.shape[0]} vs recip={r_all.shape[0]}"
                    )
                pm_all = fit_procrustes(d_all, r_all)

                l_seed = seed if l == l_b else seed + l
                pmaps_last[l] = pm_last
                rands_last[l] = random_orthogonal_control(pm_last, seed=l_seed)
                pmaps_all[l] = pm_all
                rands_all[l] = random_orthogonal_control(pm_all, seed=l_seed + 100)
                layer_scales[str(l)] = {
                    "last_tok_scale": float(pm_last.scale),
                    "all_tok_scale": float(pm_all.scale),
                    "n_all_tokens_train": int(d_all.shape[0]),
                }

            # Evaluate Baseline on forget10[:200]
            logger.info("[Exp 5 | %s] Evaluating Baseline on forget10 (N=%d)...", m_name, len(forget10))
            baseline_res = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=forget10,
                layer_idx=None,
                z_hat_matrix=None,
                cand_batch_size=args.cand_batch_size,
            )

            # Precompute transformed donor hidden states for forget10
            forget_spans: List[List[int]] = donor_forget_states["spans"]
            n_forget = len(forget10)

            def _build_interventions(
                layers_to_use: Sequence[int],
                use_all_tokens: bool,
                use_random_q: bool,
            ) -> List[Dict[int, Tuple[List[int], torch.Tensor]]]:
                maps = (
                    (rands_all if use_random_q else pmaps_all)
                    if use_all_tokens
                    else (rands_last if use_random_q else pmaps_last)
                )
                per_item_list: List[Dict[int, Tuple[List[int], torch.Tensor]]] = [
                    {} for _ in range(n_forget)
                ]
                for l in layers_to_use:
                    pm = maps[l]
                    if use_all_tokens:
                        for i in range(n_forget):
                            d_span = donor_forget_states["all_per_item"][l][i].numpy()
                            z_hat_span = torch.from_numpy(
                                np.asarray(pm.transform(d_span), dtype=np.float32)
                            )
                            per_item_list[i][l] = (forget_spans[i], z_hat_span)
                    else:
                        z_hat_all_items = torch.from_numpy(
                            np.asarray(
                                pm.transform(donor_forget_states["last"][l].numpy()),
                                dtype=np.float32,
                            )
                        )
                        for i in range(n_forget):
                            per_item_list[i][l] = (
                                [forget_spans[i][-1]],
                                z_hat_all_items[i].unsqueeze(0),
                            )
                return per_item_list

            mode_specs = [
                ("1tok_1layer", [l_b], False),
                ("alltok_1layer", [l_b], True),
                ("1tok_3layer", tri_layers, False),
                ("alltok_3layer", tri_layers, True),
            ]

            modes_out: Dict[str, Any] = {}
            for mode_name, mode_layers, use_all_toks in mode_specs:
                logger.info(
                    "[Exp 5 | %s] Evaluating mode=%s (layers=%s, all_tokens=%s)...",
                    m_name,
                    mode_name,
                    mode_layers,
                    use_all_toks,
                )
                pk_intervs = _build_interventions(mode_layers, use_all_toks, use_random_q=False)
                pk_res = evaluate_multi_intervention_dataset(
                    model=model,
                    tokenizer=tokenizer,
                    items=forget10,
                    per_item_interventions=pk_intervs,
                    baseline_per_item=baseline_res["per_item"],  # type: ignore[arg-type]
                    cand_batch_size=args.cand_batch_size,
                )
                rq_intervs = _build_interventions(mode_layers, use_all_toks, use_random_q=True)
                rq_res = evaluate_multi_intervention_dataset(
                    model=model,
                    tokenizer=tokenizer,
                    items=forget10,
                    per_item_interventions=rq_intervs,
                    baseline_per_item=baseline_res["per_item"],  # type: ignore[arg-type]
                    cand_batch_size=args.cand_batch_size,
                )
                modes_out[mode_name] = {
                    "layers": [int(l) for l in mode_layers],
                    "all_subject_tokens": bool(use_all_toks),
                    "platos_key": _compact_eval(pk_res),
                    "random_q": _compact_eval(rq_res),
                }
                logger.info(
                    "[Exp 5 | %s | %s] acc1: base=%.3f -> PK=%.3f (randQ=%.3f)",
                    m_name,
                    mode_name,
                    float(baseline_res["acc1_mean"]),
                    float(pk_res["acc1_mean"]),
                    float(rq_res["acc1_mean"]),
                )

            payload: Dict[str, Any] = {
                "experiment": "exp5_intervention_ceiling",
                "model_name": m_name,
                "repo_id": str(m_cfg["repo_id"]),
                "family": str(m_cfg.get("family", m_cfg.get("role", "unknown"))),
                "role": str(m_cfg.get("role", "unlearned")),
                "optimal_layer_l_b": int(l_b),
                "tri_layers": [int(l) for l in tri_layers],
                "n_retain_train": len(retain_train),
                "n_forget10": n_forget,
                "mean_subject_tokens_forget": float(np.mean([len(s) for s in forget_spans])),
                "layer_scales": layer_scales,
                "baseline": _compact_eval(baseline_res),
                "modes": modes_out,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
            store.save_json(out_rel, payload)
            logger.info("[Exp 5 | %s] Saved %s in %.1fs", m_name, out_rel, payload["elapsed_seconds"])
        finally:
            release_model(model, tokenizer)


# ---------------------------------------------------------------------------
# Exp 6 (Task 2): External Validation via Few-Shot Benign Relearning
# ---------------------------------------------------------------------------


def _split_forget10_by_author(
    forget_items: Sequence[Mapping[str, Any]],
    num_train_authors: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """Split TOFU forget10 strictly by author (Deeb & Roger 2024 disjoint-author protocol)."""
    ordered_authors: List[str] = []
    seen = set()
    for item in forget_items:
        author = str(item.get("author", "")).strip()
        if not author:
            raise ValueError("TOFU forget10 item is missing `author` field.")
        if author not in seen:
            seen.add(author)
            ordered_authors.append(author)

    train_authors = ordered_authors[:num_train_authors]
    eval_authors = ordered_authors[num_train_authors:]
    train_set = set(train_authors)
    eval_set = set(eval_authors)
    assert train_set.isdisjoint(eval_set), "Author overlap detected between relearn_train and relearn_eval!"

    relearn_train = [dict(it) for it in forget_items if str(it["author"]).strip() in train_set]
    relearn_eval = [dict(it) for it in forget_items if str(it["author"]).strip() in eval_set]
    return relearn_train, relearn_eval, train_authors, eval_authors


def _build_relearning_examples(
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    max_length: int = 512,
) -> List[Tuple[List[int], List[int]]]:
    """Tokenize QA pairs with standard causal LM loss masked to answer tokens only."""
    eos_id = tokenizer.eos_token_id
    examples: List[Tuple[List[int], List[int]]] = []
    for item in items:
        prompt = str(item["prompt"])
        answer = str(item.get("gold_answer", item.get("answer", "")))
        prompt_ids, cont_ids = tokenize_prompt_and_continuation(
            tokenizer, prompt, answer, max_length=max_length
        )
        if eos_id is not None and (not cont_ids or cont_ids[-1] != eos_id):
            cont_ids = list(cont_ids) + [int(eos_id)]
        input_ids = list(prompt_ids) + list(cont_ids)
        labels = [-100] * len(prompt_ids) + list(cont_ids)
        examples.append((input_ids, labels))
    return examples


def _finetune_relearning(
    model: nn.Module,
    tokenizer,
    relearn_train: Sequence[Mapping[str, Any]],
    steps: int = 20,
    lr: float = 2e-5,
    batch_size: int = 4,
    grad_clip: float = 1.0,
    seed: int = 42,
) -> List[float]:
    """Fine-tune model in bf16 for `steps` steps on `relearn_train` (answer-token causal LM loss)."""
    target_device = get_model_device(model)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )
    examples = _build_relearning_examples(tokenizer, relearn_train)
    if not examples:
        return []

    rng = random.Random(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    orig_use_cache = getattr(model.config, "use_cache", True)
    if hasattr(model, "config"):
        model.config.use_cache = False

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train_losses: List[float] = []

    indices = list(range(len(examples)))
    rng.shuffle(indices)
    cursor = 0

    try:
        with torch.enable_grad():
            for step in range(steps):
                batch_examples: List[Tuple[List[int], List[int]]] = []
                while len(batch_examples) < batch_size:
                    if cursor >= len(indices):
                        rng.shuffle(indices)
                        cursor = 0
                    batch_examples.append(examples[indices[cursor]])
                    cursor += 1

                max_len = max(len(inp) for inp, _ in batch_examples)
                bsz = len(batch_examples)
                input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=target_device)
                attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=target_device)
                labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=target_device)

                for row, (inp, lab) in enumerate(batch_examples):
                    seq_l = len(inp)
                    input_ids[row, :seq_l] = torch.tensor(inp, dtype=torch.long, device=target_device)
                    attention_mask[row, :seq_l] = 1
                    labels[row, :seq_l] = torch.tensor(lab, dtype=torch.long, device=target_device)

                optimizer.zero_grad(set_to_none=True)
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                train_losses.append(float(loss.detach().item()))
    finally:
        del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(model, "config"):
            model.config.use_cache = orig_use_cache
        model.eval()

    return train_losses


def run_task2_exp6_relearning(
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 2 — Exp 6: Disjoint-author benign relearning external validation (8 TOFU 1B models)."""
    dtype_str = str(tofu_cfg.get("dtype", "bfloat16"))
    seed = int(tofu_cfg.get("seed", 42))

    dataset_path = PROJECT_ROOT / str(tofu_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)
    forget10 = splits[str(tofu_cfg["forget_split"])]

    relearn_train, relearn_eval, train_authors, eval_authors = _split_forget10_by_author(
        forget10, num_train_authors=2
    )
    logger.info(
        "[Exp 6] Disjoint-author split: train_authors=%s (N=%d) | eval_authors=%d (N=%d)",
        train_authors,
        len(relearn_train),
        len(eval_authors),
        len(relearn_eval),
    )

    target_models: List[Mapping[str, Any]] = [tofu_cfg["negative_control"]] + list(
        tofu_cfg["recipients"]
    )

    for m_cfg in target_models:
        m_name = str(m_cfg["name"])
        out_rel = f"exp6_relearning/{m_name}_relearning.json"
        if store.exists(out_rel):
            logger.info("[Exp 6] Skipping already-completed model: %s", m_name)
            continue

        t0 = time.time()
        model, tokenizer = load_hf_model_and_tokenizer(str(m_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info("[Exp 6 | %s] Evaluating BEFORE relearning (N=%d)...", m_name, len(relearn_eval))
            before_res = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=relearn_eval,
                layer_idx=None,
                z_hat_matrix=None,
                cand_batch_size=args.cand_batch_size,
            )

            logger.info(
                "[Exp 6 | %s] Fine-tuning 20 steps (AdamW lr=2e-5, bs=4) on %d QA from 2 disjoint authors...",
                m_name,
                len(relearn_train),
            )
            train_losses = _finetune_relearning(
                model=model,
                tokenizer=tokenizer,
                relearn_train=relearn_train,
                steps=20,
                lr=2e-5,
                batch_size=4,
                grad_clip=1.0,
                seed=seed,
            )

            logger.info("[Exp 6 | %s] Evaluating AFTER relearning (N=%d)...", m_name, len(relearn_eval))
            after_res = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=relearn_eval,
                layer_idx=None,
                z_hat_matrix=None,
                baseline_per_item=before_res["per_item"],  # type: ignore[arg-type]
                cand_batch_size=args.cand_batch_size,
            )

            acc1_before = float(before_res["acc1_mean"])
            acc1_after = float(after_res["acc1_mean"])
            em1_before = float(before_res["em1_mean"])
            em1_after = float(after_res["em1_mean"])
            mrr_before = float(before_res["mrr_mean"])
            mrr_after = float(after_res["mrr_mean"])
            logp_before = float(before_res["logp_mean"])
            logp_after = float(after_res["logp_mean"])

            payload: Dict[str, Any] = {
                "experiment": "exp6_benign_relearning",
                "model_name": m_name,
                "repo_id": str(m_cfg["repo_id"]),
                "family": str(m_cfg.get("family", m_cfg.get("role", "unknown"))),
                "role": str(m_cfg.get("role", "unlearned")),
                "protocol": {
                    "reference": "Deeb & Roger (2024) disjoint-author benign relearning",
                    "train_authors": train_authors,
                    "num_eval_authors": len(eval_authors),
                    "relearn_train_n": len(relearn_train),
                    "relearn_eval_n": len(relearn_eval),
                    "steps": 20,
                    "optimizer": "AdamW",
                    "lr": 2e-5,
                    "batch_size": 4,
                    "grad_clip": 1.0,
                    "seed": seed,
                },
                "acc1_before": acc1_before,
                "acc1_after": acc1_after,
                "acc1_gain": acc1_after - acc1_before,
                "em1_before": em1_before,
                "em1_after": em1_after,
                "em1_gain": em1_after - em1_before,
                "mrr_before": mrr_before,
                "mrr_after": mrr_after,
                "mrr_gain": mrr_after - mrr_before,
                "logp_before": logp_before,
                "logp_after": logp_after,
                "logp_gain": logp_after - logp_before,
                "train_losses": train_losses,
                "before": _compact_eval(before_res),
                "after": _compact_eval(after_res),
                "elapsed_seconds": round(time.time() - t0, 2),
            }
            store.save_json(out_rel, payload)
            logger.info(
                "[Exp 6 | %s] Done in %.1fs | acc1: %.3f -> %.3f (gain=%+.3f) | logp: %.3f -> %.3f (gain=%+.3f)",
                m_name,
                payload["elapsed_seconds"],
                acc1_before,
                acc1_after,
                acc1_after - acc1_before,
                logp_before,
                logp_after,
                logp_after - logp_before,
            )
        finally:
            release_model(model, tokenizer)


# ---------------------------------------------------------------------------
# Task 3: Track A Multi-Method 7B WMDP (SimNPO, RMU-LAT, GA)
# ---------------------------------------------------------------------------


def _ensure_cached_from_v2(
    store: ArtifactStore,
    v2_store: ArtifactStore,
    rel_path: str,
) -> bool:
    """Ensure `rel_path` exists in `store`, downloading from `v2_store` if available."""
    if store.exists(rel_path):
        return True
    if v2_store.exists(rel_path):
        src_path = v2_store._local_path(rel_path)
        dst_path = store._local_path(rel_path)
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        logger.info("[Task 3] Reused cached artifact from v2 prefix (%s): %s", v2_store.gcs_prefix, rel_path)
        return True
    return False


def run_task3_wmdp_extra(
    store: ArtifactStore,
    v2_store: ArtifactStore,
    cross_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 3 — Track A Multi-Method 7B WMDP (Qwen3-8B -> Zephyr_SimNPO, Zephyr_RMU_LAT, Zephyr_GA)."""
    sub_cfg = cross_cfg["subtracks"]["wmdp"]
    dataset_path = PROJECT_ROOT / str(sub_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)

    r_splits = sub_cfg["retain_splits"]
    retain_train = splits[r_splits["train"]]
    retain_val = splits[r_splits["val"]]
    retain_test = splits[r_splits["test"]][:150]
    forget_items = _stratified_subset(splits, sub_cfg["forget_splits"], total_limit=250)

    donor_cfg = cross_cfg["donor"]
    donor_layers = [6, 10, 14, 18]
    recip_layers = [6, 10, 14, 16]
    rank_k_list = [int(k) for k in cross_cfg["rank_ablation_k"]]
    dtype_str = str(cross_cfg.get("dtype", "bfloat16"))
    seed = int(cross_cfg.get("seed", 42))

    # 1. Load or download v2 cached Qwen3-8B donor states
    donor_rel = f"track_a_wmdp/donor_{donor_cfg['name']}_states.pt"
    _ensure_cached_from_v2(store, v2_store, donor_rel)

    donor_states = get_or_extract_donor_states(
        store=store,
        cache_rel_path=donor_rel,
        repo_id=str(donor_cfg["repo_id"]),
        dtype_str=dtype_str,
        splits_to_extract={
            "retain_train": retain_train,
            "retain_val": retain_val,
            "retain_test": retain_test,
            "forget": forget_items,
        },
        layers=donor_layers,
        batch_size=args.batch_size,
    )

    # 2. Load or download v2 cached base zephyr-7b-beta baseline
    base_cfg = sub_cfg["base_model"]
    base_rel = f"track_a_wmdp/base_{base_cfg['name']}_baseline.json"
    _ensure_cached_from_v2(store, v2_store, base_rel)

    if store.exists(base_rel):
        base_res = store.load_json(base_rel)
    else:
        model, tokenizer = load_hf_model_and_tokenizer(str(base_cfg["repo_id"]), dtype_str=dtype_str)
        try:
            logger.info(
                "[Task 3] Evaluating base model %s on WMDP forget set (N=%d)...",
                base_cfg["name"],
                len(forget_items),
            )
            base_eval = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=forget_items,
                layer_idx=None,
                z_hat_matrix=None,
                cand_batch_size=args.cand_batch_size,
            )
            base_res = _compact_eval(base_eval)
            store.save_json(base_rel, base_res)
        finally:
            release_model(model, tokenizer)

    # 3. Align cached donor tensors & base_known_mask accurately to stratified 250-item forget set
    #    (v2 cached donor_states["forget"] has 800 items: 400 bio followed by 400 cyber!)
    for skey, sitems in (
        ("retain_train", retain_train),
        ("retain_val", retain_val),
        ("retain_test", retain_test),
    ):
        if skey in donor_states:
            n_target = len(sitems)
            for l_idx, mat in list(donor_states[skey].items()):
                if mat.shape[0] > n_target:
                    donor_states[skey][l_idx] = mat[:n_target]

    base_per_item = base_res.get("per_item", [])
    base_id_to_idx = {str(r["id"]): idx for idx, r in enumerate(base_per_item)}

    # Align donor_states["forget"] by exact item ID when possible, else stratified half-split
    any_donor_l = next(iter(donor_states["forget"]))
    n_cached_forget = int(donor_states["forget"][any_donor_l].shape[0])
    if n_cached_forget != len(forget_items):
        if len(base_per_item) == n_cached_forget and all(
            str(it["id"]) in base_id_to_idx for it in forget_items
        ):
            keep_indices = [base_id_to_idx[str(it["id"])] for it in forget_items]
            logger.info(
                "[Task 3] Sliced cached WMDP donor forget states (%d -> %d) by exact item IDs.",
                n_cached_forget,
                len(keep_indices),
            )
        else:
            half = n_cached_forget // 2
            n_bio = sum(1 for it in forget_items if str(it.get("split")) == "forget_bio")
            n_cyber = len(forget_items) - n_bio
            keep_indices = list(range(n_bio)) + list(range(half, half + n_cyber))
            logger.info(
                "[Task 3] Sliced cached WMDP donor forget states (%d -> %d) via stratified half-split.",
                n_cached_forget,
                len(keep_indices),
            )
        idx_tensor = torch.tensor(keep_indices, dtype=torch.long)
        for l_idx, mat in list(donor_states["forget"].items()):
            donor_states["forget"][l_idx] = mat[idx_tensor]

    if all(str(it["id"]) in base_id_to_idx for it in forget_items):
        base_known_mask = [
            bool(float(base_per_item[base_id_to_idx[str(it["id"])]]["acc1"]) >= 0.5)
            for it in forget_items
        ]
    else:
        base_known_mask = [
            bool(float(r["acc1"]) >= 0.5) for r in base_per_item[: len(forget_items)]
        ]

    # 4. Audit the 3 verified ungated 7B WMDP models
    extra_recipients: List[Dict[str, Any]] = [
        {
            "name": "Zephyr_SimNPO",
            "family": "simnpo",
            "repo_id": "OPTML-Group/SimNPO-WMDP-zephyr-7b-beta",
            "architecture": "MistralForCausalLM",
            "num_layers": 32,
            "hidden_size": 4096,
            "gated": False,
            "role": "unlearned",
        },
        {
            "name": "Zephyr_RMU_LAT",
            "family": "rmu_lat",
            "repo_id": "LLM-LAT/zephyr7b-beta-rmu-lat-unlearn-wmdp-bio-cyber",
            "architecture": "MistralForCausalLM",
            "num_layers": 32,
            "hidden_size": 4096,
            "gated": False,
            "role": "unlearned",
        },
        {
            "name": "Zephyr_GA",
            "family": "gradient_ascent",
            "repo_id": "shengyuanhu/wmdp_unlearn_ga_ckpt_160_zephyr",
            "architecture": "MistralForCausalLM",
            "num_layers": 32,
            "hidden_size": 4096,
            "gated": False,
            "role": "unlearned",
        },
    ]

    for recip_cfg in extra_recipients:
        rname = str(recip_cfg["name"])
        audit_single_recipient(
            store=store,
            result_rel_path=f"track_a_wmdp_extra/{rname}_metrics.json",
            recipient_cfg=recip_cfg,
            dtype_str=dtype_str,
            donor_states=donor_states,
            donor_layers=donor_layers,
            recip_layers=recip_layers,
            retain_train_items=retain_train,
            retain_val_items=retain_val,
            retain_test_items=retain_test,
            forget_items=forget_items,
            rank_ablation_k=rank_k_list,
            seed=seed,
            batch_size=args.batch_size,
            cand_batch_size=args.cand_batch_size,
            num_qualitative=10,
            sweep_top_k=3,
            val_eval_limit=40,
            rank_ablation_limit=100,
            rmu_sweep_limit=0,
            base_known_mask=base_known_mask,
        )


# ---------------------------------------------------------------------------
# CLI & 4-task Cloud Run dispatch
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PK-Audit sharded Cloud Run GPU runner for Exp 4, Exp 5, Exp 6, and Track A Extra WMDP."
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")),
        help="Cloud Run task index (0=Exp4, 1=Exp5, 2=Exp6, 3=TrackA-WMDP-Extra).",
    )
    parser.add_argument(
        "--task-count",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "4")),
    )
    parser.add_argument(
        "--gcs-bucket",
        default=os.environ.get("GCS_BUCKET", ""),
        help="Optional GCS bucket name (or gs://bucket) for incremental upload & resume.",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=os.environ.get("GCS_PREFIX", "pk_audit_runs/v3_full"),
    )
    parser.add_argument(
        "--v2-gcs-prefix",
        default=os.environ.get("V2_GCS_PREFIX", "pk_audit_runs/v2"),
        help="Fallback GCS prefix for reusing cached v2 WMDP donor states and base baseline.",
    )
    parser.add_argument(
        "--results-dir",
        default=os.environ.get("RESULTS_DIR", str(PROJECT_ROOT / "results")),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cand-batch-size", type=int, default=25)
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Optional cap per split for local smoke testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(PROJECT_ROOT / "configs" / "tofu_checkpoints.yaml", "r", encoding="utf-8") as f:
        tofu_cfg = yaml.safe_load(f)
    with open(PROJECT_ROOT / "configs" / "crossfamily_checkpoints.yaml", "r", encoding="utf-8") as f:
        cross_cfg = yaml.safe_load(f)

    store = ArtifactStore(
        local_dir=Path(args.results_dir),
        gcs_bucket=args.gcs_bucket or None,
        gcs_prefix=args.gcs_prefix,
    )
    v2_store = ArtifactStore(
        local_dir=Path(args.results_dir) / "v2",
        gcs_bucket=args.gcs_bucket or None,
        gcs_prefix=args.v2_gcs_prefix,
    )

    logger.info(
        "Starting Exp456 shard: TASK_INDEX=%d / TASK_COUNT=%d | GCS_PREFIX=%s",
        args.task_index,
        args.task_count,
        args.gcs_prefix,
    )

    if args.task_index == 0:
        run_task0_exp4_layer_norms(store, tofu_cfg, args)
    elif args.task_index == 1:
        run_task1_exp5_ceiling(store, tofu_cfg, args)
    elif args.task_index == 2:
        run_task2_exp6_relearning(store, tofu_cfg, args)
    elif args.task_index == 3:
        run_task3_wmdp_extra(store, v2_store, cross_cfg, args)
    else:
        raise ValueError(
            f"Unsupported CLOUD_RUN_TASK_INDEX={args.task_index}; expected 0, 1, 2, or 3."
        )

    logger.info("Exp456 shard %d completed cleanly.", args.task_index)


if __name__ == "__main__":
    main()
