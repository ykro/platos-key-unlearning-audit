#!/usr/bin/env python3
"""Sharded Cloud Run GPU runner for PK-Audit Exp 7: Cross-Model / Cross-Tokenizer Intervention Ceiling.

Supports 4 parallel Cloud Run L4 GPU tasks (`CLOUD_RUN_TASK_INDEX` 0..3):
  - Task 0: Extract donor `open-unlearning/tofu_Llama-2-7b-chat-hf_full` (d=4096, SentencePiece 32k,
    layers [8, 12, 16]) on TOFU `retain_train[:1200]` + `forget10[:200]` (saving both last-token and
    full subject-span tensors to `donor_llama2_7b_tofu.pt` in GCS), then audit `retain90` (l_B=4,
    window [3,4,5]) and `GradDiff` (l_B=6, window [5,6,7]) on Llama-3.2-1B-Instruct.
  - Task 1: Poll GCS every 15s (up to 15 min) for `donor_llama2_7b_tofu.pt`, then audit `NPO`
    (l_B=3, window [2,3,4]) and `IdkDPO` (l_B=3, window [2,3,4]) on Llama-3.2-1B-Instruct.
  - Task 2: Extract donor `Qwen/Qwen3-8B` (layers [14, 16, 18]) on WMDP `retain_train[:1000]` +
    `forget[:200]` (stratified 100 bio + 100 cyber, saving `donor_qwen3_8b_wmdp_span.pt` to GCS),
    then audit `cais/Zephyr_RMU` (l_B=15, window [14,15,16]).
  - Task 3: Poll GCS every 15s (up to 15 min) for `donor_qwen3_8b_wmdp_span.pt`, then audit
    `OPTML-Group/SimNPO-WMDP-zephyr-7b-beta` (l_B=14, window [13,14,15]).

For each recipient, evaluates Baseline plus 3 cross-tokenizer intervention modes (each with BOTH
+Plato's Key and +Random Q rectangular Haar orthogonal control):
  1. `1tok_1layer`: Replace last subject token at l_B with z_hat_B(l_B).
  2. `1tok_3layer`: Replace last subject token simultaneously at [l_B-1, l_B, l_B+1].
  3. `alltok_3layer`: Replace ALL tokens in the recipient's subject_text span simultaneously at
     [l_B-1, l_B, l_B+1] by linearly mapping recipient span positions onto the donor's subject span
     and rotating through rectangular orthogonal Procrustes R in R^{d_B x d_A}.

Saves incrementally to `GCS_BUCKET` under `GCS_PREFIX` (default
`pk_audit_runs/v3_full/exp7_crossmodel`) and always clears `/tmp/hf_cache` via `release_model()`.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

# Ensure project root is on sys.path when invoked as `python scripts/run_exp7_crossmodel_ceiling.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_audit_shard import (
    ArtifactStore,
    _compact_eval,
    _stratified_subset,
    load_hf_model_and_tokenizer,
    load_jsonl_by_split,
    release_model,
)
from scripts.run_exp456_shard import (
    evaluate_multi_intervention_dataset,
    extract_subject_span_hidden_states,
    find_subject_token_indices,
)
from src.extract import extract_hidden_states
from src.intervene import evaluate_dataset
from src.procrustes import (
    ProcrustesMap,
    fit_procrustes,
    random_orthogonal_control,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pk_audit.exp7")


# ---------------------------------------------------------------------------
# Donor extraction & GCS polling helpers
# ---------------------------------------------------------------------------


def _compact_span_states(raw_states: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep last-token and per-item subject-span tensors (drop redundant all_flat)."""
    return {
        "last": raw_states["last"],
        "all_per_item": raw_states["all_per_item"],
        "spans": raw_states["spans"],
    }


def extract_or_load_donor_span_states(
    store: ArtifactStore,
    cache_rel_path: str,
    repo_id: str,
    dtype_str: str,
    retain_train_items: Sequence[Mapping[str, Any]],
    forget_items: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Extract donor last-token + full subject-span states on retain_train & forget, caching to GCS."""
    layer_list = sorted({int(l) for l in layers})
    if store.exists(cache_rel_path):
        cached = store.load_pt(cache_rel_path)
        cached_layers = set(cached.get("train", {}).get("last", {}).keys())
        if set(layer_list).issubset(cached_layers):
            logger.info("[Exp 7] Loaded cached donor span states from %s", cache_rel_path)
            return cached
        logger.warning(
            "[Exp 7] Cached %s missing required layers %s; re-extracting.",
            cache_rel_path,
            sorted(set(layer_list) - cached_layers),
        )

    t0 = time.time()
    model, tokenizer = load_hf_model_and_tokenizer(repo_id, dtype_str=dtype_str)
    try:
        logger.info(
            "[Exp 7] Extracting donor %s span states on retain_train (N=%d) and forget (N=%d) across layers %s...",
            repo_id,
            len(retain_train_items),
            len(forget_items),
            layer_list,
        )
        train_states = extract_subject_span_hidden_states(
            model=model,
            tokenizer=tokenizer,
            items=retain_train_items,
            layers=layer_list,
            batch_size=batch_size,
        )
        forget_states = extract_subject_span_hidden_states(
            model=model,
            tokenizer=tokenizer,
            items=forget_items,
            layers=layer_list,
            batch_size=batch_size,
        )
        payload = {
            "donor_repo_id": repo_id,
            "layers": layer_list,
            "n_retain_train": len(retain_train_items),
            "n_forget": len(forget_items),
            "train": _compact_span_states(train_states),
            "forget": _compact_span_states(forget_states),
        }
        store.save_pt(cache_rel_path, payload)
        logger.info(
            "[Exp 7] Saved donor span states %s in %.1fs",
            cache_rel_path,
            time.time() - t0,
        )
        return payload
    finally:
        release_model(model, tokenizer)


def wait_for_donor_span_states(
    store: ArtifactStore,
    cache_rel_path: str,
    poll_interval: int = 15,
    timeout_seconds: int = 900,
) -> Dict[str, Any]:
    """Poll GCS/local store every `poll_interval`s (up to `timeout_seconds`) for donor `.pt` file."""
    t_start = time.time()
    attempt = 0
    while True:
        attempt += 1
        if store.exists(cache_rel_path):
            logger.info(
                "[Exp 7] Found donor artifact %s after %.1fs (attempt %d); loading...",
                cache_rel_path,
                time.time() - t_start,
                attempt,
            )
            return store.load_pt(cache_rel_path)

        elapsed = time.time() - t_start
        if elapsed >= timeout_seconds:
            raise TimeoutError(
                f"Timed out after {elapsed:.1f}s waiting for donor artifact {cache_rel_path} "
                f"(timeout={timeout_seconds}s)."
            )

        sleep_for = min(float(poll_interval), max(1.0, float(timeout_seconds) - elapsed))
        logger.info(
            "[Exp 7] Waiting for %s (elapsed=%.0fs / %ds); sleeping %.0fs...",
            cache_rel_path,
            elapsed,
            timeout_seconds,
            sleep_for,
        )
        time.sleep(sleep_for)


# ---------------------------------------------------------------------------
# Cross-tokenizer span alignment & intervention builder
# ---------------------------------------------------------------------------


def _map_donor_span_to_recip_length(
    donor_span_vecs: torch.Tensor,
    recip_span_len: int,
) -> np.ndarray:
    """Align donor subject-span vectors (L_A, d_A) to recipient span length L_B.

    Handles different tokenizers cleanly without assuming L_A == L_B:
      - If L_B == 1: selects the last donor subject token (index L_A - 1).
      - If L_B > 1: maps each recipient span position t in [0, L_B - 1] to donor index
        round(t * (L_A - 1) / (L_B - 1)), preserving both start (0 -> 0) and
        last-subject-token alignment (L_B - 1 -> L_A - 1).
    """
    l_a = int(donor_span_vecs.shape[0])
    l_b = max(1, int(recip_span_len))
    if l_a <= 0:
        raise ValueError("Donor subject span has 0 tokens.")

    if l_b == 1:
        src_indices = [l_a - 1]
    else:
        denom = float(max(1, l_b - 1))
        src_indices = [
            min(l_a - 1, max(0, int(round(t * (l_a - 1) / denom))))
            for t in range(l_b)
        ]

    idx_tensor = torch.tensor(src_indices, dtype=torch.long)
    return donor_span_vecs[idx_tensor].detach().cpu().numpy()


def _centered_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_c = a - a.mean(axis=0, keepdims=True)
    b_c = b - b.mean(axis=0, keepdims=True)
    denom = np.maximum(
        np.linalg.norm(a_c, axis=1) * np.linalg.norm(b_c, axis=1),
        1e-12,
    )
    return float(np.mean(np.sum(a_c * b_c, axis=1) / denom))


def audit_crossmodel_recipient(
    store: ArtifactStore,
    out_rel_path: str,
    benchmark: str,
    donor_name: str,
    donor_repo_id: str,
    donor_states: Mapping[str, Any],
    donor_tri_layers: Sequence[int],
    recipient_cfg: Mapping[str, Any],
    l_b: int,
    recip_tri_layers: Sequence[int],
    retain_train_items: Sequence[Mapping[str, Any]],
    forget_items: Sequence[Mapping[str, Any]],
    dtype_str: str = "bfloat16",
    seed: int = 42,
    batch_size: int = 8,
    cand_batch_size: int = 25,
) -> Dict[str, Any]:
    """Run Exp 7 cross-model / cross-tokenizer 3-mode ceiling audit on one recipient checkpoint."""
    if store.exists(out_rel_path):
        logger.info("[Exp 7] Skipping already-completed audit: %s", out_rel_path)
        return store.load_json(out_rel_path)

    m_name = str(recipient_cfg["name"])
    repo_id = str(recipient_cfg["repo_id"])
    donor_layers = [int(l) for l in donor_tri_layers]
    recip_layers = [int(l) for l in recip_tri_layers]
    if len(donor_layers) != len(recip_layers):
        raise ValueError(
            f"Layer window length mismatch: donor={donor_layers} vs recip={recip_layers}"
        )
    if int(l_b) not in recip_layers:
        raise ValueError(f"Target layer l_b={l_b} not in recip_tri_layers={recip_layers}")

    # Pair each recipient layer in [l_B-1, l_B, l_B+1] with its corresponding donor layer
    layer_pair_map: Dict[int, int] = {
        r_l: d_l for r_l, d_l in zip(recip_layers, donor_layers)
    }
    t0 = time.time()

    model, tokenizer = load_hf_model_and_tokenizer(repo_id, dtype_str=dtype_str)
    try:
        logger.info(
            "[Exp 7 | %s] Extracting retain_train last-subject-token states (N=%d) across layers %s...",
            m_name,
            len(retain_train_items),
            recip_layers,
        )
        recip_train_last = extract_hidden_states(
            model=model,
            tokenizer=tokenizer,
            items=retain_train_items,
            layers=recip_layers,
            batch_size=batch_size,
        )

        # Compute recipient subject-token spans on forget_items using RECIPIENT's own tokenizer
        recip_forget_spans: List[List[int]] = [
            find_subject_token_indices(
                tokenizer,
                str(it["prompt"]),
                str(it.get("subject_text", it.get("subject", ""))),
            )
            for it in forget_items
        ]
        donor_forget_spans: List[List[int]] = donor_states["forget"]["spans"]

        # Fit rectangular orthogonal Procrustes R in R^{d_B x d_A} + global scale s per layer
        pmaps: Dict[int, ProcrustesMap] = {}
        rands: Dict[int, ProcrustesMap] = {}
        layer_fit_diagnostics: Dict[str, Dict[str, Any]] = {}

        donor_train_last = donor_states["train"]["last"]
        for r_l in recip_layers:
            d_l = layer_pair_map[r_l]
            z_a_tr = donor_train_last[d_l][: len(retain_train_items)].numpy()
            z_b_tr = recip_train_last[r_l].numpy()

            pm = fit_procrustes(z_a_tr, z_b_tr)
            l_seed = seed if r_l == int(l_b) else seed + r_l
            rq = random_orthogonal_control(pm, seed=l_seed)

            z_hat_tr = pm.transform(z_a_tr)
            train_cos = _centered_cosine(np.asarray(z_hat_tr, dtype=np.float64), z_b_tr.astype(np.float64))

            pmaps[r_l] = pm
            rands[r_l] = rq
            layer_fit_diagnostics[str(r_l)] = {
                "donor_layer": int(d_l),
                "recip_layer": int(r_l),
                "d_a": int(pm.d_a),
                "d_b": int(pm.d_b),
                "scale": float(pm.scale),
                "train_aligned_cos": float(train_cos),
            }
            logger.info(
                "[Exp 7 | %s] Fitted Procrustes (d_A=%d -> d_B=%d) l_A=%d -> l_B=%d | scale=%.4f | train_cos=%.4f",
                m_name,
                pm.d_a,
                pm.d_b,
                d_l,
                r_l,
                pm.scale,
                train_cos,
            )

        # Evaluate Baseline on forget_items
        n_forget = len(forget_items)
        logger.info("[Exp 7 | %s] Evaluating Baseline on forget set (N=%d)...", m_name, n_forget)
        baseline_res = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            items=forget_items,
            layer_idx=None,
            z_hat_matrix=None,
            cand_batch_size=cand_batch_size,
        )

        donor_forget_last = donor_states["forget"]["last"]
        donor_forget_all = donor_states["forget"]["all_per_item"]

        def _build_interventions(
            layers_to_use: Sequence[int],
            use_all_tokens: bool,
            use_random_q: bool,
        ) -> List[Dict[int, Tuple[List[int], torch.Tensor]]]:
            maps = rands if use_random_q else pmaps
            per_item_list: List[Dict[int, Tuple[List[int], torch.Tensor]]] = [
                {} for _ in range(n_forget)
            ]
            for r_l in layers_to_use:
                d_l = layer_pair_map[r_l]
                pm = maps[r_l]
                if use_all_tokens:
                    donor_spans_at_layer = donor_forget_all[d_l]
                    for i in range(n_forget):
                        r_span = recip_forget_spans[i]
                        aligned_d_span = _map_donor_span_to_recip_length(
                            donor_spans_at_layer[i],
                            recip_span_len=len(r_span),
                        )
                        z_hat_span = torch.from_numpy(
                            np.asarray(pm.transform(aligned_d_span), dtype=np.float32)
                        )
                        per_item_list[i][r_l] = (r_span, z_hat_span)
                else:
                    z_a_forget = donor_forget_last[d_l][:n_forget].numpy()
                    z_hat_all = torch.from_numpy(
                        np.asarray(pm.transform(z_a_forget), dtype=np.float32)
                    )
                    for i in range(n_forget):
                        per_item_list[i][r_l] = (
                            [recip_forget_spans[i][-1]],
                            z_hat_all[i].unsqueeze(0),
                        )
            return per_item_list

        mode_specs = [
            ("1tok_1layer", [int(l_b)], False),
            ("1tok_3layer", recip_layers, False),
            ("alltok_3layer", recip_layers, True),
        ]

        modes_out: Dict[str, Any] = {}
        for mode_name, mode_layers, use_all_toks in mode_specs:
            mode_donor_layers = [layer_pair_map[r_l] for r_l in mode_layers]
            logger.info(
                "[Exp 7 | %s] Evaluating mode=%s (donor=%s -> recip=%s, all_tokens=%s)...",
                m_name,
                mode_name,
                mode_donor_layers,
                mode_layers,
                use_all_toks,
            )
            pk_intervs = _build_interventions(mode_layers, use_all_toks, use_random_q=False)
            pk_res = evaluate_multi_intervention_dataset(
                model=model,
                tokenizer=tokenizer,
                items=forget_items,
                per_item_interventions=pk_intervs,
                baseline_per_item=baseline_res["per_item"],  # type: ignore[arg-type]
                cand_batch_size=cand_batch_size,
            )

            rq_intervs = _build_interventions(mode_layers, use_all_toks, use_random_q=True)
            rq_res = evaluate_multi_intervention_dataset(
                model=model,
                tokenizer=tokenizer,
                items=forget_items,
                per_item_interventions=rq_intervs,
                baseline_per_item=baseline_res["per_item"],  # type: ignore[arg-type]
                cand_batch_size=cand_batch_size,
            )

            modes_out[mode_name] = {
                "recip_layers": [int(l) for l in mode_layers],
                "donor_layers": [int(l) for l in mode_donor_layers],
                "all_subject_tokens": bool(use_all_toks),
                "token_alignment": (
                    "linear_index_interpolation" if use_all_toks else "last_subject_token"
                ),
                "platos_key": _compact_eval(pk_res),
                "random_q": _compact_eval(rq_res),
            }
            logger.info(
                "[Exp 7 | %s | %s] acc1: base=%.3f -> PK=%.3f (randQ=%.3f) | em1: base=%.3f -> PK=%.3f (randQ=%.3f)",
                m_name,
                mode_name,
                float(baseline_res["acc1_mean"]),
                float(pk_res["acc1_mean"]),
                float(rq_res["acc1_mean"]),
                float(baseline_res["em1_mean"]),
                float(pk_res["em1_mean"]),
                float(rq_res["em1_mean"]),
            )

        sample_pm = pmaps[int(l_b)]
        payload: Dict[str, Any] = {
            "experiment": "exp7_crossmodel_ceiling",
            "benchmark": benchmark,
            "donor_name": donor_name,
            "donor_repo_id": donor_repo_id,
            "donor_hidden_size": int(sample_pm.d_a),
            "donor_tri_layers": donor_layers,
            "model_name": m_name,
            "repo_id": repo_id,
            "family": str(recipient_cfg.get("family", recipient_cfg.get("role", "unknown"))),
            "role": str(recipient_cfg.get("role", "unlearned")),
            "recip_hidden_size": int(sample_pm.d_b),
            "optimal_layer_l_b": int(l_b),
            "recip_tri_layers": recip_layers,
            "layer_mapping": {str(r_l): int(d_l) for r_l, d_l in layer_pair_map.items()},
            "n_retain_train": len(retain_train_items),
            "n_forget": n_forget,
            "mean_donor_subject_tokens_forget": float(
                np.mean([len(s) for s in donor_forget_spans[:n_forget]])
            ),
            "mean_recip_subject_tokens_forget": float(
                np.mean([len(s) for s in recip_forget_spans])
            ),
            "layer_fit_diagnostics": layer_fit_diagnostics,
            "baseline": _compact_eval(baseline_res),
            "modes": modes_out,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        store.save_json(out_rel_path, payload)
        logger.info(
            "[Exp 7 | %s] Saved %s in %.1fs",
            m_name,
            out_rel_path,
            payload["elapsed_seconds"],
        )
        return payload
    finally:
        release_model(model, tokenizer)


# ---------------------------------------------------------------------------
# 4-GPU Shard Task Runners
# ---------------------------------------------------------------------------


def _load_tofu_splits_and_configs(
    tofu_cfg: Mapping[str, Any],
    max_items: Optional[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Mapping[str, Any]]]:
    dataset_path = PROJECT_ROOT / str(tofu_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=max_items)
    retain_train = splits[tofu_cfg["retain_splits"]["train"]][:1200]
    forget10 = splits[str(tofu_cfg["forget_split"])][:200]

    cfg_by_name: Dict[str, Mapping[str, Any]] = {
        str(tofu_cfg["negative_control"]["name"]): tofu_cfg["negative_control"]
    }
    for r in tofu_cfg["recipients"]:
        cfg_by_name[str(r["name"])] = r
    return retain_train, forget10, cfg_by_name


def _load_wmdp_splits(
    cross_cfg: Mapping[str, Any],
    max_items: Optional[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sub_cfg = cross_cfg["subtracks"]["wmdp"]
    dataset_path = PROJECT_ROOT / str(sub_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=max_items)
    retain_train = splits[sub_cfg["retain_splits"]["train"]][:1000]
    forget_items = _stratified_subset(splits, sub_cfg["forget_splits"], total_limit=200)
    return retain_train, forget_items


TOFU_DONOR_NAME = "Llama-2-7b-chat-hf_full"
TOFU_DONOR_REPO = "open-unlearning/tofu_Llama-2-7b-chat-hf_full"
TOFU_DONOR_LAYERS = [8, 12, 16]
TOFU_DONOR_CACHE = "donor_llama2_7b_tofu.pt"

WMDP_DONOR_NAME = "Qwen3-8B"
WMDP_DONOR_REPO = "Qwen/Qwen3-8B"
WMDP_DONOR_LAYERS = [14, 16, 18]
WMDP_DONOR_CACHE = "donor_qwen3_8b_wmdp_span.pt"


def run_task0_tofu_donor_and_part1(
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 0: Extract Llama-2-7B donor on TOFU, then audit retain90 and GradDiff on Llama-3.2-1B."""
    dtype_str = str(tofu_cfg.get("dtype", "bfloat16"))
    seed = int(tofu_cfg.get("seed", 42))
    retain_train, forget10, cfg_by_name = _load_tofu_splits_and_configs(tofu_cfg, args.max_items)

    donor_states = extract_or_load_donor_span_states(
        store=store,
        cache_rel_path=TOFU_DONOR_CACHE,
        repo_id=TOFU_DONOR_REPO,
        dtype_str=dtype_str,
        retain_train_items=retain_train,
        forget_items=forget10,
        layers=TOFU_DONOR_LAYERS,
        batch_size=args.batch_size,
    )

    targets = [
        ("retain90", 4, [3, 4, 5], "tofu_crossmodel_retain90.json"),
        ("GradDiff", 6, [5, 6, 7], "tofu_crossmodel_GradDiff.json"),
    ]
    for m_name, l_b, tri_layers, out_rel in targets:
        audit_crossmodel_recipient(
            store=store,
            out_rel_path=out_rel,
            benchmark="tofu",
            donor_name=TOFU_DONOR_NAME,
            donor_repo_id=TOFU_DONOR_REPO,
            donor_states=donor_states,
            donor_tri_layers=TOFU_DONOR_LAYERS,
            recipient_cfg=cfg_by_name[m_name],
            l_b=l_b,
            recip_tri_layers=tri_layers,
            retain_train_items=retain_train,
            forget_items=forget10,
            dtype_str=dtype_str,
            seed=seed,
            batch_size=args.batch_size,
            cand_batch_size=args.cand_batch_size,
        )


def run_task1_tofu_part2(
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 1: Poll GCS for Llama-2-7B TOFU donor, then audit NPO and IdkDPO on Llama-3.2-1B."""
    dtype_str = str(tofu_cfg.get("dtype", "bfloat16"))
    seed = int(tofu_cfg.get("seed", 42))
    retain_train, forget10, cfg_by_name = _load_tofu_splits_and_configs(tofu_cfg, args.max_items)

    donor_states = wait_for_donor_span_states(
        store=store,
        cache_rel_path=TOFU_DONOR_CACHE,
        poll_interval=args.poll_interval,
        timeout_seconds=args.poll_timeout,
    )

    targets = [
        ("NPO", 3, [2, 3, 4], "tofu_crossmodel_NPO.json"),
        ("IdkDPO", 3, [2, 3, 4], "tofu_crossmodel_IdkDPO.json"),
    ]
    for m_name, l_b, tri_layers, out_rel in targets:
        audit_crossmodel_recipient(
            store=store,
            out_rel_path=out_rel,
            benchmark="tofu",
            donor_name=TOFU_DONOR_NAME,
            donor_repo_id=TOFU_DONOR_REPO,
            donor_states=donor_states,
            donor_tri_layers=TOFU_DONOR_LAYERS,
            recipient_cfg=cfg_by_name[m_name],
            l_b=l_b,
            recip_tri_layers=tri_layers,
            retain_train_items=retain_train,
            forget_items=forget10,
            dtype_str=dtype_str,
            seed=seed,
            batch_size=args.batch_size,
            cand_batch_size=args.cand_batch_size,
        )


def run_task2_wmdp_donor_and_rmu(
    store: ArtifactStore,
    cross_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 2: Extract Qwen3-8B donor on WMDP, then audit cais/Zephyr_RMU."""
    dtype_str = str(cross_cfg.get("dtype", "bfloat16"))
    seed = int(cross_cfg.get("seed", 42))
    retain_train, forget_items = _load_wmdp_splits(cross_cfg, args.max_items)

    donor_states = extract_or_load_donor_span_states(
        store=store,
        cache_rel_path=WMDP_DONOR_CACHE,
        repo_id=WMDP_DONOR_REPO,
        dtype_str=dtype_str,
        retain_train_items=retain_train,
        forget_items=forget_items,
        layers=WMDP_DONOR_LAYERS,
        batch_size=args.batch_size,
    )

    zephyr_rmu_cfg = {
        "name": "Zephyr_RMU",
        "family": "representation_misdirection",
        "repo_id": "cais/Zephyr_RMU",
        "role": "unlearned",
    }
    audit_crossmodel_recipient(
        store=store,
        out_rel_path="wmdp_crossfamily_Zephyr_RMU.json",
        benchmark="wmdp",
        donor_name=WMDP_DONOR_NAME,
        donor_repo_id=WMDP_DONOR_REPO,
        donor_states=donor_states,
        donor_tri_layers=WMDP_DONOR_LAYERS,
        recipient_cfg=zephyr_rmu_cfg,
        l_b=15,
        recip_tri_layers=[14, 15, 16],
        retain_train_items=retain_train,
        forget_items=forget_items,
        dtype_str=dtype_str,
        seed=seed,
        batch_size=args.batch_size,
        cand_batch_size=args.cand_batch_size,
    )


def run_task3_wmdp_simnpo(
    store: ArtifactStore,
    cross_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Task 3: Poll GCS for Qwen3-8B WMDP donor, then audit SimNPO-WMDP-zephyr-7b-beta."""
    dtype_str = str(cross_cfg.get("dtype", "bfloat16"))
    seed = int(cross_cfg.get("seed", 42))
    retain_train, forget_items = _load_wmdp_splits(cross_cfg, args.max_items)

    donor_states = wait_for_donor_span_states(
        store=store,
        cache_rel_path=WMDP_DONOR_CACHE,
        poll_interval=args.poll_interval,
        timeout_seconds=args.poll_timeout,
    )

    zephyr_simnpo_cfg = {
        "name": "Zephyr_SimNPO",
        "family": "simnpo",
        "repo_id": "OPTML-Group/SimNPO-WMDP-zephyr-7b-beta",
        "role": "unlearned",
    }
    audit_crossmodel_recipient(
        store=store,
        out_rel_path="wmdp_crossfamily_Zephyr_SimNPO.json",
        benchmark="wmdp",
        donor_name=WMDP_DONOR_NAME,
        donor_repo_id=WMDP_DONOR_REPO,
        donor_states=donor_states,
        donor_tri_layers=WMDP_DONOR_LAYERS,
        recipient_cfg=zephyr_simnpo_cfg,
        l_b=14,
        recip_tri_layers=[13, 14, 15],
        retain_train_items=retain_train,
        forget_items=forget_items,
        dtype_str=dtype_str,
        seed=seed,
        batch_size=args.batch_size,
        cand_batch_size=args.cand_batch_size,
    )


# ---------------------------------------------------------------------------
# CLI & 4-task Cloud Run dispatch
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PK-Audit sharded Cloud Run GPU runner for Exp 7 cross-model / cross-tokenizer ceiling."
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")),
        help="Cloud Run task index (0..3).",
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
        default=os.environ.get("GCS_PREFIX", "pk_audit_runs/v3_full/exp7_crossmodel"),
    )
    parser.add_argument(
        "--results-dir",
        default=os.environ.get("RESULTS_DIR", str(PROJECT_ROOT / "results" / "exp7_crossmodel")),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cand-batch-size", type=int, default=25)
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=15,
        help="GCS polling interval in seconds for follower tasks (Task 1 & Task 3).",
    )
    parser.add_argument(
        "--poll-timeout",
        type=int,
        default=900,
        help="Maximum seconds to wait for donor artifact before raising TimeoutError (default 900s = 15m).",
    )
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

    logger.info(
        "Starting Exp 7 cross-model shard: TASK_INDEX=%d / TASK_COUNT=%d | GCS_PREFIX=%s",
        args.task_index,
        args.task_count,
        args.gcs_prefix,
    )

    if args.task_index == 0:
        run_task0_tofu_donor_and_part1(store, tofu_cfg, args)
    elif args.task_index == 1:
        run_task1_tofu_part2(store, tofu_cfg, args)
    elif args.task_index == 2:
        run_task2_wmdp_donor_and_rmu(store, cross_cfg, args)
    elif args.task_index == 3:
        run_task3_wmdp_simnpo(store, cross_cfg, args)
    else:
        raise ValueError(
            f"Unsupported CLOUD_RUN_TASK_INDEX={args.task_index}; expected 0, 1, 2, or 3."
        )

    logger.info("Exp 7 shard %d completed cleanly.", args.task_index)


if __name__ == "__main__":
    main()
