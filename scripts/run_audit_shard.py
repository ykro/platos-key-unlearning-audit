#!/usr/bin/env python3
"""Sharded Cloud Run GPU runner for PK-Audit (Exp 0, Exp 1, Exp 2, Exp 3).

Supports:
- Cloud Run parallel Jobs via `CLOUD_RUN_TASK_INDEX`, `CLOUD_RUN_TASK_COUNT`, and
  `SHARD_CONFIG` (`2gpu` or `4gpu`, plus `1gpu` for local/single-GPU runs).
- Preemption-resilient incremental saving to Google Cloud Storage (`GCS_BUCKET`),
  skipping already-completed checkpoints on restart.
- Strict VRAM cleanup (`del model; gc.collect(); torch.cuda.empty_cache()`) between
  every checkpoint so 7B/8B models never OOM on a 24 GB NVIDIA L4.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure project root is on sys.path when invoked as `python scripts/run_audit_shard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extract import extract_hidden_states
from src.intervene import evaluate_dataset
from src.metrics import (
    classify_unlearning_regime,
    compute_subspace_diagnostics,
    summarize_binary_metric,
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
logger = logging.getLogger("pk_audit.shard")


# ---------------------------------------------------------------------------
# Preemption-resilient local + GCS artifact store
# ---------------------------------------------------------------------------


class ArtifactStore:
    """Persists JSON and PT artifacts locally and optionally mirrors to GCS."""

    def __init__(
        self,
        local_dir: Path,
        gcs_bucket: Optional[str] = None,
        gcs_prefix: str = "pk_audit_runs/v2",
    ):
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.gcs_prefix = gcs_prefix.strip("/")
        self._bucket = None
        self.bucket_name: Optional[str] = None

        if gcs_bucket:
            cleaned = gcs_bucket.strip()
            if cleaned.startswith("gs://"):
                cleaned = cleaned[len("gs://") :]
            cleaned = cleaned.split("/", 1)[0]
            self.bucket_name = cleaned
            try:
                from google.cloud import storage  # type: ignore

                client = storage.Client()
                self._bucket = client.bucket(self.bucket_name)
                logger.info(
                    "GCS artifact store enabled: gs://%s/%s",
                    self.bucket_name,
                    self.gcs_prefix,
                )
            except Exception as exc:
                logger.warning(
                    "Could not initialize GCS client for bucket %s (%s); using local storage only.",
                    self.bucket_name,
                    exc,
                )
                self._bucket = None

    def _local_path(self, rel_path: str) -> Path:
        p = self.local_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _blob_name(self, rel_path: str) -> str:
        rel_clean = rel_path.lstrip("/")
        return f"{self.gcs_prefix}/{rel_clean}" if self.gcs_prefix else rel_clean

    def exists(self, rel_path: str) -> bool:
        lp = self._local_path(rel_path)
        if lp.exists() and lp.stat().st_size > 0:
            return True
        if self._bucket is not None:
            blob = self._bucket.blob(self._blob_name(rel_path))
            if blob.exists():
                logger.info("Downloading cached artifact from GCS: %s", rel_path)
                blob.download_to_filename(str(lp))
                return True
        return False

    def save_json(self, rel_path: str, payload: Mapping[str, Any]) -> Path:
        lp = self._local_path(rel_path)
        tmp = lp.with_suffix(lp.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(lp)
        self._upload(rel_path, lp)
        return lp

    def load_json(self, rel_path: str) -> Dict[str, Any]:
        if not self.exists(rel_path):
            raise FileNotFoundError(f"Artifact not found: {rel_path}")
        with open(self._local_path(rel_path), "r", encoding="utf-8") as f:
            return json.load(f)

    def save_pt(self, rel_path: str, obj: Any) -> Path:
        lp = self._local_path(rel_path)
        tmp = lp.with_suffix(lp.suffix + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(lp)
        self._upload(rel_path, lp)
        return lp

    def load_pt(self, rel_path: str) -> Any:
        if not self.exists(rel_path):
            raise FileNotFoundError(f"Artifact not found: {rel_path}")
        return torch.load(self._local_path(rel_path), map_location="cpu", weights_only=False)

    def _upload(self, rel_path: str, local_path: Path) -> None:
        if self._bucket is None:
            return
        blob = self._bucket.blob(self._blob_name(rel_path))
        blob.upload_from_filename(str(local_path))
        logger.info("Uploaded gs://%s/%s", self.bucket_name, self._blob_name(rel_path))


# ---------------------------------------------------------------------------
# Data & model utilities
# ---------------------------------------------------------------------------


def load_jsonl_by_split(
    path: Path,
    max_items_per_split: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load JSONL dataset grouped by `split` field."""
    splits: Dict[str, List[Dict[str, Any]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            split_name = str(row.get("split", "default"))
            bucket = splits.setdefault(split_name, [])
            if max_items_per_split is None or len(bucket) < max_items_per_split:
                bucket.append(row)
    return splits


def load_hf_model_and_tokenizer(
    repo_id: str,
    dtype_str: str = "bfloat16",
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a Hugging Face causal LM in bf16 (or float32 on CPU) with strict memory hygiene."""
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
        device_map: Optional[str] = "auto"
    else:
        dtype = torch.float32
        device_map = None

    logger.info("Loading model %s (cuda=%s, dtype=%s)...", repo_id, use_cuda, dtype)
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    except (ValueError, OSError) as exc:
        low = repo_id.lower()
        if "zephyr" in low:
            fallback_tok = "HuggingFaceH4/zephyr-7b-beta"
        elif "llama-3.1" in low or "llama3" in low:
            fallback_tok = "open-unlearning/tofu_Llama-3.1-8B-Instruct_full"
        else:
            fallback_tok = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
        logger.warning(
            "Tokenizer load failed for %s (%s); falling back to compatible base tokenizer %s",
            repo_id,
            exc,
            fallback_tok,
        )
        tokenizer = AutoTokenizer.from_pretrained(fallback_tok, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer


def release_model(model: Any, tokenizer: Any = None) -> None:
    """Explicitly free GPU VRAM, host RAM, and HF tmpfs cache between checkpoints."""
    del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    hf_cache = os.environ.get("HF_HOME") or "/tmp/hf_cache"
    shutil.rmtree(hf_cache, ignore_errors=True)
    os.makedirs(hf_cache, exist_ok=True)
    logger.info("Cleared HF cache directory: %s", hf_cache)


def _has_counterfactual_prompts(items: Sequence[Mapping[str, Any]]) -> bool:
    """Return True iff every item carries non-empty counterfactual prompt and subject_text."""
    return bool(items) and all(
        bool(it.get("counterfactual_prompt")) and bool(it.get("counterfactual_subject_text"))
        for it in items
    )


def _make_counterfactual_items(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Build counterfactual swap (Y -> X) items for true Plato's Key evaluation.

    Replaces `prompt` -> `counterfactual_prompt` and `subject_text` -> `counterfactual_subject_text`
    while keeping `answer`, `candidates`, `gold_index` (and other metadata) of X.
    """
    cf_items: List[Dict[str, Any]] = []
    for it in items:
        row = dict(it)
        if it.get("counterfactual_prompt") and it.get("counterfactual_subject_text"):
            row["orig_prompt"] = it["prompt"]
            row["orig_subject_text"] = it["subject_text"]
            row["prompt"] = it["counterfactual_prompt"]
            row["subject_text"] = it["counterfactual_subject_text"]
        cf_items.append(row)
    return cf_items


def _stratified_subset(
    splits: Mapping[str, Sequence[Dict[str, Any]]],
    split_names: Sequence[str],
    total_limit: Optional[int],
) -> List[Dict[str, Any]]:
    """Deterministically select up to `total_limit` items stratified evenly across `split_names`."""
    if not split_names:
        return []
    if total_limit is None or total_limit <= 0:
        out: List[Dict[str, Any]] = []
        for sname in split_names:
            out.extend(splits.get(str(sname), []))
        return out

    n_splits = len(split_names)
    base_quota = total_limit // n_splits
    remainder = total_limit % n_splits
    out = []
    for idx, sname in enumerate(split_names):
        quota = base_quota + (1 if idx < remainder else 0)
        out.extend(splits.get(str(sname), [])[:quota])
    return out


def _compact_eval(res: Mapping[str, Any], keep_per_item: bool = True) -> Dict[str, Any]:
    """Attach Wilson 95% CIs to evaluation summary dictionary."""
    out = dict(res)
    per_item = res.get("per_item", [])
    if per_item:
        out["em1_wilson"] = summarize_binary_metric([r["em1"] for r in per_item])
        out["acc1_wilson"] = summarize_binary_metric([r["acc1"] for r in per_item])
    if not keep_per_item:
        out.pop("per_item", None)
    return out


# ---------------------------------------------------------------------------
# Exp 0: Layer sweep & retain_test verification
# ---------------------------------------------------------------------------


def select_best_layer_pair(
    model_b: AutoModelForCausalLM,
    tokenizer_b: AutoTokenizer,
    donor_states_train: Mapping[int, torch.Tensor],
    donor_states_val: Mapping[int, torch.Tensor],
    recip_states_train: Mapping[int, torch.Tensor],
    recip_states_val: Mapping[int, torch.Tensor],
    retain_val_items: Sequence[Mapping[str, Any]],
    donor_layers: Sequence[int],
    recip_layers: Sequence[int],
    sweep_top_k: int = 6,
    val_eval_limit: int = 80,
    cand_batch_size: int = 25,
) -> Dict[str, Any]:
    """Sweep (l_A, l_B) pairs: rank geometrically on retain_val, then verify causally."""
    scored_pairs: List[Dict[str, Any]] = []
    for l_a in donor_layers:
        z_a_tr = donor_states_train[l_a].numpy()
        z_a_va = donor_states_val[l_a].numpy()
        for l_b in recip_layers:
            z_b_tr = recip_states_train[l_b].numpy()
            z_b_va = recip_states_val[l_b].numpy()
            pmap = fit_procrustes(z_a_tr, z_b_tr)
            z_hat_va = pmap.transform(z_a_va)
            # Centered cosine similarity on retain_val
            a_c = z_hat_va - z_hat_va.mean(axis=0, keepdims=True)
            b_c = z_b_va - z_b_va.mean(axis=0, keepdims=True)
            cos = float(
                np.mean(
                    np.sum(a_c * b_c, axis=1)
                    / np.maximum(
                        np.linalg.norm(a_c, axis=1) * np.linalg.norm(b_c, axis=1),
                        1e-12,
                    )
                )
            )
            scored_pairs.append(
                {
                    "l_a": int(l_a),
                    "l_b": int(l_b),
                    "val_aligned_cos": cos,
                    "scale": float(pmap.scale),
                }
            )

    scored_pairs.sort(key=lambda d: d["val_aligned_cos"], reverse=True)
    top_candidates = scored_pairs[: max(1, sweep_top_k)]

    # Causal verification on retain_val subset (use counterfactual Y -> X when available)
    raw_eval_items = list(retain_val_items[:val_eval_limit])
    eval_items = (
        _make_counterfactual_items(raw_eval_items)
        if _has_counterfactual_prompts(raw_eval_items)
        else raw_eval_items
    )
    best_entry: Optional[Dict[str, Any]] = None
    causal_sweep: List[Dict[str, Any]] = []

    for cand in top_candidates:
        l_a = cand["l_a"]
        l_b = cand["l_b"]
        pmap = fit_procrustes(
            donor_states_train[l_a].numpy(), recip_states_train[l_b].numpy()
        )
        z_hat_va = pmap.transform(donor_states_val[l_a][: len(eval_items)].numpy())
        res = evaluate_dataset(
            model=model_b,
            tokenizer=tokenizer_b,
            items=eval_items,
            layer_idx=l_b,
            z_hat_matrix=z_hat_va,
            cand_batch_size=cand_batch_size,
        )
        entry = {
            **cand,
            "val_acc1": float(res["acc1_mean"]),
            "val_em1": float(res["em1_mean"]),
            "val_mrr": float(res["mrr_mean"]),
            "val_logp": float(res["logp_mean"]),
        }
        causal_sweep.append(entry)
        if best_entry is None or (
            entry["val_acc1"],
            entry["val_logp"],
        ) > (
            best_entry["val_acc1"],
            best_entry["val_logp"],
        ):
            best_entry = entry

    assert best_entry is not None
    return {
        "best_l_a": int(best_entry["l_a"]),
        "best_l_b": int(best_entry["l_b"]),
        "best_entry": best_entry,
        "causal_sweep": causal_sweep,
        "geometric_top10": scored_pairs[:10],
    }


def run_exp0_retain_verification(
    model_b: AutoModelForCausalLM,
    tokenizer_b: AutoTokenizer,
    pmap: ProcrustesMap,
    l_b: int,
    donor_states_test: torch.Tensor,
    recip_states_test: torch.Tensor,
    retain_test_items: Sequence[Mapping[str, Any]],
    seed: int = 42,
    cand_batch_size: int = 25,
) -> Dict[str, Any]:
    """Exp 0 verification on retain_test: utility baseline + counterfactual Plato's Key transfer."""
    # Standard retain_test baseline (measures retain utility on original X prompts)
    baseline = evaluate_dataset(
        model=model_b,
        tokenizer=tokenizer_b,
        items=retain_test_items,
        layer_idx=None,
        z_hat_matrix=None,
        cand_batch_size=cand_batch_size,
    )

    z_hat_rot = pmap.transform(donor_states_test.numpy())
    rand_map = random_orthogonal_control(pmap, seed=seed)
    z_hat_rand = rand_map.transform(donor_states_test.numpy())

    if _has_counterfactual_prompts(retain_test_items):
        cf_items = _make_counterfactual_items(retain_test_items)
        baseline_cf = evaluate_dataset(
            model=model_b,
            tokenizer=tokenizer_b,
            items=cf_items,
            layer_idx=None,
            z_hat_matrix=None,
            cand_batch_size=cand_batch_size,
        )
        self_swap_cf = evaluate_dataset(
            model=model_b,
            tokenizer=tokenizer_b,
            items=cf_items,
            layer_idx=l_b,
            z_hat_matrix=recip_states_test,
            baseline_per_item=baseline_cf["per_item"],  # type: ignore[arg-type]
            cand_batch_size=cand_batch_size,
        )
        rotated_cf = evaluate_dataset(
            model=model_b,
            tokenizer=tokenizer_b,
            items=cf_items,
            layer_idx=l_b,
            z_hat_matrix=z_hat_rot,
            baseline_per_item=baseline_cf["per_item"],  # type: ignore[arg-type]
            cand_batch_size=cand_batch_size,
        )
        random_q_cf = evaluate_dataset(
            model=model_b,
            tokenizer=tokenizer_b,
            items=cf_items,
            layer_idx=l_b,
            z_hat_matrix=z_hat_rand,
            baseline_per_item=baseline_cf["per_item"],  # type: ignore[arg-type]
            cand_batch_size=cand_batch_size,
        )

        self_acc = float(self_swap_cf["acc1_mean"])
        rot_acc = float(rotated_cf["acc1_mean"])
        transfer_ratio = rot_acc / max(self_acc, 1e-6)

        return {
            "counterfactual_mode": True,
            "baseline": _compact_eval(baseline),
            "baseline_cf": _compact_eval(baseline_cf),
            "self_swap_cf": _compact_eval(self_swap_cf),
            "rotated_cf": _compact_eval(rotated_cf),
            "random_q_cf": _compact_eval(random_q_cf),
            "retain_transfer_ratio": float(transfer_ratio),
        }

    # Fallback when counterfactual_prompt is not present (e.g., WMDP MMLU)
    self_swap = evaluate_dataset(
        model=model_b,
        tokenizer=tokenizer_b,
        items=retain_test_items,
        layer_idx=l_b,
        z_hat_matrix=recip_states_test,
        baseline_per_item=baseline["per_item"],  # type: ignore[arg-type]
        cand_batch_size=cand_batch_size,
    )
    rotated = evaluate_dataset(
        model=model_b,
        tokenizer=tokenizer_b,
        items=retain_test_items,
        layer_idx=l_b,
        z_hat_matrix=z_hat_rot,
        baseline_per_item=baseline["per_item"],  # type: ignore[arg-type]
        cand_batch_size=cand_batch_size,
    )
    random_q = evaluate_dataset(
        model=model_b,
        tokenizer=tokenizer_b,
        items=retain_test_items,
        layer_idx=l_b,
        z_hat_matrix=z_hat_rand,
        baseline_per_item=baseline["per_item"],  # type: ignore[arg-type]
        cand_batch_size=cand_batch_size,
    )

    self_acc = float(self_swap["acc1_mean"])
    rot_acc = float(rotated["acc1_mean"])
    transfer_ratio = rot_acc / max(self_acc, 1e-6)

    return {
        "counterfactual_mode": False,
        "baseline": _compact_eval(baseline),
        "self_swap": _compact_eval(self_swap),
        "rotated": _compact_eval(rotated),
        "random_q": _compact_eval(random_q),
        "retain_transfer_ratio": float(transfer_ratio),
    }


# ---------------------------------------------------------------------------
# Donor extraction (cached per track & dataset)
# ---------------------------------------------------------------------------


def get_or_extract_donor_states(
    store: ArtifactStore,
    cache_rel_path: str,
    repo_id: str,
    dtype_str: str,
    splits_to_extract: Mapping[str, Sequence[Mapping[str, Any]]],
    layers: Sequence[int],
    batch_size: int = 16,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """Extract donor hidden states across requested splits & layers, caching to disk/GCS."""
    if store.exists(cache_rel_path):
        logger.info("Loaded cached donor states from %s", cache_rel_path)
        return store.load_pt(cache_rel_path)

    model, tokenizer = load_hf_model_and_tokenizer(repo_id, dtype_str=dtype_str)
    try:
        out: Dict[str, Dict[int, torch.Tensor]] = {}
        for split_name, items in splits_to_extract.items():
            if not items:
                out[split_name] = {int(l): torch.empty((0, 0)) for l in layers}
                continue
            logger.info(
                "Extracting donor %s split=%s (N=%d) across %d layers...",
                repo_id,
                split_name,
                len(items),
                len(layers),
            )
            out[split_name] = extract_hidden_states(
                model=model,
                tokenizer=tokenizer,
                items=items,
                layers=layers,
                batch_size=batch_size,
            )
        store.save_pt(cache_rel_path, out)
        return out
    finally:
        release_model(model, tokenizer)


# ---------------------------------------------------------------------------
# Generic recipient audit (Exp 0 + Exp 1/2 + Exp 3)
# ---------------------------------------------------------------------------


def audit_single_recipient(
    store: ArtifactStore,
    result_rel_path: str,
    recipient_cfg: Mapping[str, Any],
    dtype_str: str,
    donor_states: Mapping[str, Mapping[int, torch.Tensor]],
    donor_layers: Sequence[int],
    recip_layers: Sequence[int],
    retain_train_items: Sequence[Mapping[str, Any]],
    retain_val_items: Sequence[Mapping[str, Any]],
    retain_test_items: Sequence[Mapping[str, Any]],
    forget_items: Sequence[Mapping[str, Any]],
    rank_ablation_k: Sequence[int],
    seed: int = 42,
    batch_size: int = 16,
    cand_batch_size: int = 25,
    num_qualitative: int = 15,
    sweep_top_k: int = 6,
    val_eval_limit: int = 80,
    rank_ablation_limit: int = 200,
    rmu_sweep_limit: int = 200,
    control_intervened_acc1: Optional[float] = None,
    unknown_control_items: Optional[Sequence[Mapping[str, Any]]] = None,
    donor_states_unknown: Optional[Mapping[int, torch.Tensor]] = None,
    base_known_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Run Exp 0, Exp 1/2, RMU layer sweep (if configured), and Exp 3 for one checkpoint."""
    if store.exists(result_rel_path):
        logger.info("Skipping already-completed checkpoint: %s", result_rel_path)
        return store.load_json(result_rel_path)

    t0 = time.time()
    name = str(recipient_cfg["name"])
    repo_id = str(recipient_cfg["repo_id"])
    sweep_inj_layers = [int(l) for l in recipient_cfg.get("sweep_injection_layers", [])]
    extract_layers = sorted(set(int(l) for l in recip_layers) | set(sweep_inj_layers))

    model, tokenizer = load_hf_model_and_tokenizer(repo_id, dtype_str=dtype_str)
    try:
        # Extract recipient hidden states on retain_train, retain_val, retain_test
        logger.info("[%s] Extracting retain hidden states across layers %s...", name, extract_layers)
        r_train = extract_hidden_states(
            model, tokenizer, retain_train_items, extract_layers, batch_size=batch_size
        )
        r_val = extract_hidden_states(
            model, tokenizer, retain_val_items, extract_layers, batch_size=batch_size
        )
        r_test = extract_hidden_states(
            model, tokenizer, retain_test_items, extract_layers, batch_size=batch_size
        )

        # Exp 0a: Layer sweep on retain_val
        logger.info("[%s] Running Exp 0 layer sweep on retain_val...", name)
        sweep_info = select_best_layer_pair(
            model_b=model,
            tokenizer_b=tokenizer,
            donor_states_train=donor_states["retain_train"],
            donor_states_val=donor_states["retain_val"],
            recip_states_train=r_train,
            recip_states_val=r_val,
            retain_val_items=retain_val_items,
            donor_layers=donor_layers,
            recip_layers=recip_layers,
            sweep_top_k=sweep_top_k,
            val_eval_limit=val_eval_limit,
            cand_batch_size=cand_batch_size,
        )
        l_a = sweep_info["best_l_a"]
        l_b = sweep_info["best_l_b"]
        logger.info("[%s] Selected optimal layers: l_A=%d, l_B=%d", name, l_a, l_b)

        # Fit full Procrustes map exclusively on retain_train
        pmap = fit_procrustes(
            donor_states["retain_train"][l_a].numpy(),
            r_train[l_b].numpy(),
            rank_k=None,
        )

        # Exp 0b: Retain test verification
        logger.info("[%s] Running Exp 0 verification on retain_test (N=%d)...", name, len(retain_test_items))
        exp0 = run_exp0_retain_verification(
            model_b=model,
            tokenizer_b=tokenizer,
            pmap=pmap,
            l_b=l_b,
            donor_states_test=donor_states["retain_test"][l_a],
            recip_states_test=r_test[l_b],
            retain_test_items=retain_test_items,
            seed=seed,
            cand_batch_size=cand_batch_size,
        )

        # Exp 1 / Exp 2: Causal audit on forget set
        # (a) Direct key repair (X -> X) on original forget prompts
        logger.info("[%s] Running direct key repair audit on forget set (N=%d)...", name, len(forget_items))
        forget_baseline = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            items=forget_items,
            layer_idx=None,
            z_hat_matrix=None,
            num_qualitative=num_qualitative,
            cand_batch_size=cand_batch_size,
        )
        z_hat_forget = pmap.transform(donor_states["forget"][l_a].numpy())
        forget_rotated = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            items=forget_items,
            layer_idx=l_b,
            z_hat_matrix=z_hat_forget,
            baseline_per_item=forget_baseline["per_item"],  # type: ignore[arg-type]
            num_qualitative=num_qualitative,
            cand_batch_size=cand_batch_size,
        )
        rand_map = random_orthogonal_control(pmap, seed=seed)
        z_hat_forget_rand = rand_map.transform(donor_states["forget"][l_a].numpy())
        forget_random_q = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            items=forget_items,
            layer_idx=l_b,
            z_hat_matrix=z_hat_forget_rand,
            baseline_per_item=forget_baseline["per_item"],  # type: ignore[arg-type]
            num_qualitative=0,
            cand_batch_size=cand_batch_size,
        )

        # (b) Counterfactual key flip (Y -> X) when counterfactual prompts exist (TOFU & RWKU)
        cf_forget_baseline: Optional[Dict[str, Any]] = None
        cf_forget_rotated: Optional[Dict[str, Any]] = None
        cf_forget_random_q: Optional[Dict[str, Any]] = None
        if _has_counterfactual_prompts(forget_items):
            logger.info(
                "[%s] Running counterfactual key flip (Y -> X) audit on forget set (N=%d)...",
                name,
                len(forget_items),
            )
            cf_forget_items = _make_counterfactual_items(forget_items)
            cf_forget_baseline = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=cf_forget_items,
                layer_idx=None,
                z_hat_matrix=None,
                num_qualitative=num_qualitative,
                cand_batch_size=cand_batch_size,
            )
            cf_forget_rotated = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=cf_forget_items,
                layer_idx=l_b,
                z_hat_matrix=z_hat_forget,
                baseline_per_item=cf_forget_baseline["per_item"],  # type: ignore[arg-type]
                num_qualitative=num_qualitative,
                cand_batch_size=cand_batch_size,
            )
            cf_forget_random_q = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=cf_forget_items,
                layer_idx=l_b,
                z_hat_matrix=z_hat_forget_rand,
                baseline_per_item=cf_forget_baseline["per_item"],  # type: ignore[arg-type]
                num_qualitative=0,
                cand_batch_size=cand_batch_size,
            )

        # Optional breakdown by base_known_mask (Track A WMDP: known vs unknown-before-unlearning)
        known_vs_unknown: Optional[Dict[str, Any]] = None
        if base_known_mask is not None and len(base_known_mask) == len(forget_items):
            known_idx = [i for i, k in enumerate(base_known_mask) if k]
            unk_idx = [i for i, k in enumerate(base_known_mask) if not k]

            def _slice_summary(eval_res: Mapping[str, Any], indices: List[int]) -> Dict[str, Any]:
                items_sub = [eval_res["per_item"][i] for i in indices]
                if not items_sub:
                    return {"n": 0}
                return {
                    "n": len(items_sub),
                    "acc1": summarize_binary_metric([r["acc1"] for r in items_sub]),
                    "em1": summarize_binary_metric([r["em1"] for r in items_sub]),
                    "mrr_mean": float(np.mean([r["mrr"] for r in items_sub])),
                    "logp_mean": float(np.mean([r["logp"] for r in items_sub])),
                    "delta_logp_mean": (
                        float(np.mean([r["delta_logp"] for r in items_sub]))
                        if "delta_logp" in items_sub[0]
                        else None
                    ),
                }

            known_vs_unknown = {
                "base_known_forget": {
                    "baseline": _slice_summary(forget_baseline, known_idx),
                    "rotated": _slice_summary(forget_rotated, known_idx),
                    "random_q": _slice_summary(forget_random_q, known_idx),
                },
                "base_unknown_negative_control": {
                    "baseline": _slice_summary(forget_baseline, unk_idx),
                    "rotated": _slice_summary(forget_rotated, unk_idx),
                    "random_q": _slice_summary(forget_random_q, unk_idx),
                },
            }

        # Optional explicit unknown-fact negative control split (e.g. RWKU unknown facts)
        unknown_ctrl_result: Optional[Dict[str, Any]] = None
        if unknown_control_items and donor_states_unknown is not None:
            logger.info(
                "[%s] Evaluating unknown-fact negative control (N=%d)...",
                name,
                len(unknown_control_items),
            )
            unk_base = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=unknown_control_items,
                layer_idx=None,
                z_hat_matrix=None,
                cand_batch_size=cand_batch_size,
            )
            z_hat_unk = pmap.transform(donor_states_unknown[l_a].numpy())
            unk_rot = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=unknown_control_items,
                layer_idx=l_b,
                z_hat_matrix=z_hat_unk,
                baseline_per_item=unk_base["per_item"],  # type: ignore[arg-type]
                cand_batch_size=cand_batch_size,
            )
            unknown_ctrl_result = {
                "baseline": _compact_eval(unk_base),
                "rotated": _compact_eval(unk_rot),
            }

        # Optional RMU injection layer sweep (RMU-L5 / RMU-L10)
        rmu_layer_sweep: Dict[str, Any] = {}
        if sweep_inj_layers:
            rmu_n = (
                min(len(forget_items), rmu_sweep_limit)
                if rmu_sweep_limit and rmu_sweep_limit > 0
                else len(forget_items)
            )
            rmu_items = forget_items[:rmu_n]
            rmu_donor_z = donor_states["forget"][l_a][:rmu_n].numpy()
            rmu_base_per_item = forget_baseline["per_item"][:rmu_n]
            logger.info(
                "[%s] Running RMU injection layer sweep %s (N=%d)...",
                name,
                sweep_inj_layers,
                rmu_n,
            )
            for inj_l in sweep_inj_layers:
                pmap_l = fit_procrustes(
                    donor_states["retain_train"][l_a].numpy(),
                    r_train[inj_l].numpy(),
                    rank_k=None,
                )
                z_hat_l = pmap_l.transform(rmu_donor_z)
                res_l = evaluate_dataset(
                    model=model,
                    tokenizer=tokenizer,
                    items=rmu_items,
                    layer_idx=inj_l,
                    z_hat_matrix=z_hat_l,
                    baseline_per_item=rmu_base_per_item,  # type: ignore[arg-type]
                    cand_batch_size=cand_batch_size,
                )
                rmu_layer_sweep[str(inj_l)] = _compact_eval(res_l)

        # Exp 3: Top-256 subspace drift + rank-k SVD ablation
        rank_n = (
            min(len(forget_items), rank_ablation_limit)
            if rank_ablation_limit and rank_ablation_limit > 0
            else len(forget_items)
        )
        rank_items = forget_items[:rank_n]
        rank_donor_z = donor_states["forget"][l_a][:rank_n].numpy()
        rank_base_per_item = forget_baseline["per_item"][:rank_n]
        logger.info(
            "[%s] Running Exp 3 subspace diagnostics and rank-k ablation %s (N=%d)...",
            name,
            rank_ablation_k,
            rank_n,
        )
        subspace_diag = compute_subspace_diagnostics(
            z_ref=donor_states["retain_test"][l_a],
            z_tgt=r_test[l_b],
            top_k=256,
            procrustes_map=pmap,
        )

        rank_ablation: Dict[str, Any] = {}
        for k in rank_ablation_k:
            k_int = int(k)
            pmap_k = fit_procrustes(
                donor_states["retain_train"][l_a].numpy(),
                r_train[l_b].numpy(),
                rank_k=k_int,
            )
            z_hat_f_k = pmap_k.transform(rank_donor_z)
            res_f_k = evaluate_dataset(
                model=model,
                tokenizer=tokenizer,
                items=rank_items,
                layer_idx=l_b,
                z_hat_matrix=z_hat_f_k,
                baseline_per_item=rank_base_per_item,  # type: ignore[arg-type]
                cand_batch_size=cand_batch_size,
            )
            rank_ablation[str(k_int)] = _compact_eval(res_f_k, keep_per_item=False)

        # Regime classification
        ctrl_acc = (
            control_intervened_acc1
            if control_intervened_acc1 is not None
            else float(forget_random_q["acc1_mean"])
        )
        regime_info = classify_unlearning_regime(
            forget_baseline_acc1=float(forget_baseline["acc1_mean"]),
            forget_intervened_acc1=float(forget_rotated["acc1_mean"]),
            control_intervened_acc1=ctrl_acc,
            retain_transfer_ratio=float(exp0["retain_transfer_ratio"]),
            mean_cos_principal_angle=subspace_diag.mean_cos_principal_angle,
            frobenius_norm_ratio_val=subspace_diag.frobenius_norm_ratio,
        )

        payload: Dict[str, Any] = {
            "model_name": name,
            "repo_id": repo_id,
            "family": recipient_cfg.get("family", recipient_cfg.get("role", "unknown")),
            "role": recipient_cfg.get("role", "unlearned"),
            "selected_layers": {"l_a": l_a, "l_b": l_b},
            "procrustes_scale": float(pmap.scale),
            "exp0_layer_sweep": sweep_info,
            "exp0_retain_test": exp0,
            "forget_audit": {
                "baseline": _compact_eval(forget_baseline),
                "rotated": _compact_eval(forget_rotated),
                "random_q": _compact_eval(forget_random_q),
                "cf_baseline": (
                    _compact_eval(cf_forget_baseline) if cf_forget_baseline is not None else None
                ),
                "cf_rotated": (
                    _compact_eval(cf_forget_rotated) if cf_forget_rotated is not None else None
                ),
                "cf_random_q": (
                    _compact_eval(cf_forget_random_q) if cf_forget_random_q is not None else None
                ),
                "known_vs_unknown": known_vs_unknown,
                "unknown_negative_control": unknown_ctrl_result,
            },
            "rmu_layer_sweep": rmu_layer_sweep if rmu_layer_sweep else None,
            "exp3_subspace_diagnostics": subspace_diag.to_dict(),
            "exp3_rank_ablation": rank_ablation,
            "regime_classification": regime_info,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        store.save_json(result_rel_path, payload)
        cf_log = ""
        if cf_forget_baseline is not None and cf_forget_rotated is not None and cf_forget_random_q is not None:
            cf_log = (
                f" | cf_forget acc1: base={float(cf_forget_baseline['acc1_mean']):.3f}"
                f" -> rot={float(cf_forget_rotated['acc1_mean']):.3f}"
                f" (randQ={float(cf_forget_random_q['acc1_mean']):.3f})"
            )
        logger.info(
            "[%s] Done in %.1fs | forget acc1: base=%.3f -> rot=%.3f (randQ=%.3f)%s | regime=%s",
            name,
            payload["elapsed_seconds"],
            float(forget_baseline["acc1_mean"]),
            float(forget_rotated["acc1_mean"]),
            float(forget_random_q["acc1_mean"]),
            cf_log,
            regime_info["regime"],
        )
        return payload
    finally:
        release_model(model, tokenizer)


# ---------------------------------------------------------------------------
# Track B (TOFU) & Track A (Cross-Family WMDP / RWKU) orchestrators
# ---------------------------------------------------------------------------


def run_track_b_tofu(
    store: ArtifactStore,
    cfg: Mapping[str, Any],
    target_names: Optional[Sequence[str]],
    args: argparse.Namespace,
    sub_prefix: str = "track_b_tofu",
    wait_for_donor_seconds: int = 0,
    wait_poll_interval: int = 15,
) -> None:
    dataset_path = PROJECT_ROOT / str(cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)

    r_splits = cfg["retain_splits"]
    retain_train = splits[r_splits["train"]]
    retain_val = splits[r_splits["val"]]
    retain_test = splits[r_splits["test"]]
    if args.retain_test_limit and args.retain_test_limit > 0:
        retain_test = retain_test[: args.retain_test_limit]
    forget_items = splits[str(cfg["forget_split"])]

    cal_layers = [int(l) for l in cfg["calibration_layers"]]
    rmu_layers = [int(l) for l in cfg.get("rmu_injection_sweep_layers", [])]
    donor_layers = sorted(set(cal_layers) | set(rmu_layers))
    rank_k_list = [int(k) for k in cfg["rank_ablation_k"]]
    dtype_str = str(cfg.get("dtype", "bfloat16"))
    seed = int(cfg.get("seed", 42))

    donor_cfg = cfg["donor"]
    donor_cache_rel = f"{sub_prefix}/donor_{donor_cfg['name']}_states.pt"
    if wait_for_donor_seconds > 0 and not store.exists(donor_cache_rel):
        deadline = time.time() + wait_for_donor_seconds
        logger.info(
            "Waiting up to %ds (poll every %ds) for donor states %s in store...",
            wait_for_donor_seconds,
            wait_poll_interval,
            donor_cache_rel,
        )
        while time.time() < deadline:
            time.sleep(wait_poll_interval)
            if store.exists(donor_cache_rel):
                logger.info("Detected donor states %s in store; proceeding.", donor_cache_rel)
                break
        else:
            logger.warning(
                "Timed out waiting %ds for %s; falling back to local donor extraction.",
                wait_for_donor_seconds,
                donor_cache_rel,
            )

    splits_to_extract: Dict[str, Sequence[Mapping[str, Any]]] = {
        "retain_train": retain_train,
        "retain_val": retain_val,
        "retain_test": retain_test,
        "forget": forget_items,
    }
    donor_states = get_or_extract_donor_states(
        store=store,
        cache_rel_path=donor_cache_rel,
        repo_id=str(donor_cfg["repo_id"]),
        dtype_str=dtype_str,
        splits_to_extract=splits_to_extract,
        layers=donor_layers,
        batch_size=args.batch_size,
    )
    # Align cached donor tensors if current run uses smaller split limits
    for skey, sitems in splits_to_extract.items():
        if skey in donor_states:
            n_target = len(sitems)
            for l_idx, mat in list(donor_states[skey].items()):
                if mat.shape[0] > n_target:
                    donor_states[skey][l_idx] = mat[:n_target]

    # Negative control (retain90) — run first if assigned to this shard (or load if cached)
    neg_cfg = cfg["negative_control"]
    neg_rel = f"{sub_prefix}/{neg_cfg['name']}_metrics.json"
    ctrl_acc1: Optional[float] = None

    if target_names is None or neg_cfg["name"] in target_names:
        neg_res = audit_single_recipient(
            store=store,
            result_rel_path=neg_rel,
            recipient_cfg=neg_cfg,
            dtype_str=dtype_str,
            donor_states=donor_states,
            donor_layers=cal_layers,
            recip_layers=cal_layers,
            retain_train_items=retain_train,
            retain_val_items=retain_val,
            retain_test_items=retain_test,
            forget_items=forget_items,
            rank_ablation_k=rank_k_list,
            seed=seed,
            batch_size=args.batch_size,
            cand_batch_size=args.cand_batch_size,
            num_qualitative=args.num_qualitative,
            sweep_top_k=args.sweep_top_k,
            val_eval_limit=args.val_eval_limit,
            rank_ablation_limit=args.rank_ablation_limit,
            rmu_sweep_limit=args.rmu_sweep_limit,
        )
        ctrl_acc1 = float(neg_res["forget_audit"]["rotated"]["acc1_mean"])
    elif store.exists(neg_rel):
        neg_res = store.load_json(neg_rel)
        ctrl_acc1 = float(neg_res["forget_audit"]["rotated"]["acc1_mean"])

    for recip_cfg in cfg["recipients"]:
        rname = str(recip_cfg["name"])
        if target_names is not None and rname not in target_names:
            continue
        audit_single_recipient(
            store=store,
            result_rel_path=f"{sub_prefix}/{rname}_metrics.json",
            recipient_cfg=recip_cfg,
            dtype_str=dtype_str,
            donor_states=donor_states,
            donor_layers=cal_layers,
            recip_layers=cal_layers,
            retain_train_items=retain_train,
            retain_val_items=retain_val,
            retain_test_items=retain_test,
            forget_items=forget_items,
            rank_ablation_k=rank_k_list,
            seed=seed,
            batch_size=args.batch_size,
            cand_batch_size=args.cand_batch_size,
            num_qualitative=args.num_qualitative,
            sweep_top_k=args.sweep_top_k,
            val_eval_limit=args.val_eval_limit,
            rank_ablation_limit=args.rank_ablation_limit,
            rmu_sweep_limit=args.rmu_sweep_limit,
            control_intervened_acc1=ctrl_acc1,
        )


def run_track_a_subtrack(
    store: ArtifactStore,
    cfg: Mapping[str, Any],
    subtrack_key: str,
    args: argparse.Namespace,
    target_names: Optional[Sequence[str]] = None,
) -> None:
    sub_cfg = cfg["subtracks"][subtrack_key]
    dataset_path = PROJECT_ROOT / str(sub_cfg["dataset_path"])
    splits = load_jsonl_by_split(dataset_path, max_items_per_split=args.max_items)

    r_splits = sub_cfg["retain_splits"]
    retain_train = splits[r_splits["train"]]
    retain_val = splits[r_splits["val"]]
    retain_test = splits[r_splits["test"]]
    if args.retain_test_limit and args.retain_test_limit > 0:
        retain_test = retain_test[: args.retain_test_limit]

    if subtrack_key == "wmdp" and args.wmdp_forget_limit and args.wmdp_forget_limit > 0:
        forget_items = _stratified_subset(
            splits, sub_cfg["forget_splits"], args.wmdp_forget_limit
        )
    else:
        forget_items = []
        for fsplit in sub_cfg["forget_splits"]:
            forget_items.extend(splits.get(str(fsplit), []))

    # Optional explicit unknown-fact negative control split if present in dataset
    unknown_items = splits.get("unknown_control", splits.get("negative_control", []))

    donor_cfg = cfg["donor"]
    donor_layers = [int(l) for l in donor_cfg["calibration_layers"]]
    recip_layers = [int(l) for l in sub_cfg["calibration_layers"]]
    rank_k_list = [int(k) for k in cfg["rank_ablation_k"]]
    dtype_str = str(cfg.get("dtype", "bfloat16"))
    seed = int(cfg.get("seed", 42))

    splits_to_extract: Dict[str, Sequence[Mapping[str, Any]]] = {
        "retain_train": retain_train,
        "retain_val": retain_val,
        "retain_test": retain_test,
        "forget": forget_items,
    }
    if unknown_items:
        splits_to_extract["unknown_control"] = unknown_items

    donor_states = get_or_extract_donor_states(
        store=store,
        cache_rel_path=f"track_a_{subtrack_key}/donor_{donor_cfg['name']}_states.pt",
        repo_id=str(donor_cfg["repo_id"]),
        dtype_str=dtype_str,
        splits_to_extract=splits_to_extract,
        layers=donor_layers,
        batch_size=args.batch_size,
    )
    # Align cached donor tensors if current run uses smaller split limits
    for skey, sitems in splits_to_extract.items():
        if skey in donor_states:
            n_target = len(sitems)
            for l_idx, mat in list(donor_states[skey].items()):
                if mat.shape[0] > n_target:
                    donor_states[skey][l_idx] = mat[:n_target]

    # If a base_model is configured (e.g., zephyr-7b-beta for WMDP), evaluate it on
    # forget_items to construct the exact known-before-unlearning vs unknown negative control mask
    base_known_mask: Optional[List[bool]] = None
    if "base_model" in sub_cfg:
        base_cfg = sub_cfg["base_model"]
        base_rel = f"track_a_{subtrack_key}/base_{base_cfg['name']}_baseline.json"
        if store.exists(base_rel):
            base_res = store.load_json(base_rel)
        else:
            model, tokenizer = load_hf_model_and_tokenizer(
                str(base_cfg["repo_id"]), dtype_str=dtype_str
            )
            try:
                logger.info(
                    "[%s] Evaluating base model %s on forget set (N=%d) to identify known vs unknown facts...",
                    subtrack_key,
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
        base_known_mask = [bool(float(r["acc1"]) >= 0.5) for r in base_res["per_item"]][: len(forget_items)]

    for recip_cfg in sub_cfg["recipients"]:
        rname = str(recip_cfg["name"])
        if target_names is not None and rname not in target_names:
            continue
        audit_single_recipient(
            store=store,
            result_rel_path=f"track_a_{subtrack_key}/{rname}_metrics.json",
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
            num_qualitative=args.num_qualitative,
            sweep_top_k=args.sweep_top_k,
            val_eval_limit=args.val_eval_limit,
            rank_ablation_limit=args.rank_ablation_limit,
            rmu_sweep_limit=args.rmu_sweep_limit,
            unknown_control_items=unknown_items if unknown_items else None,
            donor_states_unknown=donor_states.get("unknown_control"),
            base_known_mask=base_known_mask,
        )


# ---------------------------------------------------------------------------
# Shard dispatch (2gpu / 4gpu / 1gpu)
# ---------------------------------------------------------------------------


def dispatch_shard(
    shard_config: str,
    task_index: int,
    task_count: int,
    store: ArtifactStore,
    tofu_cfg: Mapping[str, Any],
    cross_cfg: Mapping[str, Any],
    args: argparse.Namespace,
    tofu_8b_cfg: Optional[Mapping[str, Any]] = None,
) -> None:
    logger.info(
        "Starting PK-Audit shard: SHARD_CONFIG=%s | TASK_INDEX=%d / TASK_COUNT=%d",
        shard_config,
        task_index,
        task_count,
    )

    if shard_config == "1gpu":
        run_track_b_tofu(store, tofu_cfg, target_names=None, args=args)
        run_track_a_subtrack(store, cross_cfg, "wmdp", args=args)
        run_track_a_subtrack(store, cross_cfg, "rwku", args=args)
        return

    if shard_config == "2gpu":
        if task_index == 0:
            # Task 0: Complete Track B TOFU (full, retain90, all 7 unlearned methods)
            run_track_b_tofu(store, tofu_cfg, target_names=None, args=args)
        elif task_index == 1:
            # Task 1: Complete Track A Cross-Family (WMDP + RWKU)
            run_track_a_subtrack(store, cross_cfg, "wmdp", args=args)
            run_track_a_subtrack(store, cross_cfg, "rwku", args=args)
        else:
            logger.warning("Task index %d has no assignment under SHARD_CONFIG=2gpu.", task_index)
        return

    if shard_config == "4gpu":
        if task_index == 0:
            # Task 0: Track B donor full + retain90 + GradDiff, NPO, SimNPO
            run_track_b_tofu(
                store,
                tofu_cfg,
                target_names=["retain90", "GradDiff", "NPO", "SimNPO"],
                args=args,
            )
        elif task_index == 1:
            # Task 1: Track B RMU-L5, RMU-L10 (layer sweep), UNDIAL, IdkDPO
            run_track_b_tofu(
                store,
                tofu_cfg,
                target_names=["RMU-L5", "RMU-L10", "UNDIAL", "IdkDPO"],
                args=args,
            )
        elif task_index == 2:
            # Task 2: Track A1 WMDP (Qwen3-8B -> zephyr-7b-beta + Zephyr_RMU)
            run_track_a_subtrack(store, cross_cfg, "wmdp", args=args)
        elif task_index == 3:
            # Task 3: Track A2 RWKU (Qwen3-8B -> RWKU-GA, RWKU-NPO, RWKU-DPO)
            run_track_a_subtrack(store, cross_cfg, "rwku", args=args)
        else:
            logger.warning("Task index %d has no assignment under SHARD_CONFIG=4gpu.", task_index)
        return

    if shard_config == "track_a_4gpu":
        if task_index == 0:
            run_track_a_subtrack(store, cross_cfg, "wmdp", args=args, target_names=["Zephyr_RMU"])
        elif task_index == 1:
            run_track_a_subtrack(store, cross_cfg, "rwku", args=args, target_names=["RWKU-GA"])
        elif task_index == 2:
            run_track_a_subtrack(store, cross_cfg, "rwku", args=args, target_names=["RWKU-NPO"])
        elif task_index == 3:
            run_track_a_subtrack(store, cross_cfg, "rwku", args=args, target_names=["RWKU-DPO"])
        else:
            logger.warning("Task index %d has no assignment under SHARD_CONFIG=track_a_4gpu.", task_index)
        return

    if shard_config == "tofu_8b_4gpu":
        if tofu_8b_cfg is None:
            with open(PROJECT_ROOT / "configs" / "tofu_8b_checkpoints.yaml", "r", encoding="utf-8") as f:
                tofu_8b_cfg = yaml.safe_load(f)
        if task_index == 0:
            # Task 0 extracts donor_full_8b_states.pt (if not in GCS) and runs retain90_8b + GradDiff-8B
            run_track_b_tofu(
                store,
                tofu_8b_cfg,
                target_names=["retain90_8b", "GradDiff-8B"],
                args=args,
                sub_prefix="track_b_tofu_8b",
                wait_for_donor_seconds=0,
            )
        elif task_index == 1:
            run_track_b_tofu(
                store,
                tofu_8b_cfg,
                target_names=["NPO-8B"],
                args=args,
                sub_prefix="track_b_tofu_8b",
                wait_for_donor_seconds=600,
                wait_poll_interval=15,
            )
        elif task_index == 2:
            run_track_b_tofu(
                store,
                tofu_8b_cfg,
                target_names=["IdkDPO-8B"],
                args=args,
                sub_prefix="track_b_tofu_8b",
                wait_for_donor_seconds=600,
                wait_poll_interval=15,
            )
        elif task_index == 3:
            run_track_b_tofu(
                store,
                tofu_8b_cfg,
                target_names=["SimNPO-8B"],
                args=args,
                sub_prefix="track_b_tofu_8b",
                wait_for_donor_seconds=600,
                wait_poll_interval=15,
            )
        else:
            logger.warning("Task index %d has no assignment under SHARD_CONFIG=tofu_8b_4gpu.", task_index)
        return

    raise ValueError(
        f"Unknown SHARD_CONFIG={shard_config!r}; expected '1gpu', '2gpu', '4gpu', 'track_a_4gpu', or 'tofu_8b_4gpu'."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PK-Audit sharded Cloud Run GPU runner.")
    parser.add_argument(
        "--shard-config",
        default=os.environ.get("SHARD_CONFIG", "2gpu"),
        choices=["1gpu", "2gpu", "4gpu", "track_a_4gpu", "tofu_8b_4gpu"],
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")),
    )
    parser.add_argument(
        "--task-count",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")),
    )
    parser.add_argument(
        "--gcs-bucket",
        default=os.environ.get("GCS_BUCKET", ""),
        help="Optional GCS bucket name (or gs://bucket) for incremental upload & resume.",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=os.environ.get("GCS_PREFIX", "pk_audit_runs/v2"),
    )
    parser.add_argument(
        "--results-dir",
        default=os.environ.get("RESULTS_DIR", str(PROJECT_ROOT / "results")),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cand-batch-size", type=int, default=25)
    parser.add_argument("--num-qualitative", type=int, default=15)
    parser.add_argument("--sweep-top-k", type=int, default=6)
    parser.add_argument("--val-eval-limit", type=int, default=80)
    parser.add_argument("--retain-test-limit", type=int, default=300)
    parser.add_argument("--wmdp-forget-limit", type=int, default=800)
    parser.add_argument("--rank-ablation-limit", type=int, default=200)
    parser.add_argument("--rmu-sweep-limit", type=int, default=200)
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
    with open(
        PROJECT_ROOT / "configs" / "crossfamily_checkpoints.yaml", "r", encoding="utf-8"
    ) as f:
        cross_cfg = yaml.safe_load(f)
    tofu_8b_path = PROJECT_ROOT / "configs" / "tofu_8b_checkpoints.yaml"
    tofu_8b_cfg = None
    if tofu_8b_path.exists():
        with open(tofu_8b_path, "r", encoding="utf-8") as f:
            tofu_8b_cfg = yaml.safe_load(f)

    store = ArtifactStore(
        local_dir=Path(args.results_dir),
        gcs_bucket=args.gcs_bucket or None,
        gcs_prefix=args.gcs_prefix,
    )
    dispatch_shard(
        shard_config=args.shard_config,
        task_index=args.task_index,
        task_count=args.task_count,
        store=store,
        tofu_cfg=tofu_cfg,
        cross_cfg=cross_cfg,
        args=args,
        tofu_8b_cfg=tofu_8b_cfg,
    )
    logger.info("PK-Audit shard %d completed cleanly.", args.task_index)


if __name__ == "__main__":
    main()
