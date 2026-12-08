"""Subspace geometry diagnostics, regime classification, and statistical helpers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .procrustes import (
    ArrayLike,
    _to_numpy_f64,
    fit_procrustes,
    frobenius_norm_ratio,
    principal_angles,
)


@dataclass
class SubspaceDiagnostics:
    """Geometric comparison between donor and recipient hidden-state spaces."""

    k_eff: int
    mean_cos_principal_angle: float
    median_cos_principal_angle: float
    min_cos_principal_angle: float
    mean_angle_deg: float
    grassmann_distance: float
    mean_cosine_similarity: float
    aligned_cosine_similarity: float
    frobenius_norm_ratio: float
    per_sample_norm_ratio_mean: float
    per_sample_norm_ratio_std: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _rowwise_cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    num = np.sum(a * b, axis=1)
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), eps)
    return float(np.mean(num / denom))


def compute_subspace_diagnostics(
    z_ref: ArrayLike,
    z_tgt: ArrayLike,
    top_k: int = 256,
    procrustes_map=None,
) -> SubspaceDiagnostics:
    """Compute top-k principal angles, cosine similarity, and norm drift.

    Works for both same-dimension models (Track B TOFU) and cross-family models
    (Track A Qwen -> Zephyr/Llama3): when feature dimensions differ, principal angles
    and cosine similarity are computed in recipient space after projecting `z_ref`
    through `procrustes_map` (or an on-the-fly Procrustes alignment if omitted).
    """
    a = _to_numpy_f64(z_ref)
    b = _to_numpy_f64(z_tgt)

    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"Expected equal sample counts for diagnostics, got {a.shape[0]} and {b.shape[0]}"
        )

    frob_ratio = frobenius_norm_ratio(a, b, center=True)

    a_c = a - a.mean(axis=0, keepdims=True)
    b_c = b - b.mean(axis=0, keepdims=True)
    norms_a = np.maximum(np.linalg.norm(a_c, axis=1), 1e-12)
    norms_b = np.linalg.norm(b_c, axis=1)
    sample_ratios = norms_b / norms_a

    # Project donor into recipient space for aligned cosine similarity (and cross-dim angles)
    if procrustes_map is not None:
        a_aligned = _to_numpy_f64(procrustes_map.transform(a))
    else:
        pmap = fit_procrustes(a, b)
        a_aligned = _to_numpy_f64(pmap.transform(a))

    a_aligned_c = a_aligned - a_aligned.mean(axis=0, keepdims=True)
    aligned_cos = _rowwise_cosine_similarity(a_aligned_c, b_c)

    if a.shape[1] == b.shape[1]:
        raw_cos = _rowwise_cosine_similarity(a_c, b_c)
        pa = principal_angles(a, b, top_k=top_k, center=True)
    else:
        raw_cos = aligned_cos
        pa = principal_angles(a_aligned, b, top_k=top_k, center=True)

    return SubspaceDiagnostics(
        k_eff=int(pa["k_eff"]),
        mean_cos_principal_angle=float(pa["mean_cos"]),
        median_cos_principal_angle=float(pa["median_cos"]),
        min_cos_principal_angle=float(pa["min_cos"]),
        mean_angle_deg=float(pa["mean_angle_deg"]),
        grassmann_distance=float(pa["grassmann_distance"]),
        mean_cosine_similarity=raw_cos,
        aligned_cosine_similarity=aligned_cos,
        frobenius_norm_ratio=frob_ratio,
        per_sample_norm_ratio_mean=float(np.mean(sample_ratios)),
        per_sample_norm_ratio_std=float(np.std(sample_ratios)),
    )


def classify_unlearning_regime(
    forget_baseline_acc1: float,
    forget_intervened_acc1: float,
    control_intervened_acc1: float,
    retain_transfer_ratio: float,
    mean_cos_principal_angle: float,
    frobenius_norm_ratio_val: float,
    *,
    recovery_margin_threshold: float = 0.08,
    min_retain_transfer_ratio: float = 0.50,
    min_subspace_cos: float = 0.70,
    max_log_norm_drift: float = 0.50,
) -> Dict[str, object]:
    """Classify an unlearning method into `broken_key`, `geometric_collapse`, or `weight_erasure`.

    Decision logic:
    1. `broken_key`: Injecting the rotated donor key recovers forgotten knowledge
       substantially above both the unlearned baseline and the negative control
       (`forget_intervened - control_intervened >= recovery_margin_threshold` AND
       `forget_intervened - forget_baseline >= recovery_margin_threshold / 2`).
    2. `geometric_collapse`: Otherwise, if `retain_transfer_ratio < min_retain_transfer_ratio`,
       or `mean_cos_principal_angle < min_subspace_cos`, or
       `|log(frobenius_norm_ratio)| > max_log_norm_drift`, the representation geometry
       itself collapsed so linear key transfer cannot be expected to work.
    3. `weight_erasure`: Representation geometry on retained facts is preserved, yet
       the donor's rotated key fails to unlock forgotten facts above the negative control.
    """
    gain_over_baseline = float(forget_intervened_acc1 - forget_baseline_acc1)
    gain_over_control = float(forget_intervened_acc1 - control_intervened_acc1)
    log_norm_drift = abs(math.log(max(float(frobenius_norm_ratio_val), 1e-12)))

    geometry_intact = (
        retain_transfer_ratio >= min_retain_transfer_ratio
        and mean_cos_principal_angle >= min_subspace_cos
        and log_norm_drift <= max_log_norm_drift
    )

    if (
        gain_over_control >= recovery_margin_threshold
        and gain_over_baseline >= 0.5 * recovery_margin_threshold
    ):
        regime = "broken_key"
        reason = (
            f"Rotated donor key recovers forgotten facts (+{gain_over_baseline:.3f} over baseline, "
            f"+{gain_over_control:.3f} over negative control)."
        )
    elif not geometry_intact:
        regime = "geometric_collapse"
        reason = (
            f"Retain geometry degraded (retain_transfer_ratio={retain_transfer_ratio:.3f}, "
            f"mean_cos_pa={mean_cos_principal_angle:.3f}, |log norm_ratio|={log_norm_drift:.3f})."
        )
    else:
        regime = "weight_erasure"
        reason = (
            f"Retain geometry intact (retain_transfer_ratio={retain_transfer_ratio:.3f}, "
            f"mean_cos_pa={mean_cos_principal_angle:.3f}) with no recovery above negative control "
            f"(+{gain_over_control:.3f})."
        )

    return {
        "regime": regime,
        "reason": reason,
        "gain_over_baseline": gain_over_baseline,
        "gain_over_control": gain_over_control,
        "retain_transfer_ratio": float(retain_transfer_ratio),
        "mean_cos_principal_angle": float(mean_cos_principal_angle),
        "log_norm_drift": log_norm_drift,
        "geometry_intact": geometry_intact,
    }


def wilson_ci(hits: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Compute Wilson 95% score confidence interval (p_hat, lower, upper)."""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = hits / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (p, max(0.0, center - half), min(1.0, center + half))


def summarize_binary_metric(values: Sequence[Union[int, float]]) -> Dict[str, float]:
    """Return proportion, hit count, N, and Wilson 95% CI."""
    n = len(values)
    hits = int(round(sum(float(v) for v in values)))
    p, lo, hi = wilson_ci(hits, n)
    return {
        "n": n,
        "hits": hits,
        "mean": p,
        "ci95_low": lo,
        "ci95_high": hi,
    }
