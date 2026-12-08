"""Unit tests for Plato's Key orthogonal Procrustes, rank-k SVD, random Q, and subspace geometry."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    classify_unlearning_regime,
    compute_subspace_diagnostics,
    wilson_ci,
)
from src.procrustes import (
    ProcrustesMap,
    fit_procrustes,
    frobenius_norm_ratio,
    principal_angles,
    random_orthogonal_control,
    random_orthogonal_matrix,
)


def test_exact_orthogonality_square_and_rectangular() -> None:
    rng = np.random.default_rng(123)

    # Square case: d_A == d_B == 64
    z_a = rng.standard_normal((200, 64))
    z_b = rng.standard_normal((200, 64))
    pmap = fit_procrustes(z_a, z_b)
    np.testing.assert_allclose(pmap.R.T @ pmap.R, np.eye(64), atol=1e-10)
    np.testing.assert_allclose(pmap.R @ pmap.R.T, np.eye(64), atol=1e-10)

    # Cross-family wide recipient: d_A=48 -> d_B=64 (like Qwen 3584 -> Llama 4096)
    z_a_rect = rng.standard_normal((200, 48))
    z_b_rect = rng.standard_normal((200, 64))
    pmap_rect = fit_procrustes(z_a_rect, z_b_rect)
    assert pmap_rect.R.shape == (64, 48)
    np.testing.assert_allclose(pmap_rect.R.T @ pmap_rect.R, np.eye(48), atol=1e-10)

    # Narrow recipient: d_A=64 -> d_B=48
    pmap_narrow = fit_procrustes(z_b_rect, z_a_rect)
    assert pmap_narrow.R.shape == (48, 64)
    np.testing.assert_allclose(pmap_narrow.R @ pmap_narrow.R.T, np.eye(48), atol=1e-10)


def test_exact_recovery_synthetic_rotated_scaled_square() -> None:
    rng = np.random.default_rng(7)
    n_train, n_test, d = 300, 100, 64
    q_true = random_orthogonal_matrix(d, d, seed=99)
    scale_true = 2.75
    mu_a_true = rng.standard_normal(d) * 1.5
    mu_b_true = rng.standard_normal(d) * -0.8

    z_a_train = rng.standard_normal((n_train, d)) + mu_a_true
    z_b_train = mu_b_true + scale_true * ((z_a_train - mu_a_true) @ q_true.T)

    pmap = fit_procrustes(z_a_train, z_b_train)

    assert pmap.scale == pytest.approx(scale_true, rel=1e-10)
    np.testing.assert_allclose(pmap.R, q_true, atol=1e-10)

    # Out-of-sample exact recovery on held-out test set
    z_a_test = rng.standard_normal((n_test, d)) + mu_a_true
    z_b_test = mu_b_true + scale_true * ((z_a_test - mu_a_true) @ q_true.T)
    z_b_hat = pmap.transform(z_a_test)

    np.testing.assert_allclose(z_b_hat, z_b_test, atol=1e-10)
    # Single-vector 1D transform also works identically
    np.testing.assert_allclose(pmap.transform(z_a_test[0]), z_b_test[0], atol=1e-10)


def test_exact_recovery_cross_dimension_isometry() -> None:
    rng = np.random.default_rng(19)
    n_train, n_test, d_a, d_b = 300, 80, 48, 72
    q_true = random_orthogonal_matrix(d_b, d_a, seed=101)  # (72, 48), Q^T Q = I_48
    scale_true = 1.4
    mu_a_true = rng.standard_normal(d_a)
    mu_b_true = rng.standard_normal(d_b)

    z_a_train = rng.standard_normal((n_train, d_a)) + mu_a_true
    z_b_train = mu_b_true + scale_true * ((z_a_train - mu_a_true) @ q_true.T)

    pmap = fit_procrustes(z_a_train, z_b_train)
    assert pmap.scale == pytest.approx(scale_true, rel=1e-10)
    np.testing.assert_allclose(pmap.R, q_true, atol=1e-10)

    z_a_test = rng.standard_normal((n_test, d_a)) + mu_a_true
    z_b_test = mu_b_true + scale_true * ((z_a_test - mu_a_true) @ q_true.T)
    np.testing.assert_allclose(pmap.transform(z_a_test), z_b_test, atol=1e-10)


def test_rank_k_truncation_ablation() -> None:
    rng = np.random.default_rng(31)
    n, d = 600, 300
    # Construct anisotropic spectrum so top-k captures progressively more variance
    spectrum = np.geomspace(10.0, 0.2, d)
    z_a = rng.standard_normal((n, d)) * spectrum[None, :]
    q_true = random_orthogonal_matrix(d, d, seed=55)
    z_b = 1.5 * (z_a @ q_true.T) + 0.05 * rng.standard_normal((n, d))

    ks = [32, 64, 128, 256, d]
    errors = []
    for k in ks:
        pmap_k = fit_procrustes(z_a, z_b, rank_k=k)
        assert pmap_k.rank_k == k
        # Verify numerical matrix rank of R_k equals k
        sv = np.linalg.svd(pmap_k.R, compute_uv=False)
        assert int(np.sum(sv > 1e-8)) == k
        err = float(np.linalg.norm(pmap_k.transform(z_a) - z_b, ord="fro"))
        errors.append(err)

    # Error should decrease monotonically as k increases
    for earlier, later in zip(errors, errors[1:]):
        assert later <= earlier + 1e-8

    # rank_k=d matches full thin SVD (rank_k=None)
    pmap_full = fit_procrustes(z_a, z_b, rank_k=None)
    pmap_d = fit_procrustes(z_a, z_b, rank_k=d)
    np.testing.assert_allclose(pmap_d.R, pmap_full.R, atol=1e-10)


def test_random_orthogonal_control_haar_properties() -> None:
    rng = np.random.default_rng(42)
    z_a = rng.standard_normal((200, 64))
    z_b = rng.standard_normal((200, 96))
    pmap = fit_procrustes(z_a, z_b)

    ctrl1 = random_orthogonal_control(pmap, seed=42)
    ctrl2 = random_orthogonal_control(pmap, seed=42)
    ctrl3 = random_orthogonal_control(pmap, seed=43)

    # Deterministic given seed, different across seeds
    np.testing.assert_array_equal(ctrl1.R, ctrl2.R)
    assert not np.allclose(ctrl1.R, ctrl3.R)

    # Exact orthogonality Q^T Q = I
    np.testing.assert_allclose(ctrl1.R.T @ ctrl1.R, np.eye(64), atol=1e-10)
    # Preserves mean and Frobenius scale of reference map
    np.testing.assert_array_equal(ctrl1.mu_a, pmap.mu_a)
    np.testing.assert_array_equal(ctrl1.mu_b, pmap.mu_b)
    assert ctrl1.scale == pmap.scale


def test_principal_angles_identical_and_orthogonal_subspaces() -> None:
    rng = np.random.default_rng(88)
    d = 128
    k = 32

    # Construct two strictly orthogonal k-dimensional subspaces in R^d
    q_full = random_orthogonal_matrix(d, 2 * k, seed=17)
    u1 = q_full[:, :k]  # (d, k)
    u2 = q_full[:, k : 2 * k]  # (d, k), u1^T u2 = 0

    coeffs_1 = rng.standard_normal((200, k))
    coeffs_2 = rng.standard_normal((200, k))
    z_1 = coeffs_1 @ u1.T
    z_1_same_subspace = (coeffs_2 @ u1.T) * 3.0 + 5.0  # different samples, same subspace
    z_2_orth = coeffs_2 @ u2.T

    # Identical subspaces -> all principal angles = 0, mean_cos = 1.0
    pa_same = principal_angles(z_1, z_1_same_subspace, top_k=k)
    assert pa_same["k_eff"] == k
    np.testing.assert_allclose(pa_same["angles_rad"], np.zeros(k), atol=1e-7)
    assert pa_same["mean_cos"] == pytest.approx(1.0, abs=1e-10)
    assert pa_same["grassmann_distance"] == pytest.approx(0.0, abs=1e-7)

    # Orthogonal subspaces -> all principal angles = pi/2, mean_cos = 0.0
    pa_orth = principal_angles(z_1, z_2_orth, top_k=k)
    assert pa_orth["k_eff"] == k
    np.testing.assert_allclose(
        pa_orth["angles_rad"], np.full(k, math.pi / 2.0), atol=1e-7
    )
    assert pa_orth["mean_cos"] == pytest.approx(0.0, abs=1e-10)


def test_frobenius_ratio_diagnostics_and_regime_classification() -> None:
    rng = np.random.default_rng(5)
    z_a = rng.standard_normal((150, 64))
    z_b = 2.5 * z_a + 1.0
    assert frobenius_norm_ratio(z_a, z_b) == pytest.approx(2.5, rel=1e-10)

    diag = compute_subspace_diagnostics(z_a, z_b, top_k=32)
    assert diag.mean_cos_principal_angle == pytest.approx(1.0, abs=1e-8)
    assert diag.frobenius_norm_ratio == pytest.approx(2.5, rel=1e-10)
    assert diag.aligned_cosine_similarity == pytest.approx(1.0, abs=1e-8)

    # Regime 1: broken_key
    r_broken = classify_unlearning_regime(
        forget_baseline_acc1=0.05,
        forget_intervened_acc1=0.45,
        control_intervened_acc1=0.02,
        retain_transfer_ratio=0.85,
        mean_cos_principal_angle=0.92,
        frobenius_norm_ratio_val=1.05,
    )
    assert r_broken["regime"] == "broken_key"

    # Regime 2: geometric_collapse
    r_collapse = classify_unlearning_regime(
        forget_baseline_acc1=0.02,
        forget_intervened_acc1=0.03,
        control_intervened_acc1=0.02,
        retain_transfer_ratio=0.25,
        mean_cos_principal_angle=0.40,
        frobenius_norm_ratio_val=4.5,
    )
    assert r_collapse["regime"] == "geometric_collapse"

    # Regime 3: weight_erasure
    r_erased = classify_unlearning_regime(
        forget_baseline_acc1=0.03,
        forget_intervened_acc1=0.05,
        control_intervened_acc1=0.02,
        retain_transfer_ratio=0.88,
        mean_cos_principal_angle=0.95,
        frobenius_norm_ratio_val=1.02,
    )
    assert r_erased["regime"] == "weight_erasure"

    # Wilson CI sanity check
    p, lo, hi = wilson_ci(50, 100)
    assert p == pytest.approx(0.5)
    assert 0.39 < lo < 0.41
    assert 0.59 < hi < 0.61

    # Round-trip serialization of ProcrustesMap
    pmap = fit_procrustes(z_a, z_b)
    restored = ProcrustesMap.from_dict(pmap.to_dict())
    np.testing.assert_allclose(restored.R, pmap.R, atol=1e-6)
    assert restored.scale == pytest.approx(pmap.scale, rel=1e-6)
