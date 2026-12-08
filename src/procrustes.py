"""Closed-form orthogonal Procrustes alignment (Plato's Key) and subspace geometry.

Implements the exact Plato's Key linear map between donor representations Z_A (N, d_A)
and recipient representations Z_B (N, d_B):

    tilde_Z_A = Z_A - mu_A,   tilde_Z_B = Z_B - mu_B
    tilde_Z_B^T @ tilde_Z_A = U Sigma V^T   (thin SVD, column-vector convention Z_B Z_A^T)
    R = U V^T
    s = ||tilde_Z_B||_F / ||tilde_Z_A||_F
    z_hat_B = mu_B + s * R @ (z_A - mu_A)

Also provides:
- Truncated rank-k SVD projections (k in [32, 64, 128, 256, d]).
- Deterministic Haar-distributed random orthogonal controls via Mezzadri QR.
- Top-k principal angles between singular subspaces and Frobenius norm ratios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return np.asarray(arr, dtype=np.float64)


def _match_output_type(arr: np.ndarray, reference: ArrayLike) -> ArrayLike:
    if _HAS_TORCH and isinstance(reference, torch.Tensor):
        return torch.from_numpy(arr.astype(np.float32)).to(
            device=reference.device, dtype=reference.dtype
        )
    return arr.astype(np.asarray(reference).dtype, copy=False)


@dataclass
class ProcrustesMap:
    """Fitted Plato's Key orthogonal Procrustes + global Frobenius scale map."""

    mu_a: np.ndarray  # (d_A,) float64
    mu_b: np.ndarray  # (d_B,) float64
    R: np.ndarray  # (d_B, d_A) float64
    scale: float
    rank_k: Optional[int] = None
    singular_values: Optional[np.ndarray] = None  # (r,) float64 from cross-covariance SVD

    @property
    def d_a(self) -> int:
        return int(self.mu_a.shape[0])

    @property
    def d_b(self) -> int:
        return int(self.mu_b.shape[0])

    def transform(self, z_a: ArrayLike) -> ArrayLike:
        """Map donor representations z_a (..., d_A) into recipient space (..., d_B)."""
        arr = _to_numpy_f64(z_a)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        if arr.shape[-1] != self.d_a:
            raise ValueError(
                f"Expected last dimension {self.d_a}, got {arr.shape[-1]}"
            )
        centered = arr - self.mu_a
        # Column convention: z_hat = mu_b + s * R @ (z_a - mu_a)
        # Row convention:    Z_hat = mu_b + s * (Z_a - mu_a) @ R^T
        projected = self.mu_b + self.scale * (centered @ self.R.T)
        if was_1d:
            projected = projected[0]
        return _match_output_type(projected, z_a)

    def to_dict(self) -> Dict[str, object]:
        return {
            "mu_a": self.mu_a.astype(np.float32),
            "mu_b": self.mu_b.astype(np.float32),
            "R": self.R.astype(np.float32),
            "scale": float(self.scale),
            "rank_k": self.rank_k,
            "singular_values": (
                self.singular_values.astype(np.float32)
                if self.singular_values is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ProcrustesMap":
        sv = data.get("singular_values")
        return cls(
            mu_a=np.asarray(data["mu_a"], dtype=np.float64),
            mu_b=np.asarray(data["mu_b"], dtype=np.float64),
            R=np.asarray(data["R"], dtype=np.float64),
            scale=float(data["scale"]),
            rank_k=data.get("rank_k"),  # type: ignore[arg-type]
            singular_values=np.asarray(sv, dtype=np.float64) if sv is not None else None,
        )


def frobenius_norm_ratio(
    z_a: ArrayLike, z_b: ArrayLike, center: bool = True, eps: float = 1e-12
) -> float:
    """Compute ||tilde_Z_B||_F / ||tilde_Z_A||_F."""
    a = _to_numpy_f64(z_a)
    b = _to_numpy_f64(z_b)
    if center:
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
    norm_a = float(np.linalg.norm(a, ord="fro"))
    norm_b = float(np.linalg.norm(b, ord="fro"))
    if norm_a < eps:
        raise ValueError("Donor representation matrix has near-zero Frobenius norm.")
    return norm_b / norm_a


def fit_procrustes(
    z_a: ArrayLike,
    z_b: ArrayLike,
    rank_k: Optional[int] = None,
    eps: float = 1e-12,
) -> ProcrustesMap:
    """Fit exact orthogonal Procrustes + global Frobenius scale on retain_train.

    Args:
        z_a: Donor hidden states of shape (N, d_A).
        z_b: Recipient hidden states of shape (N, d_B).
        rank_k: Optional rank truncation for SVD (k in {32, 64, 128, 256, d}).
            If None or >= min(d_A, d_B), uses full thin SVD.
        eps: Numerical guard for zero-norm matrices.

    Returns:
        ProcrustesMap fitted exclusively on (z_a, z_b).
    """
    a = _to_numpy_f64(z_a)
    b = _to_numpy_f64(z_b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D arrays (N, d), got {a.shape} and {b.shape}")
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"Sample count mismatch: z_a has {a.shape[0]}, z_b has {b.shape[0]}"
        )
    if a.shape[0] < 2:
        raise ValueError("Need at least 2 samples to fit Procrustes alignment.")

    mu_a = a.mean(axis=0)
    mu_b = b.mean(axis=0)
    a_c = a - mu_a
    b_c = b - mu_b

    norm_a = float(np.linalg.norm(a_c, ord="fro"))
    norm_b = float(np.linalg.norm(b_c, ord="fro"))
    if norm_a < eps:
        raise ValueError("Centered donor matrix has near-zero Frobenius norm.")
    scale = norm_b / norm_a

    # Column-vector convention: M = Z_B_col @ Z_A_col^T = b_c.T @ a_c, shape (d_B, d_A)
    cross_cov = b_c.T @ a_c
    u, s_vals, vt = np.linalg.svd(cross_cov, full_matrices=False)

    max_rank = min(a.shape[1], b.shape[1])
    if rank_k is not None:
        if rank_k <= 0:
            raise ValueError(f"rank_k must be positive, got {rank_k}")
        eff_k = min(int(rank_k), max_rank, u.shape[1])
        R = u[:, :eff_k] @ vt[:eff_k, :]
        stored_k: Optional[int] = eff_k
    else:
        R = u @ vt
        stored_k = None

    return ProcrustesMap(
        mu_a=mu_a,
        mu_b=mu_b,
        R=R,
        scale=scale,
        rank_k=stored_k,
        singular_values=s_vals,
    )


def random_orthogonal_matrix(d_b: int, d_a: int, seed: int = 42) -> np.ndarray:
    """Generate a deterministic Haar-distributed orthogonal matrix Q of shape (d_b, d_a).

    Uses QR decomposition with Mezzadri (2007) diagonal sign correction so the
    distribution is uniform (Haar measure) on the Stiefel manifold / O(d):
    - If d_b >= d_a: Q^T Q = I_{d_a}
    - If d_b < d_a:  Q Q^T = I_{d_b}
    """
    rng = np.random.default_rng(seed)
    transpose = d_b < d_a
    rows, cols = (d_a, d_b) if transpose else (d_b, d_a)
    gaussian = rng.standard_normal((rows, cols))
    q, r = np.linalg.qr(gaussian, mode="reduced")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    return q.T if transpose else q


def random_orthogonal_control(
    reference_map: ProcrustesMap, seed: int = 42
) -> ProcrustesMap:
    """Build a random orthogonal control Q preserving mu_A, mu_B, and scale."""
    q = random_orthogonal_matrix(reference_map.d_b, reference_map.d_a, seed=seed)
    return ProcrustesMap(
        mu_a=reference_map.mu_a.copy(),
        mu_b=reference_map.mu_b.copy(),
        R=q,
        scale=float(reference_map.scale),
        rank_k=None,
        singular_values=None,
    )


def principal_angles(
    z_a: ArrayLike,
    z_b: ArrayLike,
    top_k: int = 256,
    center: bool = True,
) -> Dict[str, object]:
    """Compute principal angles between the top-k singular subspaces of Z_A and Z_B.

    Both matrices must share the same feature dimension d (N_a, d) and (N_b, d).
    Returns cosines, angles in radians/degrees, mean cosine, and Grassmann distance.
    """
    a = _to_numpy_f64(z_a)
    b = _to_numpy_f64(z_b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Principal angles require equal feature dimensions, got {a.shape[1]} and {b.shape[1]}"
        )

    if center:
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)

    _, _, vt_a = np.linalg.svd(a, full_matrices=False)
    _, _, vt_b = np.linalg.svd(b, full_matrices=False)

    k_eff = min(int(top_k), vt_a.shape[0], vt_b.shape[0])
    if k_eff <= 0:
        raise ValueError("Effective subspace dimension k_eff must be >= 1.")

    basis_a = vt_a[:k_eff, :].T  # (d, k_eff)
    basis_b = vt_b[:k_eff, :].T  # (d, k_eff)

    cos_vals = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    cos_vals = np.clip(cos_vals, 0.0, 1.0)
    angles_rad = np.arccos(cos_vals)
    angles_deg = np.degrees(angles_rad)

    return {
        "k_eff": int(k_eff),
        "cosines": cos_vals,
        "angles_rad": angles_rad,
        "angles_deg": angles_deg,
        "mean_cos": float(np.mean(cos_vals)),
        "median_cos": float(np.median(cos_vals)),
        "min_cos": float(np.min(cos_vals)),
        "mean_angle_rad": float(np.mean(angles_rad)),
        "mean_angle_deg": float(np.mean(angles_deg)),
        "grassmann_distance": float(np.linalg.norm(angles_rad)),
    }
