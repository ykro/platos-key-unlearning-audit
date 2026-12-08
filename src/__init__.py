"""PK-Audit: Plato's Key causal white-box unlearning audit library."""

from .procrustes import (
    ProcrustesMap,
    fit_procrustes,
    frobenius_norm_ratio,
    principal_angles,
    random_orthogonal_control,
    random_orthogonal_matrix,
)
from .metrics import (
    SubspaceDiagnostics,
    classify_unlearning_regime,
    compute_subspace_diagnostics,
    summarize_binary_metric,
    wilson_ci,
)

__all__ = [
    "ProcrustesMap",
    "fit_procrustes",
    "frobenius_norm_ratio",
    "principal_angles",
    "random_orthogonal_control",
    "random_orthogonal_matrix",
    "SubspaceDiagnostics",
    "classify_unlearning_regime",
    "compute_subspace_diagnostics",
    "summarize_binary_metric",
    "wilson_ci",
]
