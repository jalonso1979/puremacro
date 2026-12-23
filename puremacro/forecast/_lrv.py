"""Long-run variance of an h-step loss differential, shared by the forecast tests."""
from __future__ import annotations

import warnings

import numpy as np

_KERNELS = ("rectangular", "bartlett")


def _weighted_sum(moments: np.ndarray, lags: int, kernel: str) -> np.ndarray:
    """``G0 + sum_l w_l (G_l + G_l')`` with autocovariances divided by ``T``."""
    T = moments.shape[0]
    out = moments.T @ moments / T
    for ell in range(1, min(lags, T - 1) + 1):
        w = 1.0 if kernel == "rectangular" else 1.0 - ell / (lags + 1.0)
        gamma = moments[ell:].T @ moments[:-ell] / T
        out = out + w * (gamma + gamma.T)
    return out


def _is_positive(S: np.ndarray, scale: np.ndarray) -> bool:
    """Whether ``S`` is positive definite after scaling by the lag-zero diagonal."""
    d = np.sqrt(np.diag(scale))
    if not np.all(np.isfinite(S)) or np.any(d <= 0.0):
        return False
    return bool(np.linalg.eigvalsh(S / np.outer(d, d)).min() > 1e-10)


def forecast_long_run_variance(
    moments: np.ndarray, h: int, kernel: str, func: str
) -> tuple[np.ndarray, str]:
    """Long-run variance of ``h``-step moments, and the kernel that produced it.

    An optimal ``h``-step error is MA(``h-1``), so the variance of the mean is
    ``G0 + 2 (G1 + ... + G_{h-1})`` with equal weights (Diebold and Mariano 1995).
    That sum is not positive in every sample; when it is not, Bartlett weights,
    which always give a non-negative value, replace it with a warning.
    ``kernel="bartlett"`` uses them from the start.
    """
    if kernel not in _KERNELS:
        raise ValueError(f"{func}: kernel must be one of {_KERNELS}; got {kernel!r}")
    lags = max(0, int(h) - 1)
    S = _weighted_sum(moments, lags, kernel)
    if lags == 0 or kernel == "bartlett":
        return S, kernel
    g0 = moments.T @ moments / moments.shape[0]
    if _is_positive(S, g0) or np.any(np.diag(g0) <= 0.0) or not np.all(np.isfinite(g0)):
        return S, kernel
    warnings.warn(
        f"{func}: the variance with equal weights on {lags} autocovariance(s) is not "
        "positive in this sample; Bartlett weights are used instead. The test tends to "
        "reject too often with them, so read a marginal p-value with care.",
        UserWarning,
        stacklevel=3,
    )
    return _weighted_sum(moments, lags, "bartlett"), "bartlett"
