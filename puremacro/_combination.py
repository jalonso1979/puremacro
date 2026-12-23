"""Forecast-combination weights shared by ``forecast.density`` and ``nowcast.combine``.

Every constant is relative to the size of the errors, so the weights do not
change when the data are expressed in percent or in decimals.
"""
from __future__ import annotations

import numpy as np


def inverse_mse_weights(mse: np.ndarray) -> np.ndarray:
    """Weights proportional to ``1 / mse``; models without error share all the weight."""
    exact = mse == 0.0
    if exact.any():
        return exact / exact.sum()
    inv = mse.min() / mse
    return inv / inv.sum()


def minimum_variance_weights(errors: np.ndarray, ridge: float) -> np.ndarray:
    """Bates-Granger weights ``S^-1 1 / (1' S^-1 1)`` with ``S = e'e / T``.

    ``ridge`` times the mean of the diagonal of ``S`` is added to that diagonal.
    Without errors every model has the same weight.
    """
    K = errors.shape[1]
    S = (errors.T @ errors) / errors.shape[0]
    size = float(np.trace(S)) / K
    if size == 0.0:
        return np.full(K, 1.0 / K)
    S = S / size + ridge * np.eye(K)
    ones = np.ones(K)
    w = np.linalg.solve(S, ones)
    return w / float(ones @ w)
