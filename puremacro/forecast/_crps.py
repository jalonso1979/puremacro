"""Shared rank-based kernel for the two ensemble CRPS conventions."""
from __future__ import annotations

import numpy as np


def _ensemble_crps(y: np.ndarray, draws: np.ndarray, *, fair: bool) -> np.ndarray:
    """Score independent rows in O(M log M) time and O(M) workspace per row."""
    y = np.asarray(y, dtype=float)
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 2 or not draws.size:
        raise ValueError("ensemble must be a nonempty (T, M) array")
    n, m = draws.shape
    if y.size != n or y.squeeze().ndim > 1:
        raise ValueError("expected one observed value per ensemble row")
    y = y.reshape(n)
    if m == 1:
        return np.abs(y - draws[:, 0])

    # For a sorted row, sum_{i<j} |x_j-x_i| = sum_i (2i+1-M)(x_i-y)
    # with zero-based i. Combining this with the mean absolute error gives
    # the weights below for x_i <= y and their reversal for x_i > y.
    # All summands are nonnegative, even when the two original terms nearly cancel.
    ranks = np.arange(m, dtype=float)
    if fair:
        weights = 2 * ranks / (m * (m - 1))
    else:
        weights = (2 * ranks + 1) / (m * m)

    scores = np.empty(n)
    half_max = np.finfo(float).max / 2
    for t, row in enumerate(draws):
        ordered = np.sort(row)
        if not (np.isfinite(ordered[0]) and np.isfinite(ordered[-1])):
            scores[t] = np.nan
            continue
        if not np.isfinite(y[t]):
            scores[t] = abs(y[t])
            continue
        # An unweighted distance can overflow even for a finite score.
        # Halving is exact for normal floats and leaves the ranks unchanged.
        if max(abs(y[t]), abs(ordered[0]), abs(ordered[-1])) > half_max:
            errors = y[t] * .5 - ordered * .5
            scale = 2.
        else:
            errors = y[t] - ordered
            scale = 1.
        scores[t] = scale * np.sum(np.abs(errors) * np.where(errors >= 0, weights, weights[::-1]))
    return scores
