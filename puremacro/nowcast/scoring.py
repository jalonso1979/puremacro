"""Probabilistic-forecast scoring rules.

Companion to ``puremacro.forecast.compare`` (DM / GW for point
forecasts). The functions here score *predictive distributions* —
either parametric (mean + std) or sample-based (ensemble of draws).

Implemented:
  ``crps_gaussian``    — closed-form CRPS for a Normal(μ, σ) forecast.
  ``crps_ensemble``    — sample-based CRPS via the Gneiting-Raftery
                          (2007) ensemble formula.
  ``log_score_gaussian`` — log-pdf score for a Normal forecast.
  ``brier_score``      — squared-error of probability forecasts of a
                          binary event.
  ``pit_histogram``    — Probability Integral Transform diagnostic;
                          uniform under correct calibration.

References
----------
Gneiting, T. and Raftery, A.E. (2007). Strictly proper scoring rules,
    prediction, and estimation. JASA 102(477), 359-378.
Diebold, F.X., Gunther, T.A. and Tay, A.S. (1998). Evaluating density
    forecasts with applications to financial risk management. IER 39(4).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from puremacro.forecast._crps import _ensemble_crps
from puremacro.forecast.density import (
    _crps_gaussian_kernel,
    _ks_uniformity_kernel,
)
from puremacro.forecast.mcs import model_confidence_set as _bootstrap_mcs
from puremacro.nowcast.combine import model_confidence_set as _combine_mcs


def crps_gaussian(
    realised: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
) -> np.ndarray:
    """Closed-form CRPS when the predictive distribution is N(μ, σ²).

    ``CRPS(F, y) = σ · ( z (2 Φ(z) - 1) + 2 φ(z) - 1/√π )``,
    ``z = (y - μ) / σ``.

    Delegates to the shared :func:`puremacro.forecast.density._crps_gaussian_kernel`.
    """
    return _crps_gaussian_kernel(realised, mu, sigma, ravel=False)


def crps_ensemble(
    realised: np.ndarray,
    ensemble: np.ndarray,
    *,
    fair: bool = False,
) -> np.ndarray:
    """CRPS of an ensemble of forecast draws via the shared ``_ensemble_crps`` kernel.

    Defaults to ``fair=False`` (empirical CDF score with denominator ``2 M²``)
    for backward compatibility with ``puremacro.nowcast``; pass ``fair=True``
    for the Gneiting-Raftery ``M(M - 1)`` unbiased pair denominator.
    """
    return _ensemble_crps(realised, ensemble, fair=bool(fair))


def log_score_gaussian(
    realised: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
) -> np.ndarray:
    """Per-period log predictive density of a Normal forecast.

    Parameters
    ----------
    realised : ndarray
        Realised values.
    mu : ndarray
        Predictive means.
    sigma : ndarray
        Predictive standard deviations.

    Returns
    -------
    ndarray
        ``log f(y_t | μ_t, σ_t)`` for each ``t`` (larger is better).
    """
    realised = np.asarray(realised, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    sigma_safe = np.maximum(sigma, 1e-12)
    return norm.logpdf(realised, loc=mu, scale=sigma_safe)


def brier_score(
    realised_binary: np.ndarray, predicted_prob: np.ndarray,
) -> np.ndarray:
    """Brier score for binary-event probability forecasts.

    ``BS_t = (p_t - y_t)²``, ``y_t ∈ {0, 1}``.

    Parameters
    ----------
    realised_binary : ndarray
        Observed 0/1 outcomes.
    predicted_prob : ndarray
        Forecast probabilities of the event.

    Returns
    -------
    ndarray
        ``(T,)`` array of per-period Brier scores. Smaller is better.
    """
    y = np.asarray(realised_binary, dtype=float).ravel()
    p = np.asarray(predicted_prob, dtype=float).ravel()
    return (p - y) ** 2


def pit_histogram(
    realised: np.ndarray, ensemble: np.ndarray, *, n_bins: int = 10,
) -> dict:
    """Probability Integral Transform diagnostic for ensemble forecasts.

    Computes per-period ``PIT_t = (1/M) Σ 𝟙{x_i ≤ y_t}``
    (Diebold-Gunther-Tay 1998). Under correct calibration, the histogram
    of PITs across ``t`` is uniform on ``[0, 1]``. Departures (U-shape
    ⇒ underdispersed, inverted-U ⇒ overdispersed) flag mis-specification.

    Parameters
    ----------
    realised : (T,) ndarray
        Observed values.
    ensemble : (T, M) ndarray
        ``M`` forecast draws per period.
    n_bins : int, default 10
        Number of histogram bins on ``[0, 1]``.

    Returns
    -------
    dict
        ``{"pit": (T,), "hist": (n_bins,), "edges": (n_bins + 1,)}``.
    """
    realised = np.asarray(realised, dtype=float).ravel()
    ensemble = np.asarray(ensemble, dtype=float)
    T = ensemble.shape[0]
    pit = np.empty(T)
    for t in range(T):
        pit[t] = float((ensemble[t] <= realised[t]).mean())
    hist, edges = np.histogram(pit, bins=n_bins, range=(0.0, 1.0))
    return {"pit": pit, "hist": hist, "edges": edges}


def pit_uniformity_test(
    realised: np.ndarray | pd.Series | Sequence[float],
    ensemble_or_pit: np.ndarray | pd.Series | None = None,
    mu: np.ndarray | pd.Series | None = None,
    sigma: np.ndarray | pd.Series | None = None,
    *,
    n_bins: int = 10,
    alpha: float = 0.05,
    ks_only: bool = False,
) -> Any:
    """Unified PIT uniformity test delegating to the shared ``forecast``/``nowcast`` kernels.

    When ``ks_only=True`` and a 1-D PIT vector is supplied, returns
    ``{"stat": ks_stat, "p_value": ks_pvalue}`` from ``_ks_uniformity_kernel``.
    Otherwise returns :class:`~puremacro.nowcast.evaluation.PITUniformityResult`.
    """
    if ks_only and ensemble_or_pit is None and mu is None and sigma is None:
        stat, p_val = _ks_uniformity_kernel(np.asarray(realised, dtype=float))
        return {"stat": stat, "p_value": p_val}
    from puremacro.nowcast.evaluation import pit_uniformity_test as _eval_pit_test

    return _eval_pit_test(
        realised,
        ensemble_or_pit=ensemble_or_pit,
        mu=mu,
        sigma=sigma,
        n_bins=n_bins,
        alpha=alpha,
    )


def model_confidence_set(
    forecasts_or_losses: np.ndarray | None = None,
    realised: np.ndarray | None = None,
    *,
    forecasts: np.ndarray | None = None,
    realized: np.ndarray | None = None,
    method: str = "auto",
    loss: str = "mse",
    power: float = 2.0,
    alpha: float = 0.10,
    statistic: str = "tmax",
    n_boot: int = 1000,
    block: float | None = None,
    bootstrap: str = "stationary",
    seed: int | None = None,
) -> dict[str, Any]:
    """Unified Model Confidence Set bridging combination weights and HLN (2011) bootstrap inference.

    - When called with two positional arrays ``(forecasts, realised)`` and
      ``method="auto"`` (or ``method="combine"``), returns the thresholded MSE
      subset combination ``{"combined", "weights", "method", "kept"}`` from
      :func:`puremacro.nowcast.combine.model_confidence_set`.
    - When called with a ``(T, M)`` ``losses`` matrix, keyword ``forecasts=`` /
      ``realized=``, or ``method="bootstrap"``, delegates directly to the shared
      Hansen-Lunde-Nason (2011) block-bootstrap elimination kernel
      :func:`puremacro.forecast.mcs.model_confidence_set`.
    """
    mode = str(method).strip().lower()
    if mode not in {"auto", "combine", "bootstrap"}:
        raise ValueError(
            f"method must be 'auto', 'combine', or 'bootstrap'; got {method!r}"
        )
    if mode == "combine" or (
        mode == "auto"
        and forecasts_or_losses is not None
        and realised is not None
        and forecasts is None
        and realized is None
    ):
        if forecasts_or_losses is None or realised is None:
            raise ValueError(
                "method='combine' requires positional (forecasts, realised) arrays"
            )
        return _combine_mcs(forecasts_or_losses, realised, alpha=alpha)

    fc_arg = forecasts
    real_arg = realized if realized is not None else realised
    losses_arg = forecasts_or_losses
    if real_arg is not None and fc_arg is None and losses_arg is not None:
        fc_arg = losses_arg
        losses_arg = None
    return _bootstrap_mcs(
        losses_arg,
        forecasts=fc_arg,
        realized=real_arg,
        loss=loss,
        power=power,
        alpha=alpha,
        statistic=statistic,
        n_boot=n_boot,
        block=block,
        bootstrap=bootstrap,
        seed=seed,
    )


__all__ = [
    "crps_gaussian",
    "crps_ensemble",
    "log_score_gaussian",
    "brier_score",
    "pit_histogram",
    "pit_uniformity_test",
    "model_confidence_set",
]
