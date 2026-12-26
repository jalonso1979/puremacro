"""Frequency-domain variance attribution for stationary first-order DSGE models."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
from typing import Mapping
import warnings

import numpy as np
import pandas as pd
import scipy.linalg

from ._moments import (
    ZeroVarianceWarning,
    _spectral_transfer,
    _unconditional_contributions,
)
from ._results import DynareDR
from .build import LinearModel
from .decomposition import _extract_companion_matrices
from .smets_wouters import SWResult

__all__ = ["BandVarianceResult", "band_variance_decomposition"]


@dataclass(frozen=True)
class BandVarianceResult(_TabularResultMixin):
    """Structural shock contributions to the variance of ideal bandpass cycles.

    Rows of ``contributions`` (squared model units) and ``shares`` (fractions
    within each band) are indexed by variable and band, columns by shock.
    ``band_share`` divides band variance by the variable's unconditional
    ``total_variance``, including frequencies outside the requested bands.
    A zero denominator yields NaN.
    """

    bands: Mapping[str, tuple[float, float]]
    contributions: pd.DataFrame
    shares: pd.DataFrame
    band_variance: pd.Series
    total_variance: pd.Series
    band_share: pd.Series

    def to_frame(self) -> pd.DataFrame:
        """Return one row per variable, band and shock for analysis or export."""
        idx = self.contributions.index
        n_shocks = self.contributions.shape[1]
        return pd.DataFrame({
            "Variable": idx.get_level_values("Variable").repeat(n_shocks),
            "Band": idx.get_level_values("Band").repeat(n_shocks),
            "Shock": np.tile(self.contributions.columns, len(idx)),
            "Contribution": self.contributions.to_numpy().ravel(),
            "Share": self.shares.to_numpy().ravel(),
            "BandVariance": np.repeat(self.band_variance.to_numpy(), n_shocks),
            "BandShare": np.repeat(self.band_share.to_numpy(), n_shocks),
        }).set_index(["Variable", "Band", "Shock"])


def _period_bounds(
    bands: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]]:
    if bands is None:
        return {"short": (2, 6), "business": (6, 32), "long": (32, np.inf)}
    if not isinstance(bands, Mapping) or not bands:
        raise ValueError("bands must be a nonempty mapping of names to period bounds")
    checked = {}
    for name, bounds in bands.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each band needs a nonempty name")
        pair = np.asarray(bounds)
        if pair.shape != (2,) or pair.dtype.kind not in "fiu":
            raise ValueError(f"band {name!r} needs two real period bounds")
        low, high = map(float, pair)
        if not 2 <= low < high or 2 * np.pi / low <= 2 * np.pi / high:
            raise ValueError(f"band {name!r} requires distinct frequencies and 2 <= low < high")
        checked[name] = (low, high)
    intervals = sorted(checked.values())
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("bands may share endpoints but must not overlap")
    return checked


def _innovation_variances(
    covariance: np.ndarray,
    shocks: list[str],
    sigma: float | Mapping[str, float] | None,
) -> np.ndarray:
    if sigma is not None:
        if isinstance(sigma, Mapping):
            if set(sigma).difference(shocks):
                raise ValueError("sigma contains unknown shocks")
            sizes = [sigma.get(s, 1.0) for s in shocks]
        else:
            sizes = [sigma] * len(shocks)
        if any(np.ndim(s) != 0 or np.asarray(s).dtype.kind not in "fiu" for s in sizes):
            raise ValueError("sigma must supply real standard deviations")
        sd = np.asarray(sizes, dtype=float)
        if not np.all(np.isfinite(sd)) or np.any(sd < 0):
            raise ValueError("sigma must supply finite nonnegative standard deviations")
        with np.errstate(over="raise", under="raise"):
            return sd**2

    if covariance.shape != (len(shocks), len(shocks)) or not np.all(np.isfinite(covariance)):
        raise ValueError("expected a finite covariance matrix in shock order")
    variances = np.diag(covariance)
    if np.any(variances < 0):
        raise ValueError("innovation variances must be nonnegative")
    if np.any(covariance != np.diag(variances)):
        raise ValueError(
            "shock attribution requires uncorrelated innovations; specify an orthogonal "
            "model or supply sigma explicitly to study a diagonal alternative"
        )
    return variances


def band_variance_decomposition(
    model: LinearModel | DynareDR | SWResult,
    bands: Mapping[str, tuple[float, float]] | None = None,
    *,
    sigma: float | Mapping[str, float] | None = None,
) -> BandVarianceResult:
    """Attribute stationary variance by cycle length and independent innovation.

    Parameters
    ----------
    model
        Solved first-order model, standalone Dynare decision rules or SW07
        solution. Uses the same variable timing as the reported model.
    bands
        Named nonoverlapping (shortest, longest) periods in model time
        steps. The shortest period is 2 and the longest may be np.inf.
        Defaults to short (2, 6), business (6, 32) and long (32, infinity).
        Gaps are allowed and do not change the unconditional denominator.
    sigma
        Optional scalar or named shock standard deviations overriding the
        covariance (omitted names get 1). Defaults to the model covariance,
        unit innovations for bare decision rules, or SW07 calibration.

    Returns
    -------
    BandVarianceResult
        For each shock j and variable i the contribution is the integral
        of variance(j) times |H_ij(w)|² / pi over [2*pi/longest, 2*pi/shortest],
        with H = C (exp(i w) I - A)^(-1) B + D. The total variance uses
        discrete Lyapunov equations. Shares are fractions.

    Raises
    ------
    ValueError
        Invalid bands, nonstationary or near-unit roots (modulus at least
        1 - 1e-7), correlated shocks, or excessive quadrature work.
    ArithmeticError
        The numerical checks on the spectral integrals or totals failed.
    """
    bounds = _period_bounds(bands)
    if not isinstance(model, (LinearModel, DynareDR, SWResult)):
        raise TypeError("expected a LinearModel, DynareDR or SWResult")
    if isinstance(model, SWResult) and tuple(model.eu) != (1, 1):
        raise ValueError("SWResult must have a unique stable solution")

    # LinearModel uses the declared covariance, otherwise unit innovations.
    # Do not infer variances from similarly named structural parameters.
    default = None if isinstance(model, SWResult) else 1.0
    A, B, C, D, _, variables, shocks, _, cov = _extract_companion_matrices(model, default)
    if isinstance(model, LinearModel) and model._shock_cov is not None:
        cov = np.asarray(model._shock_cov, dtype=float)
    if not shocks or not variables:
        raise ValueError("at least one shock and one variable are required")
    if any(len(set(names)) != len(names) for names in (variables, shocks)):
        raise ValueError("variable and shock names must be unique")
    if not all(np.isfinite(matrix).all() for matrix in (A, B, C, D)):
        raise ValueError("decision rules must be finite")
    variances = _innovation_variances(cov, shocks, sigma)
    roots = scipy.linalg.eigvals(A) if A.size else np.empty(0)
    if np.any(np.abs(roots) >= 1 - 1e-7):
        raise ValueError("band attribution requires a stationary model with |root| < 1 - 1e-7")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        full = _unconditional_contributions(A, B, C, D, variances)
        # A shock with structurally zero effect may pick up a signed
        # roundoff residual in the Lyapunov solve. Scale the floor to
        # each variable separately to preserve changes of measurement units.
        floor = 1e-13 * np.max(np.abs(full), axis=1, keepdims=True)
        if not np.all(np.isfinite(full)) or np.any(full < -floor):
            raise ArithmeticError("invalid unconditional variance from the Lyapunov equation")
        full = np.maximum(full, 0.0)
        values = np.empty((len(variables), len(bounds), len(shocks)))
        for i, (label, (low, high)) in enumerate(bounds.items()):
            if low == 2 and high == np.inf:
                values[:, i, :] = full
                continue
            a, b = 2 * np.pi / high, 2 * np.pi / low
            # Check each component separately. An aggregate error norm could
            # hide a poorly resolved shock in a variable with small units.
            estimates = []
            for order in (64, 128):
                estimate = np.zeros_like(full)
                for _, weight, _, H in _spectral_transfer(A, B, C, D, roots, a, b, order):
                    estimate += weight * (np.abs(H) ** 2 * variances)
                estimates.append(estimate)
            if not np.all(np.isfinite(estimate)) or np.any(
                np.abs(estimates[1] - estimates[0]) > 1e-8 * estimate + floor
            ):
                raise ArithmeticError(f"spectral integration did not converge for band {label!r}")
            values[:, i, :] = estimate

        intervals = sorted(bounds.values())
        complete = intervals[0][0] == 2 and intervals[-1][1] == np.inf and all(
            left[1] == right[0] for left, right in zip(intervals, intervals[1:])
        )
        gap = values.sum(axis=1) - full
        tolerance = 1e-8 * full + floor
        if np.any(gap > tolerance) or (complete and np.any(-gap > tolerance)):
            raise ArithmeticError("band contributions disagree with the Lyapunov variances")

        index = pd.MultiIndex.from_product([variables, list(bounds)], names=["Variable", "Band"])
        contributions = pd.DataFrame(values.reshape(len(index), len(shocks)), index, shocks)
        band = contributions.sum(axis=1).rename("BandVariance")
        total = pd.Series(full.sum(axis=1), pd.Index(variables, name="Variable"), name="TotalVariance")
        if (band == 0).any():
            warnings.warn("zero band variance gives undefined shock shares (NaN)",
                          ZeroVarianceWarning, stacklevel=2)
        shares = contributions.div(band.where(band > 0), axis=0)
        fraction = band.div(total.where(total > 0), level="Variable").rename("BandShare")
        return BandVarianceResult(bounds, contributions, shares, band, total, fraction)
