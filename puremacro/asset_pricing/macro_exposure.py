"""Dated multifactor regressions and joint macro stresses for portfolio research."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ..inference.hac import newey_west_se
from ._research import ResearchReport, dated_frame, integer
from ._validate import _validate_returns
from .rebalance import RebalanceResult, rebalance_expected_shortfall
from .tail_risk import ExpectedShortfallResult, _scenario_probabilities, optimize_expected_shortfall

__all__ = ["MacroExposureResult", "MacroScenarios", "fit_macro_exposures"]


def _units(units, names):
    if (not isinstance(units, Mapping) or set(units) != set(names)
            or not all(isinstance(v, str) and v.strip() for v in units.values())):
        raise ValueError("units must name each shock and specify its measurement unit")
    return MappingProxyType(dict(units))


def _real(frame, label):
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ValueError(f"{label} must contain real numeric values")


@dataclass(frozen=True)
class MacroScenarios(ResearchReport):
    """Joint simple returns with dated residuals and scenario probabilities.

    Each date identifies the source of the residual vector. Scenarios are
    alternatives over one interval. Their ordering is not a forecast path.
    """
    returns: pd.DataFrame
    shocks: pd.DataFrame
    probabilities: pd.Series
    units: Mapping[str, str]
    as_of: pd.Timestamp

    def optimize(self, **options: Any) -> ExpectedShortfallResult:
        """Choose fully invested weights using these returns and masses."""
        return optimize_expected_shortfall(self.returns, probabilities=self.probabilities, **options)

    def rebalance(self, **options: Any) -> RebalanceResult:
        """Choose post-fee targets from current holdings and these scenarios."""
        return rebalance_expected_shortfall(self.returns, probabilities=self.probabilities, **options)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.concat({"shock": self.shocks, "return": self.returns,
                          "mass": self.probabilities.to_frame("probability")}, axis=1)


@dataclass(frozen=True)
class MacroExposureResult(ResearchReport):
    """One regression per asset with raw-unit loadings and Bartlett HAC errors.

    R squared is undefined (NaN) for a constant asset. Standard errors cover
    the fitted slopes only. They do not quantify uncertainty in tail losses.
    """
    loadings: pd.DataFrame
    standard_errors: pd.DataFrame
    intercept: pd.Series
    r_squared: pd.Series
    residuals: pd.DataFrame
    returns: pd.DataFrame
    shocks: pd.DataFrame
    available_at: pd.Series
    as_of: pd.Timestamp
    units: Mapping[str, str]
    hac_lags: int
    condition_number: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([
            dict(asset=a, factor=k, unit=self.units[k], loading=self.loadings.at[a, k],
                 standard_error=self.standard_errors.at[a, k], intercept=self.intercept.at[a],
                 r_squared=self.r_squared.at[a])
            for a in self.loadings.index for k in self.loadings.columns
        ])

    def return_changes(
        self, changes: pd.DataFrame, *, units: Mapping[str, str],
    ) -> pd.DataFrame:
        """Map factor changes to fitted simple-return changes at each date.

        Pass a labelled model response (for example, from a sequence
        Jacobian) only when it measures the same factors over the same
        interval as the regression. This computes B times the changes.
        There is no intercept, residual, compounding or probability model.
        """
        names = self.loadings.columns
        if _units(units, names) != self.units:
            raise ValueError("shock units differ from the fitted units")
        if (not isinstance(changes, pd.DataFrame) or changes.empty
                or changes.columns.has_duplicates or set(changes.columns) != set(names)
                or changes.index.has_duplicates or changes.index.hasnans
                or not changes.index.is_monotonic_increasing):
            raise ValueError("supply increasing dates and exactly the fitted shock names")
        _real(changes, "changes")
        delta = changes.reindex(columns=names).astype(float)
        if not np.isfinite(delta.to_numpy()).all():
            raise ValueError("factor changes must be finite")
        result = delta @ self.loadings.T
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("nonfinite fitted changes")
        return result

    def scenarios(
        self, shocks: pd.Series | pd.DataFrame | None = None, *,
        units: Mapping[str, str] | None = None, probabilities: pd.Series | None = None,
    ) -> MacroScenarios:
        """Replace measured factors while retaining each joint residual vector.

        With no replacement, recover exactly the observed panel. Supply one
        Series indexed by factor name for a common stress or one row per
        historical residual date. Units must match the calibration. An
        empirical distribution of residuals at fixed shocks assumes residual
        risk is portable to those shocks. No probability is inferred from an
        impulse response. By default residual dates have equal probability.
        """
        names, dates = self.shocks.columns, self.shocks.index
        if shocks is not None or units is not None:
            if _units(units, names) != self.units:
                raise ValueError("shock units differ from the fitted units")
        if shocks is None:
            x = self.shocks.copy()
        elif isinstance(shocks, pd.Series):
            if shocks.index.has_duplicates or set(shocks.index) != set(names):
                raise ValueError("supply exactly the fitted shock names")
            _real(shocks.to_frame(), "shocks")
            x = pd.DataFrame(np.tile(shocks.reindex(names).to_numpy(dtype=float), (len(dates), 1)),
                             index=dates, columns=names)
        elif isinstance(shocks, pd.DataFrame) and shocks.index.equals(dates):
            if shocks.columns.has_duplicates or set(shocks.columns) != set(names):
                raise ValueError("supply exactly the fitted shock names")
            _real(shocks, "shocks")
            x = shocks.reindex(columns=names).astype(float).copy()
        else:
            raise ValueError("supply a shock vector or a frame matching the residual dates")
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError("scenario shocks must be finite")
        # r* = intercept + B x* + residual = r + B (x* - x).
        stressed = self.returns + (x - self.shocks) @ self.loadings.T
        if not np.isfinite(stressed.to_numpy()).all() or (stressed.to_numpy() < -1).any():
            raise ValueError("scenario generated nonfinite simple returns or returns below -1")
        p = _scenario_probabilities(probabilities, dates)
        return MacroScenarios(stressed, x, pd.Series(p, index=dates, name="probability"),
                              self.units, self.as_of)


def fit_macro_exposures(
    returns: pd.DataFrame, shocks: pd.DataFrame, *, available_at: pd.Series,
    as_of: Any, units: Mapping[str, str], hac_lags: int = 0, check_scale: bool = True,
) -> MacroExposureResult:
    """Estimate OLS sensitivities of simple returns to contemporaneous surprises.

    Rows index the end of each return interval and must match exactly across
    inputs. available_at records when the complete row, including its specific
    vintage, was available. Supply the latest release date across the data in
    that row. Rows released after as_of are excluded before fitting. This
    filter cannot reconstruct older vintages or validate user-supplied dates.

    Each factor has a named unit such as 'pp' for percentage points. The fit
    uses standardized regressors and reports decimal return per original unit.
    Bartlett HAC lags count included rows (0 gives HC0). Correlations are
    descriptive without an economic identification argument.
    """
    if (not isinstance(returns, pd.DataFrame) or not isinstance(shocks, pd.DataFrame)
            or not isinstance(returns.index, pd.DatetimeIndex)
            or not isinstance(shocks.index, pd.DatetimeIndex)
            or not isinstance(available_at, pd.Series)
            or not isinstance(available_at.index, pd.DatetimeIndex)
            or not returns.index.equals(shocks.index) or not returns.index.equals(available_at.index)
            or returns.index.has_duplicates or returns.index.hasnans
            or not returns.index.is_monotonic_increasing):
        raise ValueError("returns, shocks and available_at require the same unique increasing dates")
    if (not pd.api.types.is_datetime64_any_dtype(available_at.dtype) or available_at.isna().any()
            or as_of is None or isinstance(as_of, (bool, int, float, np.number))):
        raise ValueError("available_at and as_of must be complete dates")
    cutoff = pd.Timestamp(as_of)
    if (pd.isna(cutoff) or str(cutoff.tz) != str(returns.index.tz)
            or str(available_at.dt.tz) != str(returns.index.tz)):
        raise ValueError("as_of, available_at and observation dates must use the same time zone")
    if (available_at < returns.index).any():
        raise ValueError("available_at cannot precede the return date")
    known = available_at <= cutoff
    lags = integer(hac_lags, "hac_lags", 0)
    if known.sum() <= shocks.shape[1] + 1 or lags >= known.sum():
        raise ValueError("insufficient observations by as_of for regression or hac_lags")
    _real(returns, "returns")
    _real(shocks, "shocks")
    r = dated_frame(returns.loc[known], "returns")
    x = dated_frame(shocks.loc[known], "shocks")
    _validate_returns(r, "returns", check_scale)
    if (r.to_numpy() < -1).any():
        raise ValueError("simple returns cannot be below -1")
    labels = _units(units, x.columns)
    data = x.to_numpy()
    center, scale = data.mean(axis=0), data.std(axis=0)
    if (np.any(np.ptp(data, axis=0) == 0) or np.any(scale <= 0)
            or not np.isfinite(scale).all()):
        raise ValueError("constant or unscalable shock series")
    design = np.column_stack((np.ones(len(x)), (data - center) / scale))
    coef, _, rank, sv = np.linalg.lstsq(design, r.to_numpy(), rcond=None)
    if rank != design.shape[1] or sv[0] / sv[-1] > 1e8:
        raise ValueError("rank-deficient or ill-conditioned macro exposures")
    resid = r.to_numpy() - design @ coef
    slopes = coef[1:].T / scale
    intercept = coef[0] - slopes @ center
    errors = np.stack([newey_west_se(design, u, lags)[1:] / scale for u in resid.T])
    if not all(np.isfinite(v).all() for v in (resid, slopes, intercept, errors)):
        raise ValueError("nonfinite exposure or standard error")
    total = np.sum((r.to_numpy() - r.to_numpy().mean(axis=0))**2, axis=0)
    valid = (total > 0) & (np.ptp(r.to_numpy(), axis=0) > 0)
    r2 = np.full(len(total), np.nan)
    r2[valid] = 1 - (resid**2).sum(axis=0)[valid] / total[valid]
    return MacroExposureResult(
        pd.DataFrame(slopes, index=r.columns, columns=x.columns),
        pd.DataFrame(errors, index=r.columns, columns=x.columns),
        pd.Series(intercept, index=r.columns, name="intercept"),
        pd.Series(r2, index=r.columns, name="r_squared"),
        pd.DataFrame(resid, index=r.index, columns=r.columns),
        r, x, available_at.loc[known].copy(), cutoff, labels, lags, float(sv[0] / sv[-1]),
    )
