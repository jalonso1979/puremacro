"""Consumption shares in repeated surveys and in a one-asset HANK experiment.

The ranking variable is beginning-of-period liquid assets. Every cross-section
is ranked anew, so the estimand includes mobility. Survey weights determine
both the quantile boundaries and the fraction of consumption in each group.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from puremacro.lp._common import check_regular_index
from puremacro.lp.distributional import DistributionalLPResult, estimate_distributional_lp
from puremacro.models.hank_distributional_bridge import HANKGroupIRFResult, solve_hank_group_irf
from puremacro.models.hank_sequence_space import _mass_window_weights

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "ConsumptionShares",
    "IncidenceComparison",
    "compare_hank_incidence",
    "household_consumption_shares",
]


@dataclass(frozen=True)
class ConsumptionShares:
    """Liquid-wealth ranks, with the poorest group first.

    Each table is indexed by survey period. Group columns follow the intervals
    in edges. Kish effective counts measure weight concentration only. They
    omit strata and cluster effects.
    """

    shares: pd.DataFrame
    mass: pd.DataFrame
    effective_n: pd.DataFrame
    counts: pd.Series
    edges: tuple[float, ...]


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    if not frame.columns.is_unique or len(set(columns)) != len(columns):
        raise ValueError("Column names must be unique and input roles must be distinct.")
    for col in columns:
        if col not in frame:
            raise ValueError(f"Missing column {col!r}.")
        if not pd.api.types.is_numeric_dtype(frame[col]) or frame[col].dtype.kind in "bc":
            raise ValueError(f"Column {col!r} must contain real numbers.")
    values = frame[list(columns)].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value in {list(columns)}.")
    return values


def household_consumption_shares(
    households: pd.DataFrame,
    *,
    period: str = "period",
    household: str = "household",
    assets: str = "assets",
    consumption: str = "consumption",
    weight: str = "weight",
    edges: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
) -> ConsumptionShares:
    """Form repeated cross-sections from one record per household per period.

    Supply period-valued dates, beginning-of-period liquid assets, in-period
    consumption and positive population weights. Exact asset ties share a
    single rank interval. If it straddles a cut, the same fraction of every
    tied observation enters each adjacent group, regardless of row order.
    The method never interpolates missing dates or drops rows.
    """
    cuts = np.asarray(edges, dtype=float)
    if (
        cuts.ndim != 1 or cuts.size < 3 or not np.isfinite(cuts).all()
        or cuts[0] != 0 or cuts[-1] != 1 or np.any(np.diff(cuts) <= 0)
    ):
        raise ValueError("edges must increase strictly from 0 to 1 and define at least two groups.")
    columns = [period, household, assets, consumption, weight]
    if not households.columns.is_unique or len(set(columns)) != len(columns):
        raise ValueError("Household columns must be unique and roles distinct.")
    if households.empty or not set(columns) <= set(households):
        raise ValueError(f"Supply a nonempty household table with columns {columns}.")
    if not isinstance(households[period].dtype, pd.PeriodDtype):
        raise ValueError("Use pandas Period dates for the survey period, for example freq='Q'.")
    if households[[period, household]].isna().any().any() or households.duplicated([period, household]).any():
        raise ValueError("Each period and household pair must be unique and nonmissing.")
    values = _numeric(households, [assets, consumption, weight])
    if np.any(values[:, 1] < 0) or np.any(values[:, 2] <= 0):
        raise ValueError("Require nonnegative consumption and strictly positive weights.")

    labels = [f"G{i}" for i in range(1, cuts.size)]
    rows, masses, effective, counts = [], [], [], []
    dates = pd.PeriodIndex(households[period].unique()).sort_values()
    check_regular_index(dates, "household_consumption_shares", cumulative=False)
    positions = households.groupby(households[period], sort=False).indices
    for date in dates:
        a, c, w = values[positions[date]].T
        # Compress ties before applying exactly the same rank rule as HANK.
        _, inverse = np.unique(a, return_inverse=True)
        w = w / w.max()
        total = np.dot(w, c)
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"Require positive finite total consumption in {date}.")
        pooled = np.bincount(inverse, weights=w)
        weighted = np.vstack([
            w * _mass_window_weights(pooled, lo, hi)[inverse]
            for lo, hi in zip(cuts[:-1], cuts[1:])
        ])
        size = weighted.sum(axis=1)
        mass = size / w.sum()
        share = weighted @ c / total
        if (
            np.any(size <= 0) or not np.allclose(mass, np.diff(cuts), atol=1e-10, rtol=0)
            or not np.isclose(share.sum(), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError(f"Cannot resolve rank mass or consumption shares numerically in {date}.")
        rows.append(share)
        masses.append(mass)
        effective.append(size**2 / (weighted**2).sum(axis=1))
        counts.append(len(w))

    return ConsumptionShares(
        shares=pd.DataFrame(rows, index=dates, columns=labels),
        mass=pd.DataFrame(masses, index=dates, columns=labels),
        effective_n=pd.DataFrame(effective, index=dates, columns=labels),
        counts=pd.Series(counts, index=dates, name="households"),
        edges=tuple(cuts.tolist()),
    )


@dataclass(frozen=True)
class IncidenceComparison:
    """Conditional HANK versus LP comparisons in fractions of consumption.

    The joint table tests all groups together separately for each horizon.
    The model and identification of the innovations are treated as fixed.
    No joint cross-horizon test or survey-design correction is implied.
    """

    sample: ConsumptionShares
    lp: DistributionalLPResult
    model: HANKGroupIRFResult
    source: str
    shock: str
    shock_unit: str
    impulse_path: np.ndarray
    joint: pd.DataFrame

    def _response(self, weights: np.ndarray) -> pd.DataFrame:
        cov = self.lp.covariance_by_horizon
        assert cov is not None
        se = np.sqrt(np.maximum(0, weights @ cov @ weights))
        empirical = self.lp.irf_matrix @ weights
        structural = self.model.consumption_share_irf[self.lp.horizons] @ weights
        # Zero variance can result from deterministic shares or a degenerate
        # design. Never draw a zero-width interval in that case.
        se = np.where(se > 1e-14, se, np.nan)
        half = norm.ppf((1 + self.lp.ci) / 2) * se
        return pd.DataFrame({
            "horizon": self.lp.horizons,
            "model": structural,
            "lp": empirical,
            "model_minus_lp": structural - empirical,
            "se": se,
            "lower": empirical - half,
            "upper": empirical + half,
        }).set_index("horizon")

    def contrast(self, low: str | None = None, high: str | None = None) -> pd.DataFrame:
        """Return low minus high with the full within-horizon HAC variance."""
        groups = self.lp.bins
        low = groups[0] if low is None else low
        high = groups[-1] if high is None else high
        if low not in groups or high not in groups or low == high:
            raise ValueError(f"Choose two distinct groups from {groups}.")
        weights = np.zeros(len(groups))
        weights[groups.index(low)] = 1
        weights[groups.index(high)] = -1
        return self._response(weights)

    def to_frame(self) -> pd.DataFrame:
        """Long table of matched responses and pointwise LP intervals."""
        return pd.concat({
            name: self._response(row)
            for name, row in zip(self.lp.bins, np.eye(len(self.lp.bins)))
        }, names=["group"]).reset_index()

    def plot(
        self, low: str | None = None, high: str | None = None, *, lang: Literal["en", "es"] = "en"
    ) -> Figure:
        """Plot the consumption-share contrast in percentage points at fitted horizons."""
        import matplotlib.pyplot as plt

        if lang not in ("en", "es"):
            raise ValueError("lang must be 'en' or 'es'.")
        table = 100 * self.contrast(low, high)
        left = self.lp.bins[0] if low is None else low
        right = self.lp.bins[-1] if high is None else high
        fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
        ax.axhline(0, color="0.6", lw=0.7)
        ax.plot(table.index, table["model"], "D", color="#a84019", label="HANK")
        ax.plot(table.index, table["lp"], "o", color="#184979", label="LP")
        valid = table.dropna(subset=["lower", "upper"])
        if len(valid):
            ax.vlines(
                valid.index, valid["lower"], valid["upper"],
                color="#184979", label=f"{self.lp.ci:.0%} HAC",
            )
        ax.set_xticks(table.index)
        ax.set_xlabel("Horizonte" if lang == "es" else "Horizon")
        ax.set_ylabel("Participación en el consumo (pp)" if lang == "es" else "Consumption share (pp)")
        ax.set_title(f"{left} − {right}  |  {self.shock} = {self.impulse_path[0]:g} {self.shock_unit}")
        ax.legend(frameon=False)
        return fig

    def summary(self, lang: Literal["en", "es"] = "en") -> str:
        """Brief bilingual account of the sample and conditioning assumptions."""
        if lang not in ("en", "es"):
            raise ValueError("lang must be 'en' or 'es'.")
        dates = self.sample.shares.index
        first = f"{self.source} | {dates[0]} – {dates[-1]} | {self.shock} = {self.impulse_path[0]:g} {self.shock_unit}"
        n = self.sample.effective_n.to_numpy().min()
        if lang == "es":
            return (
                f"{first}\n{len(dates)} periodos, {len(self.lp.bins)} grupos, mínimo N efectivo = {n:.2f}.\n"
                "Participaciones en el consumo. Inferencia HAC por horizonte, condicionada al modelo "
                "y a las series agregadas. Sin ajuste por diseño muestral."
            )
        return (
            f"{first}\n{len(dates)} periods, {len(self.lp.bins)} groups, minimum effective N = {n:.2f}.\n"
            "Consumption shares. HAC inference by horizon, conditional on the model and "
            "aggregate series. No survey-design adjustment."
        )


def _joint_tests(
    lp: DistributionalLPResult, model: HANKGroupIRFResult, periods: int
) -> pd.DataFrame:
    # Adding up makes the last equation redundant. On the remaining G-1
    # coordinates a full-rank covariance is required to report a Wald test.
    assert lp.covariance_by_horizon is not None
    diff = model.consumption_share_irf[lp.horizons] - lp.irf_matrix
    df = len(lp.bins) - 1
    rows = []
    for h, delta, covariance in zip(lp.horizons, diff, lp.covariance_by_horizon):
        matrix = covariance[:-1, :-1]
        eig = np.linalg.eigvalsh(matrix)
        resolved = eig[0] > max(1e-28, 1e-12 * eig[-1])
        statistic = p = float("nan")
        if resolved:
            statistic = float(delta[:-1] @ np.linalg.solve(matrix, delta[:-1]))
            p = float(chi2.sf(statistic, df))
        rows.append({
            "horizon": h,
            "observations": periods - max(1, lp.metadata["n_lags"]) - h,
            "df": df,
            "wald": statistic,
            "p_value": p,
            "status": "ok" if resolved else "singular_covariance",
        })
    return pd.DataFrame(rows).set_index("horizon")


def compare_hank_incidence(
    households: pd.DataFrame,
    innovations: pd.DataFrame,
    *,
    source: str,
    shock: str,
    shock_unit: Literal["rate_bp", "rate_decimal", "spending_level"],
    impulse_path: Sequence[float] | np.ndarray,
    model_frequency: str,
    horizons: Iterable[int] = range(9),
    n_lags: int = 2,
    controls: Sequence[str] = (),
    ci: float = 0.90,
    edges: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    model_options: Mapping[str, Any] | None = None,
) -> IncidenceComparison:
    """Compare survey and HANK responses to the same signed policy innovation.

    Supply household columns period, household, assets, consumption, weight as
    in household_consumption_shares. The innovation table needs a contiguous
    PeriodIndex matching the survey dates and model_frequency. Name the data
    source explicitly, including simulation status where appropriate.

    The impulse_path includes impact and all subsequent periods of the
    structural experiment. Its units must match the innovation column.
    Monetary policy uses per-period Taylor-rule shocks in basis points or
    decimal rates. Spending is expressed in model goods. A unit LP innovation
    equals the signed first entry of the path. The model solves the full
    nonlinear path without rescaling responses. The user is responsible for
    identifying innovations and justifying their propagation.

    Horizons are zero-based. LP regressions project changes from t-1 to t+h
    on the innovation at t, controls, and lags of both. Intervals use the
    time-series HAC covariance conditional on the weighted share series.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Provide source, including whether the data are simulated.")
    if shock_unit not in ("rate_bp", "rate_decimal", "spending_level"):
        raise ValueError("shock_unit must be rate_bp, rate_decimal or spending_level.")
    path = np.array(impulse_path, dtype=float, copy=True)
    if path.ndim != 1 or not path.size or not np.isfinite(path).all() or path[0] == 0:
        raise ValueError("impulse_path must be a finite vector with nonzero impact.")
    hs = list(horizons)
    if (
        not hs or any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 0 for h in hs)
        or hs != sorted(set(hs)) or hs[-1] >= len(path)
    ):
        raise ValueError("horizons must be increasing unique integers from zero through len(impulse_path)-1.")
    if not isinstance(n_lags, (int, np.integer)) or isinstance(n_lags, bool) or n_lags < 0:
        raise ValueError("n_lags must be a nonnegative integer.")
    # Expose economic parameters only. Callers cannot disable diagnostics,
    # switch to a cohort, or add a simultaneous second shock.
    options = dict(model_options or {})
    extra = options.keys() - {
        "closure", "tax_type", "phi_B", "phi_G", "g_ss", "beta", "gamma",
        "r_ss", "phi_pi", "kappa", "n_a", "a_max", "tol",
    }
    if extra:
        raise ValueError(f"Unsupported model_options {sorted(extra)}.")
    if shock_unit == "spending_level" and path.min() + float(options.get("g_ss", 0)) < 0:
        raise ValueError("Spending cannot fall below zero. Check g_ss and the spending path.")

    sample = household_consumption_shares(households, edges=edges)
    if not isinstance(innovations.index, pd.PeriodIndex) or not innovations.index.equals(sample.shares.index):
        raise ValueError("The innovation PeriodIndex must exactly match all survey periods in chronological order.")
    if not model_frequency or pd.Period("2000", freq=model_frequency).freq != innovations.index.freq:
        raise ValueError("model_frequency must match the survey and innovation frequency.")
    columns = [shock, *controls]
    if any(c in sample.shares or c.startswith("__") for c in columns):
        raise ValueError("Rename shock or control columns colliding with group names or reserved LP columns.")
    x = _numeric(innovations, columns)
    observed = len(x) - max(n_lags, 1) - hs[-1]
    regressors = 1 + (n_lags + 1) * len(columns)
    if observed <= regressors:
        raise ValueError("Insufficient periods for the last horizon, controls and lag order.")
    data = sample.shares.copy()
    data[columns] = x
    data[shock] = data[shock] / path[0]
    lp = estimate_distributional_lp(
        data, shock, list(sample.shares.columns), horizons=hs,
        controls=controls, n_lags=n_lags, ci=ci, cov_type="hac", distribution_type="shares",
        retain_covariance=True,
    )
    if (
        not lp.check_adding_up() or not np.isfinite(lp.irf_matrix).all()
        or lp.covariance_by_horizon is None or not np.isfinite(lp.covariance_by_horizon).all()
    ):
        raise ValueError("Invalid LP estimates, adding-up error or missing joint HAC covariance.")

    fiscal = shock_unit == "spending_level"
    model = solve_hank_group_irf(
        shock_seq=path if fiscal else np.zeros_like(path),
        monetary_shock_seq=None if fiscal else path / (10_000 if shock_unit == "rate_bp" else 1),
        tracking="cross_section", groups=sample.edges, horizon=len(path), **options,
    )
    if model.solver_diagnostics.overall_status != "PASS":
        raise ValueError(f"Cannot compare a model with status {model.solver_diagnostics.overall_status}.")
    if (
        model.groups != lp.bins or model.tracking != "cross_section"
        or not np.array_equal(model.horizons, np.arange(len(path)))
        or not np.allclose(model.group_masses_path, np.diff(sample.edges), atol=1e-10, rtol=0)
        or not np.isfinite(model.consumption_share_irf).all()
        or np.max(np.abs(model.consumption_share_irf.sum(axis=1))) > 1e-10
    ):
        raise ValueError("The HANK ranks, horizons or consumption shares do not match the LP estimand.")
    return IncidenceComparison(
        sample=sample, lp=lp, model=model, source=source, shock=shock,
        shock_unit=shock_unit, impulse_path=path, joint=_joint_tests(lp, model, len(x)),
    )
