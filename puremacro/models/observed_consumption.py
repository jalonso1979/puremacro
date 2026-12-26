"""Observed US consumption and liquidity evidence at their native frequencies.

A quarterly aggregate local projection and triennial survey profiles answer
different questions. Neither function invents the missing quarterly micro panel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from importlib.resources import files
import io
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from puremacro.inference._ols_helpers import ols_hac

__all__ = [
    "ConsumptionProjection", "consumption_projection", "consumption_history",
    "scf_profile", "hank_profile", "event_consumption_projection",
]


def _read(stem: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = files("puremacro.models").joinpath("_observed")
    source = json.loads(root.joinpath(stem + "_sources.json").read_text(encoding="utf-8"))
    raw = root.joinpath(stem + ".csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.get("csv_sha256", source.get("sha256")):
        raise ValueError(f"checksum mismatch for {stem}.csv")
    return pd.read_csv(io.BytesIO(raw)), source


def consumption_history() -> pd.DataFrame:
    """127 full quarters of US spending growth and announcement surprises.

    Growth is 100 times the log change in real PCE within one data vintage.
    Surprises sum the published SF Fed monthly measures in percentage points.
    Source URLs and hashes are in frame.attrs["sources"].
    """
    frame, source = _read("consumption")
    frame.index = pd.PeriodIndex(frame.pop("quarter"), freq="Q")
    if (not frame.index.equals(pd.period_range("1988Q2", "2019Q4", freq="Q"))
            or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("incomplete quarterly consumption history")
    frame.attrs["sources"] = source
    return frame


@dataclass(frozen=True)
class ConsumptionProjection:
    """Cumulative log responses per signed surprise and origin-year sensitivity."""

    estimates: pd.DataFrame
    omit_year: pd.DataFrame
    metadata: dict[str, Any]

    def summary(self) -> str:
        m = self.metadata
        return (
            f"US real PCE, {m['vintage']} vintage. {m['measure']} surprise "
            f"{m['scale_bp']:+g} bp on the futures scale.\n"
            f"100 log points. Pointwise {m['ci']:.0%} HAC intervals. "
            "Omission ranges vary the included projection origins.\n"
            + self.estimates.to_string()
        )

    def plot(self, ax=None, *, lang="en"):
        """Show estimates and pointwise HAC intervals at the requested horizons."""
        import matplotlib.pyplot as plt

        if lang not in ("en", "es"):
            raise ValueError("lang must be en or es")
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
        d = self.estimates
        ax.axhline(0, color="0.45", linewidth=0.9)
        ax.errorbar(d.index, d.response, yerr=d.upper - d.response,
                    fmt="o", capsize=3, color="#176759",
                    label=f"{self.metadata['ci']:.0%} HAC")
        ax.set(xlabel="Quarters" if lang == "en" else "Trimestres",
               ylabel="100 × Δ log PCE", xticks=d.index,
               title=("Real consumption" if lang == "en" else "Consumo real")
               + f" · {self.metadata['scale_bp']:+g} " + ("bp" if lang == "en" else "pb"))
        ax.legend()
        return ax


def consumption_projection(
    *,
    vintage: str = "2024Q1",
    measure: str = "orthogonalized",
    horizons: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8),
    lags: int = 4,
    scale_bp: float = 10.0,
    ci: float = 0.95,
    start: str = "1988Q2",
    end: str = "2019Q4",
) -> ConsumptionProjection:
    """Regress cumulative real PCE growth on a quarterly futures surprise.

    Include a constant and lags of both surprises and growth. The same sample
    window bounds controls and outcomes. The origin date is t, and horizon h
    covers t through t+h inclusive. HAC uses Bartlett weights at h+1 lags
    without small-sample correction. The omission table excludes one calendar
    year of origins at a time *after* constructing dated lags and outcomes.

    A surprise is a market forecast revision, not the change in the policy
    target. These are reduced-form associations. Neither vintage was available
    to the econometrician throughout the historical sample.
    """
    if vintage not in ("2020Q1", "2024Q1") or measure not in ("raw", "orthogonalized"):
        raise ValueError("use vintage 2020Q1 or 2024Q1 and measure raw or orthogonalized")
    if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)) or not 0 <= lags < 127:
        raise ValueError("lags must be a nonnegative integer smaller than the sample")
    hs = list(horizons)
    if (not hs or any(isinstance(h, bool) or not isinstance(h, (int, np.integer))
                      or h < 0 or h >= 127 for h in hs) or hs != sorted(set(hs))):
        raise ValueError("horizons must be increasing, distinct nonnegative integers within the sample")
    for name, value in (("scale_bp", scale_bp), ("ci", ci)):
        x = np.asarray(value)
        if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x):
            raise ValueError(f"expected a finite numeric {name}")
    if scale_bp == 0 or not 0 < ci < 1:
        raise ValueError("use nonzero scale_bp and 0 < ci < 1")
    data = consumption_history()
    for bound in (start, end):
        if not isinstance(bound, str) or bound not in data.index.astype(str):
            raise ValueError("sample bounds must be observed quarters, e.g. 1994Q1")
    sample = data.loc[start:end]
    if len(sample) - lags - hs[-1] <= max(2 * lags + 6, hs[-1] + 1):
        raise ValueError("insufficient quarters for these lags, horizons and omissions")
    shock = sample[measure + "_pp"]
    growth = sample["growth_" + vintage]
    regressors = pd.DataFrame({"const": 1.0, "shock": shock})
    for lag in range(1, lags + 1):
        regressors[f"shock_{lag}"] = shock.shift(lag)
        regressors[f"growth_{lag}"] = growth.shift(lag)
    scale = float(scale_bp) / 100
    critical = norm.isf((1 - ci) / 2)
    estimates = []
    omissions = []
    for h in hs:
        # Sum log changes inside each dated window, without filling the tail.
        total = growth.rolling(h + 1, min_periods=h + 1).sum().shift(-h)
        valid = regressors.iloc[lags:len(sample) - h]
        X, y = valid.to_numpy(), total.loc[valid.index].to_numpy()
        if np.linalg.matrix_rank(X) != X.shape[1]:
            raise ValueError(f"rank deficient design at horizon {h}")
        fit = ols_hac(y, X, lags=h + 1)
        effect, se = float(fit["beta"][1] * scale), float(fit["se"][1] * abs(scale))
        if not np.isfinite(effect + se) or se <= 0:
            raise ValueError(f"unresolved HAC interval at horizon {h}")
        by_year = {}
        for year in np.unique(valid.index.year):
            keep = valid.index.year != year
            coef, _, rank, _ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            if rank != X.shape[1]:
                raise ValueError(f"rank deficient after omitting origins in {year}")
            by_year[int(year)] = float(coef[1] * scale)
        omissions.append(by_year)
        estimates.append(dict(h=h, first=str(valid.index[0]), last=str(valid.index[-1]),
                              n=len(y), response=effect, se=se, lower=effect - critical * se,
                              upper=effect + critical * se, omit_min=min(by_year.values()),
                              omit_max=max(by_year.values())))
    frame = pd.DataFrame(estimates).set_index("h")
    omitted = pd.DataFrame(omissions, index=frame.index).rename_axis(columns="excluded_origin_year")
    return ConsumptionProjection(
        frame, omitted, dict(vintage=vintage, measure=measure, scale_bp=float(scale_bp),
                             lags=int(lags), ci=float(ci), start=start, end=end,
                             sources=data.attrs["sources"]),
    )


def scf_profile(year: int | None = None) -> pd.DataFrame:
    """Weighted shares from directly reported checking and food-at-home responses.

    These triennial repeated cross-sections are conditional on reporting.
    Quintile 1 has the smallest checking balances. Family counts and weight
    retention are wave totals, repeated on each quintile row. See attrs for
    the sequential inclusion rules and source archive fingerprints.
    """
    frame, source = _read("scf")
    years = list(range(2004, 2023, 3))
    target = pd.MultiIndex.from_product([years, range(1, 6)], names=["year", "quintile"])
    frame = frame.set_index(["year", "quintile"]).sort_index()
    if not frame.index.equals(target) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("incomplete SCF wave or quintile")
    shares = frame[["mass", "food_share", "checking_share"]]
    if ((shares < 0).any().any() or not np.allclose(frame.mass, 0.2, atol=1e-9, rtol=0)
            or not np.allclose(shares.groupby(level="year").sum(), 1.0, atol=1e-9, rtol=0)):
        raise ValueError("survey shares must add up within each wave")
    if year is not None:
        if not isinstance(year, (int, np.integer)) or year not in years:
            raise ValueError(f"choose a survey year in {years}")
        frame = frame.loc[int(year)].copy()
    frame.attrs["sources"] = source
    return frame


def hank_profile(*, n_a: int = 250, **calibration: Any) -> pd.DataFrame:
    """Stationary one-asset HANK shares by model wealth quintile.

    Integrate over the invariant joint distribution. The model has a single
    composite consumption good and a single saving asset. Do not identify
    them with the narrower SCF measures without a measurement model.
    """
    from .hank_sequence_space import _mass_window_weights
    from .one_asset_hank import calibrate_one_asset_hank

    ss = calibrate_one_asset_hank(n_a=n_a, **calibration)
    mass = ss.distribution.sum(axis=1)
    spending = (ss.distribution * ss.policy_c).sum(axis=1)
    assets = mass * ss.asset_grid
    if (not ss.converged or ss.diagnostics["upper_grid_mass"] > 1e-6
            or not np.isclose(mass.sum(), 1) or np.any(mass < 0)):
        raise ValueError("unresolved HANK steady state or material mass at the asset cap")
    weights = np.vstack([_mass_window_weights(mass, i/5, (i+1)/5) for i in range(5)])
    frame = pd.DataFrame({
        "mass": weights @ mass,
        "consumption_share": weights @ spending / spending.sum(),
        "asset_share": weights @ assets / assets.sum(),
    }, index=pd.RangeIndex(1, 6, name="quintile"))
    if not np.allclose(frame.sum(), 1.0, atol=1e-9, rtol=0):
        raise RuntimeError("stationary quintile shares do not add up")
    frame.attrs.update(calibration=ss.calibration, diagnostics=ss.diagnostics)
    return frame


def event_consumption_projection(
    *,
    window: str = "combined",
    vintage: str = "2024Q1",
    start: str = "1996Q1",
    end: str = "2019Q4",
    horizons: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8),
    lags: int = 4,
    scale_bp: float = 10.0,
) -> pd.DataFrame:
    """Compare real PCE associations across the signs of equity and rate news.

    Use scheduled meetings only. Regress cumulative 100 log growth from t-1
    through t+h on contemporaneous opposite- and same-sign sums, a constant,
    and lags of total surprises and growth. The pooled specification restricts
    both slopes to be equal. The difference is opposite minus same, with the
    full within-regression HAC covariance. Intervals are pointwise, 95%.
    The event index is scaled to the one-year yield, distinct from the ED4
    index used by consumption_projection(). This is a retrospective exercise.
    """
    from puremacro.hfi.usmpd import quarterly_surprises

    if window not in ("combined", "statement"):
        raise ValueError("use the combined or statement window for this quarterly design")
    if vintage not in ("2020Q1", "2024Q1"):
        raise ValueError("choose a fixed PCE vintage, 2020Q1 or 2024Q1")
    history = consumption_history()
    dates = history.index.astype(str)
    if any(not isinstance(t, str) or t not in dates for t in (start, end)) or start > end:
        raise ValueError("use ordered quarters within the PCE sample")
    sample = history.loc[start:end]
    events = quarterly_surprises(window, scheduled_only=True)
    q = events.reindex(sample.index)
    if q.isna().any().any() or q.unclassified_count.ne(0).any():
        raise ValueError("incomplete sign coverage or missing meetings. Try starting in 1996Q1")
    hs = list(horizons)
    if (not hs or any(isinstance(h, bool) or not isinstance(h, (int, np.integer))
                      or h < 0 or h >= len(sample) for h in hs) or hs != sorted(set(hs))):
        raise ValueError("horizons must be distinct increasing integers within the sample")
    if (isinstance(lags, bool) or not isinstance(lags, (int, np.integer))
            or not 0 <= lags < len(sample)
            or len(sample) - lags - hs[-1] <= max(3 + 2 * lags, hs[-1] + 1)):
        raise ValueError("invalid lags or insufficient observations for the requested design")
    if (isinstance(scale_bp, (bool, np.bool_))
            or not isinstance(scale_bp, (int, float, np.integer, np.floating))
            or not np.isfinite(scale_bp) or scale_bp == 0):
        raise ValueError("scale_bp must be a nonzero finite number")
    growth = sample["growth_" + vintage]
    controls = pd.DataFrame({"constant": 1.0}, index=sample.index)
    for k in range(1, lags + 1):
        controls[f"lag_surprise_{k}"] = q.surprise_pp.shift(k)
        controls[f"lag_growth_{k}"] = growth.shift(k)
    rows = []
    critical = norm.isf(.025)
    for h in hs:
        origins = sample.index[lags:len(sample)-h]
        total = growth.rolling(h + 1).sum().shift(-h).loc[origins].to_numpy()
        for variables, weights in (
            (["surprise_pp"], {"pooled": [1.]}),
            (["opposite_pp", "same_pp"], {"opposite": [1., 0.], "same": [0., 1.],
                                            "difference": [1., -1.]}),
        ):
            design = np.column_stack((q.loc[origins, variables], controls.loc[origins]))
            if np.linalg.matrix_rank(design) != design.shape[1]:
                raise ValueError(f"rank deficient event design at horizon {h}")
            fit = ols_hac(total, design, lags=h + 1)
            n = len(variables)
            for term, contrast in weights.items():
                w = np.array(contrast) * (float(scale_bp) / 100)
                effect = float(w @ fit["beta"][:n])
                variance = float(w @ fit["vcov"][:n, :n] @ w)
                if not np.isfinite([effect, variance]).all() or variance <= 0:
                    raise ValueError(f"unresolved contrast at horizon {h}")
                se = float(np.sqrt(variance))
                rows.append(dict(h=h, term=term, response=effect, se=se,
                                 lower=effect-critical*se, upper=effect+critical*se,
                                 n=len(origins), first=str(origins[0]), last=str(origins[-1])))
    table = pd.DataFrame(rows).set_index(["h", "term"])
    table.attrs.update(window=window, vintage=vintage, scale_bp=float(scale_bp),
                       start=start, end=end, lags=int(lags), scheduled_only=True,
                       meetings=int(q.event_count.sum()), event_source=events.attrs["source"],
                       pce_source=history.attrs["sources"])
    return table
