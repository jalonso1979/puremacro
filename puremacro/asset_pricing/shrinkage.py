"""Conditional minimum-variance combinations of ex ante portfolio rules."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._research import ResearchReport, dated_frame, finite, integer, readonly
from ._validate import _validate_returns

__all__ = ["ConditionalShrinkageResult", "conditional_shrinkage"]


@dataclass(frozen=True)
class ConditionalShrinkageResult(ResearchReport):
    """Fully invested target and audit of the completed historical decisions.

    shrinkage is the fraction in 1/N. Variances are weighted central second
    moments of gross-of-fee simple returns over the holding horizon, without
    annualization or a degrees-of-freedom adjustment. effective_n is the
    inverse sum of squared kernel weights, not an independent sample count.
    The validation frame is indexed by decision close and records the last
    return date used in each outcome.
    """

    names: tuple[str, ...]
    weights: np.ndarray
    candidate_weights: np.ndarray
    shrinkage: float
    n_obs: int
    effective_n: float
    conditional_variance: float
    candidate_variance: float
    equal_weight_variance: float
    state_value: float
    state_scale: float
    last_outcome: pd.Timestamp
    degenerate: bool
    validation: pd.DataFrame

    def as_series(self) -> pd.Series:
        return pd.Series(self.weights.copy(), index=self.names, name="weight")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"asset": self.names, "candidate": self.candidate_weights,
                             "equal_weight": 1 / len(self.names), "weight": self.weights})


def conditional_shrinkage(
    history: pd.DataFrame, targets: pd.DataFrame, *, indicator: pd.Series | None = None,
    execution_lag: int = 2, horizon: int = 1, state_window: int = 12,
    validation_window: int = 60, min_observations: int = 20,
    bandwidth: float | None = 1., check_scale: bool = True,
) -> ConditionalShrinkageResult:
    """Learn how far to shrink today's candidate weights toward equal weights.

    Supply dated decimal simple returns through today's close and long-only,
    fully invested candidate targets at past decision closes and today.
    Wholly missing target rows mean no decision. Construct each candidate
    with information available at that close, e.g. walk_forward_weights
    applied to a constrained minimum-variance rule. External targets and
    indicators cannot be certified free of look-ahead by this function.

    At origin i, buy each candidate and 1/N separately at the same execution
    close. Their first return is row i + execution_lag. Compound each asset
    for horizon rows, allowing weights to drift. Keep at most the most recent
    validation_window completed decisions with observable states. Outcomes
    can overlap. Match horizon to the rebalance interval for consecutive
    nonoverlapping holdings. Fees belong in the outer backtest_policy ledger.

    The default state is the trailing state_window sample standard deviation
    of the cross-sectional mean return through the decision close, in decimal
    per-row units. A supplied indicator is an as-of Series in its own units.
    Gaussian kernel weights use distances to today's state in units of the
    historical states' sample standard deviation times bandwidth. Constant
    historical states or bandwidth=None give uniform weights.

    For historical candidate returns C and spreads D = equal return - C,
    minimize weighted Var(C + s*D) over 0 <= s <= 1. If spread variance is
    numerically zero every mix ties and degenerate=True selects 1/N. This
    conditional weight estimator differs from the sentiment-based covariance
    shrinkage of Lassance and Martin-Utrera (doi:10.1093/rof/rfag052).
    """
    frame = dated_frame(history, "history")
    _validate_returns(frame, "history", check_scale)
    r = frame.to_numpy()
    if np.any(r < -1):
        raise ValueError("simple returns cannot be below -1")
    lag = integer(execution_lag, "execution_lag")
    length = integer(horizon, "horizon")
    window = integer(state_window, "state_window", 2)
    count = integer(validation_window, "validation_window", 2)
    minimum = integer(min_observations, "min_observations", 2)
    if minimum > count:
        raise ValueError("min_observations cannot exceed validation_window")
    if bandwidth is not None:
        bandwidth = finite(bandwidth, "bandwidth", 0)
        if bandwidth == 0:
            raise ValueError("bandwidth must be positive or None")

    scheduled = dated_frame(targets, "targets", missing=True)
    if not scheduled.columns.equals(frame.columns) or not scheduled.index.isin(frame.index).all():
        raise ValueError("targets need the exact history columns and dates within history")
    decisions = scheduled.dropna(how="all")
    if decisions.empty or decisions.index[-1] != frame.index[-1]:
        raise ValueError("targets must include a candidate at the current decision close")
    w = decisions.to_numpy()
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(np.abs(w.sum(axis=1) - 1) > 1e-12):
        raise ValueError("candidate weights must be complete, long-only and sum to one")
    w = w / w.sum(axis=1, keepdims=True)
    origins = frame.index.get_indexer(decisions.index)
    # Only the final index of each holding interval determines maturity.
    eligible = origins <= len(frame) - lag - length
    if indicator is None:
        eligible &= origins >= window - 1
    selected = np.flatnonzero(eligible)[-count:]
    if len(selected) < minimum:
        raise ValueError(f"need {minimum} completed decisions with state history, got {len(selected)}")
    starts = origins[selected]
    ends = starts + lag + length - 1
    state_dates = frame.index[np.r_[starts, len(frame) - 1]]
    if indicator is None:
        market = r.mean(axis=1)
        values = np.array([market[i + 1 - window:i + 1].std(ddof=1)
                           for i in np.r_[starts, len(frame) - 1]])
    else:
        if (not isinstance(indicator, pd.Series)
                or not isinstance(indicator.index, pd.DatetimeIndex)
                or indicator.index.has_duplicates or not indicator.index.isin(frame.index).all()):
            raise ValueError("indicator must be a Series on unique dates within history")
        values = indicator.reindex(state_dates).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("indicator must be finite at training and current decision closes")

    past, current = values[:-1], float(values[-1])
    scale = 0. if past.max() == past.min() else float(past.std(ddof=1))
    if not np.isfinite(scale):
        raise ValueError("nonfinite state scale")
    if bandwidth is None or scale == 0:
        p = np.full(len(past), 1 / len(past))
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scores = -.5 * (((past - current) / scale) / bandwidth) ** 2
            kernel = np.exp(scores - scores.max())
            p = kernel / kernel.sum()
        if not np.isfinite(p).all() or p.max() >= 1 - 32 * np.finfo(float).eps:
            raise ValueError("insufficient kernel support, increase bandwidth or validation_window")

    # A buy-and-hold portfolio return is linear in the original weights even
    # though the asset returns compound over several rows.
    with np.errstate(over="ignore", invalid="ignore"):
        realized = (r[ends] if length == 1 else
                    np.array([np.prod(1 + r[i + lag:j + 1], axis=0) - 1
                              for i, j in zip(starts, ends)]))
    if not np.isfinite(realized).all():
        raise ValueError("nonfinite compounded returns")
    candidate = np.einsum("ij,ij->i", w[selected], realized)
    equal = realized.mean(axis=1)
    # Center relative to a supported observation first, so a constant
    # series has exactly zero variance even if sum(p) rounds away from one.
    ref = p.argmax()
    c = candidate - candidate[ref]
    e = equal - equal[ref]
    c -= p @ c
    e -= p @ e
    d = e - c
    vc, ve, vd = (float(p @ (x*x)) for x in (c, e, d))
    if not np.isfinite([vc, ve, vd]).all():
        raise ValueError("nonfinite holding-period variance")
    noise = 64 * np.finfo(float).eps * max(np.abs(candidate).max(), np.abs(equal).max())
    tied = bool(np.sqrt(vd) <= noise)
    s = 1. if tied else float(np.clip(-(p @ (c*d)) / vd, 0., 1.))
    mix = (1 - s) * w[-1] + s / len(frame.columns)
    variance = float(p @ ((c + s*d)**2))
    audit = pd.DataFrame({"outcome_date": frame.index[ends], "indicator": past,
                          "candidate_return": candidate, "equal_weight_return": equal,
                          "kernel_weight": p}, index=frame.index[starts].rename("decision"))
    return ConditionalShrinkageResult(
        tuple(frame.columns), readonly(mix), readonly(w[-1]), s, len(p), 1 / float(p @ p),
        variance, vc, ve, current, scale, frame.index[ends[-1]], tied, audit)
