"""Scenario portfolio selection under distributional uncertainty."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._tail_risk import solve_tail_risk, uniform_tail
from ._research import ResearchReport, dated_frame, finite, integer, readonly
from ._validate import _validate_returns
from .allocation import _vector
from .risk import _check_alpha

__all__ = ["ExpectedShortfallResult", "optimize_expected_shortfall", "compare_expected_shortfall"]


@dataclass(frozen=True)
class ExpectedShortfallResult(ResearchReport):
    """One-period losses in decimal units. Contributions add to nominal ES.

    A negative contribution is a hedge in the selected portfolio's tail.
    Ties at the cutoff share mass in proportion to scenario probabilities.
    The ambiguity premium and trading preference are reported separately.
    """

    names: tuple[str, ...]
    weights: np.ndarray
    risk_contributions: np.ndarray
    alpha: float
    wasserstein_radius: float
    expected_return: float
    expected_shortfall: float
    robust_expected_shortfall: float
    turnover: float
    objective: float
    optimality_gap: float
    constraint_violation: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"asset": self.names, "weight": self.weights,
                             "es_contribution": self.risk_contributions})

    def as_series(self) -> pd.Series:
        return pd.Series(self.weights.copy(), index=self.names, name="weight")


def _scenario_probabilities(probabilities: pd.Series | None, index: pd.DatetimeIndex) -> np.ndarray:
    """Validate and align masses before excluding any zero-probability rows."""
    if probabilities is None:
        p = np.full(len(index), 1 / len(index))
    else:
        if (not isinstance(probabilities, pd.Series)
                or not isinstance(probabilities.index, pd.DatetimeIndex)
                or probabilities.index.has_duplicates
                or not probabilities.index.sort_values().equals(index)):
            raise ValueError("probabilities must be a Series matching the return dates")
        p = probabilities.reindex(index).to_numpy(dtype=float)
        if not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-12:
            raise ValueError("probabilities must be nonnegative and sum to one")
        p = p / p.sum()
    return p


def optimize_expected_shortfall(
    returns: pd.DataFrame, *, alpha: float = .05,
    probabilities: pd.Series | None = None, wasserstein_radius: float = 0.,
    max_weight: Any = 1., previous_weights: Any = None,
    max_turnover: float | None = None, turnover_penalty: float = 0.,
    target_return: float | None = None, tolerance: float = 1e-7,
    check_scale: bool = True,
) -> ExpectedShortfallResult:
    """Choose long-only, fully invested weights minimizing worst-case ES.

    Supply dated one-period decimal simple returns. Each date has equal mass
    unless a probability Series assigns nonnegative masses summing to one.
    ES averages the largest losses (-returns @ weights) over exactly alpha
    mass (Rockafellar and Uryasev, 2002). A positive Wasserstein-1 radius
    adds radius * max(weight) / alpha for L1 transport on unrestricted R^n.
    This stress model can move simple returns below -100%. The radius is a
    sensitivity input in return units, not an inferred confidence level.

    target_return is a floor on the *nominal* scenario mean. max_weight and
    previous_weights accept asset-labelled Series or vectors in column order.
    Turnover is full L1 change in risky weights, with uninvested prior wealth
    in cash. An optional linear penalty expresses a preference. Use
    backtest_portfolio to account for actual lag, drift and trading fees.
    Raises on infeasibility, solver failure or failed feasibility/duality
    checks. optimality_gap is in return units, tested relative to the largest
    return magnitude, ambiguity coefficient or penalty.
    """
    frame = dated_frame(returns, "returns")
    _validate_returns(frame, "returns", check_scale)
    r = frame.to_numpy()
    if np.any(r < -1):
        raise ValueError("simple returns cannot be below -1")
    a = _check_alpha(alpha)
    radius = finite(wasserstein_radius, "wasserstein_radius", 0)
    penalty = finite(turnover_penalty, "turnover_penalty", 0)
    target = None if target_return is None else finite(target_return, "target_return")
    limit = None if max_turnover is None else finite(max_turnover, "max_turnover", 0)
    tol = finite(tolerance, "tolerance", 0)
    if not 0 < tol <= .01:
        raise ValueError("tolerance must be in (0, .01]")
    p = _scenario_probabilities(probabilities, frame.index)
    names = tuple(frame.columns)
    caps = _vector(max_weight, names, "max_weight")
    if np.any(caps < 0) or np.any(caps > 1) or caps.sum() < 1 - 1e-12:
        raise ValueError("max_weight is infeasible or outside [0,1]")
    previous = None
    if previous_weights is not None:
        previous = _vector(previous_weights, names, "previous_weights")
        if np.any(previous < 0) or previous.sum() > 1 + 1e-12:
            raise ValueError("previous_weights must be long-only and unlevered")
    elif limit is not None or penalty > 0:
        raise ValueError("turnover constraints and penalties require previous_weights")
    active = p > 0
    sol = solve_tail_risk(r[active], p[active], a, np.zeros(len(names)), caps,
                          radius=radius, previous=previous, max_turnover=limit,
                          penalty=penalty, target=target, tolerance=tol)
    return ExpectedShortfallResult(
        names, readonly(sol.weights), readonly(sol.contributions), a, radius, sol.mean,
        sol.nominal, sol.robust, sol.turnover, sol.objective, sol.gap, sol.violation)


def compare_expected_shortfall(
    strategy_returns: pd.DataFrame, benchmark: pd.Series, *, alpha: float = .05,
    block_length: int = 10, n_boot: int = 999, confidence: float = .95,
    seed: int = 0, check_scale: bool = True,
) -> pd.DataFrame:
    """Compare realized tail losses on identical dates using paired time blocks.

    Supply one column per strategy and benchmark returns, all net of costs.
    The difference is strategy ES minus benchmark ES. Negative means smaller
    loss. Each circular block draw resamples the same dates for all columns,
    then re-selects each portfolio's worst alpha mass independently.

    Lower and upper endpoints are pointwise bootstrap percentiles. These
    describe resampling variation conditional on the realized net series.
    They assume approximately stationary weak dependence, do not repeat model
    selection, and offer no simultaneous coverage or protection against
    structural breaks. Sparse tails and ties can make inference unreliable.
    """
    frame = dated_frame(strategy_returns, "strategy_returns")
    if not isinstance(benchmark, pd.Series) or not benchmark.index.equals(frame.index):
        raise ValueError("benchmark must be a Series on exactly the strategy dates")
    a = _check_alpha(alpha)
    length = integer(block_length, "block_length")
    draws = integer(n_boot, "n_boot", 19)
    level = finite(confidence, "confidence")
    rng = np.random.default_rng(integer(seed, "seed", 0))
    t = len(frame)
    if t < 3 or length >= t or not 0 < level < 1:
        raise ValueError("require T>=3, block_length<T and confidence in (0,1)")
    _validate_returns(frame, "strategy_returns", check_scale)
    ref = _validate_returns(benchmark, "benchmark", check_scale)
    data = np.column_stack((frame.to_numpy(), ref.to_numpy()))
    if np.any(data < -1):
        raise ValueError("simple returns cannot be below -1")
    _, realized = uniform_tail(data, a)
    delta = np.empty((draws, frame.shape[1]))
    offsets = np.arange(length)
    for b in range(draws):
        starts = rng.integers(0, t, size=(t + length - 1) // length)
        index = ((starts[:, None] + offsets) % t).ravel()[:t]
        _, boot = uniform_tail(data[index], a)
        delta[b] = boot[:-1] - boot[-1]
    lower, upper = np.quantile(delta, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return pd.DataFrame({
        "expected_shortfall": realized[:-1], "benchmark_es": realized[-1],
        "difference": realized[:-1] - realized[-1], "lower": lower, "upper": upper,
        "n_obs": t, "tail_mass_rows": t * a,
    }, index=frame.columns.rename("strategy"))
