"""Pointwise quantile and central interval scores for predictive distributions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .._numeric_contracts import real_scalar, real_vector
from ..inference._results import _ReportMixin

__all__ = ["QuantileScoreResult", "interval_score", "pinball_loss", "score_quantiles"]


def _probability(value: float, name: str) -> float:
    p = real_scalar(value, name)
    if not 0 < p < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return p


def _vectors(**values: ArrayLike) -> list[np.ndarray]:
    """Validate before doing arithmetic to avoid implicit broadcasting."""
    indexes = [v.index for v in values.values() if isinstance(v, pd.Series)]
    if any(not idx.equals(indexes[0]) for idx in indexes[1:]):
        raise ValueError("Series must have the same index in the same order")
    arrays = [real_vector(v, name) for name, v in values.items()]
    if any(len(a) != len(arrays[0]) for a in arrays[1:]):
        raise ValueError("All vectors must have the same length")
    return arrays


def _pinball(y: np.ndarray, q: np.ndarray, tau: float | np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        error = y - q
    if not np.isfinite(error).all():
        raise ValueError("Quantile errors exceed floating-point range")
    return np.where(error >= 0, tau, tau - 1) * error


def pinball_loss(y: ArrayLike, prediction: ArrayLike, tau: float) -> np.ndarray:
    """Loss for a single quantile forecast at each observation.

    For error e = y - prediction the loss is tau * e if e >= 0, otherwise
    (tau - 1) * e. Inputs are equal-length finite vectors and 0 < tau < 1.
    At the median the loss is half the absolute error.
    """
    actual, q = _vectors(y=y, prediction=prediction)
    return _pinball(actual, q, _probability(tau, "tau"))


def _interval(y: np.ndarray, lo: np.ndarray, hi: np.ndarray,
              alpha: float | np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        miss = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
        scores = hi - lo + 2 * (miss / alpha)
    if not np.isfinite(scores).all():
        raise ValueError("Interval scores exceed floating-point range")
    return scores


def interval_score(y: ArrayLike, lower: ArrayLike, upper: ArrayLike,
                   alpha: float) -> np.ndarray:
    """Score each central (1 - alpha) prediction interval, with 0 < alpha < 1.

    The loss is the width plus 2 / alpha times the distance outside the
    interval. Supply finite vectors of equal length. Both endpoints count
    as covered and a smaller score is better.
    """
    actual, lo, hi = _vectors(y=y, lower=lower, upper=upper)
    if np.any(lo > hi):
        raise ValueError("lower cannot exceed upper")
    return _interval(actual, lo, hi, _probability(alpha, "alpha"))


@dataclass(frozen=True)
class QuantileScoreResult(_ReportMixin):
    """Per-observation losses and sample calibration for a quantile panel.

    Columns of pinball are quantile levels. Columns of interval_scores
    and rows of calibration are nominal coverage probabilities. The wis
    series is the weighted interval score for each observation.
    """

    wis: pd.Series
    pinball: pd.DataFrame
    interval_scores: pd.DataFrame
    calibration: pd.DataFrame

    def summary(self) -> str:
        """Mean weighted interval score and calibration by interval."""
        mean_wis = (self.wis / len(self.wis)).sum()
        return (f"Mean WIS = {mean_wis:.6g} over {len(self.wis)} observations\n"
                + self.calibration.to_string())

    def to_dataframe(self) -> pd.DataFrame:
        """Observed coverage, width, interval score and tail miss rates."""
        return self.calibration.copy()

    def plot(self, *, ax: Any = None, show: bool = False) -> Any:
        """Plot observed versus nominal coverage against the 45-degree line."""
        import matplotlib.pyplot as plt

        standalone = ax is None
        if standalone:
            _, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
        ax.plot(self.calibration.index, self.calibration["coverage"], "o-")
        ax.set(xlabel="Nominal coverage", ylabel="Observed coverage",
               xlim=(-.02, 1.02), ylim=(-.02, 1.02), aspect="equal")
        if show:
            plt.show()
        return ax.figure if standalone else ax


def score_quantiles(y: pd.Series, forecasts: pd.DataFrame) -> QuantileScoreResult:
    """Score predictive quantiles against observed outcomes on a shared index.

    Rows must have matching unique labels in the same order. Numeric column
    labels must contain the median and K >= 1 pairs of levels (tau, 1 - tau)
    in (0, 1). Columns may be unordered. Values must be finite and cannot
    decrease as the quantile level increases. Ties are allowed.

    For each central interval let alpha = 2 * tau for its lower quantile.
    WIS weights the median absolute error by 1/2 and each interval score by
    alpha/2, then divides by K + 1/2 (Bracher et al., 2021). Compare forecasts
    on a common grid. Lower scores are better. Calibration counts endpoints
    as covered and reports the fractions strictly below and above each band.
    """
    if not isinstance(y, pd.Series) or not isinstance(forecasts, pd.DataFrame):
        raise TypeError("Expected a Series of outcomes and a DataFrame of forecasts")
    index = y.index
    missing = any(index.get_level_values(i).hasnans for i in range(index.nlevels))
    if missing or not index.is_unique or not index.equals(forecasts.index):
        raise ValueError("Both inputs need the same unique, nonmissing index in the same order")
    actual = real_vector(y, "y")
    levels = real_vector(forecasts.columns, "quantile levels")
    order = np.argsort(levels)
    levels = levels[order]
    k = len(levels) // 2
    if (not k or len(levels) % 2 == 0 or levels[0] <= 0 or levels[-1] >= 1
            or np.any(np.diff(levels) <= 0) or not levels[k - 1] < .5 < levels[k + 1]
            or not np.allclose(levels + levels[::-1], 1, atol=8 * np.finfo(float).eps, rtol=0)):
        raise ValueError("Provide a median and distinct symmetric quantile pairs in (0, 1)")
    q = np.column_stack([real_vector(forecasts.iloc[:, i], "forecast") for i in order])
    crossed = q[:, 1:] < q[:, :-1]
    if crossed.any():
        i, j = np.unravel_index(crossed.argmax(), crossed.shape)
        raise ValueError(f"Quantiles {levels[j]} and {levels[j + 1]} cross at {index[i]!r}")

    # Pair from the middle out so the coverage labels increase left to right.
    lo, hi = q[:, :k][:, ::-1], q[:, k + 1:]
    alpha = 2 * levels[:k][::-1]
    nominal = pd.Index(1 - alpha, name="nominal_coverage")
    if not nominal.is_unique or nominal[-1] == 1:
        raise ValueError("Coverage levels are indistinguishable at floating-point precision")
    obs = actual[:, None]
    pinball = _pinball(obs, q, levels)
    scores = _interval(obs, lo, hi, alpha)
    # Apply the normalizing weights before summing to limit overflow.
    wis = np.abs(actual - q[:, k]) / len(levels) + (scores * (alpha / len(levels))).sum(axis=1)
    calibration = pd.DataFrame({
        "coverage": ((lo <= obs) & (obs <= hi)).mean(axis=0),
        "mean_width": ((hi - lo) / len(y)).sum(axis=0),
        "mean_interval_score": (scores / len(y)).sum(axis=0),
        "below": (obs < lo).mean(axis=0),
        "above": (obs > hi).mean(axis=0),
    }, index=nominal)
    return QuantileScoreResult(
        wis=pd.Series(wis, index=index, name="wis"),
        pinball=pd.DataFrame(pinball, index=index, columns=levels),
        interval_scores=pd.DataFrame(scores, index=index, columns=nominal),
        calibration=calibration,
    )
