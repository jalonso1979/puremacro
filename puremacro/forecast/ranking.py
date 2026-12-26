"""Simultaneous comparisons of expected losses with paired time blocks."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from math import fsum
from typing import Any

import numpy as np
import pandas as pd

from .._numeric_contracts import real_scalar, real_vector
from ..inference._results import _ReportMixin
from .mcs import _bootstrap_indices

__all__ = ["ForecastRankingResult", "forecast_rankings"]


@dataclass(frozen=True)
class ForecastRankingResult(_ReportMixin):
    """Sample ranks, simultaneous rank bounds and pairwise loss comparisons.

    The ranks table uses rank 1 for the lowest loss and the minimum rank
    for sample ties. Pairwise rows follow the input column order. A negative
    difference favors model_a. Nonestimable rows have unbounded intervals
    and missing adjusted p-values. If none are estimable, critical_value is NaN.
    """

    ranks: pd.DataFrame
    pairwise: pd.DataFrame
    n_periods: int
    n_countries: int
    block_length: int
    n_boot: int
    alpha: float
    seed: int
    critical_value: float
    studentization: str
    n_degenerate_draws: int

    def summary(self) -> str:
        """Return the rank table and bootstrap settings."""
        return (
            f"Nominal {1 - self.alpha:.1%} simultaneous rank bounds, {self.n_periods} periods, "
            f"{self.n_countries} countries\n"
            f"{self.n_boot} circular bootstrap draws, block length {self.block_length}, "
            f"seed {self.seed}, {(~self.pairwise.estimable).sum()} nonestimable pairs\n"
            f"Studentization {self.studentization}, {self.n_degenerate_draws} degenerate draws\n"
            "Coverage can fall below nominal for short or persistent series.\n"
            + self.ranks.to_string()
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Return a rank table with explicit model names."""
        return self.ranks.reset_index()

    def plot(self, *, ax: Any = None, show: bool = False) -> Any:
        """Plot sample ranks and simultaneous rank bounds."""
        import matplotlib.pyplot as plt

        standalone = ax is None
        if standalone:
            _, ax = plt.subplots()
        y = np.arange(len(self.ranks))
        ax.hlines(y, self.ranks.rank_low, self.ranks.rank_high, color="C0")
        ax.scatter(self.ranks["rank"], y, color="C0")
        ax.set_yticks(y, self.ranks.index)
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_xticks(y + 1)
        ax.set_xlabel(f"Rank with nominal {1 - self.alpha:.1%} simultaneous bounds (1 = lowest loss)")
        if show:
            plt.show()
        return ax.figure if standalone else ax


def _loss_panel(losses: pd.DataFrame) -> np.ndarray:
    """Return a complete, chronologically ordered time × country × model cube."""
    if not isinstance(losses, pd.DataFrame):
        raise TypeError("losses must be a DataFrame")
    if (losses.shape[1] < 2 or not losses.columns.is_unique
            or any(not isinstance(c, str) or not c.strip() for c in losses.columns)):
        raise ValueError("Provide at least two distinct, nonempty model names")
    idx = losses.index
    if (idx.nlevels not in (1, 2) or not idx.is_unique
            or any(idx.get_level_values(k).hasnans for k in range(idx.nlevels))):
        raise ValueError("Use unique, nonmissing time or (time, country) labels")
    dates = idx.get_level_values(0).unique().sort_values()
    n = len(dates)
    countries = idx.get_level_values(1).nunique() if idx.nlevels == 2 else 1
    if n < 3:
        raise ValueError("Provide at least three periods")
    if len(idx) != n * countries:
        raise ValueError("A balanced panel needs the same countries at every date")
    if isinstance(dates, pd.PeriodIndex):
        regular = bool(np.all(np.diff(dates.asi8) == dates.freq.n))
    elif isinstance(dates, pd.DatetimeIndex):
        regular = pd.infer_freq(dates) is not None
    elif pd.api.types.is_integer_dtype(dates.dtype):
        regular = int(dates[-1]) - int(dates[0]) == n - 1
    else:
        raise ValueError("Time must be a PeriodIndex, DatetimeIndex or consecutive integers")
    if not regular:
        raise ValueError("Time must be regular without gaps")
    ordered = losses.sort_index()
    values = np.column_stack([real_vector(ordered[c], c) for c in losses])
    return values.reshape(n, countries, len(losses.columns))


def _circular_se(centered: np.ndarray, length: int) -> np.ndarray:
    """Conditional standard error over *all* circular block resamples."""
    # Time is the penultimate axis, allowing a batch of bootstrap paths.
    n = centered.shape[-2]
    full, tail = divmod(n, length)
    # All n starts are equiprobable. Independent block sums contribute
    # additive variances, including the shortened last block when present.
    extended = np.concatenate([centered, centered[..., :length - 1, :]], axis=-2)
    sums = np.concatenate([np.zeros_like(centered[..., :1, :]), extended.cumsum(axis=-2)], axis=-2)

    def variance(k: int) -> np.ndarray:
        return (sums[..., k:k + n, :] - sums[..., :n, :]).var(axis=-2)

    variance_total = full * variance(length)
    if tail:
        variance_total += variance(tail)
    return np.sqrt(variance_total) / n


def _maxima(centered: np.ndarray, std: np.ndarray, length: int, n_boot: int,
            seed: int, studentization: str) -> np.ndarray:
    """Sample common time indices for every standardized difference."""
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_boot)
    z = centered / std if studentization == "fixed" else centered
    batch = max(1, (1_000_000 if studentization == "fixed" else 250_000) // z.size)
    for start in range(0, n_boot, batch):
        size = min(batch, n_boot - start)
        idx = _bootstrap_indices(len(z), size, length, "moving", rng)
        paths = z[idx]
        means = paths.mean(axis=1)
        statistics = np.abs(means)
        if studentization == "resample":
            # Recompute the exact conditional scale on each concatenated
            # path. Retain every draw, including singular paths, in the tail.
            scales = _circular_se(paths - means[:, None, :], length)
            statistics = np.divide(statistics, scales, out=np.full_like(statistics, np.inf),
                                   where=scales > 64 * np.finfo(float).eps)
        maxima[start:start + size] = statistics.max(axis=1)
    # Count numerical ties in the upper tail. Without this guard, different
    # orders of addition can split one atom of a discrete bootstrap law.
    maxima += 32 * len(z) * np.finfo(float).eps * np.maximum(1.0, maxima)
    return np.sort(maxima)


def forecast_rankings(
    losses: pd.DataFrame,
    *,
    block_length: int,
    alpha: float = 0.05,
    n_boot: int = 1999,
    seed: int = 0,
    studentization: str = "fixed",
) -> ForecastRankingResult:
    """Compare expected losses with simultaneous two-sided intervals.

    Supply finite, lower-is-better losses in distinct named columns. Index
    rows by regular times or by (time, country) with a balanced country set.
    Use a PeriodIndex, regular DatetimeIndex or consecutive integer labels.
    Each date and each country within it get equal weight. Rows are sorted.

    Choose a circular block length in periods, from 1 to T-1. The bootstrap
    resamples whole dates jointly across models and countries. It calibrates
    the maximum absolute centered pairwise mean divided by the bootstrap
    standard error. Use studentization="fixed" for the original sample scale
    or "resample" to recompute it on each resampled path. The latter counts
    any draw with an unresolved scale for an estimable pair as an infinite
    maximum. Too many such draws give unbounded intervals for every pair.
    Adjusted p-values include a plus-one correction.
    Choose enough draws that 1/(n_boot+1) <= alpha.

    Each rank starts at 1 plus the count of competitors with significantly
    lower loss and ends at M minus the count with significantly higher loss.
    A zero or numerically unresolved bootstrap scale imposes no ordering.
    Joint coverage is approximate and requires sufficiently long, stationary,
    weakly dependent loss differences. Inference conditions on the countries.
    """
    if not isinstance(studentization, str) or studentization not in ("fixed", "resample"):
        raise ValueError("studentization must be 'fixed' or 'resample'")
    for name, value in (("block_length", block_length), ("n_boot", n_boot), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    block_length, n_boot, seed = int(block_length), int(n_boot), int(seed)
    alpha = real_scalar(alpha, "alpha")
    if not 0 < alpha < 1 or seed < 0:
        raise ValueError("Require 0 < alpha < 1 and a nonnegative seed")
    if n_boot < 2 or alpha < 1 / (n_boot + 1):
        raise ValueError("Increase n_boot to resolve the requested alpha")

    panel = _loss_panel(losses)
    n, countries, m = panel.shape
    if not 1 <= block_length < n:
        raise ValueError("block_length must be between 1 and the number of periods minus one")
    a, b = np.triu_indices(m, 1)
    # Form paired differences before pooling. Scale each pair separately
    # so changing the loss units cannot make a small standard error vanish.
    rows = panel.reshape(-1, m)
    # A common level can dwarf the gap. Compensated sums across both
    # columns retain the sign even if their displayed means round to a tie.
    try:
        means = np.array([fsum(col) / len(rows) for col in rows.T])
        delta = np.array([fsum(chain(rows[:, i], -rows[:, j])) / len(rows)
                          for i, j in zip(a, b)])
        with np.errstate(over="raise", invalid="raise"):
            diffs = (panel[:, :, a] - panel[:, :, b]).mean(axis=1)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("Rescale losses to keep means and differences finite") from exc
    units = np.max(np.abs(diffs), axis=0)
    scaled = diffs / np.where(units == 0, 1, units)
    centered = scaled - scaled.mean(axis=0)
    std = _circular_se(centered, block_length)
    se = std * units
    usable = (std > 64 * np.finfo(float).eps) & (se > 0)
    lower, upper = np.full(len(a), -np.inf), np.full(len(a), np.inf)
    p = np.full(len(a), np.nan)
    critical = np.nan
    degenerate = 0
    if usable.any():
        maxima = _maxima(centered[:, usable], std[usable], block_length, n_boot, seed, studentization)
        degenerate = int(np.isinf(maxima).sum())
        # Invert the same plus-one max test used for adjusted p-values.
        tail = np.searchsorted(np.arange(1, n_boot + 1) / (n_boot + 1), alpha, side="right")
        critical = float(maxima[n_boot - tail])
        observed = np.abs(delta[usable]) / se[usable]
        p[usable] = (1 + n_boot - maxima.searchsorted(observed)) / (n_boot + 1)
        if np.isfinite(critical):
            with np.errstate(over="ignore"):
                radius = critical * se[usable]
                lower[usable] = delta[usable] - radius
                upper[usable] = delta[usable] + radius
            if not (np.isfinite(lower[usable]).all() and np.isfinite(upper[usable]).all()):
                raise ValueError("Rescale losses to keep interval endpoints finite")

    models = losses.columns
    index = pd.MultiIndex.from_arrays([models[a], models[b]], names=["model_a", "model_b"])
    pairs = pd.DataFrame(dict(difference=delta, std_error=se, lower=lower, upper=upper,
                              p_adjusted=p, estimable=usable), index=index)
    wins = np.zeros((m, m), dtype=bool)
    wins[a, b], wins[b, a] = upper < 0, lower > 0
    better = np.zeros_like(wins)
    better[a, b], better[b, a] = delta < 0, delta > 0
    ranks = pd.DataFrame(dict(
        mean_loss=means, rank=1 + better.sum(axis=0),
        rank_low=1 + wins.sum(axis=0), rank_high=m - wins.sum(axis=1),
    ), index=models.rename("model")).sort_values("rank", kind="stable")
    return ForecastRankingResult(ranks, pairs, n, countries, block_length, n_boot,
                                 alpha, seed, critical, studentization, degenerate)
