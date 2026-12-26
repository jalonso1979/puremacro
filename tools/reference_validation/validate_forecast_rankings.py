"""Small-sample coverage experiment for paired forecast rankings.

Run from the repository root with
python -m tools.reference_validation.validate_forecast_rankings
The optional --details emits one CSV row per replication and block length.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from puremacro.forecast import forecast_rankings

SCALES = np.array([1., 1., 1.15])
NAMES = ("A", "B", "C")


def trial(periods: int, replication: int, draws: int, *, studentization: str = "fixed") -> list[dict]:
    """Use the same stationary four-quarter forecast errors for all block sizes."""
    rng = np.random.default_rng([20261213, periods, replication])
    # A common innovation per model and date, shared by all three countries.
    raw = (.8 * rng.standard_normal((periods + 3, 1, 3))
           + .6 * rng.standard_normal((periods + 3, 3, 3)))
    innovations = np.lib.stride_tricks.sliding_window_view(raw, 4, axis=0)
    errors = innovations.sum(axis=-1) / 2 * SCALES
    idx = pd.MultiIndex.from_product([range(periods), range(3)], names=["quarter", "country"])
    panel = pd.DataFrame(errors.reshape(-1, 3)**2, index=idx, columns=NAMES)
    population = pd.Series(SCALES**2, index=NAMES)
    true_rank = population.rank(method="min")
    rows = []
    for length in (1, 4, 8):
        fit = forecast_rankings(panel, block_length=length, n_boot=draws,
                                seed=int(rng.integers(2**32)), studentization=studentization)
        pairs = fit.pairwise
        ranks = fit.ranks.loc[list(NAMES)]
        truth = np.array([population[a] - population[b] for a, b in pairs.index])
        covered = (pairs.lower <= truth) & (truth <= pairs.upper)
        rows.append({
            "periods": periods, "replication": replication, "block_length": length,
            "studentization": studentization, "degenerate_draws": fit.n_degenerate_draws,
            "mean_width": (pairs.upper - pairs.lower).mean(),
            "draws": draws, "all_estimable": pairs.estimable.all(),
            "joint_difference_coverage": covered.all(),
            "joint_rank_coverage": ((ranks.rank_low <= true_rank) & (true_rank <= ranks.rank_high)).all(),
            "mean_rank_set_size": (ranks.rank_high - ranks.rank_low + 1).mean(),
        })
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Monte Carlo errors use independent panels, never pairs or countries."""
    keys = ["periods", "block_length", "studentization"]
    grouped = results.groupby(keys)
    summary = grouped[["joint_difference_coverage", "joint_rank_coverage", "mean_rank_set_size",
                       "mean_width"]].mean()
    summary["degenerate_draws"] = grouped.degenerate_draws.sum()
    summary["panels"] = grouped.size()
    summary["unresolved_panels"] = summary.panels - grouped.all_estimable.sum()
    for field in ("joint_difference_coverage", "joint_rank_coverage"):
        summary[field + "_mcse"] = grouped[field].std() / np.sqrt(summary.panels)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=500)
    parser.add_argument("--draws", type=int, default=999)
    parser.add_argument("--studentization", choices=("fixed", "resample"), default="fixed")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if args.replications < 2:
        parser.error("At least two independent replications required")
    results = pd.DataFrame([row for periods in (64, 256) for r in range(args.replications)
                            for row in trial(periods, r, args.draws, studentization=args.studentization)])
    print((results if args.details else summarize(results).reset_index()).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
