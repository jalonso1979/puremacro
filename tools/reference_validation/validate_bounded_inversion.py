"""Known-covariance experiment for the frequency identification example.

Run python -m tools.reference_validation.validate_bounded_inversion from the
source checkout. With --details emit all draws as CSV. The random observations
are Gaussian moment estimates with known sampling covariance. There is no
estimation from time series and no assumption of empirical GDP coverage.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from puremacro.structural import MomentTargets
from .frequency_identification import COVARIANCE, LABELS, invert, moments, roots

SEED = 571942


def experiment(replications: int = 500) -> pd.DataFrame:
    """Compare both calibrations with common shocks across moment selections."""
    low, high = roots()
    rng = np.random.default_rng(SEED)
    rows = []
    for truth, rival in ((low, high), (high, low)):
        center = moments(truth)
        for trial in range(replications):
            draw = center + np.linalg.cholesky(COVARIANCE) @ rng.standard_normal(3)
            for n in (2, 3):
                cov = COVARIANCE[:n, :n]
                result = invert(MomentTargets(draw[:n], cov, LABELS[:n], units="squared output"))
                record = dict(truth=truth, trial=trial, n_moments=n,
                              components=len(result.outer), evaluations=result.n_evaluations,
                              exhausted=result.budget_exhausted,
                              unresolved_width=sum(b-a for a, b in result.unresolved))
                record.update(zip(LABELS[:n], draw[:n]))
                for key, candidate in (("true", truth), ("rival", rival)):
                    # Direct S test independent of the search and its whitening.
                    diff = draw[:n] - moments(candidate)[:n]
                    point = bool(diff @ np.linalg.solve(cov, diff) <= result.critical_value)
                    inside = result.contains(candidate)
                    if inside is not None and inside != point:
                        raise AssertionError((trial, n, truth, candidate, result))
                    record[key + "_point"] = point
                    record[key + "_inner"] = inside is True
                    record[key + "_outer"] = inside is not False
                rows.append(record)
    return pd.DataFrame(rows)


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    """Point nonrejection rates, Monte Carlo errors and interval diagnostics."""
    frame = data.assign(disconnected=data.components > 1, empty=data.components == 0)
    grouped = frame.groupby(["truth", "n_moments"])
    columns = ["true_point", "true_inner", "true_outer", "rival_point", "rival_inner",
               "rival_outer", "empty", "disconnected", "unresolved_width"]
    result = grouped[columns].mean()
    result["replications"] = grouped.size()
    result["true_point_mcse"] = grouped.true_point.std() / np.sqrt(result.replications)
    result["budget_failures"] = grouped.exhausted.sum()
    result["max_evaluations"] = grouped.evaluations.max()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=500)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if args.replications < 2:
        parser.error("At least two independent replications per calibration are required")
    data = experiment(args.replications)
    print((data if args.details else summarize(data).reset_index()).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
