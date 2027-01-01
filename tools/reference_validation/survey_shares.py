"""Check net worth shares against the public 2022 and 2025 SCF files offline.

Run from the repository root with the original Board archives (any filenames).

    PYTHONPATH=. python tools/reference_validation/survey_shares.py \
        --summary-2022 scfp2022s.zip --replicates-2022 scf2022rw1s.zip \
        --summary-2025 scfp2025s.zip --replicates-2025 scf2025rw1s.zip

The Board revises extracts. Use the vintages pinned below. Standard errors
cover sampling and imputation within each wave. No cross-wave independence
assumption is needed. Only aggregate results and source metadata are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from puremacro.fetch.micro import MicroFrame, SurveyDesign
from puremacro.fetch.micro.scf import assemble, prepare_replicates, prepare_summary, scf_urls

CATEGORIES = ("negative", "zero", "positive")
MONTHS = (0.5, 1.0, 2.0)
SCREENS = ("nonpositive_income", "both", "wealth_only", "balances_only", "neither")
FAMILIES = {2022: 4595, 2025: 4360}
DIGESTS = {
    2022: {
        "summary": "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79",
        "replicates": "0135b0bcc2858bd326010ef16c1ca6c7c10f55e53c93e4f3b92fd408b342f239",
    },
    2025: {
        "summary": "cd8db59099db8f7bc4b0ee46ba1dbbfa3f463aff80f2f3d5ef35560e3cd7a067",
        "replicates": "24a91e287a120e82fc1a1fa5521951dc173c72923ae5ed4d7e5c41d3ccc5c6e4",
    },
}


def _read(path: Path, year: int, kind: str) -> pd.DataFrame:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != DIGESTS[year][kind]:
        raise ValueError(f"{year} {kind} checksum mismatch ({digest}). Check source vintage.")
    is_summary = kind == "summary"
    member = f"rscfp{year}.dta" if is_summary else f"p{year % 100}_rw1.dta"
    with ZipFile(path) as archive:
        if archive.namelist() != [member]:
            raise ValueError(f"Expected only {member} in the {year} {kind} archive.")
    columns = ["yy1", "y1", "wgt", "networth", "asset", "debt", "liq", "income"] if is_summary else None
    return pd.read_stata(path, columns=columns, convert_categoricals=False, compression="zip")


def _reference(summary: pd.DataFrame, raw: pd.DataFrame, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute scalar SDs directly from raw weights, without panel or survey estimators."""
    groups = [g.set_index("yy1").sort_index() for _, g in summary.groupby("implicate", sort=True)]
    first = groups[0]
    if len(first) != FAMILIES[year] or any(not g.index.equals(first.index) for g in groups):
        raise ValueError(f"{year} does not have the expected families in each implicate.")
    rw = raw.set_index("yy1").sort_index()
    if not rw.index.equals(first.index) or not np.array_equal(rw.y1, first.y1):
        raise ValueError(f"{year} bootstrap records do not match implicate one.")

    def indicators(group):
        values = group.asset.to_numpy() - group.debt.to_numpy()
        bins = np.column_stack((values < 0, values == 0, values > 0)).astype(float)
        columns = [bins, bins[:, 0] - bins[:, 1], values <= 0]
        income = group.income.to_numpy()
        valid = income > 0
        for months in MONTHS:
            # LIQ in 2025 is int32. Annualising before widening overflows for
            # some large accounts and incorrectly marks them as low-balance.
            low = group.liq.to_numpy(dtype=float) * 12 < months * income
            columns.extend([~valid, valid & low & (values <= 0),
                            valid & ~low & (values <= 0), valid & low & (values > 0),
                            valid & ~low & (values > 0)])
        return np.column_stack(columns)

    points = np.array([np.average(indicators(g), weights=g.wgt, axis=0) for g in groups])
    first_values = indicators(first)
    estimates = np.empty((999, points.shape[1]))
    for r in range(1, 1000):
        weights = rw[f"wt1b{r}"].fillna(0).to_numpy() * rw[f"mm{r}"].fillna(0).to_numpy()
        if not np.isfinite(weights).all() or weights.min() < 0 or weights.sum() <= 0:
            raise ValueError(f"{year} invalid weights in replicate {r}.")
        estimates[r - 1] = np.average(first_values, weights=weights, axis=0)
    variances = estimates.var(axis=0, ddof=1) + 1.2 * points.var(axis=0, ddof=1)
    return points.mean(axis=0), np.sqrt(variances)


def _wave(year: int, summary_path: Path, replicates_path: Path):
    summary = prepare_summary(_read(summary_path, year, "summary"))
    if not (summary.y1 // 10 == summary.yy1).all() or not summary.y1.is_unique:
        raise ValueError(f"{year} inconsistent family or implicate IDs.")
    if not np.isfinite(summary.to_numpy()).all() or not (summary.wgt > 0).all():
        raise ValueError(f"{year} missing values or invalid full-sample weights.")
    np.testing.assert_allclose(summary.networth, summary.asset - summary.debt, atol=1e-6, rtol=0)
    raw = _read(replicates_path, year, "replicates")
    reference = _reference(summary, raw, year)
    weights = prepare_replicates(raw)
    del raw
    summary["sign"] = np.take(CATEGORIES, np.sign(summary.networth.to_numpy()).astype(int) + 1)
    frame = MicroFrame(assemble(summary, weights, ["sign", "income", "liq", "networth"]), SurveyDesign.scf(),
                       "household", "fed.scf", str(year))
    return frame, reference


def _check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


def validate(paths: dict[int, tuple[Path, Path]]) -> dict:
    from puremacro.core import EquilibriumSystem, linearize_equilibrium
    from puremacro.fetch.micro import repeated_cross_section_panel

    waves, references = {}, {}
    for year in FAMILIES:
        waves[year], references[year] = _wave(year, *paths[year])
    panel = repeated_cross_section_panel(waves, "sign", categories=CATEGORIES)
    # Flag nonpositive income separately. Keep all families in the denominator.
    # The threshold is a sensitivity exercise, not a measure of spending needs.
    screens = {}
    for months in MONTHS:
        for frame in waves.values():
            df = frame.data
            low = df.liq < df.income * (months / 12)
            poor = df.networth <= 0
            df["screen"] = np.select(
                [df.income <= 0, poor & low, poor, low], SCREENS[:4], default=SCREENS[4]
            )
        screens[months] = repeated_cross_section_panel(waves, "screen", categories=SCREENS)
    del waves
    difference = panel.contrast({"negative": 1, "zero": -1})
    combined = panel.contrast({"negative": 1, "zero": 1})
    for table in (panel.shares, panel.standard_errors):
        if list(table.index) != list(FAMILIES) or tuple(table.columns) != CATEGORIES:
            raise ValueError("Panel wave or category order changed.")
    packaged = Path(__file__).resolve().parents[2] / "puremacro/models/_observed/wealth_targets.json"
    targets = json.loads(packaged.read_bytes())
    nonpositive = targets["scf_moments"].index("nonpositive_share")
    budget = EquilibriumSystem(lambda b, p: b * p - 1, ("transfer",), ("eligible",))
    output = {}
    for i, year in enumerate(FAMILIES):
        mean, se = references[year]
        shares = panel.shares.loc[year].to_numpy()
        errors = panel.standard_errors.loc[year].to_numpy()
        cov = panel.covariance[i]
        _check(shares, mean[:3])
        _check(errors, se[:3])
        _check(shares.sum(), 1)
        _check(cov, cov.T)
        # For three exhaustive bins, the three scalar variances and zero row
        # sums uniquely determine every off-diagonal covariance.
        _check(cov.sum(axis=0), 0)
        _check(np.sqrt(cov.diagonal()), errors)
        if np.linalg.eigvalsh(cov).min() < -1e-12:
            raise ValueError(f"{year} covariance is not positive semidefinite.")
        contrasts = np.array([table.loc[year, ["estimate", "se"]].to_numpy(dtype=float)
                              for table in (difference, combined)])
        observed = np.vstack((np.column_stack((shares, errors)), contrasts))
        by_threshold = {}
        for months, comparison in screens.items():
            pairs = np.column_stack((comparison.shares.loc[year],
                                     comparison.standard_errors.loc[year]))
            _check(pairs[:, 0].sum(), 1)
            observed = np.vstack((observed, pairs))
            by_threshold[str(months)] = dict(zip(
                SCREENS, ({"estimate": float(v), "se": float(e)} for v, e in pairs)
            ))
        reference = np.column_stack((mean, se))
        _check(observed, reference)
        if year == 2022:
            _check([mean[4], se[4]], [targets["networth"][key][nonpositive]
                                     for key in ("mean", "standard_errors")])
        # Recover the survey shares and covariance from their K-1 independent
        # coordinates. The removed mean is known because the shares sum to one.
        targets = panel.moment_targets(year)
        projection = targets.metadata["projection_matrix"]
        _check(projection.T @ targets.values + 1 / len(shares), shares)
        _check(projection.T @ targets.covariance @ projection, cov)
        eligible = combined.loc[year, "estimate"]
        lin = linearize_equilibrium(budget, [1 / eligible], [eligible], autodiff=True)
        gradient = lin.sensitivity_vjp([1.])[0]
        transfer = 1 / eligible
        transfer_se = abs(gradient) * combined.loc[year, "se"]
        _check([transfer, transfer_se], [1 / mean[4], se[4] / mean[4]**2])
        output[year] = {
            "screen_by_months_of_income": by_threshold,
            "illustrative_transfer_per_eligible_family": {
                "budget_per_family": 1, "estimate": float(transfer), "delta_se": float(transfer_se),
            },
            "archives": {k: {"url": url, "sha256": DIGESTS[year][k]}
                         for k, url in scf_urls(year).items()},
            "families": FAMILIES[year],
            "shares": shares.tolist(),
            "standard_errors": errors.tolist(),
            "covariance": cov.tolist(),
            "negative_minus_zero": {key: float(difference.loc[year, key])
                                    for key in ("estimate", "se")},
            "nonpositive": {key: float(combined.loc[year, key]) for key in ("estimate", "se")},
            "max_abs_error_vs_scalar_estimates_and_se": float(np.max(np.abs(observed - reference))),
        }
    return {
        "source": "US Survey of Consumer Finances, public summary extracts and replicate weights",
        "measure": "Shares of families by sign of net worth, all families, fractions",
        "screens": "For positive income compare networth <= 0 with liq < months * income / 12. "
                   "Separate nonpositive income. Denominator is all families.",
        "definitions": "https://www.federalreserve.gov/econres/files/networth%20flowchart.pdf",
        "categories": CATEGORIES,
        "uncertainty": "999 bootstrap replicates on implicate 1 plus Rubin pooling across "
                       "5 implicates. Within-wave sampling and imputation only.",
        "waves": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for year in FAMILIES:
        for kind in ("summary", "replicates"):
            parser.add_argument(f"--{kind}-{year}", type=Path, required=True)
    args = vars(parser.parse_args())
    paths = {y: (args[f"summary_{y}"], args[f"replicates_{y}"]) for y in FAMILIES}
    print(json.dumps(validate(paths), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
