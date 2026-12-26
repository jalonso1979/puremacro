"""Verify business ownership moments against the 2022 SCF public files.

Run from the project root using the same source vintages as wealth_targets.

    PYTHONPATH=. python tools/reference_validation/business_targets.py \
        --summary /path/to/scfp2022s.zip --replicates /path/to/scf2022rw1s.zip

Pass --output PATH to write a candidate aggregate file instead of checking
the packaged results. This program never exports families or replicate rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro._wstats import w_gini
from puremacro.fetch.micro.scf import prepare_replicates, prepare_summary, scf_urls
from tools.reference_validation.wealth_targets import DIGESTS, ROOT, _checked, verify

PACKAGED = ROOT / "puremacro/models/_observed/business_targets.json"
DEFINITIONS = {
    "positive": "BUS > 0. Positive net private business equity, active and passive combined.",
    "hbus": "HBUS = 1. Private business ownership under X3103 or X3401, including zero or negative equity.",
    "active": "ACTBUS > 0. Positive equity in actively managed businesses, including the farm business component.",
}
NAMES = ("owner_share", "owner_wealth_share", "owner_gini", "nonowner_gini",
         "owner_fraction_top10", "owner_fraction_top1",
         "owner_wealth_share_top10", "owner_wealth_share_top1",
         "owner_nonbusiness_share", "business_to_wealth")


def _tails(x: np.ndarray, owner: np.ndarray, w: np.ndarray) -> list[np.ndarray]:
    """Split tied wealth at each weighted cutoff proportionally, per weight column."""
    order = np.argsort(-x, kind="stable")
    ordered = x[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    by_value = np.add.reduceat(w[order], starts, axis=0)
    owners = np.add.reduceat((w * owner[:, None])[order], starts, axis=0)
    share = np.divide(owners, by_value, out=np.zeros_like(owners), where=by_value > 0)
    before = by_value.cumsum(axis=0) - by_value
    values = ordered[starts, None]
    result = []
    for fraction in (.10, .01):
        target = fraction * w.sum(axis=0)
        taken = np.clip(target - before, 0., by_value)
        np.testing.assert_allclose(taken.sum(axis=0), target, rtol=1e-12)
        wealth = taken * values
        result.extend([(taken * share).sum(axis=0) / target,
                       (wealth * share).sum(axis=0) / wealth.sum(axis=0)])
    return result


def _moments(group: pd.DataFrame, w: np.ndarray, definition: str) -> np.ndarray:
    owner = {"positive": group.bus > 0, "hbus": group.hbus == 1,
             "active": group.actbus > 0}[definition].to_numpy()
    x = group.networth.to_numpy(dtype=float)
    bus = group.bus.to_numpy(dtype=float)
    family10, wealth10, family1, wealth1 = _tails(x, owner, w)
    result = np.column_stack((
        w[owner].sum(axis=0) / w.sum(axis=0),
        (x[owner] @ w[owner]) / (x @ w),
        w_gini(x[owner], w[owner]),
        w_gini(x[~owner], w[~owner]),
        family10, family1, wealth10, wealth1,
        ((x-bus)[owner] @ w[owner]) / ((x-bus) @ w),
        (bus @ w) / (x @ w),
    ))
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite {definition} SCF moments")
    return result


def _estimates(groups: list[pd.DataFrame], rw: np.ndarray, definition: str) -> dict:
    points = np.vstack([_moments(g, g[["wgt"]].to_numpy(dtype=float), definition) for g in groups])
    values = np.vstack([_moments(groups[0], rw[:, i:i+32], definition) for i in range(0, 999, 32)])
    sampling = np.cov(values, rowvar=False, ddof=1)
    between = np.cov(points, rowvar=False, ddof=1)
    total = sampling + (6/5)*between
    return {
        "implicates": points.tolist(),
        "mean": points.mean(axis=0).tolist(),
        "sampling_covariance": sampling.tolist(),
        "between_covariance": between.tolist(),
        "covariance": total.tolist(),
        "standard_errors": np.sqrt(np.diag(total)).tolist(),
    }


def rebuild(summary: Path, replicates: Path) -> dict:
    data = prepare_summary(pd.read_stata(
        _checked(summary, "summary"), convert_categoricals=False,
        columns=["yy1", "y1", "wgt", "networth", "asset", "debt", "bus", "actbus", "nonactbus", "hbus"],
    ))
    if not (data.y1 // 10 == data.yy1).all() or not data.y1.is_unique:
        raise ValueError("inconsistent SCF family or implicate IDs")
    if not np.isfinite(data.to_numpy()).all() or not (data.wgt > 0).all():
        raise ValueError("incomplete SCF records or nonpositive family weights")
    if not data.hbus.isin([0, 1]).all() or (data.loc[data.hbus == 0, "bus"] != 0).any():
        raise ValueError("inconsistent business indicator")
    np.testing.assert_allclose(data.bus, data.actbus + data.nonactbus, rtol=0, atol=1e-6)
    np.testing.assert_allclose(data.networth, data.asset - data.debt, rtol=0, atol=1e-6)
    groups = [g.set_index("yy1").sort_index() for _, g in data.groupby("implicate", sort=True)]
    if len(groups[0]) != 4595 or any(not g.index.equals(groups[0].index) for g in groups):
        raise ValueError("expected identical 4595 families in each implicate")
    raw = pd.read_stata(_checked(replicates, "replicates"), convert_categoricals=False)
    np.testing.assert_array_equal(raw.set_index("yy1").sort_index().y1, groups[0].y1)
    rw = prepare_replicates(raw).set_index("yy1").sort_index().to_numpy(dtype=float)
    if rw.shape != (4595, 999) or (rw < 0).any() or not (rw.sum(axis=0) > 0).all():
        raise ValueError("invalid SCF replicate weights")

    source = {
        "source": "Federal Reserve Board, 2022 Survey of Consumer Finances, public summary and replicate files",
        "archives": {k: {"url": url, "sha256": DIGESTS[k]} for k, url in scf_urls(2022).items()},
        "codebook": "https://www.federalreserve.gov/econres/files/codebk2022.txt",
        "variable_definitions": "https://www.federalreserve.gov/econres/files/bulletin.macro.txt",
        "families": len(groups[0]), "records": len(data), "implicates": len(groups), "replicates": rw.shape[1],
        "definitions": DEFINITIONS,
        "method": "All families, retaining signed NETWORTH. Recompute classification, weighted ranks and "
                  "statistics with WGT in each of five public implicates and average the five estimates. "
                  "Top groups rank all families and split ties at each cutoff in proportion to weight. "
                  "Group Ginis normalize weights separately within each group. Subtract BUS for every "
                  "family only for owner_nonbusiness_share, keeping the original group labels. "
                  "business_to_wealth always uses aggregate BUS across all families.",
        "uncertainty": "Replicate covariance on implicate 1 (999 sets of WT1Br times MMr weights, "
                       "missing weights treated as zero), plus 6/5 of the between-implicate covariance. "
                       "Both use sample divisors, 998 and 4 respectively. Recompute ranks and cutoffs "
                       "for every replicate. Covers survey sampling and imputation within each definition.",
    }
    return {
        "country": "USA", "year": 2022, "sources": {"scf": source}, "moments": list(NAMES),
        **{name: _estimates(groups, rw, name) for name in DEFINITIONS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--replicates", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = rebuild(args.summary, args.replicates)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        print("Wrote", args.output)
    else:
        verify(result, json.loads(PACKAGED.read_bytes()))
        print("Verified", PACKAGED)
    for variant in DEFINITIONS:
        for i, name in enumerate(NAMES):
            print(variant, name, result[variant]["mean"][i], "SE", result[variant]["standard_errors"][i])


if __name__ == "__main__":
    main()
