"""Rebuild and check the 2022 US capital and family net worth targets offline.

From the repository root, pass the two as-downloaded Fed archives (any filenames).
Use the versions in the receipt. The Fed periodically replaces the extract.

    PYTHONPATH=. python tools/reference_validation/wealth_targets.py \
        --summary /path/to/scfp2022s.zip --replicates /path/to/scf2022rw1s.zip

By default check the packaged aggregates. Add --output PATH to write a new
candidate JSON for review. No microdata or replicate estimates are written.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro._wstats import w_gini, w_top_share
from puremacro.fetch.micro.scf import prepare_replicates, prepare_summary, scf_urls

ROOT = Path(__file__).resolve().parents[2]
PACKAGED = ROOT / "puremacro/models/_observed/wealth_targets.json"
DIGESTS = {
    "t01_pwt110.csv.gz": "c5f6872e35a9f794db3e181317c6729d963678c996e6c3c2e31b630575342bd4",
    "t01_pwt110.meta.json": "dc22f2b13058b22d43b14776d63628343b91fb52f7f2552b9be884e679a4c969",
    "t01_pwt110_dictionary.csv": "a0d33a6656143df2f124ee0b5117863aa968b62fe613d8a819a391b10d2c8ce1",
    "summary": "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79",
    "replicates": "0135b0bcc2858bd326010ef16c1ca6c7c10f55e53c93e4f3b92fd408b342f239",
}
NAMES = ("wealth_gini", "top10_share", "top1_share", "bottom50_share", "nonpositive_share")


def _checked(path: Path, key: str) -> Path:
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != DIGESTS[key]:
        raise ValueError(f"{key} checksum mismatch ({digest}). Check source vintage.")
    return path


def _pwt() -> dict:
    root = ROOT / "curso/data_curso"
    table = "t01_pwt110.csv.gz"
    meta = "t01_pwt110.meta.json"
    dictionary = "t01_pwt110_dictionary.csv"
    metadata = json.loads(_checked(root / meta, meta).read_bytes())
    with _checked(root / dictionary, dictionary).open(encoding="utf8") as fh:
        labels = dict(csv.reader(fh))
    with gzip.open(_checked(root / table, table), "rt", encoding="utf8") as fh:
        row, = [r for r in csv.DictReader(fh) if r["code"] == "USA" and r["year"] == "2022"]
    series = ("cn", "cgdpo", "labsh", "delta", "cgdpe", "rnna", "rgdpna")
    return {
        **{k: metadata[k] for k in ("source", "citation", "license", "doi", "url", "release")},
        "original_dta_sha256": metadata["sha256"],
        "local_sha256": {k: DIGESTS[k] for k in (table, meta, dictionary)},
        "labels": {k: labels[k] for k in series},
        "values": {k: float(row[k]) for k in series},
        "definition": "cn/cgdpo in years. Both use current PPPs in millions of 2021 US dollars. "
                      "Output-side GDP matches the production comparison. "
                      "Alpha = 1 - labsh assumes the residual share accrues to capital. "
                      "Delta is the annual average capital depreciation rate.",
    }


def _moments(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """One row per weight column. Split each weighted mass at Lorenz cutoffs."""
    return np.column_stack((
        w_gini(x, weights),
        w_top_share(x, weights, .10),
        w_top_share(x, weights, .01),
        1 - w_top_share(x, weights, .50),
        weights[x <= 0].sum(axis=0) / weights.sum(axis=0),
    ))


def _audit_point(x: np.ndarray, weights: np.ndarray, point: np.ndarray) -> None:
    """Check the Lorenz implementation by pairwise differences and weight overlap."""
    order = np.argsort(x)
    p = weights[order] / weights.sum()
    x = x[order]
    mean = p @ x
    # Block the exact double sum to keep peak memory bounded.
    difference = 0.
    for i in range(0, len(x), 64):
        block = slice(i, i + 64)
        difference += p[block] @ np.abs(x[block, None] - x) @ p
    start = np.cumsum(p) - p

    def below(q):
        return np.clip(q - start, 0., p) @ x / mean

    expected = [difference / (2 * mean), 1 - below(.90), 1 - below(.99),
                below(.50), p[x <= 0].sum()]
    np.testing.assert_allclose(point, expected, rtol=0, atol=1e-12, equal_nan=False)


def _estimates(groups: list[pd.DataFrame], rw: np.ndarray, floor: bool) -> dict:
    values = [group.networth.to_numpy(dtype=float) for group in groups]
    if floor:
        values = [np.maximum(x, 0) for x in values]
    points = np.vstack([_moments(x, group[["wgt"]].to_numpy(dtype=float))
                        for x, group in zip(values, groups, strict=True)])
    for x, group, point in zip(values, groups, points, strict=True):
        _audit_point(x, group.wgt.to_numpy(dtype=float), point)
    replicates = np.vstack([_moments(values[0], rw[:, i:i+32]) for i in range(0, 999, 32)])
    sampling = np.cov(replicates, rowvar=False, ddof=1)
    between = np.cov(points, rowvar=False, ddof=1)
    total = sampling + (6/5) * between
    return {
        "implicates": points.tolist(),
        "mean": points.mean(axis=0).tolist(),
        "sampling_covariance": sampling.tolist(),
        "between_covariance": between.tolist(),
        "covariance": total.tolist(),
        "standard_errors": np.sqrt(np.diag(total)).tolist(),
    }


def rebuild(summary: Path, replicates: Path) -> dict:
    pwt = _pwt()
    data = prepare_summary(pd.read_stata(
        _checked(summary, "summary"), convert_categoricals=False,
        columns=["yy1", "y1", "wgt", "networth", "asset", "debt"],
    ))
    raw = pd.read_stata(_checked(replicates, "replicates"), convert_categoricals=False)
    if not (data.y1 // 10 == data.yy1).all() or not data.y1.is_unique:
        raise ValueError("inconsistent SCF family and implicate IDs")
    if data.isna().any().any() or not (data.wgt > 0).all():
        raise ValueError("incomplete SCF records or nonpositive family weights")
    np.testing.assert_allclose(data.networth, data.asset - data.debt, rtol=0, atol=1e-6)
    groups = [g.set_index("yy1").sort_index() for _, g in data.groupby("implicate", sort=True)]
    if len(groups[0]) != 4595 or any(not g.index.equals(groups[0].index) for g in groups):
        raise ValueError("expected the same 4595 families in all five implicates")
    np.testing.assert_array_equal(raw.set_index("yy1").sort_index().y1, groups[0].y1)
    rw = prepare_replicates(raw).set_index("yy1").sort_index().to_numpy(dtype=float)
    if rw.shape != (4595, 999) or (rw < 0).any() or not (rw.sum(axis=0) > 0).all():
        raise ValueError("invalid SCF replicate weights")
    scf = {
        "source": "Board of Governors of the Federal Reserve System, "
                  "2022 Survey of Consumer Finances, public summary extract and replicate weights",
        "archives": {k: {"url": url, "sha256": DIGESTS[k]} for k, url in scf_urls(2022).items()},
        "codebook": "https://www.federalreserve.gov/econres/files/codebk2022.txt",
        "families": len(groups[0]),
        "records": len(data),
        "implicates": len(groups),
        "replicates": rw.shape[1],
        "definition": "All SCF families. NETWORTH = ASSET - DEBT, including negatives. "
                      "The public data include Fed edits, disclosure protection and multiple "
                      "imputations. Normalize WGT within each implicate and average the five "
                      "separate statistics. Population Gini and wealth shares use a piecewise "
                      "linear Lorenz curve with fractional weights at cutoffs. "
                      "Nonpositive share counts families with net worth <= 0.",
        "uncertainty": "Sample covariance of 999 estimates on implicate 1 with the Board's "
                       "WT1Br times MMr weights (absent cases get zero), plus 6/5 times the "
                       "sample covariance across the five implicates. Divisors 998 and 4. "
                       "Covers SCF sampling and imputation only.",
    }
    return {
        "country": "USA", "year": 2022,
        "sources": {"pwt": pwt, "scf": scf},
        "scf_moments": list(NAMES),
        "networth": _estimates(groups, rw, False),
        "floor_negative": _estimates(groups, rw, True),
    }


def verify(actual, expected) -> None:
    """Require exact metadata and allow platform rounding of aggregate arrays."""
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("inconsistent receipt keys")
        for key in expected:
            verify(actual[key], expected[key])
    elif isinstance(expected, list) and not isinstance(expected[0], str):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14, equal_nan=False)
    elif actual != expected:
        raise ValueError(f"receipt mismatch {actual!r} vs {expected!r}")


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
    pwt = result["sources"]["pwt"]["values"]
    print("capital_output", pwt["cn"] / pwt["cgdpo"])
    for variant in ("networth", "floor_negative"):
        for i, name in enumerate(NAMES):
            print(variant, name, result[variant]["mean"][i], "SE", result[variant]["standard_errors"][i])


if __name__ == "__main__":
    main()
