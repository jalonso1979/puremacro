"""Rebuild the direct-response SCF quintiles from local Federal Reserve files.

Run with --raw DIR to verify the packaged table and receipt. Add --out DIR
for a verified copy. Only use --record --out DIR after auditing new inputs.
No household records are written to disk.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

PACKAGED = Path(__file__).resolve().parents[2] / "puremacro/models/_observed"
BASE = "https://www.federalreserve.gov/econres/files/"
YEARS = range(2004, 2023, 3)
PER_YEAR = {1: 365, 2: 52, 3: 26, 4: 12, 5: 4, 6: 1, 11: 2, 31: 24}
BALANCES = (3506, 3510, 3514, 3518, 3522, 3526, 3529)
ITEMS = (3024, 3025, 3501, 3504, 6695, 8446, *BALANCES)
FIELDS = [f"{tag}{number}" for number in ITEMS for tag in "XJ"]
COLUMNS = ["YY1", "Y1", "X42001", *FIELDS]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_wave(data: bytes, *, columns: list[str] | None = None) -> tuple[pd.DataFrame, str]:
    with ZipFile(io.BytesIO(data)) as archive:
        (member,) = [name for name in archive.namelist() if name.lower().endswith(".dta")]
        with archive.open(member) as stream:
            with pd.read_stata(stream, iterator=True, convert_categoricals=False) as reader:
                names = {name.upper(): name for name in reader.variable_labels()}
                frame = reader.read(columns=[names[key] for key in (COLUMNS if columns is None else columns)])
    frame.columns = frame.columns.str.upper()
    return frame.sort_values("Y1").reset_index(drop=True), member


def select(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Restrict to complete, stable direct reports. Count each YY1 once."""
    ids = frame.YY1.to_numpy(dtype=float).reshape(-1, 5)
    cases = frame.Y1.to_numpy(dtype=float).reshape(-1, 5)
    if (
        not np.isfinite(ids).all()
        or not (ids == ids[:, :1]).all()
        or not (np.diff(ids[:, 0]) > 0).all()
        or not (cases == 10 * ids + np.arange(1, 6)).all()
    ):
        raise ValueError("Expected one complete set of five implicates per family.")
    weights = frame.X42001.to_numpy(dtype=float).reshape(-1, 5)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Expected strictly positive, finite SCF weights.")
    w = weights.mean(axis=1)  # X42001 is implicate-specific.
    total_weight = w.sum()
    keep = np.ones(len(w), dtype=bool)
    stages = []

    def require(stage, condition):
        before = int(keep.sum())
        keep[:] &= np.asarray(condition, dtype=bool)
        stages.append(
            dict(
                stage=stage,
                excluded=before - int(keep.sum()),
                retained=int(keep.sum()),
                retained_weight=round(float(w[keep].sum() / total_weight), 12),
            )
        )

    # Evaluate each block on all copies before requiring exact agreement.
    def every(condition):
        return np.asarray(condition).reshape(-1, 5).all(axis=1)

    food = frame.X3024
    freq = frame.X3025
    require("food_original", every((frame.J3024 == 0) & (frame.J3025 == 0)))
    require(
        "food_annualizable",
        every(((food > 0) & freq.isin(PER_YEAR)) | ((food == -1) & (freq == -1))),
    )
    holder = frame.X3501 == 1
    nonholder = frame.X3501 == 5
    require("checking_status", every((frame.J3501 == 0) & (holder | nonholder)))
    count = frame.X3504
    reported = (frame.J3504 == 0) & (frame.J6695 == 0) & count.isin(range(1, 11))
    absent = (frame.J3504 == 1) & (frame.J6695 == 1) & (count == 0)
    require(
        "checking_counts",
        every((frame.X6695 == count) & ((holder & reported) | (nonholder & absent))),
    )
    require("complete_grid", every((frame.X8446 == 0) & (frame.J8446 == 1)))
    checking = np.zeros(len(frame))
    complete = np.ones(len(frame), dtype=bool)
    # Slot seven is the total of all remaining balances, not one account.
    for position, code in enumerate(BALANCES, 1):
        amount, flag = frame[f"X{code}"], frame[f"J{code}"]
        valid = (flag == 0) & ((amount > 0) | (amount == -1))
        skipped = (flag == 1) & (amount == 0)
        complete &= np.where(count >= position, valid, skipped)
        checking += np.where(amount > 0, amount, 0.0)
    require("checking_balances", every(complete))
    values = frame[FIELDS].to_numpy(dtype=float).reshape(-1, 5, len(FIELDS))
    require(
        "identical_responses", (np.isfinite(values) & (values == values[:, :1])).all(axis=(1, 2))
    )
    if not keep.any():
        raise ValueError("No families meet the direct-report requirements.")
    annual = np.where(food == -1, 0.0, food * freq.map(PER_YEAR))
    sample = pd.DataFrame(
        dict(household=ids[:, 0], weight=w, checking=checking[::5], food=annual[::5])
    ).loc[keep]
    diagnostics = dict(
        households=len(w),
        retained=len(sample),
        stages=stages,
        nonholders=int(nonholder.to_numpy()[::5][keep].sum()),
        seven_or_more=int((count.to_numpy()[::5][keep] >= 7).sum()),
        zero_food=int((sample.food == 0).sum()),
        zero_checking=int((sample.checking == 0).sum()),
    )
    return sample, diagnostics


def quintile_weights(w: np.ndarray, balances: np.ndarray) -> np.ndarray:
    """Split each family weight across quintiles, pooling exact balance ties."""
    _, index = np.unique(balances, return_inverse=True)
    pooled = np.bincount(index, weights=w)
    cumulative = np.r_[0.0, pooled.cumsum()]
    edges = np.linspace(0.0, cumulative[-1], 6)
    lower = np.maximum(cumulative[:-1, None], edges[:-1])
    upper = np.minimum(cumulative[1:, None], edges[1:])
    fractions = np.maximum(upper - lower, 0.0) / pooled[:, None]
    return w[:, None] * fractions[index]


def quintiles(year: int, sample: pd.DataFrame, info: dict) -> list[dict]:
    """Allocate each balance tie proportionally across overlapping weights."""
    w, food, checking = sample[["weight", "food", "checking"]].to_numpy(dtype=float).T
    assigned = quintile_weights(w, checking)
    size = assigned.sum(axis=0)
    mass = size / w.sum()
    kish = size**2 / (assigned**2).sum(axis=0)
    np.testing.assert_allclose(assigned.sum(axis=1), w, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(mass, 0.2, rtol=0, atol=1e-12)

    def summarize(values):
        total = (w * values).sum()
        if not np.isfinite(total) or total <= 0 or (values < 0).any():
            raise ValueError(f"{year}: require nonnegative amounts with positive total.")
        sums = (assigned * values[:, None]).sum(axis=0)
        shares = sums / total
        np.testing.assert_allclose(shares.sum(), 1.0, rtol=0, atol=1e-11)
        return shares, sums / size

    food_share, mean_food = summarize(food)
    checking_share, mean_checking = summarize(checking)
    if (np.diff(checking_share) < -1e-12).any():
        raise ValueError("Inconsistent checking ranks.")
    return [
        dict(
            year=year,
            quintile=i + 1,
            mass=mass[i],
            food_share=food_share[i],
            checking_share=checking_share[i],
            effective_n=kish[i],
            mean_food=mean_food[i],
            mean_checking=mean_checking[i],
            households=info["households"],
            retained=len(w),
            retained_weight=info["stages"][-1]["retained_weight"],
            zero_checking_share=w[checking == 0].sum() / w.sum(),
        )
        for i in range(5)
    ]


def check_incidence(year: int, sample: pd.DataFrame, groups: list[dict]) -> None:
    """Cross-check fractional ties via PureMacro with reversed input order."""
    from puremacro.models.incidence import household_consumption_shares

    data = sample.assign(period=pd.Period(str(year), freq="Y"), balances=sample.checking)
    for item, share in (("food", "food_share"), ("balances", "checking_share")):
        result = household_consumption_shares(data.iloc[::-1], assets="checking", consumption=item)
        for actual, column in [
            (result.mass, "mass"),
            (result.shares, share),
            (result.effective_n, "effective_n"),
        ]:
            np.testing.assert_allclose(
                actual.iloc[0].to_numpy(), [row[column] for row in groups], atol=1e-12, rtol=1e-10
            )


def rebuild(raw: Path, expected: dict | None, validate: bool = False) -> tuple[bytes, bytes]:
    waves, rows = [], []
    for year in YEARS:
        archive, codebook = f"scf{year}s.zip", f"codebk{year}.txt"
        data = (raw / archive).read_bytes()
        wave = dict(
            year=year,
            archive=archive,
            archive_url=BASE + archive,
            archive_sha256=sha256(data),
            codebook=codebook,
            codebook_url=BASE + codebook,
            codebook_sha256=sha256((raw / codebook).read_bytes()),
        )
        if expected is not None:
            known = expected["waves"][len(waves)]
            if any(value != known[key] for key, value in wave.items()):
                raise ValueError(f"{year}: input source or SHA-256 mismatch.")
        frame, member = read_wave(data)
        sample, info = select(frame)
        groups = quintiles(year, sample, info)
        if validate:
            check_incidence(year, sample, groups)
        rows.extend(groups)
        waves.append(dict(**wave, member=member, **info))

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: format(value, ".12g") if isinstance(value, (float, np.floating)) else value
                for key, value in row.items()
            }
        )
    table = buffer.getvalue().encode("utf-8")
    manifest = {
        "survey": "Federal Reserve Board, Survey of Consumer Finances, public full Stata files",
        "csv_sha256": sha256(table),
        "columns": COLUMNS,
        "rules": {
            "unit": "One family per YY1 per year. Require Y1 = 10*YY1 + 1 through 5.",
            "weight": "Mean of five finite positive X42001 weights per family.",
            "food_original": "J3024=J3025=0 for food at home and its frequency.",
            "food_annualizable": "Positive X3024 times multiplier for X3025, or both -1 for zero.",
            "frequency_multipliers": {str(k): v for k, v in PER_YEAR.items()},
            "checking_status": "J3501=0. X3501=1 holder or 5 nonholder.",
            "checking_counts": "X3504=X6695. Holder count 1..10 with both J=0. Nonholder both X=0 and J=1.",
            "complete_grid": "X8446=0 and J8446=1, no early grid exit.",
            "checking_balances": "Sum X3506/3510/3514/3518/3522/3526 plus remaining total X3529 for count >=7. Each applicable X>0 or -1 (nothing) with J=0. Each unused slot X=0 with J=1.",
            "identical_responses": "All rules in every implicate and all selected X/J items finite and identical across five, except weights.",
            "rank": "Ascending gross checking within each wave. Split exact ties in proportion to weighted rank overlap.",
            "diagnostics": "Retained weight relative to all surveyed families. Zero checking share relative to retained weight. Kish effective n uses fractional family weights per quintile.",
        },
        "waves": waves,
    }
    receipt = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return table, receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record audited sources without checking existing hashes.",
    )
    parser.add_argument(
        "--check-incidence",
        action="store_true",
        help="Validate against PureMacro in the active environment.",
    )
    args = parser.parse_args()
    if args.record and args.out is None:
        parser.error("--record requires --out")
    receipt_name = "scf_sources.json"
    expected = None if args.record else json.loads((PACKAGED / receipt_name).read_bytes())
    table, receipt = rebuild(args.raw, expected, args.check_incidence)
    if expected is not None:
        if (
            receipt != (PACKAGED / receipt_name).read_bytes()
            or table != (PACKAGED / "scf.csv").read_bytes()
        ):
            raise ValueError("Packaged SCF aggregates or receipt differ from the rebuild.")
    if args.out is not None:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "scf.csv").write_bytes(table)
        (args.out / receipt_name).write_bytes(receipt)
    print(f"SCF {len(YEARS)} waves, scf.csv SHA-256 {sha256(table)}")


if __name__ == "__main__":
    main()
