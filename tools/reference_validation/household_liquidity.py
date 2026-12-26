"""Verify or rebuild same-family SCF liquidity comparisons from public full files.

Run python tools/reference_validation/household_liquidity.py --raw RAW_DIR
at the checkout root. Only aggregate tables and source receipts can be written.
The review-only --record option still enforces the existing SCF input hashes.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import observed_scf as scf
else:
    import observed_scf as scf


AMOUNTS = tuple(range(3730, 3761, 6))
TYPES = tuple(range(3732, 3763, 6))
DEPOSITS = (1, 4, 6, 12)
ITEMS = (3727, 3728, 6755, 8473, 3765, *AMOUNTS, *TYPES, 3719, 3721)
EXTRA = [f"{tag}{number}" for number in ITEMS for tag in "XJ"]
TABLE, RECEIPT = "liquidity.csv", "liquidity_sources.json"


def select_balances(frame: pd.DataFrame, sample: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Extend the strict food and checking screen to savings accounts and CDs."""
    weights = frame.X42001.to_numpy(dtype=float).reshape(-1, 5).mean(axis=1)
    if not np.array_equal(frame.YY1.to_numpy()[::5][sample.index], sample.household):
        raise ValueError("Checking sample and extra fields are misaligned.")
    keep = np.isin(np.arange(len(weights)), sample.index)
    stages = []

    def require(stage, condition):
        before = int(keep.sum())
        keep[:] &= np.asarray(condition, dtype=bool).reshape(-1, 5).all(axis=1)
        stages.append(dict(
            stage=stage,
            excluded=before - int(keep.sum()),
            retained=int(keep.sum()),
            retained_weight=round(float(weights[keep].sum() / weights.sum()), 12),
        ))

    def skipped(code):
        return (frame[f"J{code}"] == 1) & (frame[f"X{code}"] == 0)

    count = frame.X3728
    holder = frame.X3727 == 1
    absent = frame.X3727 == 5
    require("savings_status", (frame.J3727 == 0) & (holder | absent))
    reported = (frame.J3728 == 0) & (frame.J6755 == 0) & (count == frame.X6755)
    require("savings_counts", (holder & reported & count.isin(range(1, 11)))
            | (absent & skipped(3728) & skipped(6755)))
    # The seventh slot pools balances without distinguishing account types.
    require("at_most_six", count <= 6)
    require("full_grid", skipped(8473) & skipped(3765))
    savings = np.zeros(len(frame))
    complete = np.ones(len(frame), dtype=bool)
    for position, (amount, kind) in enumerate(zip(AMOUNTS, TYPES), 1):
        balance = frame[f"X{amount}"]
        code = frame[f"X{kind}"]
        direct = ((frame[f"J{amount}"] == 0) & ((balance > 0) | (balance == -1))
                  & (frame[f"J{kind}"] == 0) & ((code > 0) | (code == -7)))
        active = count >= position
        complete &= np.where(active, direct, skipped(amount) & skipped(kind))
        savings += np.where(active & code.isin(DEPOSITS) & (balance > 0), balance, 0.)
    require("savings_types_and_amounts", complete)
    cd = frame.X3721
    require("cd_status_and_total", (frame.J3719 == 0) & (
        ((frame.X3719 == 1) & (frame.J3721 == 0) & (cd > 0))
        | ((frame.X3719 == 5) & skipped(3721))
    ))
    raw = frame[EXTRA].to_numpy(dtype=float).reshape(-1, 5, len(EXTRA))
    require("identical_across_copies", (np.isfinite(raw) & (raw == raw[:, :1])).all(axis=2))
    if not keep.any():
        raise ValueError("No families meet the expanded direct-response screen.")
    target = sample.loc[np.flatnonzero(keep)].copy()
    target["deposits"] = target.checking + savings[::5][keep]
    target["deposits_cd"] = target.deposits + cd.to_numpy(dtype=float)[::5][keep]
    return target, stages


def compare(year: int, target: pd.DataFrame, info: dict, check: bool) -> list[dict]:
    """Compute shares and per-quintile bounds on same-family rank overlap."""
    w = target.weight.to_numpy()
    base = scf.quintile_weights(w, target.checking.to_numpy())
    size = base.sum(axis=0)
    rows = []
    for measure in ("checking", "deposits", "deposits_cd"):
        ranked = target.assign(checking=target[measure])
        groups = scf.quintiles(year, ranked, info)
        if check:
            scf.check_incidence(year, ranked, groups)
        other = scf.quintile_weights(w, target[measure].to_numpy())
        # No cross-sectional identity is observed within a split tie.
        # A family's contribution to a shared cell lies between the Frechet
        # bounds for its two assigned weights. The baseline is identical.
        lower = np.maximum(0., base + other - w[:, None]).sum(axis=0) / size
        upper = np.minimum(base, other).sum(axis=0) / size
        if measure == "checking":
            lower = np.ones(5)
        if (lower < -1e-10).any() or (upper > 1 + 1e-10).any() or (lower > upper + 1e-10).any():
            raise ValueError("Inconsistent quintile overlap.")
        for index, group in enumerate(groups):
            rows.append(dict(
                year=year, measure=measure, quintile=index + 1,
                mass=group["mass"], food_share=group["food_share"],
                balance_share=group["checking_share"], mean_food=group["mean_food"],
                mean_balance=group["mean_checking"], effective_n=group["effective_n"],
                households=group["households"], checking_sample=info["checking_sample"],
                retained=group["retained"], retained_weight=group["retained_weight"],
                zero_balance_share=group["zero_checking_share"],
                overlap_lower=lower[index], overlap_upper=upper[index],
            ))
    return rows


def rebuild(raw: Path, *, check: bool = False) -> tuple[bytes, bytes]:
    baseline = (scf.PACKAGED / "scf_sources.json").read_bytes()
    original = json.loads(baseline)
    rows, waves = [], []
    for year, source in zip(scf.YEARS, original["waves"], strict=True):
        if source["year"] != year:
            raise ValueError("Unexpected SCF year.")
        archive = (raw / source["archive"]).read_bytes()
        codebook = (raw / source["codebook"]).read_bytes()
        if (scf.sha256(archive) != source["archive_sha256"]
                or scf.sha256(codebook) != source["codebook_sha256"]):
            raise ValueError(f"{year}: SCF input SHA-256 mismatch.")
        frame, member = scf.read_wave(archive, columns=[*scf.COLUMNS, *EXTRA])
        sample, info = scf.select(frame)
        if member != source["member"] or any(v != source[k] for k, v in info.items()):
            raise ValueError(f"{year}: original checking screen failed to reproduce.")
        target, stages = select_balances(frame, sample)
        info.update(checking_sample=len(sample), stages=stages)
        rows.extend(compare(year, target, info, check))
        waves.append(dict(
            year=year, archive_url=source["archive_url"], archive_sha256=source["archive_sha256"],
            codebook_url=source["codebook_url"], codebook_sha256=source["codebook_sha256"],
            checking_sample=len(sample), stages=stages,
        ))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    table = buffer.getvalue().encode()
    source = dict(
        survey=original["survey"], csv_sha256=scf.sha256(table),
        scf_sources_sha256=scf.sha256(baseline), extra_columns=EXTRA,
        measures={
            "checking": "Original checking calculation restricted to the common sample.",
            "deposits": "Checking plus savings grid types 1, 4, 6, 12. Public categories pool some other accounts.",
            "deposits_cd": "Deposits plus the total from the CD question X3721.",
        },
        requirements=[
            "Start from the directly reported food and checking screen in scf_sources.json.",
            "X3727=1 with X3728=X6755 between 1 and 6, or X3727=5 with both counts inapplicable.",
            "X8473 and X3765 must be inapplicable. No early exit or pooled untyped total.",
            "For each savings slot require a type and balance (positive or -1 for nothing), or both inapplicable.",
            "X3719=1 with positive total X3721 or X3719=5 with X3721 inapplicable.",
            "All applicable J=0. Inapplicable X=0 with J=1. Require agreement in all five copies.",
            "Weighted quintiles pool exact balance ties. Overlap is relative to the checking quintile.",
        ],
        waves=waves,
    )
    return table, (json.dumps(source, indent=2) + "\n").encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--record", type=Path, help="Write a new audited table and receipt.")
    parser.add_argument("--check-incidence", action="store_true")
    args = parser.parse_args()
    table, receipt = rebuild(args.raw, check=args.check_incidence)
    for filename, data in [(TABLE, table), (RECEIPT, receipt)]:
        if args.record:
            args.record.mkdir(exist_ok=True, parents=True)
            (args.record / filename).write_bytes(data)
        elif (scf.PACKAGED / filename).read_bytes() != data:
            raise ValueError(f"Packaged {filename} differs from rebuild.")
    print(f"Verified {len(scf.YEARS)} waves, {TABLE} SHA-256 {scf.sha256(table)}")


if __name__ == "__main__":
    main()
