"""Rebuild and check the December 18, 2026 San Francisco Fed event snapshot.

Download the two links in usmpd_sources.json to RAW and run
python tools/reference_validation/observed_usmpd.py RAW [--out OUTPUT].
Checks the authenticated downloads and the published factors before writing.
Requires pandas, NumPy and openpyxl. Use --record only for an audited new vintage.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

PACKAGED = Path(__file__).resolve().parents[2] / "puremacro/hfi/_observed"
PAGE = "https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/"
FILES = ("USMPD.xlsx", "monetary-policy-surprises.zip")
WINDOWS = {
    "statement": ("Statements", "STMT"),
    "conference": ("Press Conferences", "PC"),
    "combined": ("Monetary Events", "ME"),
    "minutes": ("Minutes", "MIN"),
}


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reconstruct(frame, yields, minutes):
    # Acosta et al. (2025), as implemented in the SF Fed's mps.R.
    columns = ["MP2", "ED2", "ED3", "ED4"]
    if not minutes:
        columns.insert(0, "MP1")
    x = frame[columns]
    if not np.isfinite(x.to_numpy()).all() or not (x.std() > 0).all():
        raise ValueError("incomplete or constant futures changes")
    standardized = (x - x.mean()) / x.std()
    # Regression scale cancels both sign and normalization of the first component.
    pc = np.linalg.svd(standardized.to_numpy(), full_matrices=False)[0][:, 0]
    change = yields.reindex(frame.index)
    mask = change.notna().to_numpy()
    design = np.column_stack((np.ones(len(pc)), pc))
    if mask.sum() < 3 or np.linalg.matrix_rank(design[mask]) < 2:
        raise ValueError("not enough one-year yield changes to normalize this window")
    beta = np.linalg.lstsq(design[mask], change.to_numpy()[mask], rcond=None)[0][1]
    return pc * beta, frame.index[~mask].strftime("%Y-%m-%d").tolist()


def rebuild(raw: Path, expected: dict | None):
    workbook, archive = [(raw / name).read_bytes() for name in FILES]
    hashes = {n: _hash(b) for n, b in zip(FILES, (workbook, archive))}
    if expected is not None and hashes != expected["raw_sha256"]:
        raise ValueError("different USMPD vintage or altered files")
    with ZipFile(io.BytesIO(archive)) as z:
        def table(member):
            # Parse decimal text directly so both pandas 2 and 3 round trip the
            # published factors even when their CSV parser defaults differ.
            data = pd.read_csv(io.BytesIO(z.read(member)), dtype=str).set_index("Date")
            data.index = pd.to_datetime(data.index, format="%Y-%m-%d")
            data = data.astype(float)
            if not data.index.is_unique or not data.index.is_monotonic_increasing:
                raise ValueError(f"invalid calendar in {member}")
            return data

        dy = table("y1.csv").SVENY01.diff()
        meetings = table("mps.csv")
        minutes = table("mps_minutes.csv")
    pieces, diagnostics = [], {}
    with pd.ExcelFile(io.BytesIO(workbook)) as book:
        for name, (sheet, label) in WINDOWS.items():
            data = pd.read_excel(book, sheet_name=sheet).set_index("Date")
            if name == "minutes":
                data = data[data.index.year >= 2005]
            published = (minutes if name == "minutes" else meetings)[label].dropna()
            if (not data.index.equals(published.index)
                    or not data.index.equals(pd.DatetimeIndex(data.date_time.dt.normalize()))
                    or not np.isfinite(published).all()):
                raise ValueError(f"{sheet} event dates or surprises do not match")
            rebuilt, missing = _reconstruct(data, dy, name == "minutes")
            np.testing.assert_allclose(rebuilt, published, atol=1e-12, rtol=0)
            diagnostics[name] = dict(count=len(data), first=str(data.index[0].date()),
                                     last=str(data.index[-1].date()),
                                     missing_normalization_dates=missing,
                                     missing_equity=int(data.SP500.isna().sum()),
                                     flat_equity=int((data.SP500 == 0).sum()))
            print(name, len(data), "max error (pp)", abs(rebuilt - published).max())
            if name in ("combined", "statement"):
                if not data.Unscheduled.isin([0, 1]).all():
                    raise ValueError("missing meeting schedule indicator")
                unscheduled = data.Unscheduled
            elif name == "conference":
                unscheduled = schedule.loc[data.index]
            else:
                unscheduled = pd.Series(pd.NA, index=data.index, dtype="Int64")
            if name == "statement":
                schedule = unscheduled
            if name == "combined" and not schedule.equals(unscheduled):
                raise ValueError("meeting schedule flags disagree")
            pieces.append(pd.DataFrame(dict(
                window=name, surprise_pp=published, unscheduled=unscheduled.astype("Int64"),
                sp500_sign=np.sign(data.SP500).astype("Int64"),
            )))
    csv = pd.concat(pieces).to_csv(index_label="date", lineterminator="\n",
                                   float_format="%.17g").encode()
    metadata = {
        "provider": "Federal Reserve Bank of San Francisco, U.S. Monetary Policy Event-Study Database",
        "page": PAGE, "vintage": "2026-12-18",
        "paper": "https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf",
        "urls": ["https://www.frbsf.org/wp-content/uploads/" + f + "?2026-12-18=" for f in FILES],
        "raw_sha256": hashes, "csv_sha256": _hash(csv), "windows": diagnostics,
        "units": "percentage points, scaled by one-year yield changes as in mps.R",
        "method": "Published mps.csv and mps_minutes.csv, matched to same-window equity signs. "
                  "Absent yield dates excluded only in slope normalization. Full-vintage factors.",
    }
    return csv, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and args.out is None:
        parser.error("supply --out to record")
    manifest = "usmpd_sources.json"
    expected = None if args.record else json.loads((PACKAGED / manifest).read_bytes())
    csv, meta = rebuild(args.raw, expected)
    if expected is not None:
        if meta != expected or csv != (PACKAGED / "usmpd.csv").read_bytes():
            raise ValueError("rebuilt events differ from packaged snapshot")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "usmpd.csv").write_bytes(csv)
        (args.out / manifest).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
