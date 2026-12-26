"""Audit the Figure 4 t statistic using the Python standard library only.

Run from a checkout with Python 3.11+. Optionally supply --archive DataSet.zip
to verify the authors' actual display command without executing RATS.
The exit code follows the literal published comparison (currently 1).
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, localcontext
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


DATA = Path(__file__).resolve().parents[2] / "puremacro" / "replication" / "data"
METADATA_SHA256 = "06cf9cffee4213684b0abd9d05a158e00e880cc6260cfab632cf6a2793ee13d7"


def verified(content: bytes, expected: str) -> bytes:
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("RR2010 source checksum mismatch")
    return content


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def remove_projection(x, direction):
    scale = dot(x, direction) / dot(direction, direction)
    return [a - scale * b for a, b in zip(x, direction, strict=True)]


def fit(rows):
    """Estimate the cumulative coefficient directly by partial regression."""
    # Replace lags 1..10 by their differences from the current shock.
    # The current shock's coefficient is then b0 + ... + b10. The last
    # two lags remain separate controls, exactly as in the original design.
    taxes = [100 * (Decimal(r["defic"]) / Decimal(r["nomgdp"])
                    + Decimal(r["longr"]) / Decimal(r["nomgdp"])) for r in rows]
    log_gdp = [Decimal(r["gdp"]).ln() for r in rows]
    periods = range(12, len(rows))
    x = taxes[12:]
    y = [100 * (log_gdp[t] - log_gdp[t - 1]) for t in periods]
    controls = [[Decimal(1)] * len(x)]
    for lag in range(1, 13):
        controls.append([taxes[t - lag] - (taxes[t] if lag <= 10 else 0) for t in periods])
    # Modified Gram-Schmidt on the nuisance regressors gives the residual
    # variation in x and y. Inference uses df from the full regression.
    for i, direction in enumerate(controls):
        x = remove_projection(x, direction)
        y = remove_projection(y, direction)
        for j in range(i + 1, len(controls)):
            controls[j] = remove_projection(controls[j], direction)
    df = len(x) - len(controls) - 1
    coefficient = dot(x, y) / dot(x, x)
    residuals = remove_projection(y, x)
    se = (dot(residuals, residuals) / df / dot(x, x)).sqrt()
    return coefficient, se, coefficient / se, len(x), df


def audit(archive: Path | None = None):
    metadata = json.loads(verified((DATA / "rr2010_original_metadata.json").read_bytes(),
                                   METADATA_SHA256))
    contents = verified((DATA / "rr2010_original.csv").read_bytes(), metadata["csv_sha256"])
    rows = list(csv.DictReader(io.StringIO(contents.decode("utf-8"))))
    source = None
    if archive is not None:
        payload = verified(archive.read_bytes(), metadata["archive_sha256"])
        with ZipFile(io.BytesIO(payload)) as z:
            program = verified(z.read(metadata["program_member"]), metadata["program_sha256"])
        command = program.splitlines()[46].strip().decode("ascii")
        if command != "DISPLAY H %SUMLC SERROR %CDSTAT":
            raise ValueError("Unrecognized RATS output format")
        source = {"archive_sha256": metadata["archive_sha256"],
                  "program_sha256": metadata["program_sha256"],
                  "program_member": metadata["program_member"], "line": 47, "command": command}
    with localcontext() as context:
        context.prec = 80
        coefficient, se, t, n, df = fit(rows)
        targets = metadata["published_targets"]
        gap = abs(t - Decimal(str(targets["t_statistic"])))
        tolerance = Decimal(str(targets["rounding_half_width"]))
        return {"method": "Partial regression with transformed tax lags, conventional OLS",
                "precision": context.prec, "csv_sha256": metadata["csv_sha256"],
                "nobs": n, "df_resid": df, "response_h10": str(coefficient),
                "se_h10": str(se), "t_h10": str(t), "published_t": targets["t_statistic"],
                "tolerance": str(tolerance), "excess": str(max(Decimal(0), gap - tolerance)),
                "published_t_passed": gap <= tolerance, "verified_program": source}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    result = audit(parser.parse_args().archive)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["published_t_passed"] else 1)
