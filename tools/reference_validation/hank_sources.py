"""Resolve exact sources for HANK experiments predating preference warm starts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MODEL = Path("puremacro/models/one_asset_hank.py")
_ARCHIVE_DIR = _ROOT / "tests/fixtures/hank_nonlinear_continuation/sources"
_ARCHIVE = _ARCHIVE_DIR / (_MODEL.as_posix() + ".txt")
_ORIGINAL = "504ce484ca9fe2a4f7086c0b44ad36498a790e580ca70ad33c3ab09bde9d7a23"

# Keep archived runs bound to their original generators. The live solvers
# have since added multi-state household hooks, explicit NumPy masks and
# sparse Newton blocks. Verify *both* files without rewriting old records.
_VERIFIED_ARCHIVES: dict[tuple[Path, str], str] = {
    (
        Path("puremacro/dsge/stacked_newton.py"),
        "27bbca2e3172eac23a9741a6bc78d73e1a44c10f0ce97ab839058b6e1a64c814",
    ): "58261f2bc38c91894c69cbdc66a0043eb7d302555b8113856166e748cca1e89f",
    (
        Path("puremacro/models/hank_sequence_space.py"),
        "f88b01f0b040105598f9e0456327d4f6e01c1d40cd49ed72873a49d8eb391a86",
    ): "61a470f7c7537740ad31a45d8c114221f2df527a5ed02573303f42aa57cc0c19",
    (
        Path("puremacro/models/hank_two_asset_equilibrium.py"),
        "5e1b106e135064ffffb78dc4895e3e6ff5cb1c81d770df4517084bba34c4b42c",
    ): "8cca3c43108cc61a82175856dae6b61d7ffbdb6ac8c41aebc3b2200c4d45dd45",
}


def hank_source(path: Path, expected: str) -> Path:
    """Bind historical measurements to their generator and check the live solver.

    Several records are themselves hashed by downstream experiments. Keep
    their bytes intact. For the one-asset study, also check that only
    the opt-in calibration entry point changed.
    """
    for (rel_path, orig_sha), live_sha in _VERIFIED_ARCHIVES.items():
        if path == _ROOT / rel_path and expected == orig_sha:
            if hashlib.sha256(path.read_bytes()).hexdigest() != live_sha:
                raise ValueError(f"live HANK source {rel_path} differs from verified revision")
            archived = _ARCHIVE_DIR / (rel_path.as_posix() + ".txt")
            if hashlib.sha256(archived.read_bytes()).hexdigest() != orig_sha:
                raise ValueError(f"archived HANK snapshot {archived} does not match {orig_sha}")
            return archived
    if path != _ROOT / _MODEL or expected != _ORIGINAL:
        return path
    live = path.read_bytes()
    manifest = Path(__file__).with_name("hank_identification") / "evidence/manifest.json"
    if hashlib.sha256(live).hexdigest() != json.loads(manifest.read_text())["solver_hash"]:
        raise ValueError("live HANK source differs from the identification study")

    def outside_calibration(source):
        left = source.index(b"def calibrate_one_asset_hank(")
        right = source.index(b"def _household_jacobians(")
        return source[:left], source[right:]

    if outside_calibration(live) != outside_calibration(_ARCHIVE.read_bytes()):
        raise ValueError("HANK source changed outside calibration")
    return _ARCHIVE
