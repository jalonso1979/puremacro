"""The course data builder accepts either a flat cache or a configured split archive."""

from pathlib import Path
from runpy import run_path

import pytest


def test_klems_archive_and_precedence(tmp_path, monkeypatch):
    namespace = run_path(
        str(Path(__file__).resolve().parents[1] / "curso/scripts/construir_panel_korv.py")
    )
    resolve = namespace["_directorio_klems"]
    monkeypatch.setitem(resolve.__globals__, "DATA", tmp_path)
    staging = tmp_path / "stage"
    staging.mkdir()
    monkeypatch.setenv("MAV_KLEMS_ROOT", str(tmp_path))
    monkeypatch.delenv("MAV_KLEMS_CACHE", raising=False)
    with pytest.raises(FileNotFoundError):
        resolve(None, staging)
    flat = tmp_path / "flat"
    flat.mkdir()
    for name in namespace["ARCHIVOS"]:
        src = (
            tmp_path
            / ("LaborMarkets" if name == "labour_accounts.csv" else "MacroAccounts")
            / "euklems"
            / name
        )
        src.parent.mkdir(exist_ok=True, parents=True)
        src.write_text(name)
        (flat / name).write_text(name)
    assert resolve(None, staging) == staging
    assert all((staging / name).read_text() == name for name in namespace["ARCHIVOS"])
    monkeypatch.setenv("MAV_KLEMS_CACHE", str(flat))
    assert resolve(None, staging) == flat.resolve()
    with pytest.raises(FileNotFoundError):
        resolve(str(tmp_path / "missing"), staging)
