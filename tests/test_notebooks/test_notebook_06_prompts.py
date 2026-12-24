"""The closing prompts of notebook 06 ask for two edits; both must run to the end."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"


@pytest.mark.parametrize("old, new", [
    ("restrictions = {0: [-1, -1, +1]}", "restrictions = {0: [-1, -1, -1]}"),
    ("order = [2, 0, 1]", "order = [0, 1, 2]"),
])
@pytest.mark.parametrize("name", ["06_svar_identification.py", "06_svar_identification_es.py"])
def test_the_prompts_run(monkeypatch, name, old, new):
    monkeypatch.chdir(NOTEBOOKS)
    monkeypatch.syspath_prepend(str(NOTEBOOKS))
    source = Path(name).read_text(encoding="utf-8")
    assert source.count(old) == 1
    with plt.rc_context():
        try:
            exec(compile(source.replace(old, new), name, "exec"), {"__name__": "notebook"})
        finally:
            plt.close("all")
