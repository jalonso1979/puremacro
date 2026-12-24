"""Fast tests for the notebook build tooling and shared style helpers."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]   # the repository root


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_nbstyle_helpers():
    nb = _load(PROJ / "notebooks" / "_nbstyle.py", "_nbstyle_under_test")
    nb.apply_style()                       # must not raise
    assert len(nb.palette(3)) == 3
    assert len(nb.palette(20)) == 20       # extends beyond the base grays
    assert len(nb.styles(2)) == 2
    assert len(nb.styles(9)) == 9          # cycles beyond the base styles


def test_discover_excludes_underscore():
    bn = _load(PROJ / "tools" / "build_notebooks.py", "build_notebooks_under_test")
    srcs = bn.discover_sources()
    assert all(p.suffix == ".py" for p in srcs)
    assert all(not p.name.startswith("_") for p in srcs)   # _nbstyle.py excluded
    # deterministic build order: sorted by full path (course/ notebooks sort
    # as a block after the top-level ones, so names alone are NOT sorted)
    assert srcs == sorted(srcs)
    assert any(p.parent.name == "course" for p in srcs)    # course/ included


def test_cli_list_runs():
    rc = subprocess.run(
        [sys.executable, str(PROJ / "tools" / "build_notebooks.py"), "--list"],
        cwd=PROJ, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert rc.returncode == 0, rc.stderr


def test_stored_warnings_keep_no_folder(tmp_path):
    bn = _load(PROJ / "tools" / "build_notebooks.py", "build_notebooks_clean")
    lines = [
        "/private/var/folders/ab/T/ipykernel_12/345.py:7: UserWarning: a/b.py:3: is kept\n",
        "  plt.show()\n",
        "C:\\Users\\some one\\Temp\\ipykernel_12\\345.py:8: RuntimeWarning: x\n",
        "ipykernel_12/345.py:9: FutureWarning: y\n",
        "/home/some one/puremacro/dsge/smc.py:10: UserWarning: z\n",
        "Saved in /home/user/figure.png\n",
    ]
    nb = {"cells": [{"cell_type": "code", "source": ["open('/tmp/a.py')"], "outputs": [
        {"output_type": "stream", "name": "stderr", "text": lines},
        {"output_type": "display_data", "data": {"text/plain": ["á"]}}]}], "nbformat": 4}
    path = tmp_path / "n.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    assert bn.clean_stored_text(path) == 4
    new = json.loads(path.read_text(encoding="utf-8"))
    assert new["cells"][0]["outputs"][0]["text"] == [
        "345.py:7: UserWarning: a/b.py:3: is kept\n", lines[1], "345.py:8: RuntimeWarning: x\n",
        "345.py:9: FutureWarning: y\n", "smc.py:10: UserWarning: z\n", lines[5]]
    new["cells"][0]["outputs"][0]["text"] = lines
    assert new == nb                       # nothing else changed
    before = path.read_bytes()
    assert bn.clean_stored_text(path) == 0
    assert path.read_bytes() == before


def test_committed_notebooks_store_no_folder_of_the_computer_that_ran_them():
    bn = _load(PROJ / "tools" / "build_notebooks.py", "build_notebooks_committed")
    for source in bn.discover_sources("all"):
        path = source.with_suffix(".ipynb")
        if path.exists():
            for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
                for out in cell.get("outputs", []):
                    text = "".join(out.get("text", []))
                    assert not bn._WARNING_FOLDER.search(text), (path.name, text[:200])
