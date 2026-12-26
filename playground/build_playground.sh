#!/usr/bin/env bash
# Build the puremacro JupyterLite browser playground into playground/dist/.
# Run from the puremacro project root:  bash playground/build_playground.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # puremacro project root
PG="$ROOT/playground"
cd "$ROOT"

echo "==> 1/5 build the clean-room wheel"
# Build into wheels/ (NOT pypi/): JupyterLite auto-indexes <lite_dir>/pypi/, so
# placing the wheel there AND listing it in PipliteAddon.piplite_urls would
# register it twice and abort the build ("two tasks, common target"). wheels/ is
# referenced only by the explicit piplite_urls in jupyter_lite_config.json.
#
# Always build from an isolated clean-room staging directory rather than the
# live working tree: setuptools otherwise seeds wheels/sdists from a stale
# puremacro.egg-info/SOURCES.txt or uncommitted puremacro/examples/output/*.png
# artifacts (which once produced a 29 MB polluted wheel).
rm -rf "$PG/wheels"; mkdir -p "$PG/wheels"
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/puremacro-playground-stage.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

python - "$ROOT" "$STAGE_DIR" <<'PY'
import pathlib, shutil, sys

root = pathlib.Path(sys.argv[1]).resolve()
stage = pathlib.Path(sys.argv[2]).resolve()

for rel in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
    src = root / rel
    if src.is_file():
        shutil.copy2(src, stage / rel)

def _ignore(dirpath: str, names: list[str]) -> set[str]:
    dp = pathlib.Path(dirpath).resolve()
    rel_parts = dp.relative_to(root).parts
    ignored: set[str] = set()
    if rel_parts[:2] == ("puremacro", "examples") and "output" in names:
        ignored.add("output")
    for n in names:
        if (
            n in ("__pycache__", ".DS_Store", ".pytest_cache")
            or n.endswith((".pyc", ".pyo", ".png", ".egg-info"))
            or (n.startswith("test_") and n.endswith(".py"))
        ):
            ignored.add(n)
    return ignored

shutil.copytree(root / "puremacro", stage / "puremacro", ignore=_ignore)
PY

python -m pip wheel "$STAGE_DIR" -w "$PG/wheels" --no-deps --no-build-isolation
WHEEL="$(ls "$PG"/wheels/puremacro-*.whl | head -1)"
echo "    wheel: $WHEEL"

echo "==> 1.5/5 verify clean-room wheel hygiene (research_guard, 0 PNGs, 0 test_*.py, < 10.5 MB)"
python "$ROOT/tools/research_guard.py" "$WHEEL"
python - "$WHEEL" <<'PY'
import pathlib, sys, zipfile

wheel = pathlib.Path(sys.argv[1])
max_bytes = int(10.5 * 1_000_000)  # 10.5 MB strict cap
size_bytes = wheel.stat().st_size
with zipfile.ZipFile(wheel) as zf:
    names = zf.namelist()

pngs = [n for n in names if n.lower().endswith(".png")]
tests = [n for n in names if pathlib.PurePosixPath(n).name.startswith("test_") and n.endswith(".py")]

errors = []
if pngs:
    errors.append(f"found {len(pngs)} .png file(s) in wheel: {pngs[:5]}")
if tests:
    errors.append(f"found {len(tests)} test_*.py file(s) in wheel: {tests[:5]}")
if size_bytes >= max_bytes:
    errors.append(f"wheel size {size_bytes / 1e6:.2f} MB exceeds 10.50 MB cap ({max_bytes} bytes)")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"    hygiene PASS: {size_bytes / 1e6:.2f} MB (< 10.50 MB), {len(names)} entries, 0 .png, 0 test_*.py")
PY

# Re-pin PipliteAddon on the wheel we just built. The version used to be
# hard-coded in jupyter_lite_config.json and drifted (it still said 0.92.0 while
# pyproject was at 0.93.0): piplite then points at a file that `rm -rf wheels`
# just deleted, so `%pip install puremacro` in the browser either fails or
# silently falls back to PyPI over the network — exactly what the offline
# playground promises not to need. Rewriting the pin here keeps them in sync
# forever and preserves any other key in the config.
python - "$PG/jupyter_lite_config.json" "$(basename "$WHEEL")" <<'PY'
import json, pathlib, sys
cfg_path, wheel_name = pathlib.Path(sys.argv[1]), sys.argv[2]
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
cfg.setdefault("PipliteAddon", {})["piplite_urls"] = [f"./wheels/{wheel_name}"]
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
print(f"    piplite pin: ./wheels/{wheel_name}")
PY

echo "==> 2/5 assemble content/ (showcase notebooks + manifest + slides_labs + tutorials + offline config)"
rm -rf "$PG/content"; mkdir -p "$PG/content"
cp "$PG/manifest.json" "$PG/content/manifest.json"
cp "$ROOT"/notebooks/[0-9][0-9]_*.ipynb "$PG/content/"
cp "$ROOT"/notebooks/investment_research*.ipynb "$PG/content/" 2>/dev/null || true
cp "$ROOT"/notebooks/local_llm_uncertainty*.ipynb "$PG/content/" 2>/dev/null || true
cp "$ROOT"/notebooks/course/[0-9]*.ipynb "$PG/content/" 2>/dev/null || true   # legacy course companion lessons (Spanish)
cp "$ROOT"/notebooks/_nbstyle.py "$PG/content/"
cp "$ROOT"/notebooks/course/_tutor.py "$PG/content/" 2>/dev/null || true       # offline qwen3-4b AI-tutor helper (bilingual)
if [ -d "$ROOT/docs/tutorials" ]; then
  mkdir -p "$PG/content/tutorials"
  cp "$ROOT"/docs/tutorials/*.ipynb "$PG/content/tutorials/" 2>/dev/null || true
fi
if [ -d "$ROOT/docs/es/tutorials" ]; then
  mkdir -p "$PG/content/es/tutorials"
  cp "$ROOT"/docs/es/tutorials/*.ipynb "$PG/content/es/tutorials/" 2>/dev/null || true
fi
# Course lessons resolve their data as `_nb/"course"/"data"`, and in the flat
# content/ dir `_nb` is content/ itself (it holds _nbstyle.py). So the CSV/parquet
# files must land in content/course/data/ or lessons 01b..24 die on the first
# read — Pyodide has no sockets, the files have to travel with the build.
if [ -d "$ROOT/notebooks/course/data" ]; then
  mkdir -p "$PG/content/course"
  cp -R "$ROOT/notebooks/course/data" "$PG/content/course/"
fi
# The offline pin (disablePyPIFallback) belongs at the lite dir ROOT, not inside
# content/. Inside the contents dir jupyterlite treats it as a config to patch at
# <dist>/content/jupyter-lite.json -- a directory that is never created -- which is
# how the Pages build died under core 0.2.3; under 0.8.x the file is ignored
# outright instead, so the setting silently never applied in either. At $PG/ it
# merges into dist/jupyter-lite.json, which is the file the browser reads.
cp "$PG"/content_static/jupyter-lite.json "$PG/jupyter-lite.json"
for py_demo in "$PG"/[0-9][0-9]_*.py; do
  [ -f "$py_demo" ] || continue
  stem="$(basename "$py_demo" .py)"
  python -m jupytext --to ipynb --output "$PG/content/${stem}.ipynb" "$py_demo"
done
if [ -d "$PG/slides_labs" ]; then
  mkdir -p "$PG/content/slides_labs"
  for slide_py in "$PG"/slides_labs/slide_*.py; do
    [ -f "$slide_py" ] || continue
    stem="$(basename "$slide_py" .py)"
    python -m jupytext --to ipynb --output "$PG/content/slides_labs/${stem}.ipynb" "$slide_py"
  done
fi

echo "==> 3/5 inject the %pip bootstrap cell into every notebook in content/"
# The glob must cover EVERY notebook copied above, not just 00..19_: the old
# `[0-1][0-9]_*` missed both the lettered stems (01b_, 04b_, 10b_, 10c_) and the
# course lessons 20..25 (HANK is the week-11 lesson, not an elective), which then
# hit ModuleNotFoundError on their first import cell in JupyterLite.
# `[0-9][0-9]*.ipynb` matches every NN-prefixed notebook (including converted
# playground/*.py demos such as 00_start_here, 00_start_here_es, 01_workbench_demo,
# 02_fiscal_tariff_hank_lab, and 03_dynamic_dynare_lab) and leaves the .py helpers
# (_nbstyle.py, _tutor.py) alone. inject_pip_cell.py is idempotent.
python "$PG/inject_pip_cell.py" "$PG"/content/*.ipynb
if [ -d "$PG/content/slides_labs" ]; then
  python "$PG/inject_pip_cell.py" "$PG"/content/slides_labs/*.ipynb
fi
if [ -d "$PG/content/tutorials" ]; then
  python "$PG/inject_pip_cell.py" "$PG"/content/tutorials/*.ipynb
fi
if [ -d "$PG/content/es/tutorials" ]; then
  python "$PG/inject_pip_cell.py" "$PG"/content/es/tutorials/*.ipynb
fi

echo "==> 4/5 jupyter lite build"
cd "$PG"
# Wipe dist/ first: jupyterlite builds are INCREMENTAL, and a stale dist
# once shipped an old wheel in the piplite index alongside the new one
# (0.91.0 vs 0.92.0, 2026-07-20). A clean build is cheap; a stale index
# is silent.
rm -rf ./dist
# jupyter lite reads jupyter_lite_config.json (PipliteAddon) from this dir.
jupyter lite build --contents ./content --output-dir ./dist

echo "==> 4.5/5 build documentation site"
python -m mkdocs build --strict -f "$ROOT/mkdocs.yml" -d "$PG/dist/docs"

echo "==> 5/5 done"
echo "    serve locally:  python -m http.server -d \"$PG/dist\" 8000"
echo "    then open:      http://localhost:8000/lab/index.html"
