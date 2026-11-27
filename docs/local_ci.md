> 🇬🇧 English · 🇪🇸 [Español](es/local_ci.md)

# Local Qualification and Affected-Test Tooling

`puremacro` provides lightweight developer tooling under `tools/` to mirror the
GitHub Actions CI matrix locally and run fast, targeted checks before pushing.

---

## Local qualification

`tools/local_ci.py` runs standardized CI profiles using only the Python standard
library and writes structured reports (`report.json`, `report.md`, and
per-step `.log` files) under `reviews/local-ci/<UTC timestamp>/`:

- **`quick`**: selects affected tests via `tools/affected_tests.py` and ensures
  `tests/test_public_api.py` is included.
- **`track --paths ...`**: runs `pytest` on explicit test files or nodeids.
- **`full`**: runs the complete qualification matrix:
  1. `pytest -n 10 --dist loadfile --no-loadscope-reorder` on `.venv311` (or `--python`) with `PUREMACRO_TIMING_SCALE=3`, `PUREMACRO_LLM_MODE=cache`, and single-thread BLAS variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`);
  2. the same `pytest` suite on `.venv` (Python 3.14), unless `--single-python` is passed (falling back to serial execution if `pytest-xdist` is not installed there);
  3. `mypy puremacro --ignore-missing-imports` natively and with `--platform win32 --no-incremental`;
  4. `python tools/release_check.py --no-tests`;
  5. `mkdocs build --strict --site-dir <tmpdir>/pm-site`;
  6. `python -m build --wheel` into a temporary directory followed by `tools/check_installed_examples.py <whl>`;
  7. optional `--opt-in`: `pytest -m "slow or reference or replication"`.

Any step whose optional tool or virtual environment is missing (`mkdocs`, the
`build` module, `.venv`) is marked **skipped** with an explicit reason and never
attempts to install packages. `PYTHONPATH` is pinned to the checked repository
root for child Python processes so worktrees and checkouts always test their
own source tree.

```bash
# Dry-run step plan and JSON summary
python tools/local_ci.py full --report-only

# Fast pre-commit check based on changed files
python tools/local_ci.py quick

# Focused test paths for a single feature track
python tools/local_ci.py track --paths tests/test_tools_local_ci.py tests/test_public_api.py

# Full matrix without Python 3.14, or including opt-in markers
python tools/local_ci.py full --single-python
python tools/local_ci.py full --opt-in
```

Useful options across profiles:

- `--python <path>`: override the primary Python interpreter (defaults to `.venv311/bin/python`, falling back to the main checkout `.venv311` inside a worktree or `sys.executable`).
- `--workers <n>`: `pytest-xdist` worker count (default `10`).
- `--report-only`: write `report.json` / `report.md` and print the JSON step plan without executing steps.
- `--repo <path>` / `--report-dir <path>`: override the target checkout or report output folder.

---

## Affected-test selection (`tools/affected_tests.py`)

`tools/affected_tests.py` parses `puremacro/` with Python's `ast` module
(resolving both absolute and relative imports), gathers changed files from git
(`<base>...HEAD`, unstaged, staged, and untracked files), computes the
reverse-dependency closure, and selects test files under `tests/` and
`puremacro/tests/` whose imports intersect the closure.

- `tests/test_public_api.py` and `tests/test_bilingual_docs.py` are always included when present.
- `tests/test_docs_code_blocks.py` is added whenever `docs/` changed.
- Modified or newly created test files are always included.

```bash
python tools/affected_tests.py --print
python tools/affected_tests.py --explain --base main
```

---

## Lazy top-level package loading

`puremacro/__init__.py` uses PEP 562 `__getattr__` (with `TYPE_CHECKING`
annotations and `__dir__`) to load `build_climate_panel` and
`build_financial_panel` on first attribute access instead of importing
`numpy`, `pandas`, and `pyarrow` eagerly at `import puremacro`.

```python
import os
import subprocess
import sys
from pathlib import Path
import puremacro

repo_root = str(Path(puremacro.__file__).resolve().parents[1])
env = dict(os.environ, PYTHONPATH=repo_root)
subprocess.run(
    [sys.executable, "-c", "import sys, puremacro; assert 'pandas' not in sys.modules"],
    env=env,
    check=True,
)
assert "build_climate_panel" in dir(puremacro)
assert puremacro.__version__
```
