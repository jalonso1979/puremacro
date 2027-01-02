"""Tests for tools/affected_tests.py, tools/local_ci.py, and lazy puremacro.__init__."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AFFECTED_SCRIPT = REPO_ROOT / "tools" / "affected_tests.py"
LOCAL_CI_SCRIPT = REPO_ROOT / "tools" / "local_ci.py"


def _load_tool(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


affected_tests = _load_tool("affected_tests", AFFECTED_SCRIPT)
local_ci = _load_tool("local_ci", LOCAL_CI_SCRIPT)


@pytest.fixture(autouse=True)
def _clean_git_env(monkeypatch):
    """Strip inherited GIT_* hook variables so temp repos stay isolated."""
    for name in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(name, raising=False)


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return res.stdout.strip()


def _init_git_repo(repo: Path, files: dict[str, str]) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _write_files(repo, files)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo


# ---------------------------------------------------------------------------
# Import graph & reverse closure tests
# ---------------------------------------------------------------------------


def test_build_import_graph_resolves_relative_and_absolute_imports(tmp_path):
    _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "from .a import fa\n",
            "pkg/a.py": "def fa():\n    return 1\n",
            "pkg/b.py": "from .a import fa\n\ndef fb():\n    return fa()\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/c.py": "from ..b import fb\nfrom . import d\n",
            "pkg/sub/d.py": "from .. import a\n",
            "pkg/isolated.py": "VALUE = 42\n",
        },
    )

    graph = affected_tests.build_import_graph(tmp_path, package="pkg")

    assert graph.forward_deps["pkg"] == {"pkg.a"}
    assert graph.forward_deps["pkg.a"] == set()
    assert graph.forward_deps["pkg.b"] == {"pkg.a"}
    assert graph.forward_deps["pkg.sub.c"] == {"pkg.b", "pkg.sub.d"}
    assert graph.forward_deps["pkg.sub.d"] == {"pkg.a"}
    assert graph.forward_deps["pkg.isolated"] == set()

    assert graph.reverse_deps["pkg.a"] == {"pkg", "pkg.b", "pkg.sub.d"}
    assert graph.reverse_deps["pkg.b"] == {"pkg.sub.c"}
    assert graph.reverse_deps["pkg.sub.d"] == {"pkg.sub.c"}


def test_reverse_closure_correctness(tmp_path):
    _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "from .a import fa\n",
            "pkg/a.py": "def fa():\n    return 1\n",
            "pkg/b.py": "from .a import fa\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/c.py": "from ..b import fa\n",
            "pkg/leaf.py": "from pkg.sub import c\n",
            "pkg/isolated.py": "X = 0\n",
        },
    )
    graph = affected_tests.build_import_graph(tmp_path, package="pkg")

    assert affected_tests.reverse_closure(graph, ["pkg.a"]) == {
        "pkg",
        "pkg.a",
        "pkg.b",
        "pkg.sub.c",
        "pkg.leaf",
    }
    assert affected_tests.reverse_closure(graph, ["pkg.sub.c"]) == {
        "pkg.sub.c",
        "pkg.leaf",
    }
    assert affected_tests.reverse_closure(graph, ["pkg.isolated"]) == {"pkg.isolated"}


# ---------------------------------------------------------------------------
# Affected-test selection on a throwaway git repo
# ---------------------------------------------------------------------------


def test_affected_tests_on_fake_diff(tmp_path):
    repo = _init_git_repo(
        tmp_path / "repo",
        {
            "puremacro/__init__.py": '__version__ = "6.6.0"\n',
            "puremacro/alpha.py": "def fn():\n    return 1\n",
            "puremacro/beta.py": "from .alpha import fn\n\ndef g():\n    return fn() + 1\n",
            "puremacro/gamma.py": "def h():\n    return 3\n",
            "puremacro/tests/__init__.py": "",
            "puremacro/tests/test_internal_beta.py": "from ..beta import g\n\ndef test_g():\n    assert g() == 2\n",
            "tests/test_public_api.py": "def test_api():\n    assert True\n",
            "tests/test_bilingual_docs.py": "def test_docs():\n    assert True\n",
            "tests/test_docs_code_blocks.py": "def test_blocks():\n    assert True\n",
            "tests/test_alpha.py": "from puremacro.alpha import fn\n\ndef test_a():\n    assert fn() == 1\n",
            "tests/test_beta.py": "from puremacro.beta import g\n\ndef test_b():\n    assert g() == 2\n",
            "tests/test_gamma.py": "from puremacro.gamma import h\n\ndef test_c():\n    assert h() == 3\n",
            "docs/guide.md": "# Guide\n",
        },
    )

    # 1. Clean repo -> only always-included tests.
    clean = affected_tests.select_affected_tests(repo, base="main")
    assert clean.changed_files == []
    assert clean.selected_tests == [
        "tests/test_bilingual_docs.py",
        "tests/test_public_api.py",
    ]

    # 2. Uncommitted change in alpha.py -> propagates through beta.py to internal & top-level tests.
    (repo / "puremacro" / "alpha.py").write_text("def fn():\n    return 99\n", encoding="utf-8")
    uncommitted = affected_tests.select_affected_tests(repo, base="main")
    assert uncommitted.selected_tests == [
        "puremacro/tests/test_internal_beta.py",
        "tests/test_alpha.py",
        "tests/test_beta.py",
        "tests/test_bilingual_docs.py",
        "tests/test_public_api.py",
    ]

    # 3. Feature branch commit + docs change + untracked new test + staged change in gamma.py.
    (repo / "puremacro" / "alpha.py").write_text("def fn():\n    return 1\n", encoding="utf-8")
    _git(repo, "checkout", "-q", "-b", "feat/demo")
    (repo / "docs" / "guide.md").write_text("# Updated guide\n", encoding="utf-8")
    _git(repo, "add", "docs/guide.md")
    _git(repo, "commit", "-q", "-m", "docs update")

    (repo / "puremacro" / "gamma.py").write_text("def h():\n    return 10\n", encoding="utf-8")
    _git(repo, "add", "puremacro/gamma.py")
    (repo / "tests" / "test_new_untracked.py").write_text("def test_u():\n    assert True\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(AFFECTED_SCRIPT), "--repo", str(repo), "--base", "main", "--print"],
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    # Keep the bytes intact here. Text mode would hide CRLF from this test.
    assert proc.stdout.endswith(b"\n")
    lines = proc.stdout.decode("utf-8").removesuffix("\n").split("\n")
    assert lines == [
        "tests/test_bilingual_docs.py",
        "tests/test_docs_code_blocks.py",
        "tests/test_gamma.py",
        "tests/test_new_untracked.py",
        "tests/test_public_api.py",
    ]

    # 4. --explain prints explanation; nonexistent explicit --base fails closed.
    explain = subprocess.run(
        [sys.executable, str(AFFECTED_SCRIPT), "--repo", str(repo), "--base", "main", "--explain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert explain.returncode == 0
    assert "docs/ changed" in explain.stdout
    assert "puremacro.gamma" in explain.stdout

    bad_base = subprocess.run(
        [sys.executable, str(AFFECTED_SCRIPT), "--repo", str(repo), "--base", "no-such-ref"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert bad_base.returncode != 0


# ---------------------------------------------------------------------------
# local_ci.py dry-run & execution tests
# ---------------------------------------------------------------------------


def test_local_ci_full_report_only_emits_valid_json(tmp_path):
    report_dir = tmp_path / "ci-report"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            str(LOCAL_CI_SCRIPT),
            "full",
            "--report-only",
            "--repo",
            str(REPO_ROOT),
            "--report-dir",
            str(report_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["profile"] == "full"
    assert payload["report_only"] is True
    assert payload["passed"] is True
    assert "sha" in payload["git"] and "dirty" in payload["git"]
    assert "primary" in payload["interpreters"]

    step_names = [s["name"] for s in payload["steps"]]
    assert step_names == [
        "pytest_primary",
        "pytest_py314",
        "mypy_native",
        "mypy_win32",
        "release_check",
        "mkdocs_build",
        "wheel_examples",
        "pytest_opt_in",
    ]
    assert (report_dir / "report.json").is_file()
    assert (report_dir / "report.md").is_file()


def test_local_ci_skips_missing_tools_and_writes_reports_in_temp_repo(tmp_path):
    repo = _init_git_repo(
        tmp_path / "mini",
        {
            "puremacro/__init__.py": '__version__ = "0.1.0"\n',
            "tests/test_ok.py": "def test_ok():\n    assert 1 + 1 == 2\n",
            "tests/test_fail.py": "def test_fail():\n    assert False\n",
        },
    )

    # full --report-only on repo without .venv, mkdocs.yml, release_check.py
    dry = subprocess.run(
        [
            sys.executable,
            str(LOCAL_CI_SCRIPT),
            "full",
            "--report-only",
            "--repo",
            str(repo),
            "--python",
            sys.executable,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert dry.returncode == 0, dry.stderr
    dry_json = json.loads(dry.stdout)
    by_name = {s["name"]: s for s in dry_json["steps"]}
    assert by_name["pytest_py314"]["status"] == "skipped"
    assert by_name["release_check"]["status"] == "skipped"
    assert by_name["mkdocs_build"]["status"] == "skipped"
    assert by_name["pytest_opt_in"]["status"] == "skipped"
    assert Path(dry_json["report_dir"]).is_relative_to(repo / "reviews" / "local-ci")

    # track on passing test -> exit 0 + report + log written
    pass_run = subprocess.run(
        [
            sys.executable,
            str(LOCAL_CI_SCRIPT),
            "track",
            "--paths",
            "tests/test_ok.py",
            "--repo",
            str(repo),
            "--python",
            sys.executable,
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert pass_run.returncode == 0, pass_run.stdout + pass_run.stderr

    # track on failing test -> non-zero exit + failed status recorded
    fail_run = subprocess.run(
        [
            sys.executable,
            str(LOCAL_CI_SCRIPT),
            "track",
            "--paths",
            "tests/test_fail.py",
            "--repo",
            str(repo),
            "--python",
            sys.executable,
            "--workers",
            "1",
            "--report-dir",
            str(tmp_path / "fail-report"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert fail_run.returncode == 1
    fail_report = json.loads((tmp_path / "fail-report" / "report.json").read_text(encoding="utf-8"))
    assert fail_report["passed"] is False
    assert fail_report["steps"][0]["status"] == "failed"
    assert (tmp_path / "fail-report" / "pytest_track.log").is_file()


# ---------------------------------------------------------------------------
# Lazy top-level __init__.py loader contract
# ---------------------------------------------------------------------------


def test_top_level_puremacro_lazy_loader():
    code = """
import sys
import puremacro

assert "pandas" not in sys.modules
assert "numpy" not in sys.modules
assert "puremacro.climate_panel" not in sys.modules
assert "puremacro.financial_panel" not in sys.modules
assert "puremacro.dynamic" not in sys.modules
assert {"__version__", "load", "dynare", "build_climate_panel", "build_financial_panel"} == set(puremacro.__all__)
assert {"load", "dynare"}.issubset(dir(puremacro))
loader = puremacro.load
runner = puremacro.dynare
from puremacro.dynamic import load, dynare
assert loader is load
assert runner is dynare and callable(runner) and callable(runner.inspect)
assert "numpy" not in sys.modules
assert "pandas" not in sys.modules
assert "puremacro.dp" not in sys.modules and "puremacro.dsge" not in sys.modules
assert {"build_climate_panel", "build_financial_panel"}.issubset(set(dir(puremacro)))

fn1 = puremacro.build_climate_panel
fn2 = puremacro.build_financial_panel
from puremacro.climate_panel import build_climate_panel as real_fn1
from puremacro.financial_panel import build_financial_panel as real_fn2
assert fn1 is real_fn1
assert fn2 is real_fn2

try:
    getattr(puremacro, "_definitely_missing_attr")
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError")
print("OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "OK"
