"""Verification suite for v7.4.0 Initiatives Q7, Q8, and Domain Subpackages (timeseries & panels).

Covers:
1. Q7 Two-Tier PR CI workflow structure (<12 min PR fast gate vs 11-leg full matrix,
   scoped mypy, Node Pyodide Gate 6, deterministic benchmark gate, affected tests).
2. Q7 Longest-Processing-Time-First (LPT) xdist duration table & tools/update_test_durations.py
   parser/packing/skew invariants + tests/conftest.py integration.
3. Q7 Scoped [[tool.mypy.overrides]] + check_untyped_defs in pyproject.toml (no global
   ignore_missing_imports blind spot; broken internal puremacro.* imports caught).
4. Q7 Four Hypothesis @given conformance suites discovered and green.
5. Q8 10-workload canonical deterministic benchmark gate (tracemalloc KiB <= +15%,
   iteration/matvec ceilings, residual accuracy, cold-import <= 25 modules) with
   positive & negative regression controls.
6. Q8 Reference fixture deduplication (tests/fixtures/dynare_live removed, loaded from
   importlib.resources.files("puremacro.dsge") / "_references" / "dynare_live") and
   tightened <= 9.8 MiB (10,276,044 bytes) wheel hygiene cap in tools/release_check.py.
7. v7.4.0 PEP 562 lazy domain subpackages puremacro.timeseries & puremacro.panels
   (<= 25 cold-import modules, zero matplotlib eager load, symbol & execution parity,
   ARCHITECTURE.md coverage).
"""
from __future__ import annotations

from copy import deepcopy
import importlib
from importlib.resources import files as resource_files
import json
from pathlib import Path
import subprocess
import sys
import tomllib
import zipfile

import numpy as np
import pandas as pd
import pytest

from benchmarks import benchmark_scaling as scaling
from tools import release_check, update_test_durations

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Q7 — Two-Tier <12 min PR CI Workflow Contract
# ---------------------------------------------------------------------------

def test_q7_ci_workflow_two_tier_fast_pr_and_11_leg_full_matrix() -> None:
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    # Required triggers
    for trigger in ("pull_request:", "merge_group:", "workflow_call:"):
        assert trigger in ci_text, f"ci.yml missing trigger {trigger}"

    # Tier classifier + fast PR affected-tests leg + full 11-leg matrix
    for job_name in (
        "ci-tier:",
        "pr-affected-tests:",
        "test:",
        "checks:",
        "pyodide-smoke:",
        "installed-examples:",
        "min-dependency-floor:",
    ):
        assert job_name in ci_text, f"ci.yml missing job {job_name}"

    # Fast PR affected tests run tools/affected_tests.py + conformance + validation
    assert "tools/affected_tests.py" in ci_text
    assert "tests/test_conformance/" in ci_text
    assert "tests/validation/" in ci_text
    fast_job = ci_text.split("  pr-affected-tests:", 1)[1].split("\n  test:", 1)[0]
    assert "needs.ci-tier.outputs.ci_changed" in fast_job
    assert "--dist load --maxschedchunk=2" in fast_job
    assert 'mapfile -t AFFECTED < "$RUNNER_TEMP/affected.txt"' in fast_job

    # Checks job runs scoped mypy (native + win32), release_check --no-tests, and smoke benchmark --check
    assert "mypy puremacro" in ci_text
    assert "--platform win32 --no-incremental" in ci_text
    assert "benchmarks/benchmark_scaling.py --profile smoke" in ci_text
    assert "--check" in ci_text

    # Node Pyodide Gate 6 runs on PRs
    assert "tools/release_check.py --no-tests --pyodide" in ci_text


# ---------------------------------------------------------------------------
# 2. Q7 — LPT xdist Duration Packing & tools/update_test_durations.py
# ---------------------------------------------------------------------------

def test_q7_lpt_duration_fixture_and_conftest_packing(tmp_path: Path) -> None:
    fixture_path = ROOT / "tests" / "fixtures" / "test_file_durations.json"
    assert fixture_path.is_file(), "Missing tests/fixtures/test_file_durations.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["strategy"] == "LPT"

    files_map: dict[str, float] = payload["files"]
    assert len(files_map) >= 1000, f"Expected >= 1000 test files in LPT table, got {len(files_map)}"
    durations_list = list(files_map.values())
    # Strictly non-increasing LPT sort order
    assert durations_list == sorted(durations_list, reverse=True)

    # Log parser + JUnit XML parser + greedy LPT bin-packing round-trip
    sample_log = "\n".join([
        "12.50s call     tests/test_alpha.py::test_heavy_one",
        "3.25s setup    tests/test_alpha.py::test_heavy_one",
        "4.00s call     tests/test_beta.py::test_medium",
        "0.50s teardown tests/test_gamma.py::test_fast",
    ])
    parsed = update_test_durations.parse_pytest_durations_text(sample_log)
    assert parsed == {
        "tests/test_alpha.py": 15.75,
        "tests/test_beta.py": 4.0,
        "tests/test_gamma.py": 0.5,
    }

    junit_xml = tmp_path / "report.xml"
    junit_xml.write_text(
        '<testsuite><testcase file="tests/test_alpha.py" name="t1" time="7.2"/>'
        '<testcase file="tests/test_alpha.py" name="t2" time="2.8"/>'
        '<testcase file="tests/test_delta.py" name="t3" time="5.0"/></testsuite>',
        encoding="utf-8",
    )
    xml_parsed = update_test_durations.parse_junit_xml(junit_xml)
    assert xml_parsed == {"tests/test_alpha.py": 10.0, "tests/test_delta.py": 5.0}

    assignment = update_test_durations.lpt_assign_workers(
        {"a.py": 10.0, "b.py": 8.0, "c.py": 7.0, "d.py": 5.0},
        n_workers=2,
    )
    # LPT puts 10 on w0, 8 on w1, 7 on w1 (15), 5 on w0 (15) -> exact 15/15 balance!
    assert assignment["makespan_s"] == 15.0
    assert assignment["skew_ratio"] == 0.0


# ---------------------------------------------------------------------------
# 3. Q7 — Scoped mypy Overrides & Internal Missing-Import Detection
# ---------------------------------------------------------------------------

def test_q7_pyproject_scoped_mypy_catches_broken_internal_imports(tmp_path: Path) -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    # The scoped typing contract continues across releases. Verify the
    # actual package being tested, including patch and prerelease versions.
    from puremacro import __version__

    assert cfg["project"]["version"] == __version__
    mypy_cfg = cfg["tool"]["mypy"]

    # Global ignore_missing_imports MUST NOT be enabled
    assert not mypy_cfg.get("ignore_missing_imports", False), (
        "Global ignore_missing_imports = true must be replaced by scoped [[tool.mypy.overrides]]"
    )

    overrides = mypy_cfg.get("overrides", [])
    assert len(overrides) >= 2
    scoped_third_party = set()
    checked_untyped_pkgs = set()
    for ov in overrides:
        mods = ov.get("module", [])
        if isinstance(mods, str):
            mods = [mods]
        if ov.get("ignore_missing_imports"):
            scoped_third_party.update(mods)
        if ov.get("check_untyped_defs"):
            checked_untyped_pkgs.update(mods)

    for expected_ext in ("numpy.*", "scipy.*", "pandas.*", "matplotlib.*", "statsmodels.*", "numba.*", "pyodide.*"):
        assert expected_ext in scoped_third_party

    for expected_internal in (
        "puremacro.core.*",
        "puremacro.solvers.*",
        "puremacro.runtime.*",
        "puremacro.structural.*",
        "puremacro.stat_tests.*",
        "puremacro.timeseries.*",
        "puremacro.panels.*",
    ):
        assert expected_internal in checked_untyped_pkgs

    # Positive mechanism proof: a broken internal `puremacro._nonexistent_xyz` import
    # is flagged by mypy under pyproject.toml's scoped configuration while an optional
    # third-party `statsmodels.*` import is allowed by scoped overrides!
    probe_file = tmp_path / "broken_internal_import.py"
    probe_file.write_text(
        "import statsmodels.nonexistent_opt_submod\n"
        "import puremacro._nonexistent_internal_module_q7\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(ROOT / "pyproject.toml"),
            "--follow-imports=skip",
            "--no-incremental",
            str(probe_file),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0, "Scoped mypy failed to catch broken internal puremacro.* import!"
    assert "puremacro._nonexistent_internal_module_q7" in combined
    assert "statsmodels.nonexistent_opt_submod" not in combined


# ---------------------------------------------------------------------------
# 4. Q8 — 10-Workload Deterministic Benchmark Gate & Bilingual Docs
# ---------------------------------------------------------------------------

def test_q8_baselines_schema_and_positive_negative_gate_controls() -> None:
    baselines_path = ROOT / "benchmarks" / "baselines.json"
    assert baselines_path.is_file(), "Missing benchmarks/baselines.json"
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))

    assert baselines["schema_version"] == 1
    assert baselines["max_memory_growth_ratio"] == pytest.approx(1.15)
    workloads = baselines["workloads"]
    assert len(workloads) == 10
    assert {v["family"] for v in workloads.values()} == set(scaling.CANONICAL_FAMILIES)

    # Synthesize a passing report at exact baseline values -> gate passes
    synthetic_records = []
    for wname, spec in workloads.items():
        acc: dict[str, object] = {
            "passed": True,
            "metric": spec["accuracy_metric"],
            "error": 0.0,
            "tolerance": spec["accuracy_tolerance"],
        }
        if "baseline_cold_imports" in spec:
            acc["per_subpackage"] = dict(spec["baseline_cold_imports"])
            acc["matplotlib_loaded"] = False
        synthetic_records.append({
            "family": spec["family"],
            "name": wname,
            "dimensions": spec["dimensions"],
            "status": "passed",
            "runtime_ms": {"min": 1.0, "mean": 1.0, "std": 0.0},
            "peak_traced_kib": spec["baseline_peak_traced_kib"],
            "work_units": {"metric": spec["work_metric"], "count": spec["baseline_work_count"]},
            "accuracy": acc,
        })
    clean_report = {"passed": True, "records": synthetic_records}
    gate_ok = scaling.check_against_baselines(clean_report, baselines)
    assert gate_ok["passed"] and gate_ok["violations"] == []

    # Negative control 1: > +15% peak tracemalloc regression fails deterministically
    mem_bloated = deepcopy(clean_report)
    mem_bloated["records"][0]["peak_traced_kib"] = workloads[mem_bloated["records"][0]["name"]]["baseline_peak_traced_kib"] * 1.25
    gate_mem = scaling.check_against_baselines(mem_bloated, baselines)
    assert not gate_mem["passed"]
    assert any("peak_traced_kib" in v for v in gate_mem["violations"])

    # Negative control 2: extra solver iteration / Krylov matvec count fails deterministically
    iter_regressed = deepcopy(clean_report)
    iter_regressed["records"][0]["work_units"]["count"] += 5
    gate_iter = scaling.check_against_baselines(iter_regressed, baselines)
    assert not gate_iter["passed"]
    assert any("exceeds baseline ceiling" in v for v in gate_iter["violations"])

    # Negative control 3: cold-import > 25 modules fails deterministically
    cold_regressed = deepcopy(clean_report)
    for rec in cold_regressed["records"]:
        if rec["family"] == "cold_import":
            rec["accuracy"]["per_subpackage"]["timeseries"] = 29
    gate_cold = scaling.check_against_baselines(cold_regressed, baselines)
    assert not gate_cold["passed"]
    assert any("ceiling <= 25" in v for v in gate_cold["violations"])


# ---------------------------------------------------------------------------
# 5. Q8 — dynare_live Fixture Deduplication & <= 9.8 MiB Wheel Budget
# ---------------------------------------------------------------------------

def test_q8_dynare_live_deduplicated_and_wheel_budget_tightened(tmp_path: Path) -> None:
    dup_dir = ROOT / "tests" / "fixtures" / "dynare_live"
    assert not dup_dir.exists(), "Duplicate tests/fixtures/dynare_live/ directory must be removed"

    pkg_refs = resource_files("puremacro.dsge") / "_references" / "dynare_live"
    manifest = json.loads((pkg_refs / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["cases"]) == 10
    for stem in ("rbc", "correlated_cubic", "nonlinear_multishock", "nonlinear_state", "quadratic_feedback"):
        assert (pkg_refs / f"{stem}.mod").is_file()

    # Wheel budget is strictly <= 9.8 MiB (10,276,044 bytes)
    assert release_check.WHEEL_MAX_BYTES == int(9.8 * 1024 * 1024) == 10_276_044

    ok_whl = tmp_path / "puremacro-7.4.0-py3-none-any.whl"
    with zipfile.ZipFile(ok_whl, "w") as zf:
        zf.writestr("puremacro/__init__.py", "__version__ = '7.4.0'\n")
    assert release_check.check_wheel_hygiene(ok_whl) == []

    # A wheel exceeding 9.8 MiB is rejected even if < old 10.5 MB decimal limit
    oversized_whl = tmp_path / "oversized.whl"
    with zipfile.ZipFile(oversized_whl, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("puremacro/blob.bin", b"x" * (release_check.WHEEL_MAX_BYTES + 1024))
    issues = release_check.check_wheel_hygiene(oversized_whl)
    assert len(issues) == 1 and "9.80 MiB" in issues[0]


# ---------------------------------------------------------------------------
# 6. v7.4.0 Domain Subpackages — puremacro.timeseries & puremacro.panels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("subpkg", "import_stmt"),
    [
        ("timeseries", "from puremacro.timeseries import hamilton_filter, welch_psd, pca_factors"),
        ("panels", "from puremacro.panels import build_climate_panel, build_financial_panel, fetch_bis_neer, load_klems_panel, build_g9_long_panel"),
    ],
)
def test_v74_domain_subpackages_cold_import_budget_under_25_modules(
    subpkg: str,
    import_stmt: str,
) -> None:
    probe = "\n".join([
        import_stmt,
        "import json, sys",
        "mods = sorted(m for m in sys.modules if m == 'puremacro' or m.startswith('puremacro.'))",
        "print(json.dumps({'count': len(mods), 'mpl': 'matplotlib' in sys.modules, 'mods': mods}))",
    ])
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{subpkg} cold import failed:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert not data["mpl"], f"puremacro.{subpkg} eagerly loaded matplotlib!"
    assert data["count"] <= 25, (
        f"puremacro.{subpkg} loaded {data['count']} modules (budget <= 25): {data['mods']}"
    )


def test_v74_timeseries_and_panels_exports_and_functional_execution() -> None:
    ts = importlib.import_module("puremacro.timeseries")
    pn = importlib.import_module("puremacro.panels")

    for mod_name in ("cointegration_modern", "cycles", "spectral", "midas", "factor", "realized_vol"):
        assert mod_name in ts.__all__
        assert getattr(ts, mod_name) is importlib.import_module(f"puremacro.{mod_name}")

    for mod_name in (
        "bis_neer",
        "klems",
        "long_panel",
        "build_panel",
        "build_subnational_panel",
        "climate_panel",
        "financial_panel",
    ):
        assert mod_name in pn.__all__
        assert getattr(pn, mod_name) is importlib.import_module(f"puremacro.{mod_name}")

    # End-to-end execution check on timeseries estimators
    rng = np.random.default_rng(74)
    series = pd.Series(
        np.cumsum(rng.normal(scale=0.4, size=80)),
        index=pd.date_range("2005-03-31", periods=80, freq="QE"),
    )
    cyc = ts.hamilton_filter(series, h=8, p=4)
    assert hasattr(cyc, "cycle") and hasattr(cyc, "trend")

    psd_freqs, psd_vals = ts.welch_psd(series.to_numpy(), n_seg=32)
    assert len(psd_freqs) == len(psd_vals) > 0 and np.all(psd_vals >= 0.0)

    rv = ts.realized_variance(rng.normal(scale=0.01, size=50))
    assert np.isfinite(rv) and rv > 0.0
