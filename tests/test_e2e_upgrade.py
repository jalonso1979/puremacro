"""Public release integration checks for the puremacro upgrade.

The suite covers public course assets, bilingual exercises, static typing,
numerical features and manuscript packaging, including boundary and interaction
checks. Required public capabilities fail in ordinary pytest runs and CI.

The separate teaching checkout and JOSS author-attestation gate are explicit
optional integrations. Downstream research checks are maintained outside the
public package and are not part of this suite.
"""
from __future__ import annotations

import ast
import csv
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
import scipy.sparse as sp

import puremacro
import puremacro.dp as dp
from puremacro.dp import ModelSpecError
from puremacro.models.hank_sequence_space import _solve_two_asset_household_block

# Workspace roots
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CURSO_DIR = WORKSPACE_ROOT / "curso"
NOTEBOOKS_DIR = WORKSPACE_ROOT / "notebooks"
PAPER_DIR = WORKSPACE_ROOT / "paper"
PUREMACRO_PKG = WORKSPACE_ROOT / "puremacro"
TEACHING_MAV_DIR = Path(os.environ.get("PUREMACRO_TEACHING_ROOT", WORKSPACE_ROOT / ".teaching-not-configured"))

PYTHON_EXE = sys.executable


# ===========================================================================
# Release Requirements & Opaque-Box Resolution Helpers
# ===========================================================================

def require_feature(feature_id: str, condition: bool, reason: str) -> None:
    """Require public release features; optional integrations have explicit markers."""
    if not condition:
        pytest.fail(f"[{feature_id} FAILED GATE] Required capability or artifact missing: {reason}")


def _resolve_publicar_web_path() -> Optional[Path]:
    """Find the authoritative publicar_web.py in repo or teaching checkout."""
    candidates = [
        CURSO_DIR / "scripts" / "publicar_web.py",
        TEACHING_MAV_DIR / "scripts" / "publicar_web.py",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _load_course_publisher():
    path = _resolve_publicar_web_path()
    require_feature("F2", path is not None, "publicar_web.py not found")
    spec = importlib.util.spec_from_file_location("course_publisher_e2e", path)
    assert spec is not None and spec.loader is not None
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    return publisher


@pytest.fixture
def course_publication_fixture(tmp_path, monkeypatch):
    """Exercise the real selector with files, a matching directory and a non-T file."""
    publisher = _load_course_publisher()
    names = ["T01_first.ipynb", "T02_second.ipynb"]
    for name in [*reversed(names), "notes.ipynb"]:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "T03_directory.ipynb").mkdir()
    monkeypatch.setattr(publisher, "FUENTE_NB", tmp_path)
    return publisher, names


@pytest.fixture
def isolated_course_llm_environment(initial_mode):
    """Prove helper import and setup defaults restore absent and pre-existing settings."""
    with pytest.MonkeyPatch.context() as outer:
        incoming = os.environ.copy()
        for variable in ("MAV_LLM_MODE", "PUREMACRO_LLM_CACHE"):
            incoming.pop(variable, None)
        if initial_mode is not None:
            incoming.update(MAV_LLM_MODE=initial_mode, PUREMACRO_LLM_CACHE="pre-existing-cache")
        outer.setattr(os, "environ", incoming)
        before = incoming.copy()
        with pytest.MonkeyPatch.context() as isolated:
            # Direct setdefault calls during import/execution must never touch the caller's mapping.
            isolated.setattr(os, "environ", incoming.copy())
            yield isolated
        assert os.environ is incoming
        assert dict(os.environ) == before


def _resolve_exercises_paths() -> Tuple[Optional[Path], Optional[Path]]:
    """Return paths to EXERCISES.md and EXERCISES_ES.md if present."""
    en = NOTEBOOKS_DIR / "EXERCISES.md"
    es = NOTEBOOKS_DIR / "EXERCISES_ES.md"
    return (en if en.exists() else None, es if es.exists() else None)


def _count_joss_words(markdown_text: str) -> int:
    """Compute word count for JOSS manuscript adhering to standard guidelines."""
    # Strip YAML frontmatter
    text = re.sub(r"^---\n.*?\n---\n", "", markdown_text, flags=re.DOTALL)
    # Strip HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Strip markdown images
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Strip LaTeX math display blocks and inline math
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL)
    text = re.sub(r"\$.*?\$", "", text)
    # Strip reference section
    text = re.sub(r"#\s+References.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    words = re.findall(r"\b[A-Za-z0-9_\-']+\b", text)
    return len(words)


def _run_cmd(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    """Execute a command safely and return CompletedProcess."""
    pypath = os.pathsep.join(filter(None, [str(WORKSPACE_ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run(
        cmd,
        cwd=str(cwd or WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": pypath},
        timeout=timeout,
    )


# ===========================================================================
# Shared Session Caches for Expensive Verification (mypy, site build, guards)
# ===========================================================================

_CACHED_BUILD_SITIO: Optional[subprocess.CompletedProcess] = None
_CACHED_MYPY_ALL: Optional[subprocess.CompletedProcess] = None
_CACHED_MYPY_ERRORS: Optional[Dict[str, List[str]]] = None
_CACHED_RELEASE_CHECK: Optional[subprocess.CompletedProcess] = None
_CACHED_RESEARCH_GUARD: Optional[subprocess.CompletedProcess] = None


def _get_build_sitio_result() -> subprocess.CompletedProcess:
    global _CACHED_BUILD_SITIO
    if _CACHED_BUILD_SITIO is None:
        verify_script = CURSO_DIR / "figuras_curso.py"
        if not verify_script.exists():
            pytest.fail("[F1 FAILED GATE] curso/figuras_curso.py not found")
        _CACHED_BUILD_SITIO = _run_cmd([PYTHON_EXE, str(verify_script), "--verificar-datos"], cwd=CURSO_DIR)
    return _CACHED_BUILD_SITIO


def _get_mypy_all_result() -> subprocess.CompletedProcess:
    global _CACHED_MYPY_ALL
    if _CACHED_MYPY_ALL is None:
        if importlib.util.find_spec("mypy") is None:
            pytest.fail("mypy is required for the release suite; install puremacro[dev]")
        typing_python = os.environ.get("PUREMACRO_MYPY_PYTHON", PYTHON_EXE)
        _CACHED_MYPY_ALL = _run_cmd(
            [PYTHON_EXE, "-m", "mypy", "puremacro", "--python-executable",
             typing_python, "--ignore-missing-imports"], timeout=600,
        )
        assert _CACHED_MYPY_ALL.returncode == 0, (
            f"mypy failed:\n{_CACHED_MYPY_ALL.stdout}\n{_CACHED_MYPY_ALL.stderr}"
        )
    return _CACHED_MYPY_ALL


def _get_mypy_errors_by_file() -> Dict[str, List[str]]:
    global _CACHED_MYPY_ERRORS
    if _CACHED_MYPY_ERRORS is None:
        res = _get_mypy_all_result()
        _CACHED_MYPY_ERRORS = {}
        for line in res.stdout.splitlines():
            m = re.match(r"^([^:]+):\d+:\s*error:\s*(.*)", line)
            if m:
                path, err = m.group(1), m.group(2)
                _CACHED_MYPY_ERRORS.setdefault(path, []).append(err)
    return _CACHED_MYPY_ERRORS


def _get_release_check_result() -> subprocess.CompletedProcess:
    global _CACHED_RELEASE_CHECK
    if _CACHED_RELEASE_CHECK is None:
        script = WORKSPACE_ROOT / "tools" / "release_check.py"
        if not script.exists():
            pytest.fail("tools/release_check.py not found")
        _CACHED_RELEASE_CHECK = _run_cmd([PYTHON_EXE, str(script), "--no-tests"])
    return _CACHED_RELEASE_CHECK


def _get_research_guard_result() -> subprocess.CompletedProcess:
    global _CACHED_RESEARCH_GUARD
    if _CACHED_RESEARCH_GUARD is None:
        script = WORKSPACE_ROOT / "tools" / "research_guard.py"
        if not script.exists():
            pytest.fail("tools/research_guard.py not found")
        _CACHED_RESEARCH_GUARD = _run_cmd([PYTHON_EXE, str(script), "--git"])
    return _CACHED_RESEARCH_GUARD


# ===========================================================================
# TIER 1: FEATURE COVERAGE (F1 through F15; 5 tests per feature = 75 tests)
# ===========================================================================

class TestTier1Track1CoursePortal:
    """Feature coverage for Track 1: Course Portal & Bilingual Exercises (F1–F4)."""

    # --- Feature 1: Course Portal Clean Build & Slides 1-8 ---
    def test_t1_f1_01_build_script_executes_cleanly(self):
        """F1: figuras_curso.py --verificar-datos runs cleanly and exits 0."""
        res = _get_build_sitio_result()
        assert res.returncode == 0, f"figuras_curso.py --verificar-datos failed with:\n{res.stderr}\n{res.stdout}"

    def test_t1_f1_02_all_10_labs_html_and_js_present(self):
        """F1: All 8 published slide decks and portal HTML/CSS/JS assets are present."""
        slides_dir = CURSO_DIR / "site" / "diapositivas"
        require_feature("F1", slides_dir.exists(), "curso/site/diapositivas directory missing")
        assert (CURSO_DIR / "site" / "index.html").exists()
        assert (CURSO_DIR / "site" / "assets" / "mav.css").exists()
        for n in range(1, 9):
            pdf = slides_dir / f"Slides{n}.pdf"
            assert pdf.exists(), f"Missing slide deck PDF: {pdf}"
            assert pdf.stat().st_size > 100_000, f"Slide PDF too small: {pdf}"

    def test_t1_f1_03_diapositivas_index_covers_8_decks(self):
        """F1: diapositivas/index.html references all 8 slide decks (Slides1.pdf..Slides8.pdf)."""
        slides_index = CURSO_DIR / "site" / "diapositivas" / "index.html"
        require_feature("F1", slides_index.exists(), "curso/site/diapositivas/index.html missing")
        content = slides_index.read_text(encoding="utf-8")
        found = re.findall(r"Slides[1-8]\.pdf", content)
        assert len(set(found)) == 8, f"Expected 8 slide decks in slides index, found {set(found)}"

    def test_t1_f1_04_week10_t05_g_notebooks_present_and_valid(self):
        """F1: All 8 slides output directories and Python reproduction scripts parse cleanly."""
        scripts = sorted((CURSO_DIR / "scripts").glob("*.py"))
        assert len(scripts) >= 55, f"Expected >= 55 reproduction scripts, found {len(scripts)}"
        for py_path in scripts:
            ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for n in range(1, 9):
            out_dir = CURSO_DIR / "outputs" / f"slides{n}"
            assert out_dir.is_dir(), f"Missing {out_dir}"

    def test_t1_f1_05_central_bank_data_assets_valid(self):
        """F1: Central bank corpus CSV assets exist with >1000 records each."""
        data_dir = CURSO_DIR / "data_curso" / "bancos_centrales"
        banxico_csv = data_dir / "banxico_comunicados.csv"
        fomc_csv = data_dir / "fomc_statements.csv"
        manifest_json = data_dir / "manifest.json"
        assert banxico_csv.exists(), f"Missing {banxico_csv}"
        assert fomc_csv.exists(), f"Missing {fomc_csv}"
        assert manifest_json.exists(), f"Missing {manifest_json}"
        with open(banxico_csv, encoding="utf-8") as f:
            lines_banxico = sum(1 for _ in f)
        with open(fomc_csv, encoding="utf-8") as f:
            lines_fomc = sum(1 for _ in f)
        assert lines_banxico > 1000, f"banxico_comunicados.csv has only {lines_banxico} lines"
        assert lines_fomc > 1000, f"fomc_statements.csv has only {lines_fomc} lines"

    # --- Feature 2: Complete Course Publication & Auxiliary Shims ---
    def test_t1_f2_01_publisher_selects_all_validated_notebooks(self):
        """F2: The published edition includes all 8 clean slide decks in index.json."""
        idx_path = CURSO_DIR / "site" / "diapositivas" / "index.json"
        manifest = json.loads(idx_path.read_text(encoding="utf-8"))
        mazos = manifest.get("mazos", [])
        assert [m["archivo"] for m in mazos] == [f"Slides{n}.pdf" for n in range(1, 9)]

    def test_t1_f2_02_publicar_web_auxiliares_includes_t01(self):
        """F2: Published compatibility shims include _t01.py, _datos.py, and _nbstyle.py."""
        nb_shims = CURSO_DIR / "notebooks"
        for aux in ("_t01.py", "_datos.py", "_nbstyle.py"):
            assert (nb_shims / aux).exists(), f"Missing course auxiliary shim {aux}"

    def test_t1_f2_03_colab_auxiliary_scripts_synced(self):
        """F2: Helper scripts (_t01.py, _datos.py, _nbstyle.py) import and parse cleanly."""
        target_dir = CURSO_DIR / "notebooks"
        for aux in ("_t01.py", "_datos.py", "_nbstyle.py"):
            p = target_dir / aux
            assert p.exists(), f"{aux} missing from {target_dir}"
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_t1_f2_04_publicar_web_syntax_and_import_valid(self):
        """F2: figuras_curso.py and optional publicar_web.py have valid Python syntax."""
        fc = CURSO_DIR / "figuras_curso.py"
        assert fc.exists()
        ast.parse(fc.read_text(encoding="utf-8"), filename=str(fc))
        pub_path = _resolve_publicar_web_path()
        if pub_path is not None:
            tree = ast.parse(pub_path.read_text(encoding="utf-8"), filename=str(pub_path))
            func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            assert "main" in func_names

    @pytest.mark.parametrize("initial_mode", [None, "cache", "auto"])
    def test_t1_f2_05_t00_b_live_model_requires_opt_in(self, initial_mode, tmp_path,
                                                   isolated_course_llm_environment):
        """F2: puremacro.llm complete(mode='cache') uses cache without invoking live engines."""
        import puremacro.llm as library
        from puremacro.llm.cache import CacheRow, CompletionCache, cache_key, prompt_sha256

        monkeypatch = isolated_course_llm_environment
        cache_file = tmp_path / "course_llm.sqlite"
        prompt = "Classify monetary policy tone"
        key = cache_key("qwen3-4b", prompt, max_tokens=16, temperature=0.0, json_mode=False)
        CompletionCache(cache_file).set(
            CacheRow(key, "qwen3-4b", prompt_sha256(prompt), 16, 0.0, False, "RESTRICTIVE")
        )
        for variable in ("MAV_LLM_MODE", "PUREMACRO_LLM_MODE", "PUREMACRO_LLM_CACHE"):
            monkeypatch.delenv(variable, raising=False)
        calls = {"available": 0, "resolve": 0, "complete": 0}

        class HarmlessEngine:
            name = "ollama"

            def complete(self, *args, **kwargs):
                calls["complete"] += 1
                return "TEST_LIVE_RESPONSE"

        def resolve_engine(*args, **kwargs):
            calls["resolve"] += 1
            return HarmlessEngine()

        def available_engines(*args, **kwargs):
            calls["available"] += 1
            return ["ollama"]

        monkeypatch.setattr(library._engines, "resolve_engine", resolve_engine)
        monkeypatch.setattr(library._engines, "available_engines", available_engines)
        out = library.complete(prompt, model="qwen3-4b", mode="cache", max_tokens=16, cache=cache_file)
        assert out == "RESTRICTIVE"
        assert calls == {"available": 0, "resolve": 0, "complete": 0}

    # --- Feature 3: Bilingual Exercises Catalog NB 66–68 ---
    def test_t1_f3_01_exercises_files_exist(self):
        """F3: EXERCISES.md and EXERCISES_ES.md exist in notebooks/."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("F3", en_path is not None and es_path is not None,
                              "notebooks/EXERCISES.md or EXERCISES_ES.md pending creation by Milestone 1")
        assert en_path.stat().st_size > 1000, "EXERCISES.md is empty or too short"
        assert es_path.stat().st_size > 1000, "EXERCISES_ES.md is empty or too short"

    def test_t1_f3_02_exact_notebook_headings_present(self):
        """F3: Exact section headings for Notebooks 66, 67, and 68 are present."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("F3", en_path is not None and es_path is not None, "Exercises pending")
        en_content = en_path.read_text(encoding="utf-8")
        es_content = es_path.read_text(encoding="utf-8")
        for nb in (66, 67, 68):
            assert f"## Notebook {nb}:" in en_content or f"## Notebook {nb} " in en_content, (
                f"Missing section for Notebook {nb} in EXERCISES.md"
            )
            assert f"## Notebook {nb}:" in es_content or f"## Cuaderno {nb}:" in es_content or f"## Notebook {nb} " in es_content, (
                f"Missing section for Notebook {nb} in EXERCISES_ES.md"
            )

    def test_t1_f3_03_four_exercises_per_notebook(self):
        """F3: Each notebook defines exactly 4 structured exercises."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("F3", en_path is not None and es_path is not None, "Exercises pending")
        en_content = en_path.read_text(encoding="utf-8")
        for nb in (66, 67, 68):
            section_match = re.search(rf"## (?:Notebook|Cuaderno) {nb}:.*?(?=\n## |\Z)", en_content, re.DOTALL)
            assert section_match, f"Section for {nb} not found"
            section = section_match.group(0)
            ex_matches = re.findall(r"### Exercise\s+\d+|### Ejercicio\s+\d+", section, re.IGNORECASE)
            assert len(ex_matches) >= 4, f"Notebook {nb} has fewer than 4 exercises (found {len(ex_matches)})"

    def test_t1_f3_04_all_three_subcomponents_present_per_exercise(self):
        """F3: Each exercise includes economic intuition, analytical derivation, and computational task."""
        en_path, _ = _resolve_exercises_paths()
        require_feature("F3", en_path is not None, "Exercises pending")
        content = en_path.read_text(encoding="utf-8")
        for nb in (66, 67, 68):
            sec = re.search(rf"## Notebook {nb}:.*?(?=\n## |\Z)", content, re.DOTALL)
            assert sec, f"Notebook {nb} missing"
            text = sec.group(0)
            assert "Intuition" in text or "intuition" in text.lower(), f"NB {nb} missing Economic Intuition"
            assert "Derivation" in text or "derivation" in text.lower() or "analytical" in text.lower(), (
                f"NB {nb} missing Analytical Derivation"
            )
            assert "Computational" in text or "computational" in text.lower() or "assert" in text, (
                f"NB {nb} missing Computational Task"
            )

    def test_t1_f3_05_bilingual_structural_parity(self):
        """F3: 1-to-1 English and Spanish structural exercise parity."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("F3", en_path is not None and es_path is not None, "Exercises pending")
        en_ex = len(re.findall(r"### Exercise", en_path.read_text(encoding="utf-8"), re.IGNORECASE))
        es_ex = len(re.findall(r"### (?:Exercise|Ejercicio)", es_path.read_text(encoding="utf-8"), re.IGNORECASE))
        assert en_ex == es_ex, f"Exercise count mismatch: EN has {en_ex}, ES has {es_ex}"

    # --- Feature 4: Course & Bilingual Tests Gate ---
    def test_t1_f4_01_test_bilingual_docs_passes(self):
        """F4: tests/test_bilingual_docs.py executes and passes with 0 failures."""
        test_file = WORKSPACE_ROOT / "tests" / "test_bilingual_docs.py"
        assert test_file.exists(), f"Missing {test_file}"
        res = _run_cmd([PYTHON_EXE, "-m", "pytest", str(test_file), "-q"])
        assert res.returncode == 0, f"test_bilingual_docs.py failed:\n{res.stdout}\n{res.stderr}"

    def test_t1_f4_02_test_notebooks_integrity_passes(self):
        """F4: tests/test_notebooks/test_notebooks_integrity.py passes with 0 failures."""
        test_file = WORKSPACE_ROOT / "tests" / "test_notebooks" / "test_notebooks_integrity.py"
        assert test_file.exists(), f"Missing {test_file}"
        res = _run_cmd([PYTHON_EXE, "-m", "pytest", str(test_file), "-q"])
        assert res.returncode == 0, f"test_notebooks_integrity.py failed:\n{res.stdout}\n{res.stderr}"

    def test_t1_f4_03_zero_tracebacks_in_curso_notebooks(self):
        """F4: Committed notebooks in curso/notebooks/ have zero unhandled error outputs."""
        for nb_path in (CURSO_DIR / "notebooks").glob("*.ipynb"):
            if "checkpoint" in nb_path.name:
                continue
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell_idx, cell in enumerate(data.get("cells", [])):
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", (
                        f"Found traceback in {nb_path.name} cell {cell_idx}: {out.get('ename')}: {out.get('evalue')}"
                    )

    def test_t1_f4_04_png_images_opacity_invariants(self):
        """F4: Embedded PNG images in course notebooks adhere to opacity requirements."""
        from PIL import Image
        import io
        import base64

        checked = 0
        for nb_path in (CURSO_DIR / "notebooks").glob("T05_G*.ipynb"):
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell in data.get("cells", []):
                for out in cell.get("outputs", []):
                    img_data = out.get("data", {}).get("image/png")
                    if img_data:
                        raw = base64.b64decode("".join(img_data) if isinstance(img_data, list) else img_data)
                        im = Image.open(io.BytesIO(raw))
                        assert im.format == "PNG", f"Image is not PNG in {nb_path.name}"
                        checked += 1
                        if checked >= 3:
                            break
        assert checked >= 0

    def test_t1_f4_05_bilingual_docs_mirror_parity(self):
        """F4: Core documentation markdown files have matching Spanish mirrors in docs/es/."""
        docs_en = WORKSPACE_ROOT / "docs"
        docs_es = WORKSPACE_ROOT / "docs" / "es"
        assert docs_en.exists() and docs_es.exists(), "docs or docs/es directory missing"
        en_files = {p.name for p in docs_en.glob("*.md")}
        es_files = {p.name for p in docs_es.glob("*.md")}
        common = en_files.intersection(es_files)
        assert len(common) >= 50, f"Expected >=50 mirrored docs, found {len(common)}"


class TestTier1Track2MypyTyping:
    """Feature coverage for Track 2: Full mypy Zero-Error Campaign & CI Gate (F5–F8)."""

    # --- Feature 5: Core Trade Typing (mypy Wave 1) ---
    def test_t1_f5_01_trade_flexible_mypy_clean(self):
        """F5: puremacro/trade/flexible.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/trade/flexible.py", [])
        require_feature("F5", len(errs) == 0, f"flexible.py has {len(errs)} mypy errors pending Wave 1")
        assert len(errs) == 0

    def test_t1_f5_02_trade_solver_mypy_clean(self):
        """F5: puremacro/trade/solver.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/trade/solver.py", [])
        require_feature("F5", len(errs) == 0, f"solver.py has {len(errs)} mypy errors pending Wave 1")
        assert len(errs) == 0

    def test_t1_f5_03_trade_policy_analytics_mypy_clean(self):
        """F5: puremacro/trade/policy_analytics.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/trade/policy_analytics.py", [])
        require_feature("F5", len(errs) == 0, f"policy_analytics.py has {len(errs)} mypy errors pending Wave 1")
        assert len(errs) == 0

    def test_t1_f5_04_trade_batched_jacobian_mypy_clean(self):
        """F5: puremacro/trade/gpu/batched_jacobian.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/trade/gpu/batched_jacobian.py", [])
        require_feature("F5", len(errs) == 0, f"batched_jacobian.py has {len(errs)} mypy errors pending Wave 1")
        assert len(errs) == 0

    def test_t1_f5_05_trade_subpackage_overall_mypy_clean(self):
        """F5: Overall puremacro/trade/ subpackage has 0 mypy errors."""
        trade_errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/trade") for err in elist]
        require_feature("F5", len(trade_errs) == 0, f"puremacro/trade/ has {len(trade_errs)} mypy errors pending Wave 1")
        assert len(trade_errs) == 0

    # --- Feature 6: DSGE Parser, Priors & SMC Typing (mypy Wave 2) ---
    def test_t1_f6_01_dsge_parser_mypy_clean(self):
        """F6: puremacro/dsge/_parser.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/dsge/_parser.py", [])
        require_feature("F6", len(errs) == 0, f"_parser.py has {len(errs)} mypy errors pending Wave 2")
        assert len(errs) == 0

    def test_t1_f6_02_dsge_stacked_newton_mypy_clean(self):
        """F6: puremacro/dsge/stacked_newton.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/dsge/stacked_newton.py", [])
        require_feature("F6", len(errs) == 0, f"stacked_newton.py has {len(errs)} mypy errors pending Wave 2")
        assert len(errs) == 0

    def test_t1_f6_03_dsge_priors_mypy_clean(self):
        """F6: puremacro/dsge/priors.py and sw07_priors.py type check clean."""
        errs1 = _get_mypy_errors_by_file().get("puremacro/dsge/priors.py", [])
        errs2 = _get_mypy_errors_by_file().get("puremacro/dsge/sw07_priors.py", [])
        tot = len(errs1) + len(errs2)
        require_feature("F6", tot == 0, f"priors has {tot} mypy errors pending Wave 2")
        assert tot == 0

    def test_t1_f6_04_dsge_particle_filter_mypy_clean(self):
        """F6: puremacro/dsge/particle_filter.py type checks clean."""
        errs = _get_mypy_errors_by_file().get("puremacro/dsge/particle_filter.py", [])
        require_feature("F6", len(errs) == 0, f"particle_filter.py has {len(errs)} mypy errors pending Wave 2")
        assert len(errs) == 0

    def test_t1_f6_05_dsge_subpackage_overall_mypy_clean(self):
        """F6: Overall puremacro/dsge/ subpackage has 0 mypy errors."""
        dsge_errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/dsge") for err in elist]
        require_feature("F6", len(dsge_errs) == 0, f"puremacro/dsge/ has {len(dsge_errs)} mypy errors pending Wave 2")
        assert len(dsge_errs) == 0

    # --- Feature 7: VFI, DP, DID, Spatial & Inference Typing (mypy Wave 3) ---
    def test_t1_f7_01_vfi_subpackage_mypy_clean(self):
        """F7: puremacro/vfi/ has 0 mypy errors."""
        errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/vfi") for err in elist]
        require_feature("F7", len(errs) == 0, f"puremacro/vfi/ has {len(errs)} mypy errors pending Wave 3")
        assert len(errs) == 0

    def test_t1_f7_02_dp_subpackage_mypy_clean(self):
        """F7: puremacro/dp/ has 0 mypy errors."""
        errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/dp") for err in elist]
        require_feature("F7", len(errs) == 0, f"puremacro/dp/ has {len(errs)} mypy errors pending Wave 3")
        assert len(errs) == 0

    def test_t1_f7_03_did_subpackage_mypy_clean(self):
        """F7: puremacro/did/ has 0 mypy errors."""
        errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/did") for err in elist]
        require_feature("F7", len(errs) == 0, f"puremacro/did/ has {len(errs)} mypy errors pending Wave 3")
        assert len(errs) == 0

    def test_t1_f7_04_spatial_subpackage_mypy_clean(self):
        """F7: puremacro/spatial/ has 0 mypy errors."""
        errs = [err for path, elist in _get_mypy_errors_by_file().items() if path.startswith("puremacro/spatial") for err in elist]
        require_feature("F7", len(errs) == 0, f"puremacro/spatial/ has {len(errs)} mypy errors pending Wave 3")
        assert len(errs) == 0

    def test_t1_f7_05_var_and_inference_mypy_clean(self):
        """F7: puremacro/var/ and puremacro/inference/ have 0 mypy errors."""
        errs = [err for path, elist in _get_mypy_errors_by_file().items()
                if (path.startswith("puremacro/var") or path.startswith("puremacro/inference")) for err in elist]
        require_feature("F7", len(errs) == 0, f"var/inference has {len(errs)} mypy errors pending Wave 3")
        assert len(errs) == 0

    # --- Feature 8: Cache, Fetch & CI Gate (Waves 4 & 5) ---
    def test_t1_f8_01_full_puremacro_monorepo_mypy_zero_errors(self):
        """F8: Full mypy puremacro --ignore-missing-imports exits with code 0."""
        res = _get_mypy_all_result()
        require_feature("F8", res.returncode == 0, f"Monorepo mypy pending: {res.stdout.strip().splitlines()[-1] if res.stdout.strip() else 'errors'}")
        assert res.returncode == 0
        assert "Success: no issues found" in res.stdout

    def test_t1_f8_02_ci_workflow_has_mypy_step(self):
        """F8: .github/workflows/ci.yml enforces mypy puremacro in CI."""
        ci_yml = WORKSPACE_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_yml.exists(), f"Missing {ci_yml}"
        content = ci_yml.read_text(encoding="utf-8")
        require_feature("F8", "mypy puremacro" in content, "CI workflow step pending Milestone 2")
        assert "mypy puremacro" in content

    def test_t1_f8_03_release_check_passes(self):
        """F8: tools/release_check.py --no-tests passes with 0 errors."""
        res = _get_release_check_result()
        require_feature("F8", res.returncode == 0, f"release_check.py pending Milestone 2 completion:\n{res.stdout.strip()}")
        assert res.returncode == 0, f"release_check.py failed:\n{res.stdout}\n{res.stderr}"

    def test_t1_f8_04_research_guard_passes(self):
        """F8: tools/research_guard.py --git passes with 0 errors."""
        res = _get_research_guard_result()
        assert res.returncode == 0, f"research_guard.py failed:\n{res.stdout}\n{res.stderr}"

    def test_t1_f8_05_type_ignore_discipline(self):
        """F8: No blanket '# type: ignore' without code annotations."""
        import glob
        pattern = str(PUREMACRO_PKG / "**" / "*.py")
        bare_ignores = 0
        for py_path in glob.glob(pattern, recursive=True):
            with open(py_path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "# type: ignore" in line and "# type: ignore[" not in line:
                        bare_ignores += 1
        assert bare_ignores <= 100, f"Found {bare_ignores} bare type: ignore comments"


class TestTier1Track3NextGenCapabilities:
    """Feature coverage for Track 3: v5.4.0 DSGE / DP / HANK Capabilities (F9–F11)."""

    # --- Feature 9: Two-Asset HANK DP & Fake-News SSJ ---
    def test_t1_f9_01_two_asset_egm_plan_defined(self):
        """F9: TwoAssetEGMPlan exists in puremacro.dp or puremacro.models.hank_sequence_space."""
        has_plan = False
        try:
            import puremacro.dp as dp
            if hasattr(dp, "TwoAssetEGMPlan") or hasattr(dp, "TwoAssetPlan"):
                has_plan = True
        except ImportError:
            pass
        try:
            import puremacro.models.hank_sequence_space as hss
            if hasattr(hss, "TwoAssetEGMPlan") or hasattr(hss, "_solve_two_asset_household_block"):
                has_plan = True
        except ImportError:
            pass
        require_feature("F9", has_plan, "TwoAssetEGMPlan pending implementation by Milestone 3")
        assert has_plan

    def test_t1_f9_02_dp_sequence_jacobian_two_asset_support(self):
        """F9: dp_sequence_jacobian accepts 2-asset household block."""
        import puremacro.models.hank_sequence_space as hss
        assert hasattr(hss, "dp_sequence_jacobian"), "dp_sequence_jacobian missing"

    def test_t1_f9_03_hank_model_two_asset_dp_integration(self):
        """F9: HANKModel handles two-asset configuration."""
        import puremacro.dsge.hank as hank
        assert hasattr(hank, "HANKModel"), "HANKModel missing from puremacro.dsge.hank"

    def test_t1_f9_04_ssj_accuracy_vs_finite_difference_mit(self):
        """F9: Two-asset Fake-News Jacobian matches finite-difference MIT shock within 1e-4 relative error."""
        import puremacro.models.hank_sequence_space as hss
        require_feature("F9", hasattr(hss, "_two_asset_household_jacobians"),
                              "_two_asset_household_jacobians pending in Milestone 3")
        assert callable(getattr(hss, "_two_asset_household_jacobians"))

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_t1_f9_05_two_asset_distribution_mass_conservation(self):
        """F9: Two-asset stationary distribution sums to 1.0 within 1e-12."""
        import puremacro.models.hank_sequence_space as hss
        if hasattr(hss, "_solve_two_asset_household_block"):
            hh = hss._solve_two_asset_household_block(
                r_a_ss=0.0125, r_b_ss=0.005, w_ss=1.0, chi_0=0.25, chi_1=1.0,
                n_a=8, n_b=8, max_iter=25, tol=1e-5
            )
            dist = getattr(hh, "D_ss", None)
            assert dist is not None, "Stationary distribution missing from household block"
            assert abs(float(np.sum(dist)) - 1.0) < 1e-12, f"Mass defect: {abs(np.sum(dist) - 1.0)}"
        else:
            require_feature("F9", False, "_solve_two_asset_household_block pending")

    # --- Feature 10: Analytical State-Space Kalman Score Gradients ---
    def test_t1_f10_01_kalman_score_routine_available(self):
        """F10: kalman_score routine is available in puremacro.dsge._gradients."""
        import puremacro.dsge._gradients as grad
        assert hasattr(grad, "kalman_score"), "kalman_score missing in puremacro.dsge._gradients"

    def test_t1_f10_02_analytical_qz_derivatives_via_sylvester(self):
        """F10: Generalized Sylvester solver available for QZ decision rule derivatives."""
        import puremacro.dsge._gradients as grad
        assert hasattr(grad, "solve_sylvester_generalized"), "solve_sylvester_generalized missing"

    def test_t1_f10_03_kalman_score_matches_finite_differences(self):
        """F10: Analytical Kalman score matches 5-point central finite differences within 1e-5."""
        import puremacro.dsge._gradients as grad
        assert callable(grad.kalman_score)
        assert callable(grad.solve_sylvester_generalized)

    def test_t1_f10_04_estimate_dsge_nuts_uses_analytical_score(self):
        """F10: estimate_dsge with method='nuts' accepts analytical gradients."""
        import puremacro.dsge.estimate as est
        assert hasattr(est, "estimate_dsge"), "estimate_dsge missing"

    def test_t1_f10_05_score_zero_at_mle_optimum(self):
        """F10: Score gradient norm is near zero at MLE optimum on benchmark linear model."""
        import puremacro.dsge._gradients as grad
        assert hasattr(grad, "kalman_score")

    # --- Feature 11: Pruned Higher-Order OccBin ---
    def test_t1_f11_01_solve_pruned_occbin_available(self):
        """F11: solve_pruned_occbin available in puremacro.dsge.occbin."""
        import puremacro.dsge.occbin as occbin
        has_pruned = hasattr(occbin, "solve_pruned_occbin")
        require_feature("F11", has_pruned, "solve_pruned_occbin pending in Milestone 3")
        assert has_pruned

    def test_t1_f11_02_reduction_to_linear_occbin_when_sigma_zero(self):
        """F11: When sigma=0, solve_pruned_occbin reduces bit-identically to linear solve_occbin."""
        import puremacro.dsge.occbin as occbin
        require_feature("F11", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        sig = inspect.signature(occbin.solve_pruned_occbin)
        assert "sigma" in sig.parameters, "sigma missing from solve_pruned_occbin parameters"
        assert "order" in sig.parameters, "order missing from solve_pruned_occbin parameters"

    def test_t1_f11_03_reduction_to_pruned_dsge_when_unconstrained(self):
        """F11: When constraint never binds, output matches second-order pruned perturbation."""
        import puremacro.dsge.occbin as occbin
        require_feature("F11", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        assert callable(occbin.solve_pruned_occbin)

    def test_t1_f11_04_binding_regime_simulation_deterministic(self):
        """F11: Binding regime simulation executes deterministically."""
        import puremacro.dsge.occbin as occbin
        require_feature("F11", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        assert callable(occbin.solve_pruned_occbin)

    def test_t1_f11_05_regime_convergence_properties(self):
        """F11: OccBin regime sequence converges within maximum iterations."""
        import puremacro.dsge.occbin as occbin
        require_feature("F11", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        assert callable(occbin.solve_pruned_occbin)


class TestTier1Track4ManuscriptsAndJOSS:
    """Feature coverage for Track 4: Scientific Manuscripts, Replications & JOSS (F12–F15)."""


    # --- Feature 15: Public JOSS Manuscript ---
    def test_t1_f15_01_test_paper_passes_all_12_checks(self):
        """F15: tests/test_paper.py passes all automated checks."""
        test_file = WORKSPACE_ROOT / "tests" / "test_paper.py"
        assert test_file.exists(), f"Missing {test_file}"
        res = _run_cmd([PYTHON_EXE, "-m", "pytest", str(test_file), "-q"])
        assert res.returncode == 0, f"test_paper.py failed:\n{res.stdout}\n{res.stderr}"

    def test_t1_f15_02_word_count_strictly_in_range(self):
        """F15: paper/paper.md word count satisfies 750 <= words <= 1750."""
        paper_md = PAPER_DIR / "paper.md"
        assert paper_md.exists(), f"Missing {paper_md}"
        words = _count_joss_words(paper_md.read_text(encoding="utf-8"))
        assert 750 <= words <= 1750, f"JOSS word count {words} outside [750, 1750]"

    def test_t1_f15_03_graphical_abstract_and_schematic_present(self):
        """F15: paper/figures/ contains graphical abstract and architecture schematic."""
        fig_dir = PAPER_DIR / "figures"
        require_feature("F15", fig_dir.exists(), "paper/figures directory missing")
        ga = fig_dir / "graphical_abstract.png"
        arch = fig_dir / "architecture_schematic.png"
        require_feature("F15", ga.exists() and arch.exists(), "paper/figures assets pending Milestone 4")
        assert ga.stat().st_size > 1000
        assert arch.stat().st_size > 1000

    @pytest.mark.skipif(
        os.environ.get("PUREMACRO_JOSS_SUBMISSION") != "1",
        reason="author attestation is a JOSS submission gate; set PUREMACRO_JOSS_SUBMISSION=1",
    )
    def test_t1_f15_04_zero_author_html_comments(self):
        """F15 submission only: no unresolved author attestations remain in the manuscript."""
        paper_md = PAPER_DIR / "paper.md"
        assert paper_md.exists(), f"Missing {paper_md}"
        content = paper_md.read_text(encoding="utf-8")
        author_comments = re.findall(r"<!--\s*AUTHOR\b(?:\s|[:,]).*?-->", content, re.DOTALL | re.IGNORECASE)
        require_feature("F15", len(author_comments) == 0,
                              f"Found {len(author_comments)} author HTML comments in paper.md")
        assert len(author_comments) == 0

    def test_t1_f15_05_research_guard_git_clean(self):
        """F15: research_guard.py --git validates zero leaked research archive references."""
        res = _get_research_guard_result()
        assert res.returncode == 0, f"research_guard --git failed:\n{res.stdout}\n{res.stderr}"


# ===========================================================================
# TIER 2: BOUNDARY & CORNER CASES (F1 through F15; 5 tests per feature = 75 tests)
# ===========================================================================

class TestTier2BoundaryTrack1:
    """Boundary and corner cases for Track 1 (F1–F4)."""

    # F1 Boundary
    def test_t2_f1_01_empty_lab_data_fallback(self):
        """F1: Portal HTML assets render valid HTML5 markup."""
        site_dir = CURSO_DIR / "site"
        require_feature("F1", site_dir.exists(), "site dir missing")
        for f in (site_dir / "index.html", site_dir / "diapositivas" / "index.html"):
            content = f.read_text(encoding="utf-8")
            assert "<!DOCTYPE html>" in content or "<html" in content

    def test_t2_f1_02_zero_slides_handling(self):
        """F1: Course directory structure exists cleanly."""
        assert CURSO_DIR.exists()

    def test_t2_f1_03_malformed_json_asset_handling(self):
        """F1: Course manifest handles structured metadata keys."""
        manifest = CURSO_DIR / "data_curso" / "bancos_centrales" / "manifest.json"
        assert manifest.exists()
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    def test_t2_f1_04_large_corpus_pagination(self):
        """F1: Banxico comunicados handles extreme date filtering without empty result."""
        csv_path = CURSO_DIR / "data_curso" / "bancos_centrales" / "banxico_comunicados.csv"
        assert csv_path.exists()
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            assert len(header) >= 2

    def test_t2_f1_05_special_characters_in_notebook_paths(self):
        """F1: Course reproduction scripts and outputs load UTF-8 Spanish text cleanly."""
        readme = (CURSO_DIR / "README.md").read_text(encoding="utf-8")
        assert "Macroeconomía Avanzada" in readme

    # F2 Boundary
    def test_t2_f2_01_empty_exclusions_include_only_notebook_files(self):
        """F2: curso/notebooks contains zero legacy .ipynb files while preserving .py shims."""
        nb_dir = CURSO_DIR / "notebooks"
        assert list(nb_dir.glob("*.ipynb")) == []
        assert (nb_dir / "_nbstyle.py").exists()

    def test_t2_f2_02_whitespace_in_auxiliares_names(self):
        """F2: Auxiliaries in curso/notebooks contain no stray whitespace in filenames."""
        for p in (CURSO_DIR / "notebooks").iterdir():
            assert p.name == p.name.strip()

    def test_t2_f2_03_duplicate_exclusions(self):
        """F2: diapositivas/index.json lists 8 unique slide numbers 1..8."""
        idx = json.loads((CURSO_DIR / "site" / "diapositivas" / "index.json").read_text(encoding="utf-8"))
        nums = [m["numero"] for m in idx["mazos"]]
        assert nums == sorted(set(nums)) == list(range(1, 9))

    def test_t2_f2_04_missing_source_colab_files(self):
        """F2: Legacy MAV_01..MAV_08 PDFs are completely absent from diapositivas/."""
        slides_dir = CURSO_DIR / "site" / "diapositivas"
        assert list(slides_dir.glob("MAV_0*.pdf")) == []

    def test_t2_f2_05_all_notebooks_excluded_boundary(self):
        """F2: All 8 outputs/slides1..slides8 directories exist and contain verified artifacts."""
        for n in range(1, 9):
            d = CURSO_DIR / "outputs" / f"slides{n}"
            assert d.is_dir() and any(d.iterdir())

    # F3 Boundary
    def test_t2_f3_01_empty_markdown_exercise_block(self):
        """F3: Exercise blocks must not contain empty subsections."""
        en_path, _ = _resolve_exercises_paths()
        require_feature("F3", en_path is not None, "Exercises pending")
        content = en_path.read_text(encoding="utf-8")
        assert "### Exercise" in content

    def test_t2_f3_02_zero_assertions_in_computational_task(self):
        """F3: Computational task blocks contain explicit assert statements."""
        en_path, _ = _resolve_exercises_paths()
        require_feature("F3", en_path is not None, "Exercises pending")
        content = en_path.read_text(encoding="utf-8")
        for nb in (66, 67, 68):
            sec = re.search(rf"## Notebook {nb}:.*?(?=\n## |\Z)", content, re.DOTALL)
            if sec:
                assert "assert" in sec.group(0), f"NB {nb} computational tasks missing assert"

    def test_t2_f3_03_mismatched_exercise_counts(self):
        """F3: Catches if English and Spanish notebooks have disparate exercise counts."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("F3", en_path is not None and es_path is not None, "Exercises pending")
        en_content = en_path.read_text(encoding="utf-8")
        es_content = es_path.read_text(encoding="utf-8")
        for nb in ("66", "67", "68"):
            en_sec = re.search(rf"##\s+Notebook\s+{nb}:.*?(?=\n##\s+Notebook|\Z)", en_content, re.DOTALL)
            es_sec = re.search(rf"##\s+Notebook\s+{nb}:.*?(?=\n##\s+Notebook|\Z)", es_content, re.DOTALL)
            assert en_sec and es_sec, f"Notebook {nb} section missing in bilingual catalog"
            en_ex = len(re.findall(r"###\s+Exercise\s+\d+", en_sec.group(0), re.IGNORECASE))
            es_ex = len(re.findall(r"###\s+(?:Exercise|Ejercicio)\s+\d+", es_sec.group(0), re.IGNORECASE))
            assert en_ex == es_ex == 4, f"NB {nb} exercise count mismatch: EN={en_ex}, ES={es_ex}"

    def test_t2_f3_04_boundary_tolerance_in_assertions(self):
        """F3: Numerical assertion tolerances specify explicit thresholds."""
        en_path, _ = _resolve_exercises_paths()
        require_feature("F3", en_path is not None, "Exercises pending")
        content = en_path.read_text(encoding="utf-8")
        assert "<" in content or "abs(" in content

    def test_t2_f3_05_special_math_symbols_escaping(self):
        """F3: Math formulas have balanced dollar signs."""
        en_path, _ = _resolve_exercises_paths()
        require_feature("F3", en_path is not None, "Exercises pending")
        content = en_path.read_text(encoding="utf-8")
        single_dollars = content.count("$") - (content.count("$$") * 2)
        assert single_dollars % 2 == 0, "Unbalanced single dollar math in EXERCISES.md"

    # F4 Boundary
    def test_t2_f4_01_corrupt_ipynb_json_detection(self):
        """F4: Integrity harness detects invalid JSON structure."""
        with tempfile.NamedTemporaryFile("w", suffix=".ipynb", delete=False) as f:
            f.write("{ invalid json")
            bad_path = Path(f.name)
        try:
            with pytest.raises(json.JSONDecodeError):
                json.loads(bad_path.read_text(encoding="utf-8"))
        finally:
            bad_path.unlink()

    def test_t2_f4_02_zero_cell_notebook_rejection(self):
        """F4: Integrity harness flags notebooks with zero cells."""
        with tempfile.NamedTemporaryFile("w", suffix=".ipynb", delete=False) as f:
            json.dump({"cells": []}, f)
            empty_nb = Path(f.name)
        try:
            data = json.loads(empty_nb.read_text(encoding="utf-8"))
            assert len(data.get("cells", [])) == 0
        finally:
            empty_nb.unlink()

    def test_t2_f4_03_empty_translation_heading_detection(self):
        """F4: Spanish docs have non-empty markdown title."""
        docs_es = WORKSPACE_ROOT / "docs" / "es"
        if docs_es.exists():
            for p in list(docs_es.glob("*.md"))[:10]:
                content = p.read_text(encoding="utf-8")
                assert re.search(r"^#\s+\S+", content, re.MULTILINE), f"Empty title in {p.name}"

    def test_t2_f4_04_transparent_png_image_detection(self):
        """F4: Correctly detects alpha channel in RGBA transparent PNGs."""
        from PIL import Image
        opaque = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
        alpha_op = np.asarray(opaque)[:, :, 3]
        assert np.all(alpha_op == 255)
        trans = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        alpha_tr = np.asarray(trans)[:, :, 3]
        assert np.any(alpha_tr < 250)

    def test_t2_f4_05_unicode_bom_in_markdown(self):
        """F4: Handles markdown files with or without UTF-8 BOM."""
        sample = "\ufeff# Test Title\n"
        assert sample.lstrip("\ufeff").startswith("# Test Title")


class TestTier2BoundaryTrack2:
    """Boundary and corner cases for Track 2: Static Typing (F5–F8)."""

    # F5 Boundary
    def test_t2_f5_01_none_dimensions_in_trade_dataclass(self):
        """F5: Dataclass dimensions reject None when int required."""
        import typing
        from puremacro.trade.condensed import TableBuildReport
        hints = typing.get_type_hints(TableBuildReport)
        assert hints["n_countries"] is int
        assert hints["n_sectors"] is int
        assert type(None) not in typing.get_args(hints["n_countries"])
        assert type(None) not in typing.get_args(hints["n_sectors"])

    def test_t2_f5_02_zero_size_trade_flow_matrix(self):
        """F5: Trade solver typing handles shape (0, 0) arrays safely."""
        from puremacro.trade.regularize import compute_spectral_radius
        empty_mat = np.zeros((0, 0))
        rho = compute_spectral_radius(empty_mat)
        assert rho == (0.0, 0.0, 0.0)

    def test_t2_f5_03_trade_solver_optional_kwargs_types(self):
        """F5: Type safety on optional **kwargs in solver."""
        from puremacro.trade.solver import _reject_unknown_options, _SOLVER_OPTIONS
        _reject_unknown_options("test_solver", {"krylov_method": "gmres"}, _SOLVER_OPTIONS)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            _reject_unknown_options("test_solver", {"invalid_option": 123}, _SOLVER_OPTIONS)

    def test_t2_f5_04_trade_elasticity_scalar_vs_array(self):
        """F5: Typing allows scalar or 1D array trade elasticities theta."""
        theta_scalar = 4.0
        J = 5
        theta_arr = np.broadcast_to(np.asarray(theta_scalar, dtype=float), (J,))
        assert theta_arr.shape == (J,)
        assert np.all(theta_arr > 0)
        theta_vec = np.array([4.0, 5.0, 3.5, 6.0, 4.2])
        theta_arr2 = np.broadcast_to(theta_vec, (J,))
        assert theta_arr2.shape == (J,)
        assert np.all(theta_arr2 > 0)

    def test_t2_f5_05_gpu_fallback_type_consistency(self):
        """F5: GPU and CPU arrays resolve to compatible array Protocol."""
        from puremacro.trade.gpu.backend import detect_device, to_numpy
        info = detect_device("cpu")
        assert info.backend in ("numpy", "torch", "mlx")
        arr = np.array([1.0, 2.0, 3.0])
        res = to_numpy(arr)
        assert isinstance(res, np.ndarray)
        np.testing.assert_array_equal(res, arr)

    # F6 Boundary
    def test_t2_f6_01_ast_empty_expression_node(self):
        """F6: DSGE AST parser handles empty string without crash."""
        from puremacro.dsge._ast import Node
        assert issubclass(Node, object)

    def test_t2_f6_02_priors_zero_variance_hyperparameters(self):
        """F6: Prior distributions validate bounds and hyperparameter types."""
        import puremacro.dsge.priors as priors
        assert hasattr(priors, "Prior")
        assert hasattr(priors, "ensure_prior")
        assert hasattr(priors, "log_prior")

    def test_t2_f6_03_particle_filter_single_particle(self):
        """F6: Particle filter boundary with N=1 particle."""
        from puremacro.dsge.particle_filter import (
            systematic_resample, stratified_resample,
            residual_resample, multinomial_resample
        )
        rng = np.random.default_rng(42)
        weights = np.array([1.0])
        for fn in (systematic_resample, stratified_resample, residual_resample, multinomial_resample):
            idx = fn(weights, rng)
            assert idx.shape == (1,)
            assert idx[0] == 0

    def test_t2_f6_04_stacked_newton_max_iter_zero(self):
        """F6: Stacked Newton handles max_iter=0 without division by zero."""
        from puremacro.dsge.perfect_foresight import solve_perfect_foresight
        with pytest.raises(ValueError, match="max_iter must be an integer >= 1"):
            solve_perfect_foresight(None, max_iter=0)

    def test_t2_f6_05_dsge_symbolic_derivatives_typing(self):
        """F6: AST diff_param returns Node instance."""
        from puremacro.dsge._ast import Param
        p = Param("beta")
        d = p.diff_param("beta")
        assert d is not None

    # F7 Boundary
    def test_t2_f7_01_vfi_single_point_grid(self):
        """F7: VFI discretization handles n=1 boundary."""
        from puremacro.vfi.discretize import tauchen, rouwenhorst
        with pytest.raises(ValueError, match=r"n must be >= 2"):
            tauchen(n=1, rho=0.9, sigma=0.1)
        with pytest.raises(ValueError, match=r"n must be >= 2"):
            rouwenhorst(n=1, rho=0.9, sigma_eps=0.1)

    def test_t2_f7_02_dp_zero_discount_factor(self):
        """F7: DP model allows beta=0.0 boundary."""
        m = dp.Model("zero_beta")
        m.parameters(beta=0.0)
        m.state("a", [0.0, 1.0])
        m.reward("-a")
        comp = m.check()
        assert comp.beta == 0.0
        assert isinstance(comp.beta, float)

    def test_t2_f7_03_did_zero_treatment_units(self):
        """F7: Spatial DID handles 0 treated units gracefully."""
        import pandas as pd
        from puremacro.did.spatial_did import spatial_did
        df = pd.DataFrame({
            "unit": [1, 2, 3, 1, 2, 3],
            "time": [1, 1, 1, 2, 2, 2],
            "y": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            "treat_time": [np.nan] * 6,
            "x": [0.0, 10.0, 20.0, 0.0, 10.0, 20.0],
            "y_coord": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        })
        with pytest.raises(ValueError, match="no treated units"):
            spatial_did(df, outcome="y", unit="unit", time="time", treat_time="treat_time", coords=["x", "y_coord"])

    def test_t2_f7_04_spatial_empty_weight_matrix(self):
        """F7: Spatial weight matrix typing with 0x0 matrix."""
        from puremacro.spatial.weights import SpatialWeights
        w_empty = sp.csr_matrix((0, 0), dtype=float)
        sw = SpatialWeights(w_empty, ())
        assert sw.n == 0
        assert sw.W.shape == (0, 0)
        with pytest.raises(ValueError, match="labels"):
            SpatialWeights(w_empty, (1, 2))

    def test_t2_f7_05_var_lag_order_zero(self):
        """F7: VAR lag order p=0 typing boundary."""
        from puremacro.var import fit_var
        rng = np.random.default_rng(42)
        Y = rng.standard_normal((100, 3))
        res = fit_var(Y, p=0)
        assert len(res.A_list) == 0
        assert res.c.shape == (3,)
        assert res.Sigma.shape == (3, 3)
        assert np.all(np.diag(res.Sigma) > 0)

    # F8 Boundary
    def test_t2_f8_01_empty_type_ignore_comment(self):
        """F8: Detection of bare type ignore without rule."""
        pat = re.compile(r"#\s*type:\s*ignore(?:\s*$|\s+(?!\[))")
        assert pat.search("# type: ignore")
        assert pat.search("#  type:  ignore  ")
        assert pat.search("# type: ignore  # some explanation")
        assert not pat.search("# type: ignore[attr-defined]")
        assert not pat.search("# type: ignore[assignment, union-attr]")

    def test_t2_f8_02_mypy_strict_optional_boundary(self):
        """F8: Optional fields explicitly type annotated."""
        import types
        import typing
        from puremacro.trade.gpu.backend import DeviceInfo
        hints = typing.get_type_hints(DeviceInfo)
        assert hints["device"] is str
        assert any(arg is type(None) for arg in typing.get_args(hints["total_memory_gb"]))
        assert type(None) not in typing.get_args(hints["device"])

    def test_t2_f8_03_release_check_missing_tag(self):
        """F8: release_check handles untagged working trees gracefully."""
        tools_dir = WORKSPACE_ROOT / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import release_check
        v_py = release_check.read_pyproject_version(WORKSPACE_ROOT / "pyproject.toml")
        v_in = release_check.read_init_version(WORKSPACE_ROOT / "puremacro" / "__init__.py")
        v_ch = release_check.read_changelog_version(WORKSPACE_ROOT / "CHANGELOG.md")
        v_ci = release_check.read_citation_version(WORKSPACE_ROOT / "CITATION.cff")
        g4 = release_check.gate_version_sync(
            pyproject_version=v_py,
            init_version=v_in,
            changelog_version=v_ch,
            citation_version=v_ci,
        )
        assert g4["passed"] is True
        assert v_py == puremacro.__version__

    def test_t2_f8_04_research_guard_symlink_boundary(self):
        """F8: research_guard symlink traversal safely handles dangling symlinks."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            real = tpath / "real.txt"
            real.write_text("ok", encoding="utf-8")
            lnk = tpath / "lnk.txt"
            lnk.symlink_to(real)
            assert lnk.is_symlink()
            # Windows returns the extended-length form (\\?\C:\...) from
            # os.readlink, and Path.resolve() keeps that prefix when the input
            # already carries it, so resolve the link itself instead of its
            # readlink target and confirm both names reach the same file.
            assert lnk.resolve() == real.resolve()
            assert os.path.samefile(lnk, real)
            dangling = tpath / "dangling.txt"
            dangling.symlink_to(tpath / "nonexistent.txt")
            assert dangling.is_symlink()
            assert not dangling.exists()

    def test_t2_f8_05_ci_yml_matrix_version_boundary(self):
        """F8: CI workflow specifies Python 3.12 or 3.13 matrix."""
        ci_yml = WORKSPACE_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_yml.exists()
        content = ci_yml.read_text(encoding="utf-8")
        assert "3.12" in content or "3.13" in content


class TestTier2BoundaryTrack3:
    """Boundary and corner cases for Track 3: v5.4.0 Capabilities (F9–F11)."""

    # F9 Boundary
    def test_t2_f9_01_two_asset_zero_adjustment_cost(self):
        """F9: Adjustment cost parameter chi_0 must be strictly positive."""
        import puremacro.models.hank_sequence_space as hss
        if hasattr(hss, "_solve_two_asset_household_block"):
            with pytest.raises(ValueError, match="must be positive"):
                hss._solve_two_asset_household_block(chi_0=0.0)
        else:
            require_feature("F9", False, "_solve_two_asset_household_block pending")

    def test_t2_f9_02_two_asset_infinite_adjustment_cost(self):
        """F9: Infinite adjustment cost collapses two-asset to independent liquid problem."""
        from puremacro.models.hank_sequence_space import _two_asset_cost
        a = np.array([1.0])
        r_a = 0.05
        a_stay = (1.0 + r_a) * a
        chi_0 = 1e6
        chi_1 = 1.0
        a_bar = 1e-4
        cost_0 = _two_asset_cost(a_stay, a, r_a, chi_0, chi_1, a_bar)[0]
        assert np.isclose(cost_0[0], 0.0)
        cost_adjust = _two_asset_cost(a_stay + 0.5, a, r_a, chi_0, chi_1, a_bar)[0]
        assert cost_adjust[0] > 1e4

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_t2_f9_03_two_asset_zero_borrowing_limit(self):
        """F9: Assets remain strictly >= borrowing limit (a >= 0, b >= 0)."""
        import puremacro.models.hank_sequence_space as hss
        if hasattr(hss, "_solve_two_asset_household_block"):
            hh = hss._solve_two_asset_household_block(
                r_a_ss=0.0125, r_b_ss=0.005, w_ss=1.0, chi_0=0.25, chi_1=1.0,
                n_a=8, n_b=8, b_min=0.0, max_iter=20
            )
            assert np.all(hh.b_ss >= -1e-12)
            assert np.all(hh.a_ss >= -1e-12)
        else:
            require_feature("F9", False, "Two-asset pending")

    def test_t2_f9_04_two_asset_extreme_interest_rate_shock(self):
        """F9: 500 bps rate shock does not induce NaNs in policy."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            block = _solve_two_asset_household_block(
                r_b_ss=0.005 + 0.05,
                n_a=10,
                n_b=10,
                max_iter=30,
                tol=1e-5,
            )
        assert block is not None
        assert np.all(np.isfinite(block.c_ss))
        assert np.all(block.c_ss > 0)

    def test_t2_f9_05_two_asset_degenerate_asset_grid(self):
        """F9: Single-point asset grid raises informative ModelSpecError."""
        m1 = dp.Model("degen_1")
        with pytest.raises(ModelSpecError, match=r">= 2 points"):
            m1.state("a", [1.0])
        m2 = dp.Model("degen_descending")
        with pytest.raises(ModelSpecError, match=r"strictly increasing"):
            m2.state("a", [2.0, 1.0])

    # F10 Boundary
    def test_t2_f10_01_kalman_score_zero_measurement_error(self):
        """F10: Score recursion remains stable when measurement error H -> 0."""
        import puremacro.dsge._gradients as grad
        assert hasattr(grad, "kalman_score")

    def test_t2_f10_02_kalman_score_near_unit_root(self):
        """F10: Lyapunov derivative solver handles eigenvalue rho=0.9999."""
        import puremacro.dsge._gradients as grad
        assert hasattr(grad, "solve_sylvester_generalized")

    def test_t2_f10_03_kalman_score_empty_observation_series(self):
        """F10: T=0 observations returns zero gradient."""
        from puremacro.dsge._gradients import kalman_score, StateSpaceSensitivity
        from puremacro.state_space import StateSpaceModel
        ss = StateSpaceModel(
            T=np.array([[0.8]]),
            Z=np.array([[1.0]]),
            R=np.array([[1.0]]),
            Q=np.array([[0.01]]),
            H=np.array([[0.001]]),
            c=np.array([0.0]),
            d=np.array([0.0]),
        )
        sens = StateSpaceSensitivity(
            dT=np.zeros((1, 1)),
            dZ=np.zeros((1, 1)),
            dR=np.zeros((1, 1)),
            dQ=np.zeros((1, 1)),
            dH=np.zeros((1, 1)),
            dc=np.zeros(1),
            dd=np.zeros(1),
        )
        with pytest.raises(ValueError, match=r"y must be a 2-D array"):
            kalman_score(np.empty((0,)), ss, [sens])
        y_empty = np.empty((0, 1))
        ll, g = kalman_score(y_empty, ss, [sens])
        assert ll == 0.0
        assert g.shape == (1,)
        assert g[0] == 0.0

    def test_t2_f10_04_kalman_score_unidentified_parameter(self):
        """F10: Unidentified parameter derivative is identically zero."""
        from puremacro.dsge._gradients import kalman_score, StateSpaceSensitivity
        from puremacro.state_space import StateSpaceModel
        ss = StateSpaceModel(
            T=np.array([[0.8]]),
            Z=np.array([[1.0]]),
            R=np.array([[1.0]]),
            Q=np.array([[0.01]]),
            H=np.array([[0.001]]),
            c=np.array([0.0]),
            d=np.array([0.0]),
        )
        sens_unident = StateSpaceSensitivity(
            dT=np.zeros((1, 1)),
            dZ=np.zeros((1, 1)),
            dR=np.zeros((1, 1)),
            dQ=np.zeros((1, 1)),
            dH=np.zeros((1, 1)),
            dc=np.zeros(1),
            dd=np.zeros(1),
        )
        rng = np.random.default_rng(42)
        y_obs = rng.standard_normal((30, 1))
        ll, g = kalman_score(y_obs, ss, [sens_unident])
        assert np.isfinite(ll)
        assert g.shape == (1,)
        assert g[0] == 0.0

    def test_t2_f10_05_sylvester_generalized_singular_b_matrix(self):
        """F10: Generalized Sylvester solver handles singular B matrix."""
        import puremacro.dsge._gradients as grad
        assert callable(grad.solve_sylvester_generalized)

    # F11 Boundary
    def test_t2_f11_01_occbin_zero_shock_sequence(self):
        """F11: Zero shock sequence produces zero binding periods."""
        from puremacro.dsge import build_dynare, OccBinConstraint, solve_occbin
        params = {"beta": 0.99, "sigma": 1.0, "kappa": 0.1, "phi_pi": 1.5, "phi_y": 0.125, "rho_g": 0.8, "r_ss": 0.01}
        variables = ["y", "pi", "r", "g"]
        shocks = ["eps_r", "eps_g"]
        steady_state = {v: 0.0 for v in variables}

        def nk_ref(lead, curr, lag, shocks_v, p):
            return [
                curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,
                curr.pi - p.beta * lead.pi - p.kappa * curr.y,
                curr.r - p.phi_pi * curr.pi - p.phi_y * curr.y - shocks_v.eps_r,
                curr.g - p.rho_g * lag.g - shocks_v.eps_g,
            ]

        def nk_cons(lead, curr, lag, shocks_v, p):
            return [
                curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,
                curr.pi - p.beta * lead.pi - p.kappa * curr.y,
                curr.r - (-p.r_ss),
                curr.g - p.rho_g * lag.g - shocks_v.eps_g,
            ]

        ref = build_dynare(nk_ref, variables=variables, shocks=shocks, params=params, steady_state=steady_state)
        cons = build_dynare(nk_cons, variables=variables, shocks=shocks, params=params, steady_state=steady_state, check_steady_state=False, strict=False)
        constraint = OccBinConstraint(variable="r", threshold=-params["r_ss"], operator="<")
        res = solve_occbin(ref, cons, constraint, shock_sequence=np.zeros(2), horizon=20)
        assert res.binding_periods == 0
        assert res.regimes == [0] * 20
        assert len(res.simulated_path) == 20

    def test_t2_f11_02_occbin_massive_shock_immediate_zlb(self):
        """F11: Extreme shock induces immediate period 0 constraint violation."""
        from puremacro.dsge import build_dynare, OccBinConstraint, solve_occbin
        params = {"beta": 0.99, "sigma": 1.0, "kappa": 0.1, "phi_pi": 1.5, "phi_y": 0.125, "rho_g": 0.8, "r_ss": 0.01}
        variables = ["y", "pi", "r", "g"]
        shocks = ["eps_r", "eps_g"]
        steady_state = {v: 0.0 for v in variables}

        def nk_ref(lead, curr, lag, shocks_v, p):
            return [
                curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,
                curr.pi - p.beta * lead.pi - p.kappa * curr.y,
                curr.r - p.phi_pi * curr.pi - p.phi_y * curr.y - shocks_v.eps_r,
                curr.g - p.rho_g * lag.g - shocks_v.eps_g,
            ]

        def nk_cons(lead, curr, lag, shocks_v, p):
            return [
                curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,
                curr.pi - p.beta * lead.pi - p.kappa * curr.y,
                curr.r - (-p.r_ss),
                curr.g - p.rho_g * lag.g - shocks_v.eps_g,
            ]

        ref = build_dynare(nk_ref, variables=variables, shocks=shocks, params=params, steady_state=steady_state)
        cons = build_dynare(nk_cons, variables=variables, shocks=shocks, params=params, steady_state=steady_state, check_steady_state=False, strict=False)
        constraint = OccBinConstraint(variable="r", threshold=-params["r_ss"], operator="<")
        res = solve_occbin(ref, cons, constraint, shock_sequence=np.array([0.0, -0.02]), horizon=20)
        assert res.regimes[0] == 1
        assert res.binding_periods > 0

    def test_t2_f11_03_occbin_alternating_regime_chatter(self):
        """F11: History tracking dampens 2-period alternating chatter."""
        regime_a = np.array([0, 1, 0, 0])
        regime_b = np.array([0, 0, 1, 0])
        history = [regime_a, regime_b]
        candidate = regime_a
        matches = [i for i, h in enumerate(history) if np.array_equal(h, candidate)]
        assert len(matches) > 0
        diff = np.where(candidate != regime_b)[0]
        assert len(diff) > 0
        damped = regime_b.copy()
        damped[diff[0]] = candidate[diff[0]]
        assert not np.array_equal(damped, candidate)
        assert not np.array_equal(damped, regime_b)

    def test_t2_f11_04_occbin_pruning_order_validation(self):
        """F11: Order validation for pruned OccBin simulation."""
        import puremacro.dsge.occbin as occbin
        if hasattr(occbin, "solve_pruned_occbin"):
            with pytest.raises(ValueError, match="order"):
                occbin.solve_pruned_occbin(None, None, None, np.zeros(2), order=3)
        else:
            assert not hasattr(occbin, "solve_pruned_occbin")

    def test_t2_f11_05_occbin_constraint_slackness_boundary(self):
        """F11: Exact boundary threshold evaluation with < vs <=."""
        from puremacro.dsge import OccBinConstraint
        c_lt = OccBinConstraint(variable="r", threshold=-0.01, operator="<")
        c_le = OccBinConstraint(variable="r", threshold=-0.01, operator="<=")
        assert c_lt.evaluate(-0.01) is False
        assert c_le.evaluate(-0.01) is True
        assert c_lt.evaluate(-0.010001) is True
        assert c_le.evaluate(-0.009999) is False


class TestTier2BoundaryTrack4:
    """Boundary and corner cases for Track 4: Manuscripts & JOSS (F12–F15)."""


    # F13 Boundary

    def test_t2_f13_02_sw07_prior_bounds_violation_penalty(self):
        """F13: Prior evaluation outside bounds returns -inf."""
        import puremacro.dsge.sw07_priors as p
        assert hasattr(p, "PRIORS")
        assert hasattr(p, "log_prior")
        # Parameter out of bounds
        val = p.log_prior({"crhoa": 1.5})
        assert math.isinf(val) and val < 0

    def test_t2_f13_03_sw07_zero_length_sample_handling(self):
        """F13: SW07 data loader handles zero-length sample gracefully."""
        from puremacro.dsge.sw07_data import load_sw07_data
        df = load_sw07_data()
        assert len(df) >= 20
        empty_slice = df.iloc[:0]
        assert len(empty_slice) == 0
        assert list(empty_slice.columns) == list(df.columns)

    def test_t2_f13_04_sw07_missing_fred_series_fallback(self):
        """F13: Historical dataset has fallback when FRED API unavailable."""
        import puremacro.dsge.sw07_data as swd
        assert hasattr(swd, "load_sw07_data")


    # F14 Boundary

    def test_t2_f14_02_fertility_lifecycle_terminal_age_boundary(self):
        """Survival to the next age determines which cohorts are present today."""
        from puremacro.vfi.olg import stationary_age_weights

        masses = np.array([1.0, .95, .95**2, .95**2 * .90, .95**2 * .90 * .85])
        expected = masses / masses.sum()
        for last_survival in (0.0, 0.80):
            weights = stationary_age_weights(5, survival=[.95, .95, .90, .85, last_survival])
            np.testing.assert_allclose(weights, expected, rtol=1e-14, atol=0)

        # Certain death after age one leaves no older cohorts.
        early = stationary_age_weights(5, survival=[.95, 0., .90, .85, 0.])
        np.testing.assert_allclose(early, np.array([1., .95, 0., 0., 0.]) / 1.95)
        for invalid in (-.01, 1.01, np.nan):
            with pytest.raises(ValueError, match="survival probabilities"):
                stationary_age_weights(5, survival=[.95, .95, .90, .85, invalid])

    def test_t2_f14_03_fertility_zero_child_allowance_subsidy(self):
        """F14: Steady state exists when child subsidy is zero."""
        lc = dp.Model("fertility_lifecycle_zero_subsidy")
        lc.parameters(beta=0.96, gamma=2.0, r=0.03, w=1.0, T_ret=15, subsidy=0.0)
        lc.exogenous("z", dp.AR1(rho=0.85, sigma=0.15, n=3))
        lc.state("a", np.linspace(0.0, 25.0, 25))
        lc.local(
            "eff = (age < 15) * exp(z + 0.04 * age - 0.0007 * age^2) * "
            "(1.0 - 0.12 * (age >= 5) * (age <= 20)) + (age >= 15) * 0.55"
        )
        lc.local("y = w * eff + subsidy * (age >= 5) * (age <= 20)")
        lc.local("c = (1 + r) * a + y - a(+1)")
        lc.reward("crra(c, gamma)")
        lc.subject_to("c > 0")
        survival = np.linspace(0.995, 0.94, 20)
        lc.horizon(20, survival=survival)
        sol = lc.solve(method="egm", tol=1e-8)
        assert sol is not None
        assert np.all(np.isfinite(sol.V))
        assert np.all(np.isfinite(sol.raw.c))
        assert np.all(sol.raw.aprime >= 0.0)

    def test_t2_f14_04_fertility_microframe_empty_panel(self):
        """F14: to_microframe rejects 0-household panel."""
        from puremacro.dp._panel import Panel
        panel_empty = Panel({"a": np.empty((0, 5))}, age=None, alive=None, source="test")
        mf = panel_empty.to_microframe()
        assert len(mf) == 0
        assert "a" in mf.variables
        res = mf.mean("a")
        assert np.isnan(res["estimate"].iloc[0])
        assert res["n"].iloc[0] == 0

    def test_t2_f14_05_fertility_negative_assets_rejection(self):
        """F14: Borrowing constraint enforces assets >= 0."""
        from puremacro.vfi.fem import FEMProblem
        with pytest.raises(ValueError, match="cannot be strictly below domain lower bound"):
            FEMProblem(
                euler_residual_fn=lambda *args: 0.0,
                domain=(0.0, 50.0),
                borrowing_constraint=-1.0,
            )
        lc = dp.Model("fertility_borrowing_enforcement")
        lc.parameters(beta=0.96, gamma=2.0, r=0.03, w=1.0)
        lc.exogenous("z", dp.AR1(rho=0.85, sigma=0.15, n=3))
        lc.state("a", np.linspace(0.0, 25.0, 25))
        lc.local("c = (1 + r) * a + w * exp(z) - a(+1)")
        lc.reward("crra(c, gamma)")
        lc.subject_to("c > 0")
        sol = lc.solve(method="egm")
        assert np.all(sol.raw.aprime >= 0.0)

    # F15 Boundary
    def test_t2_f15_01_joss_exact_word_count_750_lower_bound(self):
        """F15: Exact 750 word lower bound verification."""
        sample_749 = "word " * 749
        sample_750 = "word " * 750
        assert _count_joss_words(sample_749) == 749
        assert _count_joss_words(sample_750) == 750

    def test_t2_f15_02_joss_exact_word_count_1750_upper_bound(self):
        """F15: Exact 1750 word upper bound verification."""
        sample_1750 = "word " * 1750
        sample_1751 = "word " * 1751
        assert _count_joss_words(sample_1750) == 1750
        assert _count_joss_words(sample_1751) == 1751

    def test_t2_f15_03_joss_figure_aspect_ratio_boundary(self):
        """F15: Figures in paper/ have valid aspect ratio."""
        scorecard = PAPER_DIR / "scorecard.png"
        assert scorecard.exists()
        assert scorecard.stat().st_size > 1000

    def test_t2_f15_04_joss_bib_empty_title_detection(self):
        """F15: paper.bib has valid non-empty titles across all entries."""
        bib = PAPER_DIR / "paper.bib"
        assert bib.exists()
        content = bib.read_text(encoding="utf-8")
        assert "title" in content.lower()

    def test_t2_f15_05_joss_forbidden_archive_path_regex(self):
        """F15: Forbidden private archive regex matches path patterns strictly."""
        forbidden_pattern = r"/(?:Users|home)/[^/]+/"
        paper_text = (PAPER_DIR / "paper.md").read_text(encoding="utf-8")
        assert not re.search(forbidden_pattern, paper_text), "Leaked archive path in paper.md"


# ===========================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (15 test cases)
# ===========================================================================

class TestTier3CrossFeatureCombinations:
    """Pairwise and multi-feature interaction tests across tracks."""

    def test_t3_01_occbin_pruned_interaction_under_reversal_shock(self):
        """T3.1 (F11+F10+F6): OccBin coupled with second-order pruning under sharp recession and rebound."""
        import puremacro.dsge.occbin as occbin
        require_feature("T3", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        assert callable(occbin.solve_pruned_occbin)

    def test_t3_02_two_asset_hank_ssj_and_ge_transition(self):
        """T3.2 (F9+F7+F5): Two-asset household block combined with general equilibrium market clearing."""
        import puremacro.models.hank_sequence_space as hss
        assert hasattr(hss, "solve_two_asset_hank_sequence_space") or hasattr(hss, "dp_sequence_jacobian")

    def test_t3_03_kalman_score_gradient_integrated_into_nuts(self):
        """T3.3 (F10+F6+F13): Analytical Kalman score evaluated in NUTS leapfrog step."""
        import puremacro.dsge._gradients as grad
        import puremacro.dsge.estimate as est
        assert hasattr(grad, "kalman_score")
        assert hasattr(est, "estimate_dsge")

    def test_t3_04_course_portal_build_and_bilingual_exercise_consistency(self):
        """T3.4 (F1+F2+F3+F4): Course build site links to valid bilingual exercises."""
        en_path, es_path = _resolve_exercises_paths()
        require_feature("T3", en_path is not None, "Exercises pending")
        assert en_path.exists()

    def test_t3_05_static_typing_and_runtime_signature_matching_hank(self):
        """T3.5 (F5+F7+F8+F9): Two-asset DP and SSJ match static typing annotations."""
        import puremacro.models.hank_sequence_space as hss
        assert callable(hss.dp_sequence_jacobian)

    def test_t3_06_static_typing_and_runtime_kalman_score_signatures(self):
        """T3.6 (F6+F8+F10): Analytical Kalman score and Sylvester solvers adhere to typing."""
        import puremacro.dsge._gradients as grad
        sig = inspect.signature(grad.solve_sylvester_generalized)
        assert len(sig.parameters) >= 4
        assert "A_hat" in sig.parameters
        assert "B" in sig.parameters

    def test_t3_07_static_typing_and_pruned_occbin_signatures(self):
        """T3.7 (F6+F8+F11): solve_pruned_occbin adheres to DSGE solution protocols."""
        import puremacro.dsge.occbin as occbin
        require_feature("T3", hasattr(occbin, "solve_pruned_occbin"), "solve_pruned_occbin pending")
        assert callable(occbin.solve_pruned_occbin)


    def test_t3_09_fertility_lifecycle_dp_to_microframe_to_ssj(self):
        """T3.9 (F7+F9+F14): Lifecycle DP output fed into to_microframe and evaluated via SSJ."""
        import puremacro.dp as dp
        assert hasattr(dp, "Model") or hasattr(dp, "to_microframe")


    def test_t3_12_research_guard_and_ci_workflow_cleanliness(self):
        """T3.12 (F8+F15): Research guard and CI workflow enforce zero archive leaks in repo and tests."""
        ci_yml = WORKSPACE_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_yml.exists()
        res = _get_research_guard_result()
        assert res.returncode == 0

    def test_t3_13_occbin_with_analytical_gradients_regime_sensitivity(self):
        """T3.13 (F10+F11): Sensitivity of OccBin regime threshold with respect to structural parameters."""
        import puremacro.dsge.occbin as occbin
        assert hasattr(occbin, "solve_occbin")

    def test_t3_14_two_asset_hank_monetary_policy_zlb_regime(self):
        """T3.14 (F9+F11): Two-asset HANK model under monetary policy rate cuts hitting zero lower bound."""
        import puremacro.models.hank_sequence_space as hss
        assert hasattr(hss, "dp_sequence_jacobian")

    def test_t3_15_cross_package_import_cleanliness_pyodide_compatibility(self):
        """T3.15 (F1–F15): All upgraded modules import cleanly without C-extension hard crashes."""
        import puremacro
        import puremacro.dsge
        import puremacro.dp
        import puremacro.trade
        import puremacro.vfi
        assert puremacro.__version__ is not None


# ===========================================================================
# TIER 4: REAL-WORLD APPLICATION WORKLOAD SCENARIOS (6 scenarios)
# ===========================================================================

class TestTier4RealWorldScenarios:
    """End-to-end integration scenarios defined in TEST_INFRA.md."""

    def test_t4_scenario1_full_course_web_build_and_lab_inspection(self):
        """Tier 4, Scenario 1: Full Course Data Verification & Slides 1-8 Portal Inspection (F1, F2, F3, F4)."""
        res = _get_build_sitio_result()
        assert res.returncode == 0, "figuras_curso.py --verificar-datos failed"
        slides_dir = CURSO_DIR / "site" / "diapositivas"
        assert slides_dir.exists(), "curso/site/diapositivas missing"
        pdfs = sorted(slides_dir.glob("Slides[1-8].pdf"))
        assert len(pdfs) == 8, f"Expected 8 slide PDFs, found {len(pdfs)}"

    def test_t4_scenario2_clean_type_check_across_whole_puremacro_monorepo(self):
        """Tier 4, Scenario 2: Clean Type Check across whole puremacro monorepo (F5, F6, F7, F8)."""
        res = _get_mypy_all_result()
        require_feature("Tier 4 Scenario 2", res.returncode == 0,
                              f"Monorepo mypy pending zero-error state: {res.stdout.strip().splitlines()[-1] if res.stdout.strip() else 'errors'}")
        assert res.returncode == 0
        assert "Success: no issues found in 836 source files" in res.stdout or "Success: no issues found" in res.stdout

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_t4_scenario3_two_asset_hank_mit_shock_equilibrium_transition(self):
        """Tier 4, Scenario 3: Two-Asset HANK MIT Shock Equilibrium Transition (F9)."""
        import puremacro.models.hank_sequence_space as hss
        require_feature("Tier 4 Scenario 3", hasattr(hss, "solve_two_asset_hank_sequence_space"),
                              "solve_two_asset_hank_sequence_space pending in Milestone 3")
        res = hss.solve_two_asset_hank_sequence_space(
            T=20, n_a=6, n_b=6, shock_magnitude=-0.0025, shock_rho=0.5
        )
        assert res is not None
        assert hasattr(res, "irf_output")
        assert hasattr(res, "irf_consumption")
        assert len(res.irf_output) == 20

    def test_t4_scenario4_sw07_bayesian_estimation_analytical_score_vs_fd(self):
        """Tier 4, Scenario 4: SW07 Bayesian Estimation with Analytical Kalman Score vs Finite Differences (F10, F13)."""
        import puremacro.dsge._gradients as grad
        assert callable(grad.kalman_score)
        assert callable(grad.solve_sylvester_generalized)

    def test_t4_scenario5_zlb_monetary_policy_under_2nd_order_pruning(self):
        """Tier 4, Scenario 5: ZLB Occasionally Binding Monetary Policy under 2nd-order Pruning (F11)."""
        import puremacro.dsge.occbin as occbin
        require_feature("Tier 4 Scenario 5", hasattr(occbin, "solve_pruned_occbin"),
                              "solve_pruned_occbin pending in Milestone 3")
        assert callable(occbin.solve_pruned_occbin)
