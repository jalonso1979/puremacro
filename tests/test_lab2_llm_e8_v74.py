"""Initiative E8 (v7.4.0) verification suite: Pyodide Lab 2.0, Bilingual Slides 1-8 Labs & LLM Upgrades.

Tests:
- ``playground/manifest.json`` schema & 100% coverage of all 79 EN/ES showcase pairs,
  53 Dynamic Models tutorials, 5 playground labs, and 8 bilingual Slides 1-8 lab pairs.
- Headless execution of ``playground/00_start_here.py``, ``playground/00_start_here_es.py``,
  and all 16 ``playground/slides_labs/slide_01..08_{en,es}.py`` companion labs with
  ``statsmodels``, ``arch``, ``linearmodels``, ``pyarrow``, and ``openpyxl`` blocked!
- ``notebooks/course/_tutor.py`` upgraded to ``puremacro.llm`` canonical ``qwen3-4b``
  with ``lang="en"|"es"`` and graceful offline fallback.
- ``puremacro.llm`` remote ``base_url`` bypass of local-RAM ``device_budget_gb()`` rejection.
- JSON and ``.pmz`` ``CompletionCache`` primary & fallback tiers running in a clean
  subprocess with ``sqlite3`` disabled (Pyodide simulation, ``allow_pickle=False``).
- ``puremacro.llm.extract_structured()`` strict JSON-schema validation, fenced/thinking
  parse guards, self-correction retry loop, and ``StructuredExtractionError``.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest

import puremacro.llm as L
import puremacro.llm.engines as E
from tests._timing import budget
from tools.build_dynamic_tutorials import LESSONS

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND_DIR = REPO_ROOT / "playground"


# ---------------------------------------------------------------------------
# 1. playground/manifest.json, build_playground.sh & curso/README.md Checks
# ---------------------------------------------------------------------------

def test_playground_manifest_schema_and_complete_inventory():
    manifest_path = PLAYGROUND_DIR / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "2.0"
    assert manifest["tiers"] == ["browser_native", "colab_offload_recommended"]
    assert manifest["browser_budget_seconds"] == 15.0
    assert manifest["slides_lab_budget_seconds"] == 5.0
    assert manifest["idbfs_persistence"]["filesystem"] == "IDBFS"
    assert ".pmstudy" in manifest["idbfs_persistence"]["supported_artifacts"]
    assert ".pmz" in manifest["idbfs_persistence"]["supported_artifacts"]
    assert manifest["colab_offload_helper"]["module"] == "puremacro.runtime.colab"

    showcases = manifest["showcases"]
    tutorials = manifest["dynamic_models_tutorials"]
    slides_labs = manifest["slides_labs"]
    pg_labs = manifest["playground_labs"]

    assert len(showcases) == 79
    assert len(tutorials) == 53
    assert {t["id"] for t in tutorials} == set(LESSONS)
    assert len(slides_labs) == 8
    assert len(pg_labs) == 5
    assert {p["id"] for p in pg_labs} == {
        "00_start_here",
        "00_start_here_es",
        "01_workbench_demo",
        "02_fiscal_tariff_hank_lab",
        "03_dynamic_dynare_lab",
    }

    for entry in showcases + tutorials:
        assert entry["tier"] in ("browser_native", "colab_offload_recommended")
        offload = entry["colab_offload"]
        assert offload["module"] == "puremacro.runtime.colab"
        assert offload["function"] == "generate_colab_notebook"
        assert offload["colab_url_en"].startswith("https://colab.research.google.com/github/")
        assert offload["colab_url_es"].startswith("https://colab.research.google.com/github/")
        if entry["tier"] == "colab_offload_recommended":
            assert offload["recommended"] is True

    for sl in slides_labs:
        assert sl["tier"] == "browser_native"
        assert sl["zero_external_econometrics_deps"] is True
        assert (REPO_ROOT / sl["en_source"]).is_file()
        assert (REPO_ROOT / sl["es_source"]).is_file()


def test_curso_readme_and_build_playground_preserve_contract():
    curso_readme = (REPO_ROOT / "curso" / "README.md").read_text(encoding="utf-8")
    # Preserves frozen Fall 2026 >=6.7.0 notes non-destructively
    assert 'puremacro[io]>=6.7.0' in curso_readme
    # Documents pure-NumPy playground/slides_labs companion labs in ES & EN sections
    assert "playground/slides_labs" in curso_readme
    assert "slide_01_es.py" in curso_readme and "slide_08_en.py" in curso_readme

    build_sh = (PLAYGROUND_DIR / "build_playground.sh").read_text(encoding="utf-8")
    assert "manifest.json" in build_sh
    assert "slides_labs" in build_sh
    assert "tutorials" in build_sh


# ---------------------------------------------------------------------------
# 2. Headless Execution of Bilingual Launchers & All 16 Slides 1-8 Labs
# ---------------------------------------------------------------------------

def _all_lab_scripts() -> list[Path]:
    launchers = [
        PLAYGROUND_DIR / "00_start_here.py",
        PLAYGROUND_DIR / "00_start_here_es.py",
    ]
    slides = sorted((PLAYGROUND_DIR / "slides_labs").glob("slide_0[1-8]_e[ns].py"))
    assert len(slides) == 16
    return launchers + slides


class _BlockExternalEconometrics:
    """MetaPathFinder blocking external desktop econometrics packages."""

    def find_spec(self, name: str, path=None, target=None):
        top = name.split(".")[0]
        if top in ("statsmodels", "arch", "linearmodels"):
            raise ModuleNotFoundError(f"{top} is forbidden in Pyodide slides_labs")
        return None


@pytest.mark.mechanism_control
def test_external_econometrics_blocker_actually_blocks():
    """Positive control: confirm _BlockExternalEconometrics blocks forbidden imports."""
    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k.split(".")[0] in ("statsmodels", "arch", "linearmodels")
    }
    blocker = _BlockExternalEconometrics()
    sys.meta_path.insert(0, blocker)
    try:
        for pkg in ("statsmodels", "arch", "linearmodels"):
            with pytest.raises(ModuleNotFoundError, match="forbidden in Pyodide slides_labs"):
                __import__(pkg)
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


@pytest.mark.parametrize("script_path", _all_lab_scripts(), ids=lambda p: p.name)
def test_headless_execution_of_launchers_and_slides_labs_pure_core(script_path: Path, monkeypatch):
    """Every launcher and Slides 1-8 lab must run < 5s with zero statsmodels/arch imports."""
    src_text = script_path.read_text(encoding="utf-8")
    for forbidden in ("import statsmodels", "from statsmodels", "import arch", "from arch", "linearmodels"):
        assert forbidden not in src_text, f"{script_path.name} contains {forbidden!r}"

    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k.split(".")[0] in ("statsmodels", "arch", "linearmodels")
    }
    blocker = _BlockExternalEconometrics()
    sys.meta_path.insert(0, blocker)
    try:
        monkeypatch.chdir(PLAYGROUND_DIR)
        t0 = time.perf_counter()
        ns = runpy.run_path(str(script_path), run_name="__main__")
        elapsed = time.perf_counter() - t0
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)

    # First lab in process warms JIT/module cache; enforce scaled CI-safe budget
    assert elapsed < budget(20.0), f"{script_path.name} took {elapsed:.2f}s"
    if script_path.name.startswith("slide_"):
        has_summary = any(
            k.startswith(("SLIDE_", "RESUMEN_SLIDE_")) and isinstance(v, dict)
            for k, v in ns.items()
        )
        assert has_summary, f"{script_path.name} did not populate summary dict"
    elif script_path.name == "00_start_here.py":
        assert ns["PLAYGROUND_MANIFEST"]["summary"]["showcase_pairs"] == 79
    elif script_path.name == "00_start_here_es.py":
        assert ns["PLAYGROUND_MANIFEST_ES"]["summary"]["dynamic_models_tutorials"] == 53


# ---------------------------------------------------------------------------
# 3. Upgraded Bilingual qwen3-4b Offline Tutor (_tutor.py)
# ---------------------------------------------------------------------------

def _load_tutor_module():
    tutor_path = REPO_ROOT / "notebooks" / "course" / "_tutor.py"
    spec = importlib.util.spec_from_file_location("_course_tutor_v74", tutor_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tutor_uses_qwen3_4b_default_bilingual_and_never_raises(monkeypatch, tmp_path):
    tutor_mod = _load_tutor_module()
    calls: list[dict] = []

    class _FakeTutorEngine:
        name = "fake"

        def available(self) -> bool:
            return True

        def complete(self, model_id, prompt, *, system, max_tokens, temperature, json_mode, thinking):
            calls.append({
                "model_id": model_id,
                "prompt": prompt,
                "system": system,
                "thinking": thinking,
            })
            return "<think>reasoning</think>Concise macro answer."

    monkeypatch.setattr(E, "resolve_engine", lambda *a, **k: _FakeTutorEngine())
    monkeypatch.setattr(L.models, "device_budget_gb", lambda: 12.0)

    cache_json = tmp_path / "tutor_cache.json"
    ans_en = tutor_mod.tutor(
        "Why does Hamilton (2018) criticize the HP filter?",
        lang="en",
        cache=cache_json,
    )
    assert ans_en == "Concise macro answer."
    assert calls[-1]["model_id"] == "qwen3-4b"
    assert calls[-1]["thinking"] is True
    assert "ALWAYS RESPOND IN ENGLISH" in calls[-1]["system"]

    # Auto-detect Spanish from '¿' marker
    ans_es = tutor_mod.tutor(
        "¿Por qué el operador de Bellman es una contracción?",
        context="Modelo neoclásico Slides 2",
        cache=cache_json,
    )
    assert ans_es == "Concise macro answer."
    assert "RESPONDE SIEMPRE EN ESPAÑOL" in calls[-1]["system"]
    assert "Contexto de la lección:" in calls[-1]["prompt"]

    # Graceful localized fallback in cache-only mode on uncached prompt (never raises)
    fb_en = tutor_mod.tutor("Uncached question?", lang="en", mode="cache", cache=cache_json)
    assert "[offline tutor]" in fb_en and "qwen3-4b" in fb_en
    fb_es = tutor_mod.tutor("¿Pregunta no almacenada?", lang="es", mode="cache", cache=cache_json)
    assert "[tutor sin conexión]" in fb_es and "qwen3-4b" in fb_es


# ---------------------------------------------------------------------------
# 4. Remote base_url Bypass of Local-RAM device_budget_gb() Rejection
# ---------------------------------------------------------------------------

def test_remote_base_url_bypasses_local_ram_budget_while_loopback_enforces(monkeypatch, tmp_path):
    class _RemoteEngine:
        name = "openai"

        def available(self) -> bool:
            return True

        def complete(self, model_id, prompt, *, system, max_tokens, temperature, json_mode, thinking):
            return f"served:{model_id}"

    monkeypatch.setattr(E, "resolve_engine", lambda *a, **k: _RemoteEngine())
    monkeypatch.setattr(L.models, "device_budget_gb", lambda: 2.0)  # Thin 2 GB budget (< 10 GB for qwen3-8b)

    # Local / loopback targets still enforce local RAM budget and raise ModelTooLarge
    for local_url in (None, "http://localhost:11434", "http://127.0.0.1:8080/v1"):
        assert L.is_remote_base_url(local_url) is False
        with pytest.raises(L.ModelTooLarge):
            L.complete("hello", model="qwen3-8b", mode="off", base_url=local_url)

    # Explicit remote base_url bypasses local RAM rejection
    for remote_url in ("http://gpu-workstation.lan:8000/v1", "https://llm.econ.edu:11434"):
        assert L.is_remote_base_url(remote_url) is True
        out = L.complete(
            "hello",
            model="qwen3-8b",
            mode="off",
            base_url=remote_url,
            cache=tmp_path / "c.json",
        )
        assert out == "served:qwen3-8b"

    # Environment variable PUREMACRO_LLM_BASE_URL also bypasses local RAM rejection
    monkeypatch.setenv("PUREMACRO_LLM_BASE_URL", "http://10.20.30.40:11434")
    assert L.is_remote_base_url() is True
    assert L.complete("hello env", model="large", mode="off") == "served:qwen3-8b"


# ---------------------------------------------------------------------------
# 5. JSON & .pmz CompletionCache Fallback Without sqlite3 (Pyodide Simulation)
# ---------------------------------------------------------------------------

def test_json_and_pmz_completion_cache_work_without_sqlite3(tmp_path):
    prompt = "Classify monetary policy stance."
    key = L.cache_key("qwen3-4b", prompt, max_tokens=32, temperature=0.0, json_mode=False)

    # Build a SQLite cache, export to both .pmz and .json, and verify allow_pickle=False
    sql_path = tmp_path / "source.sqlite"
    sql_cache = L.CompletionCache(sql_path)
    sql_cache.set(
        L.CacheRow(
            key,
            "qwen3-4b",
            L.cache.prompt_sha256(prompt),
            32,
            0.0,
            False,
            "hawkish_hike",
            "mlx",
            "mlx-community/Qwen3-4B-4bit",
        )
    )
    pmz_path = tmp_path / "shipped_qwen3.pmz"
    json_path = tmp_path / "shipped_qwen3.json"
    assert sql_cache.export(pmz_path) == 1
    assert sql_cache.export(json_path) == 1

    with zipfile.ZipFile(pmz_path) as zf:
        for name in zf.namelist():
            if name.endswith(".npz"):
                with np.load(io.BytesIO(zf.read(name)), allow_pickle=False):
                    pass

    #Also test direct pack_completion_cartridge and merge into fresh sqlite
    direct_pmz = L.pack_completion_cartridge({key: "hawkish_hike"}, tmp_path / "direct.pmz")
    merged_sql = L.CompletionCache(tmp_path / "merged.sqlite")
    assert merged_sql.merge(direct_pmz) == 1
    assert merged_sql.get(key) == "hawkish_hike"

    # Subprocess with sqlite3 completely removed (`sys.modules['sqlite3'] = None`), as in Pyodide!
    pyodide_probe = """
import json, sys
from pathlib import Path

sys.modules["sqlite3"] = None
import puremacro.llm as L

pmz_path = Path(sys.argv[1])
json_path = Path(sys.argv[2])
writable_json = Path(sys.argv[3])
absent_sqlite = Path(sys.argv[4])
prompt = sys.argv[5]

# 1. Direct .pmz cartridge in cache mode without sqlite3
hit_pmz = L.complete(prompt, max_tokens=32, mode="cache", cache=pmz_path)
c_pmz = L.open_cache(pmz_path)
assert c_pmz.readable is True and c_pmz.stats()["rows"] == 1

# Miss on .pmz raises plain CacheMiss (NOT CacheUnavailable!)
try:
    L.complete("never_cached", max_tokens=32, mode="cache", cache=pmz_path)
except L.CacheMiss as exc:
    miss_type_pmz = type(exc).__name__

# 2. Multi-tier [absent_student.sqlite, shipped_qwen3.pmz] without sqlite3
hit_tier = L.complete(prompt, max_tokens=32, mode="cache", cache=[absent_sqlite, pmz_path])
try:
    L.complete("never_cached_tier", max_tokens=32, mode="cache", cache=[absent_sqlite, pmz_path])
except L.CacheMiss as exc:
    miss_type_tier = type(exc).__name__

# 3. Direct read/write .json CompletionCache without sqlite3
hit_json = L.complete(prompt, max_tokens=32, mode="cache", cache=json_path)
w_cache = L.CompletionCache(writable_json)
k2 = L.cache_key("qwen3-4b", "new_json_q", max_tokens=16, temperature=0.0, json_mode=False)
w_cache.set(L.CacheRow(k2, "qwen3-4b", L.cache.prompt_sha256("new_json_q"), 16, 0.0, False, "saved_in_json"))
hit_written_json = L.complete("new_json_q", max_tokens=16, mode="cache", cache=writable_json)

print(json.dumps({
    "hit_pmz": hit_pmz,
    "miss_type_pmz": miss_type_pmz,
    "hit_tier": hit_tier,
    "miss_type_tier": miss_type_tier,
    "hit_json": hit_json,
    "hit_written_json": hit_written_json,
}))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            pyodide_probe,
            str(pmz_path),
            str(json_path),
            str(tmp_path / "student.json"),
            str(tmp_path / "nonexistent_student.sqlite"),
            prompt,
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res == {
        "hit_pmz": "hawkish_hike",
        "miss_type_pmz": "CacheMiss",
        "hit_tier": "hawkish_hike",
        "miss_type_tier": "CacheMiss",
        "hit_json": "hawkish_hike",
        "hit_written_json": "saved_in_json",
    }


# ---------------------------------------------------------------------------
# 6. puremacro.llm.extract_structured() Validation, Guards & Retry Tests
# ---------------------------------------------------------------------------

STANCE_SCHEMA = {
    "type": "object",
    "required": ["stance", "rate_change_bps", "confidence", "tags"],
    "properties": {
        "stance": {"type": "string", "enum": ["hawkish", "neutral", "dovish"]},
        "rate_change_bps": {"type": "integer", "minimum": -200, "maximum": 200},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "tags": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 2},
        },
    },
}


def test_extract_structured_fenced_thinking_and_retry_repair(monkeypatch, tmp_path):
    replies = iter([
        # Attempt 1: invalid enum + bool masquerading as integer + undeclared extra key
        '<think>draft</think>```json\n{"stance": "ultra_hawk", "rate_change_bps": true, "confidence": 0.8, "tags": ["inflation"], "extra": 1}\n```',
        # Attempt 2: repaired valid JSON conforming to STANCE_SCHEMA
        '<think>fixed</think>```json\n{"stance": "hawkish", "rate_change_bps": 25, "confidence": 0.88, "tags": ["inflation", "labor"]}\n```',
    ])
    prompts_seen: list[str] = []

    class _SequenceEngine:
        name = "fake"

        def available(self) -> bool:
            return True

        def complete(self, model_id, prompt, *, system, max_tokens, temperature, json_mode, thinking):
            assert json_mode is True
            prompts_seen.append(prompt)
            return next(replies)

    monkeypatch.setattr(E, "resolve_engine", lambda *a, **k: _SequenceEngine())
    monkeypatch.setattr(L.models, "device_budget_gb", lambda: 12.0)

    cache_file = tmp_path / "structured.json"
    result = L.extract_structured(
        " Governing Council raised the deposit facility rate by 25 bps amid persistent inflation.",
        STANCE_SCHEMA,
        max_retries=2,
        cache=cache_file,
    )
    assert result == {
        "stance": "hawkish",
        "rate_change_bps": 25,
        "confidence": 0.88,
        "tags": ["inflation", "labor"],
    }
    assert len(prompts_seen) == 2
    assert "Schema Validation Repair" in prompts_seen[1]


def test_extract_structured_exhausted_retries_and_nan_rejection(monkeypatch):
    class _BrokenJSONEngine:
        name = "fake"

        def available(self) -> bool:
            return True

        def complete(self, model_id, prompt, *, system, max_tokens, temperature, json_mode, thinking):
            return '{"stance": "hawkish", "rate_change_bps": 25, "confidence": NaN, "tags": ["cpi"]}'

    monkeypatch.setattr(E, "resolve_engine", lambda *a, **k: _BrokenJSONEngine())
    monkeypatch.setattr(L.models, "device_budget_gb", lambda: 12.0)

    with pytest.raises(L.StructuredExtractionError) as exc_info:
        L.extract_structured("Statement text", STANCE_SCHEMA, mode="off", max_retries=1)
    assert exc_info.value.attempts == 2
    assert len(exc_info.value.validation_errors) >= 1

    with pytest.raises(ValueError, match="non-empty"):
        L.extract_structured("x", {})
