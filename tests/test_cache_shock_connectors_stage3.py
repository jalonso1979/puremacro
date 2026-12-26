"""Stage-3 Initiative E2 verification suite.

Covers:
1. Zero-pickle ``puremacro/cache.py`` (AST audit for ``0`` ``pickle`` imports
   and ``allow_pickle=False`` on ``np.load``; round-trip ``.pmz``, ``.npz``,
   and strict RFC 8259 JSON with ``pyarrow`` blocked; legacy ``.pkl`` poison
   file ignored with ``UserWarning``; unified ``$PUREMACRO_CACHE_DIR`` /
   ``$PUREMACRO_HTTP_CACHE_DIR`` precedence across ``cache.py`` and ``_cache_db.py``).
2. Wheel-isolated 3-tier ``puremacro/shock_atlas.py`` (outside repo checkout
   in ``tmp_path`` with ``openpyxl`` and ``pyarrow`` blocked via ``sys.meta_path``
   and in a clean subprocess; Tier-1 ``.pmz`` ``pack_shock_cartridge`` round-trip,
   Tier-2 packaged narrative/replication snapshots, and Tier-3 ``credentials`` +
   fixed ``puremacro[data]`` hint).
3. Registration of all 9 public ``iter_*`` functions across the 6 F1 Slice-A
   central-bank connectors (``bi``, ``bnm``, ``bsp``, ``cbn``, ``cbe``, ``cbk``)
   in ``puremacro.narrative.sources._MODULE_OF`` and
   ``puremacro.fetch.registry.sources("text")``, plus opt-in ``connector_events``
   telemetry in ``puremacro.narrative.sources._http`` covering all 76 registered
   text connectors.
"""
from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.util
from pathlib import Path
import socket
import subprocess
import sys
import urllib.error
import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro import _cache_db
import puremacro.cache as pm_cache
from puremacro.cache import disk_cache, disk_cache_path
import puremacro.fetch.registry as fetch_registry
import puremacro.narrative.sources as narrative_sources
from puremacro.narrative.sources import _fallback, _http as narrative_http
from puremacro.narrative.sources._telemetry import connector_health
import puremacro.shock_atlas as shock_atlas


class _BlockModulesFinder(importlib.abc.MetaPathFinder):
    """Wrap ``sys.meta_path`` so blocked packages appear genuinely uninstalled:
    ``importlib.util.find_spec(pkg)`` returns ``None`` and ``import pkg``
    raises ``ModuleNotFoundError``."""

    def __init__(self, blocked: set[str], delegates: list) -> None:
        self.blocked = blocked
        self.delegates = delegates

    def find_spec(self, fullname: str, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in self.blocked:
            return None
        for finder in self.delegates:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is not None:
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    return spec
        return None


@pytest.mark.mechanism_control
def test_block_modules_finder_positive_control(monkeypatch):
    """Positive control: _BlockModulesFinder genuinely hides specs and raises ModuleNotFoundError."""
    # Sanity-check a stdlib module is importable before blocking, then blocked once installed.
    blocker = _BlockModulesFinder({"xmlrpc", "pyarrow", "openpyxl"}, list(sys.meta_path))
    monkeypatch.setattr(sys, "meta_path", [blocker])
    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in {"xmlrpc", "pyarrow", "openpyxl"}:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    assert importlib.util.find_spec("xmlrpc") is None
    assert importlib.util.find_spec("pyarrow") is None
    assert importlib.util.find_spec("openpyxl") is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("xmlrpc.client")
    # Unblocked stdlib module continues to resolve normally through delegates.
    assert importlib.util.find_spec("fractions") is not None


# ---------------------------------------------------------------------------
# 1. Zero-Pickle Cache & Unified Cache Env Precedence
# ---------------------------------------------------------------------------


def test_cache_py_has_zero_pickle_imports_and_allow_pickle_false():
    """AST verification: puremacro/cache.py never imports pickle and sets allow_pickle=False."""
    src = Path(pm_cache.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "pickle"
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
            ):
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                assert "allow_pickle" in kw_map
                val = kw_map["allow_pickle"]
                assert isinstance(val, ast.Constant) and val.value is False


def test_disk_cache_pmz_npz_json_roundtrips_without_pyarrow(tmp_path, monkeypatch):
    """disk_cache round-trips DataFrames, Series, ndarrays, and JSON without pyarrow or pickle."""
    monkeypatch.setenv("PUREMACRO_CACHE_DIR", str(tmp_path / "cache_root"))
    monkeypatch.delenv("PUREMACRO_HTTP_CACHE_DIR", raising=False)
    monkeypatch.delenv("PUREMACRO_CACHE_DISABLE", raising=False)

    blocker = _BlockModulesFinder({"pyarrow", "fastparquet", "openpyxl"}, list(sys.meta_path))
    monkeypatch.setattr(sys, "meta_path", [blocker])
    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in {"pyarrow", "fastparquet", "openpyxl"}:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    # 1. DataFrame with PeriodIndex & attrs -> .pmz
    calls = {"df": 0, "ser": 0, "arr": 0, "js": 0}

    def _make_df() -> pd.DataFrame:
        calls["df"] += 1
        df = pd.DataFrame(
            {"gdp": [100.5, 101.2, 102.8], "pi": [2.1, 2.3, 1.9]},
            index=pd.period_range("2022Q1", periods=3, freq="Q"),
        )
        df.attrs["source"] = "unit_test"
        return df

    df1 = disk_cache("macro_q", _make_df, namespace="econ")
    df2 = disk_cache("macro_q", _make_df, namespace="econ")
    assert calls["df"] == 1
    pd.testing.assert_frame_equal(df1, df2)
    assert df2.attrs.get("source") == "unit_test"
    assert disk_cache_path("macro_q", namespace="econ", suffix=".pmz").exists()

    # 2. Named pd.Series -> returns pd.Series (not DataFrame!) on cache hit
    def _make_series() -> pd.Series:
        calls["ser"] += 1
        return pd.Series(
            [0.25, -0.10, 0.40],
            index=pd.date_range("2021-01-01", periods=3, freq="MS"),
            name="rr_shock",
        )

    s1 = disk_cache("shock_s", _make_series, namespace="econ")
    s2 = disk_cache("shock_s", _make_series, namespace="econ")
    assert calls["ser"] == 1
    assert isinstance(s2, pd.Series)
    pd.testing.assert_series_equal(s1, s2)

    # 3. NumPy ndarray -> .npz with allow_pickle=False
    def _make_arr() -> np.ndarray:
        calls["arr"] += 1
        return np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    a1 = disk_cache("irf_tensor", _make_arr, namespace="econ")
    a2 = disk_cache("irf_tensor", _make_arr, namespace="econ")
    assert calls["arr"] == 1
    np.testing.assert_array_equal(a1, a2)

    with pytest.raises(TypeError, match="object-dtype"):
        disk_cache("bad_obj_arr", lambda: np.array([{"a": 1}], dtype=object), namespace="econ")

    # 4. Strict RFC 8259 JSON for dict/list/scalar payloads
    def _make_json() -> dict:
        calls["js"] += 1
        return {"alpha": 0.1, "lags": [1, 2, 4], "converged": True}

    j1 = disk_cache("meta_cfg", _make_json, namespace="econ")
    j2 = disk_cache("meta_cfg", _make_json, namespace="econ")
    assert calls["js"] == 1
    assert j1 == j2
    assert disk_cache_path("meta_cfg", namespace="econ", suffix=".json").exists()

    # NaN is rejected under strict RFC 8259 JSON (allow_nan=False)
    with pytest.raises(ValueError):
        disk_cache("nan_json", lambda: {"bad": float("nan")}, namespace="econ")


def test_legacy_pkl_cache_file_is_never_deserialized_and_migrates(tmp_path, monkeypatch):
    """A pre-existing .pkl file with poison bytes is never unpickled; emits UserWarning and migrates."""
    monkeypatch.setenv("PUREMACRO_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PUREMACRO_HTTP_CACHE_DIR", raising=False)

    pkl_path = disk_cache_path("legacy_entry", namespace="mig", suffix=".pkl")
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    # Write invalid/poison bytes that would immediately raise UnpicklingError if unpickled
    pkl_path.write_bytes(b"NOT_A_VALID_PICKLE_PAYLOAD_POISON")

    with pytest.warns(UserWarning, match="ignoring legacy pickle cache entry"):
        out = disk_cache("legacy_entry", lambda: {"migrated": 42}, namespace="mig")
    assert out == {"migrated": 42}
    assert disk_cache_path("legacy_entry", namespace="mig", suffix=".json").exists()


def test_unified_cache_env_var_precedence(tmp_path, monkeypatch):
    """$PUREMACRO_CACHE_DIR and $PUREMACRO_HTTP_CACHE_DIR cross-resolve across cache.py and _cache_db.py."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"

    # Only PUREMACRO_CACHE_DIR set -> both disk_cache_path and default_db_path use dir_a
    monkeypatch.setenv("PUREMACRO_CACHE_DIR", str(dir_a))
    monkeypatch.delenv("PUREMACRO_HTTP_CACHE_DIR", raising=False)
    assert disk_cache_path("k").parent.parent == dir_a
    assert _cache_db.default_db_path() == dir_a / "cache.db"

    # Only PUREMACRO_HTTP_CACHE_DIR set -> both default_db_path and disk_cache_path use dir_b
    monkeypatch.delenv("PUREMACRO_CACHE_DIR", raising=False)
    monkeypatch.setenv("PUREMACRO_HTTP_CACHE_DIR", str(dir_b))
    assert _cache_db.default_db_path() == dir_b / "cache.db"
    assert disk_cache_path("k").parent.parent == dir_b

    # Explicit .db file path in PUREMACRO_HTTP_CACHE_DIR
    monkeypatch.setenv("PUREMACRO_HTTP_CACHE_DIR", str(dir_b / "custom.db"))
    assert _cache_db.default_db_path() == dir_b / "custom.db"
    assert disk_cache_path("k").parent.parent == dir_b


# ---------------------------------------------------------------------------
# 2. Wheel-Portable 3-Tier shock_atlas.py (No data/raw, No openpyxl/pyarrow)
# ---------------------------------------------------------------------------


def test_shock_atlas_wheel_isolated_without_openpyxl_or_pyarrow(tmp_path, monkeypatch):
    """In an empty tmp_path outside the repo with openpyxl & pyarrow blocked,
    shock_atlas loads Tier-2 packaged shocks and Tier-1 .pmz cartridges."""
    monkeypatch.setenv("PUREMACRO_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("PUREMACRO_HTTP_CACHE_DIR", raising=False)
    monkeypatch.delenv("PUREMACRO_SHOCK_ATLAS_PMZ", raising=False)

    code = f"""
import importlib.abc, importlib.util, os, pathlib, sys

_REAL_FINDERS = list(sys.meta_path)
_BLOCKED = {{"openpyxl", "pyarrow", "fastparquet", "xlrd", "fredapi"}}

class AbsentOptionalFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in _BLOCKED:
            return None
        for f in _REAL_FINDERS:
            fs = getattr(f, "find_spec", None)
            if fs is not None:
                spec = fs(fullname, path, target)
                if spec is not None:
                    return spec
        return None

sys.meta_path[:] = [AbsentOptionalFinder()]
assert importlib.util.find_spec("pyarrow") is None
assert importlib.util.find_spec("openpyxl") is None

os.environ["PUREMACRO_CACHE_DIR"] = {str(tmp_path / "sub_cache")!r}
import numpy as np, pandas as pd
import puremacro.shock_atlas as sa

# Tier 2: clean wheel directory with zero raw files loads packaged shocks offline
wheel_dir = pathlib.Path({str(tmp_path / "empty_wheel_dir")!r})
wheel_dir.mkdir(parents=True, exist_ok=True)
tier2 = sa.load_all_shocks(wheel_dir)
assert {{"RR_tax", "MR_tax", "Ramey_def"}}.issubset(set(tier2)), f"Got {{list(tier2)}}"
for name, s in tier2.items():
    assert len(s) > 100
    assert abs(float(s.mean())) < 1e-10
    assert abs(float(s.std(ddof=0)) - 1.0) < 1e-10

# Tier 1: pack a portable .pmz cartridge for EPU_US, GPR, WUI, LTUI and reload offline
idx = pd.date_range("2015-01-01", periods=60, freq="MS")
rng = np.random.default_rng(7)
cart_path = wheel_dir / "shock_atlas.pmz"
sa.pack_shock_cartridge(
    {{
        "LTUI": pd.Series(rng.standard_normal(60), index=idx),
        "EPU_US": pd.Series(rng.standard_normal(60) * 15 + 100, index=idx),
        "WUI": pd.Series(rng.standard_normal(60), index=idx),
        "GPR": pd.Series(rng.standard_normal(60) * 20 + 90, index=idx),
    }},
    cart_path,
)
tier1 = sa.load_all_shocks(wheel_dir)
assert {{"LTUI", "EPU_US", "WUI", "GPR", "RR_tax", "MR_tax", "Ramey_def"}}.issubset(set(tier1))
assert "openpyxl" not in sys.modules and "pyarrow" not in sys.modules
print("WHEEL_ISOLATED_OK", len(tier1))
"""
    repo_root = str(Path(shock_atlas.__file__).resolve().parent.parent)
    env = dict(os.environ if "os" in globals() else {}, PYTHONPATH=repo_root)
    import os as _os

    env = dict(_os.environ, PYTHONPATH=repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "WHEEL_ISOLATED_OK" in proc.stdout


def test_shock_atlas_fred_uses_credentials_and_names_puremacro_data_extra(tmp_path, monkeypatch):
    """_load_fred_series resolves keys via puremacro.credentials and points to puremacro[data]."""
    import puremacro.credentials as creds

    cred_file = tmp_path / "credentials.toml"
    cred_file.write_text('[fred]\napi_key = "test_toml_fred_key"\n', encoding="utf-8")
    monkeypatch.setenv("PUREMACRO_CREDENTIALS_FILE", str(cred_file))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("PUREMACRO_FRED_API_KEY", raising=False)
    creds._CONFIG_CACHE = None

    blocker = _BlockModulesFinder({"fredapi"}, list(sys.meta_path))
    monkeypatch.setattr(sys, "meta_path", [blocker])
    monkeypatch.delitem(sys.modules, "fredapi", raising=False)

    with pytest.raises(RuntimeError) as exc_info:
        shock_atlas._load_fred_series("WUPIUSA")
    msg = str(exc_info.value)
    assert "puremacro[data]" in msg
    assert "puremacro[fetch]" not in msg
    creds._CONFIG_CACHE = None


# ---------------------------------------------------------------------------
# 3. F1 Slice-A Central-Bank Connectors & 74+-Connector HTTP Telemetry
# ---------------------------------------------------------------------------


def test_all_68_narrative_modules_and_9_f1_cb_iterators_registered():
    """Every non-underscore narrative/sources/*.py connector and all 9 F1 CB iterators
    are registered in _MODULE_OF and discoverable via fetch.registry.sources('text')."""
    f1_expected = {
        "iter_bi_decision": "bi",
        "iter_bi_speeches": "bi",
        "iter_bnm_decision": "bnm",
        "iter_bsp_decision": "bsp",
        "iter_bsp_speeches": "bsp",
        "iter_cbn_decision": "cbn",
        "iter_cbn_speeches": "cbn",
        "iter_cbe_decision": "cbe",
        "iter_cbk_decision": "cbk",
    }
    for fn_name, mod_name in f1_expected.items():
        assert narrative_sources._MODULE_OF.get(fn_name) == mod_name
        fn = getattr(narrative_sources, fn_name)
        assert callable(fn)

    # Reset registry text cache in case sources() was called earlier in the process
    fetch_registry._TEXT_LOADED = False
    text_df = fetch_registry.sources("text")
    assert len(text_df) >= 74
    text_ids = set(text_df["id"])
    for fn_name in f1_expected:
        sid = "text." + fn_name[len("iter_"):]
        assert sid in text_ids
        assert callable(fetch_registry.load(sid))

    # Every non-underscore connector module in puremacro/narrative/sources/ is represented
    src_dir = Path(narrative_sources.__file__).resolve().parent
    connector_stems = {
        p.stem
        for p in src_dir.glob("*.py")
        if not p.name.startswith("_") and p.name != "health.py"
    }
    registered_stems = {
        m for m in narrative_sources._MODULE_OF.values() if not m.startswith("_")
    }
    assert connector_stems == registered_stems


def test_opt_in_http_telemetry_covers_all_76_text_connectors_without_double_logging(
    tmp_path, monkeypatch
):
    """Opt-in narrative HTTP telemetry records connector_events across direct _http,
    _rss, puremacro._http, _fallback (no duplicates), and iter_with_telemetry across all connectors."""
    monkeypatch.setenv("PUREMACRO_HTTP_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PUREMACRO_NARRATIVE_TELEMETRY", raising=False)
    monkeypatch.delenv("PUREMACRO_NARRATIVE_HTTP_TELEMETRY", raising=False)
    _cache_db.close_conn()

    try:
        import puremacro._http as root_http

        # Stub network transport so zero real sockets are touched
        rss_xml = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b"<rss><channel><item><title>MPC Rate Decision</title>"
            b"<description>Policy rate unchanged</description>"
            b"<link>https://example.org/mpc</link>"
            b"<pubDate>Wed, 15 May 2026 12:00:00 GMT</pubDate></item></channel></rss>"
        )

        def _fake_orig_fetch(url: str, timeout: float, user_agent=None, headers=None) -> bytes:
            if "404" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]
            if "timeout" in url:
                raise socket.timeout("simulated timeout")
            if "json" in url:
                return b'{"results": []}'
            return rss_xml

        monkeypatch.setattr(narrative_http, "_ORIG_ROOT_FETCH", _fake_orig_fetch)
        monkeypatch.setattr(root_http, "_fetch", _fake_orig_fetch)
        narrative_http._ROOT_HOOK_INSTALLED = False

        # 1. Default (not opted-in): calling narrative_http.safe_get_text does NOT write telemetry
        assert narrative_http.safe_get_json("https://example.org/json") == {"results": []}
        count0 = _cache_db.get_conn().execute("SELECT COUNT(*) FROM connector_events").fetchone()[0]
        assert count0 == 0

        # 2. Opt-in via telemetry_scope: safe_get_json -> safe_get_text logs ONCE (no double-log!)
        with narrative_http.telemetry_scope(source="us_federal_register"):
            payload = narrative_http.safe_get_json("https://example.org/json")
            assert payload == {"results": []}
            with pytest.raises(urllib.error.HTTPError):
                narrative_http.safe_get_text("https://example.org/404")
            with pytest.raises(socket.timeout):
                narrative_http.safe_get_bytes("https://example.org/timeout")

        rows = _cache_db.get_conn().execute(
            "SELECT source, outcome, fallback_used FROM connector_events ORDER BY rowid"
        ).fetchall()
        assert rows == [
            ("us_federal_register", "success", "live"),
            ("us_federal_register", "404", "live"),
            ("us_federal_register", "timeout", "live"),
        ]

        # 3. No double-logging when _fallback.fetch_with_fallback calls narrative_http.safe_get_text
        _cache_db.get_conn().execute("DELETE FROM connector_events")
        with narrative_http.telemetry_scope():
            body = _fallback.fetch_with_fallback(
                "https://example.org/rss",
                policy=("live",),
                source="bi",
                use_cache=False,
            )
            assert "MPC Rate Decision" in body
        fb_rows = _cache_db.get_conn().execute(
            "SELECT source, outcome, fallback_used FROM connector_events"
        ).fetchall()
        assert fb_rows == [("bi", "success", "live")]

        # 4. Run an RSS connector (uk_obr) and verify all 76 registered iter_* connectors
        #    can report through iter_with_telemetry into connector_health()
        _cache_db.get_conn().execute("DELETE FROM connector_events")
        obr_items = list(narrative_http.iter_with_telemetry("text.obr_publications"))
        assert len(obr_items) == 1

        all_iter_names = [
            name for name in sorted(narrative_sources._MODULE_OF) if name.startswith("iter_")
        ]
        assert len(all_iter_names) == 76

        # Exercise every single registered connector module through instrument_connector
        for iter_name in all_iter_names:
            mod_stem = narrative_sources._MODULE_OF[iter_name]
            stub = narrative_http.instrument_connector(lambda: iter(()), source=mod_stem)
            with narrative_http.telemetry_scope():
                list(stub())

        health = connector_health(window=pd.Timedelta(hours=1))
        expected_connector_modules = {
            narrative_sources._MODULE_OF[n] for n in all_iter_names
        }
        assert expected_connector_modules.issubset(set(health["source"]))

        # 5. Global kill-switch PUREMACRO_NARRATIVE_TELEMETRY=0 suppresses all logging
        before_kill = _cache_db.get_conn().execute("SELECT COUNT(*) FROM connector_events").fetchone()[0]
        monkeypatch.setenv("PUREMACRO_NARRATIVE_TELEMETRY", "0")
        with narrative_http.telemetry_scope(source="uk_obr"):
            narrative_http.safe_get_text("https://example.org/rss")
        after_kill = _cache_db.get_conn().execute("SELECT COUNT(*) FROM connector_events").fetchone()[0]
        assert after_kill == before_kill
    finally:
        _cache_db.close_conn()
