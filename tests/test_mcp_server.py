"""Tests for the zero-dependency puremacro MCP stdio server."""
from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import puremacro.mcp_server as mcp_server
from puremacro.mcp_server import (
    MCP_PROTOCOL_VERSION,
    PUREMACRO_MCP_TOOLS,
    UnknownToolError,
    _to_json_safe,
    call_tool,
    list_tools,
    serve_stdio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _encode_content_length(payload: dict[str, object]) -> bytes:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def _decode_content_length_stream(raw: bytes) -> list[dict[str, object]]:
    frames: list[dict[str, object]] = []
    pos = 0
    while pos < len(raw):
        sep = raw.find(b"\r\n\r\n", pos)
        assert sep != -1, f"Missing header terminator in {raw[pos:]!r}"
        header_block = raw[pos:sep].decode("ascii")
        headers: dict[str, str] = {}
        for line in header_block.split("\r\n"):
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        length = int(headers["content-length"])
        body_start = sep + 4
        body_end = body_start + length
        body_bytes = raw[body_start:body_end]
        assert len(body_bytes) == length
        frames.append(json.loads(body_bytes.decode("utf-8")))
        pos = body_end
    return frames


def _sample_panel_rows() -> list[dict[str, object]]:
    return [
        {"country": "US", "date": "2020-01-01", "y": 1.0, "x": 0.2},
        {"country": "US", "date": "2020-04-01", "y": 1.4, "x": 0.5},
        {"country": "US", "date": "2020-07-01", "y": 1.7, "x": None},
        {"country": "US", "date": "2020-10-01", "y": 2.0, "x": 0.1},
        {"country": "EA", "date": "2020-01-01", "y": 0.8, "x": 0.3},
        {"country": "EA", "date": "2020-04-01", "y": 1.1, "x": 0.4},
        {"country": "EA", "date": "2020-07-01", "y": 1.3, "x": 0.6},
        {"country": "EA", "date": "2020-10-01", "y": 1.5, "x": 0.2},
    ]


def _sample_ts_rows(n: int = 60, seed: int = 7) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=n, freq="QS")
    x = rng.normal(0.0, 1.0, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=float)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + 0.8 * x[t] + 0.4 * x[t - 1] + 0.2 * z[t] + rng.normal(0.0, 0.25)
    return [
        {"date": str(d.date()), "y": float(y[i]), "x": float(x[i]), "z": float(z[i])}
        for i, d in enumerate(dates)
    ]


# ---------------------------------------------------------------------------
# Import / Pyodide invariant & registry metadata
# ---------------------------------------------------------------------------


def test_top_level_imports_are_stdlib_only_and_lazy() -> None:
    src_path = Path(mcp_server.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top_level_modules.add(node.module.split(".")[0])

    forbidden_top = {
        "puremacro",
        "statsmodels",
        "linearmodels",
        "arch",
        "sqlite3",
        "ssl",
        "bs4",
        "pdfplumber",
        "pypdf",
        "pyarrow",
        "openpyxl",
    }
    assert top_level_modules.isdisjoint(forbidden_top)
    assert "sqlite3" not in top_level_modules

    probe = (
        "import json, sys, puremacro.mcp_server as m; "
        "tools = [t['name'] for t in m.list_tools()]; "
        "loaded = sorted(sys.modules); "
        "print(json.dumps({'tools': tools, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    data = json.loads(proc.stdout)
    assert len(data["tools"]) == 22
    loaded = set(data["loaded"])
    lazy_submodules = {
        "statsmodels",
        "linearmodels",
        "arch",
        "sqlite3",
        "ssl",
        "puremacro.data",
        "puremacro.lp",
        "puremacro.var",
        "puremacro.reports",
        "puremacro.dsge",
        "puremacro.trade",
        "puremacro.fetch",
        "puremacro.validation",
        "puremacro.workbench",
        "puremacro.structural",
        "puremacro.models",
    }
    assert loaded.isdisjoint(lazy_submodules), f"Eagerly loaded: {sorted(loaded & lazy_submodules)}"


def test_tool_registry_schema_and_deepcopy() -> None:
    expected = {
        "preflight_panel",
        "lp_hac",
        "lp_sensitivity_grid",
        "compare_irfs",
        "score_irf_against_targets",
        "tariff_scenario_batch",
        "connector_freshness_report",
        "validation_scorecard",
        "hank_fiscal_closures",
        "cce_mg_panel_lp",
        "identification_robust_set",
        "run_workbench_dossier",
        "var_conditional_forecast",
        "proxy_svar_ar_set",
        "dsge_inspect_mod",
        "dsge_solve_and_audit",
        "dp_solve_mod",
        "hank_distributional_bridge",
        "structural_minimum_distance",
        "realtime_nowcast_news",
        "registry_discover_sources",
        "study_run_and_compare",
    }
    assert set(PUREMACRO_MCP_TOOLS) == expected
    tools = list_tools()
    assert {t["name"] for t in tools} == expected

    # Deep copy protection
    tools[0]["description"] = "mutated"
    assert PUREMACRO_MCP_TOOLS[tools[0]["name"]]["description"] != "mutated"

    for spec in list_tools():
        assert isinstance(spec["description"], str) and len(spec["description"]) > 15
        schema = spec["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        annotations = spec["annotations"]
        assert annotations["readOnlyHint"] is True
        assert annotations["destructiveHint"] is False
        encoded = json.dumps(spec, allow_nan=False)
        assert json.loads(encoded) == spec


def test_call_tool_validation_and_unknown_tool() -> None:
    with pytest.raises(UnknownToolError):
        call_tool("nonexistent_tool", {})

    # Unknown property rejected via additionalProperties=False
    with pytest.raises(ValueError, match="unsupported field"):
        call_tool("validation_scorecard", {"list_only": True, "bogus": 1})

    # Missing required parameter
    with pytest.raises(ValueError, match="is required"):
        call_tool("lp_hac", {"rows": _sample_ts_rows(30)})

    # Boolean is not an integer
    with pytest.raises(ValueError, match="must be an integer"):
        call_tool("lp_hac", {"rows": _sample_ts_rows(30), "y": "y", "x": "x", "horizon": True})

    # Non-finite floats rejected cleanly
    with pytest.raises(ValueError, match="finite number"):
        call_tool(
            "lp_hac",
            {"rows": _sample_ts_rows(30), "y": "y", "x": "x", "alpha": float("nan")},
        )


def test_json_safe_serializer_handles_nonfinite_containers() -> None:
    @dataclasses.dataclass
    class _Demo:
        val: float
        when: datetime
        arr: np.ndarray

    df = pd.DataFrame({"h": [0, 1], "beta": [1.25, float("nan")], "margin": [float("inf"), float("-inf")]})
    # LPResult sets index = df['h'], leaving duplicate 'h' index/column names
    df.index = df["h"]

    obj = {
        "demo": _Demo(
            val=float("nan"),
            when=datetime(2026, 5, 1, 12, 30, tzinfo=timezone.utc),
            arr=np.array([1.0, float("inf"), float("-inf")]),
        ),
        "table": df,
        "path": Path("a/b.csv"),
    }
    safe = _to_json_safe(obj)
    dumped = json.dumps(safe, allow_nan=False)
    decoded = json.loads(dumped)
    assert decoded["demo"]["val"] is None
    assert decoded["demo"]["arr"] == [1.0, None, None]
    assert decoded["table"] == [
        {"h": 0, "beta": 1.25, "margin": None},
        {"h": 1, "beta": None, "margin": None},
    ]
    assert math.isfinite(decoded["table"][0]["beta"])
    assert decoded["path"] == os.fspath(Path("a/b.csv"))
    assert Path(decoded["path"]) == Path("a/b.csv")


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 protocol, framing & error handling
# ---------------------------------------------------------------------------


def test_stdio_ndjson_handshake_notifications_and_errors() -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}},
        {"jsonrpc": "2.0", "id": 0, "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "validation_scorecard", "arguments": {"subsystem": "unit_root", "list_only": True}}},
        {"jsonrpc": "2.0", "id": 4, "method": "unknown/method"},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "missing_tool"}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "lp_hac", "arguments": {"y": "y"}}},
        {"jsonrpc": "1.0", "id": 7, "method": "ping"},
    ]
    raw_in = "\n".join(json.dumps(r) for r in requests) + "\n{not-valid-json\n"
    stdin = io.StringIO(raw_in)
    stdout = io.StringIO()

    rc = serve_stdio(stdin=stdin, stdout=stdout)
    assert rc == 0

    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    # Notifications produce zero messages -> 9 responses (1,0,2,3,4,5,6,7 + parse error)
    assert len(lines) == 9

    init_resp, ping_resp, list_resp, call_resp, unk_meth, unk_tool, bad_args, bad_ver, parse_err = lines
    assert init_resp["id"] == 1
    assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert init_resp["result"]["serverInfo"]["name"] == "puremacro"
    assert init_resp["result"]["capabilities"]["tools"]["listChanged"] is False

    assert ping_resp == {"jsonrpc": "2.0", "id": 0, "result": {}}
    assert len(list_resp["result"]["tools"]) == 22

    assert call_resp["id"] == 3
    assert call_resp["result"]["isError"] is False
    assert call_resp["result"]["structuredContent"]["n_cases"] == 3
    assert len(call_resp["result"]["content"]) == 1
    assert call_resp["result"]["content"][0]["type"] == "text"

    assert unk_meth["error"]["code"] == -32601
    assert unk_tool["error"]["code"] == -32602
    assert bad_args["result"]["isError"] is True
    assert bad_args["result"]["structuredContent"]["error_type"] == "ValueError"
    assert bad_ver["error"]["code"] == -32600
    assert parse_err["error"]["code"] == -32700


def test_stdio_content_length_binary_and_utf8_text() -> None:
    utf8_rows = [
        {"country": "ES", "date": "2020-01-01", "pib_españa": 1.0},
        {"country": "ES", "date": "2020-04-01", "pib_españa": 1.5},
        {"country": "ES", "date": "2020-07-01", "pib_españa": 1.9},
        {"country": "ES", "date": "2020-10-01", "pib_españa": 2.2},
    ]
    reqs = [
        {"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": "pf",
            "method": "tools/call",
            "params": {
                "name": "preflight_panel",
                "arguments": {
                    "rows": utf8_rows,
                    "unit_col": "country",
                    "time_col": "date",
                    "min_obs": 6,
                    "run_stationarity": False,
                    "run_seasonality": False,
                },
            },
        },
        [{"jsonrpc": "2.0", "id": 9, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/note"}],
    ]

    # Binary Content-Length framing (multi-byte UTF-8)
    raw_bytes = b"".join(_encode_content_length(r) if isinstance(r, dict) else _encode_content_length_raw(r) for r in reqs)
    bin_out = io.BytesIO()
    serve_stdio(stdin=io.BytesIO(raw_bytes), stdout=bin_out)
    decoded = _decode_content_length_stream(bin_out.getvalue())
    assert len(decoded) == 3
    assert decoded[0]["result"]["protocolVersion"] == "2025-03-26"
    assert decoded[1]["id"] == "pf"
    assert decoded[1]["result"]["isError"] is False
    assert isinstance(decoded[2], list) and decoded[2] == [{"jsonrpc": "2.0", "id": 9, "result": {}}]

    # TextIO fallback for Content-Length (byte counting on UTF-8 text stream)
    text_in = io.StringIO(raw_bytes.decode("utf-8"))
    text_out = io.StringIO()
    serve_stdio(stdin=text_in, stdout=text_out)
    text_frames = _decode_content_length_stream(text_out.getvalue().encode("utf-8"))
    assert len(text_frames) == 3
    assert text_frames[1]["result"]["structuredContent"]["panel_shape"][0] == 4


def _encode_content_length_raw(payload: object) -> bytes:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


# ---------------------------------------------------------------------------
# allowed_root path safety
# ---------------------------------------------------------------------------


def test_allowed_root_security_controls(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("date,y,x\n2020-01-01,1.0,0.5\n", encoding="utf-8")

    inside_csv = root / "panel.csv"
    pd.DataFrame(_sample_panel_rows()).to_csv(inside_csv, index=False)

    bad_ext = root / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")

    # Disallowed when allowed_root=None
    with pytest.raises(PermissionError, match="allowed_root"):
        call_tool("preflight_panel", {"data_path": str(inside_csv)})

    # Traversal rejected
    with pytest.raises(PermissionError, match="escapes allowed_root"):
        call_tool("preflight_panel", {"data_path": "../secret.csv"}, allowed_root=root)

    # Unsupported extension rejected
    with pytest.raises(ValueError, match="not permitted"):
        call_tool("preflight_panel", {"data_path": "notes.txt"}, allowed_root=root)

    # Valid relative path succeeds
    res = call_tool(
        "preflight_panel",
        {
            "data_path": "panel.csv",
            "unit_col": "country",
            "time_col": "date",
            "run_stationarity": False,
            "run_seasonality": False,
        },
        allowed_root=root,
    )
    assert res["panel_shape"][0] == 8
    assert res["n_units"] == 2


def test_allowed_root_symlink_escape_rejected(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("date,y,x\n2020-01-01,1.0,0.5\n", encoding="utf-8")
    link_path = root / "escape.csv"
    try:
        os.symlink(outside, link_path)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable on host: {exc}")

    with pytest.raises(PermissionError, match="escapes allowed_root"):
        call_tool("preflight_panel", {"data_path": "escape.csv"}, allowed_root=root)


# ---------------------------------------------------------------------------
# Individual tool execution tests (all 8 tools)
# ---------------------------------------------------------------------------


def test_tool_preflight_panel_columns_and_markdown() -> None:
    rows = _sample_panel_rows()
    columns = {k: [r[k] for r in rows] for k in rows[0]}
    out = call_tool(
        "preflight_panel",
        {
            "columns": columns,
            "unit_col": "country",
            "time_col": "date",
            "min_obs": 6,
            "run_stationarity": False,
            "run_seasonality": False,
            "include_markdown": True,
        },
    )
    assert out["panel_shape"][0] == 8
    assert out["n_units"] == 2
    assert "summary" in out and isinstance(out["summary"], str)
    assert "markdown" in out and "|" in out["markdown"] and "variable" in out["markdown"]
    json.dumps(out, allow_nan=False)


def test_tool_lp_hac_and_sensitivity_grid(tmp_path: Path) -> None:
    rows = _sample_ts_rows(n=64, seed=11)
    csv_path = tmp_path / "ts.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    hac = call_tool(
        "lp_hac",
        {
            "data_path": "ts.csv",
            "y": "y",
            "x": "x",
            "controls": ["z"],
            "time_col": "date",
            "horizons": [0, 1, 2, 3],
            "n_lags": 2,
            "ci": 0.90,
        },
        allowed_root=tmp_path,
    )
    assert hac["horizons"] == [0, 1, 2, 3]
    assert len(hac["table"]) == 4
    assert all(math.isfinite(row["beta"]) and math.isfinite(row["se"]) for row in hac["table"])

    grid_out = call_tool(
        "lp_sensitivity_grid",
        {
            "rows": rows,
            "time_col": "date",
            "y": "y",
            "x": "x",
            "estimator": "lp_hac",
            "grid": {
                "n_lags": [1, 2],
                "estimator": ["lp_hac", "la_lp"],
            },
            "base_kwargs": {"horizons": [0, 1, 2]},
        },
    )
    assert grid_out["horizons"] == [0, 1, 2]
    assert len(grid_out["table"]) >= 4
    assert "summary" in grid_out and grid_out["summary"]
    json.dumps(grid_out, allow_nan=False)


def test_tool_lp_sensitivity_grid_lp_did_and_mix_guard() -> None:
    rng = np.random.default_rng(42)
    panel_rows: list[dict[str, object]] = []
    for u in range(16):
        cohort = 5 if u < 6 else (7 if u < 10 else 999)
        unit_fe = 0.2 * u
        for t in range(12):
            treat = 1 if t >= cohort else 0
            effect = 1.5 * treat * (1 + 0.1 * max(t - cohort, 0))
            panel_rows.append(
                {
                    "unit": f"u{u:02d}",
                    "time": t,
                    "treat": treat,
                    "y": float(unit_fe + 0.1 * t + effect + rng.normal(0.0, 0.1)),
                }
            )

    did_out = call_tool(
        "lp_sensitivity_grid",
        {
            "rows": panel_rows,
            "y": "y",
            "x": "treat",
            "unit_col": "unit",
            "time_col": "time",
            "estimator": "lp_did",
            "grid": {"weights": ["equal", "vw"]},
            "base_kwargs": {"horizons": [0, 1, 2], "pre_window": 2},
        },
    )
    assert set([0, 1, 2]).issubset(set(did_out["horizons"]))
    assert len(did_out["table"]) >= 4
    json.dumps(did_out, allow_nan=False)

    with pytest.raises(ValueError, match="Cannot combine 'lp_did'"):
        call_tool(
            "lp_sensitivity_grid",
            {
                "rows": panel_rows,
                "y": "y",
                "x": "treat",
                "unit_col": "unit",
                "time_col": "time",
                "grid": {"estimator": ["lp_did", "panel_lp"], "weights": ["equal"]},
            },
        )

    with pytest.raises(ValueError, match="requires 'unit_col'"):
        call_tool(
            "lp_sensitivity_grid",
            {
                "rows": panel_rows,
                "y": "y",
                "x": "treat",
                "estimator": "lp_did",
                "grid": {"weights": ["equal", "vw"]},
            },
        )


def test_csv_row_bounds_enforced_across_irf_tools(tmp_path: Path) -> None:
    n_over = 50_002
    cmp_csv = tmp_path / "oversize_compare.csv"
    cmp_lines = ["spec,h,point,se"] + [f"s{i % 2},{i},0.1,0.05" for i in range(n_over)]
    cmp_csv.write_text("\n".join(cmp_lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exceeds maximum of 50000 rows"):
        call_tool("compare_irfs", {"data_path": "oversize_compare.csv"}, allowed_root=tmp_path)

    tgt_csv = tmp_path / "oversize_targets.csv"
    tgt_lines = ["variable,shock,h,value,se"] + [f"y,mp,{i},0.1,0.05" for i in range(n_over)]
    tgt_csv.write_text("\n".join(tgt_lines) + "\n", encoding="utf-8")

    small_model = [{"h": 0, "y": 0.1}]
    with pytest.raises(ValueError, match="exceeds maximum of 50000 rows"):
        call_tool(
            "score_irf_against_targets",
            {"model_irf": small_model, "targets_path": "oversize_targets.csv"},
            allowed_root=tmp_path,
        )

    mdl_csv = tmp_path / "oversize_model.csv"
    mdl_lines = ["h,y"] + [f"{i},0.1" for i in range(n_over)]
    mdl_csv.write_text("\n".join(mdl_lines) + "\n", encoding="utf-8")
    small_targets = [{"variable": "y", "shock": "mp", "h": 0, "value": 0.1, "se": 0.05}]
    with pytest.raises(ValueError, match="exceeds maximum of 50000 rows"):
        call_tool(
            "score_irf_against_targets",
            {"model_irf_path": "oversize_model.csv", "targets": small_targets},
            allowed_root=tmp_path,
        )


def test_tool_compare_irfs_and_score_irf_against_targets(tmp_path: Path) -> None:
    irf_a = [
        {"horizon": 0, "irf": -0.5, "se": 0.1},
        {"horizon": 1, "irf": -0.35, "se": 0.1},
        {"horizon": 2, "irf": -0.15, "se": 0.08},
        {"horizon": 3, "irf": -0.05, "se": 0.06},
    ]
    irf_b = [
        {"horizon": 0, "irf": -0.45, "se": 0.12},
        {"horizon": 1, "irf": -0.30, "se": 0.11},
        {"horizon": 2, "irf": -0.10, "se": 0.09},
        {"horizon": 3, "irf": -0.02, "se": 0.07},
    ]
    cmp_out = call_tool(
        "compare_irfs",
        {
            "results": {"baseline_lp": irf_a, "smooth_lp": irf_b},
            "baseline": "baseline_lp",
            "include_markdown": True,
        },
    )
    assert cmp_out["baseline"] == "baseline_lp"
    assert cmp_out["horizons"] == [0, 1, 2, 3]
    assert "markdown" in cmp_out

    # 1) Table-based scoring
    model_rows = [
        {"shock": "mp", "variable": "y", "horizon": h, "irf": val}
        for h, val in [(0, -0.48), (1, -0.32), (2, -0.14), (3, -0.04)]
    ]
    target_rows = [
        {"shock": "mp", "variable": "y", "horizon": r["horizon"], "irf": r["irf"], "se": r["se"]}
        for r in irf_a
    ]
    sc_diag = call_tool(
        "score_irf_against_targets",
        {
            "model_irf": model_rows,
            "targets": target_rows,
            "weight_mode": "diagonal",
            "include_markdown": True,
        },
    )
    assert sc_diag["weight_mode_used"] == "diagonal"
    assert sc_diag["rmse"] < 0.05
    assert "markdown" in sc_diag

    # 2) Covariance-weighted MomentTargets scoring via JSON files under allowed_root
    cov = np.diag([0.01, 0.01, 0.0064, 0.0036]).tolist()
    model_json = tmp_path / "model.json"
    targets_json = tmp_path / "targets.json"
    model_json.write_text(json.dumps(model_rows), encoding="utf-8")
    targets_json.write_text(
        json.dumps(
            {
                "values": [r["irf"] for r in irf_a],
                "labels": [f"y:mp:h={r['horizon']}" for r in irf_a],
                "covariance": cov,
                "metadata": {"shock": "mp"},
            }
        ),
        encoding="utf-8",
    )
    sc_cov = call_tool(
        "score_irf_against_targets",
        {
            "model_irf_path": "model.json",
            "targets_path": "targets.json",
            "weight_mode": "covariance",
        },
        allowed_root=tmp_path,
    )
    assert sc_cov["weight_mode_used"] == "covariance"
    assert sc_cov["chi2_df"] == 4
    assert math.isfinite(sc_cov["chi2_stat"])
    assert math.isfinite(sc_cov["covariance_condition_number"])


def test_tool_tariff_scenario_batch_composite_and_file_calibration(tmp_path: Path) -> None:
    from puremacro.trade.data import synthetic_codes, synthetic_icio_table

    # 1) Synthetic ICIO with overlapping CompositeTariffScenario
    out = call_tool(
        "tariff_scenario_batch",
        {
            "model_source": "synthetic",
            "n_countries": 3,
            "n_sectors": 2,
            "seed": 3,
            "scenarios": [
                {
                    "name": "c01_on_c02_10pct",
                    "importer": "C01",
                    "description": "10% across the board on imports from C02",
                    "tariffs": [
                        {"exporter": "C02", "sector": "*", "rate": 0.10}
                    ],
                },
                {
                    "name": "us_china_composite",
                    "on_conflict": "last_wins",
                    "scenarios": [
                        {
                            "name": "broad",
                            "importer": "C01",
                            "tariffs": {"C02:*": 0.10},
                        },
                        {
                            "name": "s02_override",
                            "importer": "C01",
                            "tariffs": [{"exporter": "C02", "sector": "S02", "rate": 0.25}],
                        },
                    ],
                },
            ],
            "include_markdown": True,
        },
    )
    assert out["model_source"] == "synthetic"
    assert out["resolve_only"] is False
    assert "us_china_composite" in out["composite_conflicts"]
    assert len(out["composite_conflicts"]["us_china_composite"]) == 1
    assert out["composite_conflicts"]["us_china_composite"][0]["resolved_rate"] == pytest.approx(0.25)
    assert len(out["scenario_summary"]) >= 2
    assert "markdown" in out

    # 2) File-based calibration (resolve_only=True)
    tbl = synthetic_icio_table(3, 2, seed=5)
    c_codes, s_codes = synthetic_codes(3, 2)
    cal_path = tmp_path / "icio.json"
    cal_path.write_text(
        json.dumps({"matrix": tbl.tolist(), "country_codes": c_codes, "sector_codes": s_codes}),
        encoding="utf-8",
    )
    res_only = call_tool(
        "tariff_scenario_batch",
        {
            "model_source": "file",
            "data_path": "icio.json",
            "resolve_only": True,
            "scenarios": [
                {"name": "targeted", "importer": "C01", "tariffs": [{"exporter": "C02", "sector": "S01", "rate": 0.15}]}
            ],
        },
        allowed_root=tmp_path,
    )
    assert res_only["resolve_only"] is True
    assert res_only["country_codes"] == c_codes


def test_tool_connector_freshness_report_and_validation_scorecard(tmp_path: Path) -> None:
    from puremacro._cache_db import bootstrap_schema

    rec = call_tool(
        "connector_freshness_report",
        {
            "mode": "recorded",
            "sources": ["fred.csv", "oecd.qna_panel"],
            "lang": "es",
            "include_markdown": True,
        },
    )
    assert rec["mode"] == "recorded"
    assert len(rec["records"]) == 2
    assert "summary" in rec and isinstance(rec["summary"], str)
    assert "markdown" in rec

    db_file = tmp_path / "empty_cache.db"
    with contextlib.closing(sqlite3.connect(db_file)) as conn:
        with conn:
            bootstrap_schema(conn)
    cache_rep = call_tool(
        "connector_freshness_report",
        {"mode": "cache", "sources": ["fred.csv"], "db_path": "empty_cache.db"},
        allowed_root=tmp_path,
    )
    assert cache_rep["mode"] == "cache"
    assert len(cache_rep["records"]) == 1

    val_list = call_tool("validation_scorecard", {"subsystem": "unit_root", "list_only": True})
    assert val_list["subsystem"] == "unit_root"
    assert val_list["n_cases"] == 3

    val_run = call_tool("validation_scorecard", {"subsystem": "unit_root"})
    assert val_run["all_passed"] is True
    assert val_run["n_cases"] == 3
    assert val_run["n_passed"] == 3
    json.dumps(val_run, allow_nan=False)


# ---------------------------------------------------------------------------
# End-to-end subprocess stdio smoke test
# ---------------------------------------------------------------------------


def test_subprocess_cli_smoke_list_and_stdio(tmp_path: Path) -> None:
    list_proc = subprocess.run(
        [sys.executable, "-m", "puremacro.mcp_server", "--list-tools"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    listed = json.loads(list_proc.stdout)
    assert len(listed["tools"]) == 22

    csv_path = tmp_path / "panel.csv"
    pd.DataFrame(_sample_panel_rows()).to_csv(csv_path, index=False)

    ndjson_in = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "preflight_panel",
                        "arguments": {
                            "data_path": "panel.csv",
                            "unit_col": "country",
                            "time_col": "date",
                            "run_stationarity": False,
                            "run_seasonality": False,
                        },
                    },
                }
            ),
        ]
    ) + "\n"

    stdio_proc = subprocess.run(
        [sys.executable, "-m", "puremacro.mcp_server", "--allowed-root", str(tmp_path)],
        cwd=str(REPO_ROOT),
        input=ndjson_in,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    responses = [json.loads(line) for line in stdio_proc.stdout.splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["result"]["serverInfo"]["name"] == "puremacro"
    assert len(responses[1]["result"]["tools"]) == 22
    assert responses[2]["result"]["structuredContent"]["panel_shape"][0] == 8


# ---------------------------------------------------------------------------
# Expanded 4 read-only tools tests
# ---------------------------------------------------------------------------


def _sample_macro_panel_rows(n_units: int = 4, n_periods: int = 24) -> list[dict[str, object]]:
    rng = np.random.default_rng(19)
    dates = pd.date_range("2015-01-01", periods=n_periods, freq="QS")
    f_t = rng.normal(0.0, 0.5, size=n_periods)
    rows: list[dict[str, object]] = []
    for u in range(n_units):
        iso = f"C{u:02d}"
        x = np.zeros(n_periods)
        y = np.zeros(n_periods)
        for t in range(1, n_periods):
            x[t] = 0.35 * x[t - 1] + 0.4 * f_t[t] + rng.normal(0.0, 0.6)
            y[t] = 0.30 * y[t - 1] - 0.65 * x[t] + 0.5 * f_t[t] + rng.normal(0.0, 0.3)
        for t in range(n_periods):
            rows.append(
                {
                    "country": iso,
                    "date": dates[t].strftime("%Y-%m-%d"),
                    "y": float(y[t]),
                    "x": float(x[t]),
                }
            )
    return rows


def test_mcp_hank_fiscal_closures_and_bounds() -> None:
    res = call_tool(
        "hank_fiscal_closures",
        {
            "horizon": 20,
            "n_a": 40,
            "phi_B": 0.08,
            "include_unfinanced": False,
            "include_markdown": True,
        },
    )
    assert res["parameters"]["horizon"] == 20
    assert res["parameters"]["n_a"] == 40
    assert len(res["table"]) == 4
    assert all(row["status"].startswith("PASS") for row in res["table"])
    assert "balanced_budget" in res["markdown"]
    json.dumps(res, allow_nan=False)

    with pytest.raises(ValueError, match="120"):
        call_tool("hank_fiscal_closures", {"horizon": 121, "n_a": 40})
    with pytest.raises(ValueError, match="150"):
        call_tool("hank_fiscal_closures", {"horizon": 20, "n_a": 151})


def test_mcp_cce_mg_panel_lp_and_allowed_root(tmp_path: Path) -> None:
    panel_rows = _sample_macro_panel_rows()
    csv_path = tmp_path / "cce_panel.csv"
    pd.DataFrame(panel_rows).to_csv(csv_path, index=False)

    res_mg = call_tool(
        "cce_mg_panel_lp",
        {
            "data_path": "cce_panel.csv",
            "y": "y",
            "x": "x",
            "unit_col": "country",
            "time_col": "date",
            "estimator": "mean_group",
            "horizons": [0, 1, 2],
            "n_lags": 1,
            "include_markdown": True,
        },
        allowed_root=tmp_path,
    )
    assert res_mg["estimator"] == "mean_group"
    assert res_mg["horizons"] == [0, 1, 2]
    assert len(res_mg["table"]) == 3
    assert "| h |" in res_mg["markdown"]
    assert "beta" in res_mg["markdown"]
    json.dumps(res_mg, allow_nan=False)

    with pytest.raises(ValueError, match="either 'n_lags' or 'lags'"):
        call_tool(
            "cce_mg_panel_lp",
            {
                "rows": panel_rows,
                "y": "y",
                "x": "x",
                "unit_col": "country",
                "time_col": "date",
                "n_lags": 1,
                "lags": 1,
            },
        )

    res_pooled = call_tool(
        "cce_mg_panel_lp",
        {
            "rows": panel_rows,
            "y": "y",
            "x": "x",
            "unit_col": "country",
            "time_col": "date",
            "estimator": "pooled",
            "horizons": [0, 1],
            "n_lags": 1,
        },
    )
    assert res_pooled["estimator"] == "pooled"
    assert len(res_pooled["table"]) == 2

    with pytest.raises(PermissionError):
        call_tool(
            "cce_mg_panel_lp",
            {
                "data_path": "../outside.csv",
                "y": "y",
                "x": "x",
                "unit_col": "country",
                "time_col": "date",
            },
            allowed_root=tmp_path,
        )


def test_mcp_identification_robust_set() -> None:
    res = call_tool(
        "identification_robust_set",
        {
            "targets": {
                "values": [4.0, 0.0],
                "covariance": [[1.0, 0.0], [0.0, 0.5]],
                "labels": ["m1", "m2"],
            },
            "model_moments": {"m1": 4.1, "m2": 0.0},
            "curve": {
                "offset": [0.0, 0.0],
                "loading": [1.0, 0.0],
                "linear": 0.0,
                "quadratic": 1.0,
                "parameter_name": "rho",
                "definition_id": "mcp_quad",
            },
            "domain": [-2.2, 5.0],
            "grid": [-2.0, 0.0, 2.0],
            "include_markdown": True,
        },
    )
    assert res["moment_test"]["accepted"] is True
    assert res["confidence_set"]["resolved"] is True
    assert res["confidence_set"]["n_intervals"] == 2
    assert res["confidence_set"]["truncated"] is True
    assert res["moment_grid"]["continuous_complete"] is False
    assert "Robust Confidence Set" in res["markdown"]
    json.dumps(res, allow_nan=False)


def test_mcp_run_workbench_dossier_and_allowed_root(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    dates = pd.date_range("2000-01-01", periods=60, freq="QS")
    x = rng.normal(size=60)
    y = -0.6 * x + rng.normal(scale=0.3, size=60)
    ts_df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "y": y, "x": x})
    csv_path = tmp_path / "ts_wb.csv"
    ts_df.to_csv(csv_path, index=False)

    res = call_tool(
        "run_workbench_dossier",
        {
            "data_path": "ts_wb.csv",
            "y": "y",
            "x": "x",
            "time_col": "date",
            "horizons": [0, 1, 2, 3],
            "lags": 1,
            "run_sensitivity": False,
            "moment_test_targets": {
                "values": [1.0, 0.0],
                "covariance": [[0.25, 0.0], [0.0, 0.25]],
                "labels": ["m1", "m2"],
            },
            "model_moments": [1.0, 0.0],
            "moment_curve": {
                "offset": [0.0, 0.0],
                "loading": [1.0, 0.2],
                "parameter_name": "delta",
                "definition_id": "mcp_wb_curve",
            },
            "lang": "es",
            "include_markdown": True,
        },
        allowed_root=tmp_path,
    )
    assert res["passed"] is True
    assert res["moment_test"]["accepted"] is True
    assert res["moment_confidence_set"]["resolved"] is True
    assert "Expediente" in res["summary"]
    assert "Conjunto de confianza robusto" in res["markdown"]
    serialized = json.dumps(res, allow_nan=False)
    assert str(tmp_path) not in serialized

    with pytest.raises(PermissionError):
        call_tool(
            "run_workbench_dossier",
            {"data_path": "../escape.csv", "y": "y", "x": "x"},
            allowed_root=tmp_path,
        )


def test_mcp_var_conditional_forecast_and_bounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    T = 80
    dates = pd.date_range("2000-01-01", periods=T, freq="QS")
    y1 = np.zeros(T, dtype=float)
    y2 = np.zeros(T, dtype=float)
    for t in range(1, T):
        e1 = rng.normal(scale=0.5)
        e2 = rng.normal(scale=0.5)
        y1[t] = 0.6 * y1[t - 1] + 0.15 * y2[t - 1] + e1
        y2[t] = 0.1 * y1[t - 1] + 0.55 * y2[t - 1] + 0.3 * e1 + e2
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "r": y1, "y": y2})
    csv_path = tmp_path / "var_data.csv"
    df.to_csv(csv_path, index=False)

    res = call_tool(
        "var_conditional_forecast",
        {
            "data_path": "var_data.csv",
            "time_col": "date",
            "variables": ["r", "y"],
            "lags": 1,
            "horizon": 4,
            "conditions": [{"variable": "r", "h": 1, "value": 1.25}, {"variable": "r", "h": 2, "value": 1.0}],
            "free_shocks": ["r"],
            "include_markdown": True,
        },
        allowed_root=tmp_path,
    )
    assert res["status"] == "exact"
    assert res["condition_residual"] < 1e-10
    assert len(res["conditional"]) == 4
    assert abs(res["conditional"][0]["r"] - 1.25) < 1e-10
    assert abs(res["conditional"][1]["r"] - 1.0) < 1e-10
    assert res["modesty"]["kl_divergence"] >= 0.0
    assert 0.5 <= res["modesty"]["q"] <= 1.0
    assert "Conditional" in res["summary"]
    assert "r" in res["markdown"]
    json.dumps(res, allow_nan=False)

    # Bound violations fail closed
    with pytest.raises(ValueError, match="120"):
        call_tool(
            "var_conditional_forecast",
            {"rows": _sample_ts_rows(40), "variables": ["y", "x"], "horizon": 121, "conditions": []},
        )
    with pytest.raises(ValueError, match="24"):
        call_tool(
            "var_conditional_forecast",
            {"rows": _sample_ts_rows(40), "variables": ["y", "x"], "lags": 25, "horizon": 2, "conditions": []},
        )
    too_many = [{"variable": "y", "h": 1, "value": 0.0}] * 201
    with pytest.raises(ValueError, match="200"):
        call_tool(
            "var_conditional_forecast",
            {"rows": _sample_ts_rows(40), "variables": ["y", "x"], "horizon": 2, "conditions": too_many},
        )


def test_mcp_var_linear_restrictions():
    base = {"rows": _sample_ts_rows(60), "variables": ["y", "x"], "horizon": 3}
    terms = [{"variable": "x", "h": 1, "weight": -1.0},
             {"variable": 0, "h": 3, "weight": 1.0}]
    restriction = {"terms": terms, "target": 2.5}
    result = call_tool("var_conditional_forecast", {**base, "linear_conditions": [restriction]})
    assert result["n_conditions"] == result["rank"] == 1
    assert result["non_driving_residual"] == 0
    assert result["conditional"][2]["y"] - result["conditional"][0]["x"] == pytest.approx(2.5)
    json.dumps(result, allow_nan=False)
    duplicate = {"terms": [terms[0], {**terms[0], "variable": 1}], "target": 2.5}
    with pytest.raises(ValueError, match="duplicate"):
        call_tool("var_conditional_forecast", {**base, "linear_conditions": [duplicate]})
    with pytest.raises(ValueError, match="combined maximum"):
        call_tool("var_conditional_forecast", {
            **base, "conditions": [{"variable": 0, "h": 1, "value": 0.0}],
            "linear_conditions": [restriction] * 200,
        })


def test_mcp_proxy_svar_ar_set_and_bounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    T = 160
    dates = pd.date_range("1985-01-01", periods=T, freq="QS")
    A = np.array([[0.7, 0.1], [-0.1, 0.7]])
    B = np.array([[1.0, 1.5], [0.8, -1.5]])
    eps = rng.standard_normal((T, 2))
    u = eps @ B.T
    Y = np.zeros((T, 2))
    for t in range(1, T):
        Y[t] = A @ Y[t - 1] + u[t]
    z_strong = 1.5 * eps[:, 0] + rng.standard_normal(T)
    z_weak = 0.05 * eps[:, 0] + rng.standard_normal(T)
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "rate": Y[:, 0],
            "gdp": Y[:, 1],
            "z_strong": z_strong,
            "z_weak": z_weak,
        }
    )

    res_strong = call_tool(
        "proxy_svar_ar_set",
        {
            "rows": df.to_dict(orient="records"),
            "time_col": "date",
            "variables": ["rate", "gdp"],
            "instrument": "z_strong",
            "lags": 1,
            "horizon": 4,
            "level": 0.95,
            "include_markdown": True,
        },
    )
    assert res_strong["first_stage_F"] > 10.0
    assert len(res_strong["sets"]) == 2 * 5
    assert all(row["set_type"] in {"bounded", "union_of_rays", "real_line", "empty"} for row in res_strong["sets"])
    assert any(row["target_var"] == "gdp" and row["set_type"] == "bounded" for row in res_strong["sets"])
    assert "Target: gdp" in res_strong["markdown"]
    json.dumps(res_strong, allow_nan=False)

    # Weak IV exercises unbounded/non-finite endpoints converted to JSON-safe None
    res_weak = call_tool(
        "proxy_svar_ar_set",
        {
            "rows": df.to_dict(orient="records"),
            "variables": ["rate", "gdp"],
            "instrument": "z_weak",
            "target_vars": ["gdp"],
            "normalize_var": "rate",
            "lags": 1,
            "horizon": 3,
        },
    )
    assert res_weak["first_stage_F"] < 10.0
    assert len(res_weak["sets"]) == 4
    json.dumps(res_weak, allow_nan=False)

    # Bound and path violations fail closed
    with pytest.raises(ValueError, match="120"):
        call_tool(
            "proxy_svar_ar_set",
            {"rows": df.to_dict(orient="records"), "variables": ["rate", "gdp"], "instrument": "z_strong", "horizon": 121},
        )
    with pytest.raises(PermissionError):
        call_tool(
            "proxy_svar_ar_set",
            {"data_path": "../escape.csv", "variables": ["rate", "gdp"], "instrument": "z_strong"},
            allowed_root=tmp_path,
        )


def test_mcp_resources_and_prompts_stage3_surface() -> None:
    from puremacro.mcp_server import (
        UnknownPromptError,
        UnknownResourceError,
        get_prompt,
        list_prompts,
        list_resources,
        read_resource,
    )

    resources = list_resources()
    uris = {r["uri"] for r in resources}
    assert uris == {
        "puremacro://dsge/references",
        "puremacro://registry/sources",
        "puremacro://datasets/catalog",
        "puremacro://docs/signal_contract",
    }
    for uri in uris:
        res_payload = read_resource(uri)
        assert res_payload["contents"][0]["uri"] == uri
        assert len(res_payload["contents"][0]["text"]) > 20

    with pytest.raises(UnknownResourceError):
        read_resource("puremacro://unknown/item")

    prompts = list_prompts()
    prompt_names = {p["name"] for p in prompts}
    assert prompt_names == {
        "dynare_migration_audit",
        "empirical_to_structural_bridge",
        "empirical_to_hank_validation",
        "proxy_svar_weak_iv_audit",
        "latam_realtime_nowcast_brief",
    }

    p_hank = get_prompt("empirical_to_hank_validation", {"shock": "g_shock", "bin_cols": "q1,q2,q3,q4,q5"})
    assert "hank_distributional_bridge" in p_hank["messages"][0]["content"]["text"]

    p_svar = get_prompt("proxy_svar_weak_iv_audit", {"variables": "rate,gdp,cpi", "instrument": "gk_mp"})
    assert "proxy_svar_ar_set" in p_svar["messages"][0]["content"]["text"]

    p_latam = get_prompt("latam_realtime_nowcast_brief", {"country": "MEX", "lang": "es"})
    assert "realtime_nowcast_news" in p_latam["messages"][0]["content"]["text"]

    with pytest.raises(ValueError, match="Missing required prompt argument"):
        get_prompt("empirical_to_hank_validation", {"shock": "g_shock"})
    with pytest.raises(UnknownPromptError):
        get_prompt("nonexistent_prompt", {})

    # JSON-RPC framing for resources/list, resources/read, prompts/list, prompts/get
    reqs = [
        {"jsonrpc": "2.0", "id": 10, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 11, "method": "resources/read", "params": {"uri": "puremacro://datasets/catalog"}},
        {"jsonrpc": "2.0", "id": 12, "method": "prompts/list"},
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "prompts/get",
            "params": {"name": "latam_realtime_nowcast_brief", "arguments": {"country": "BRA"}},
        },
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    stdout = io.StringIO()
    assert serve_stdio(stdin=stdin, stdout=stdout) == 0
    resps = [json.loads(ln) for ln in stdout.getvalue().splitlines() if ln.strip()]
    assert len(resps[0]["result"]["resources"]) == 4
    assert "datasets" in resps[1]["result"]["contents"][0]["text"]
    assert len(resps[2]["result"]["prompts"]) == 5
    assert "BRA" in resps[3]["result"]["messages"][0]["content"]["text"]


def test_mcp_hank_distributional_bridge_and_caps(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    T = 48
    dates = pd.date_range("2010-01-01", periods=T, freq="QS")
    shock = rng.normal(0.0, 0.01, size=T)
    # 5 quintile consumption share changes summing to zero
    raw_bins = np.column_stack([
        0.5 * shock + rng.normal(0, 0.002, T),
        0.2 * shock + rng.normal(0, 0.002, T),
        0.0 * shock + rng.normal(0, 0.002, T),
        -0.3 * shock + rng.normal(0, 0.002, T),
        -0.4 * shock + rng.normal(0, 0.002, T),
    ])
    raw_bins -= raw_bins.mean(axis=1, keepdims=True)
    df = pd.DataFrame(
        raw_bins,
        columns=["q1", "q2", "q3", "q4", "q5"],
    )
    df.insert(0, "date", dates.strftime("%Y-%m-%d"))
    df.insert(1, "g_shock", shock)

    res = call_tool(
        "hank_distributional_bridge",
        {
            "rows": df.to_dict(orient="records"),
            "time_col": "date",
            "shock": "g_shock",
            "bin_cols": ["q1", "q2", "q3", "q4", "q5"],
            "lags": 1,
            "horizons": [0, 1, 2, 3],
            "horizon": 16,
            "n_a": 40,
            "groups": "quintiles",
            "closure": "balanced_budget",
            "tax_type": "lump_sum",
            "lang": "es",
            "include_markdown": True,
        },
    )
    assert len(res["groups"]) == 5
    assert res["aligned_horizons"] == [0, 1, 2, 3]
    assert res["empirical_lp"]["adding_up_max_error"] < 1e-11
    assert res["conservation_audit"]["consumption_adding_up_error"] < 1e-10
    assert "markdown" in res and len(res["markdown"]) > 30
    json.dumps(res, allow_nan=False)

    # Grid cap & path sandbox checks
    with pytest.raises(ValueError, match="150"):
        call_tool(
            "hank_distributional_bridge",
            {
                "empirical_targets": {
                    "horizons": [0, 1],
                    "groups": ["Q1", "Q2"],
                    "irf_matrix": [[0.1, -0.1], [0.05, -0.05]],
                },
                "groups": 2,
                "n_a": 151,
            },
        )
    with pytest.raises(PermissionError):
        call_tool(
            "hank_distributional_bridge",
            {"data_path": "../escape.csv", "shock": "g_shock", "bin_cols": ["q1", "q2"]},
            allowed_root=tmp_path,
        )


def test_mcp_structural_minimum_distance_modes() -> None:
    # Mode 1: Parametric linear/AR1 IRF model
    true_imp, true_rho = -0.8, 0.65
    hs = [0, 1, 2, 3, 4]
    target_vals = [true_imp * (true_rho ** h) for h in hs]
    cov = np.diag([0.02] * len(hs)).tolist()

    res_param = call_tool(
        "structural_minimum_distance",
        {
            "targets": {
                "values": target_vals,
                "covariance": cov,
                "labels": [f"y:mp:h={h}" for h in hs],
                "units": "pct",
            },
            "parametric_model": {
                "kind": "irf_ar1",
                "theta0": [-0.5, 0.4],
                "parameter_names": ["impact", "rho"],
                "bounds": [[-5.0, 5.0], [-0.99, 0.99]],
                "horizons": hs,
            },
            "assume_correct_specification": True,
            "include_markdown": True,
        },
    )
    assert res_param["success"] is True
    assert res_param["theta"][0] == pytest.approx(true_imp, abs=1e-5)
    assert res_param["theta"][1] == pytest.approx(true_rho, abs=1e-5)
    assert "top_identifying_moment" in res_param["ags_sensitivity"]
    assert "Sensitivity" in res_param["markdown"]
    json.dumps(res_param, allow_nan=False)

    # Mode 2: Pre-evaluated moment grid + joint-HAC lp_targets
    ts_rows = _sample_ts_rows(72, seed=404)
    grid_pts = [[0.2], [0.5], [0.8], [1.1], [1.4]]
    grid_moms = [[g[0] * (0.6 ** h) for h in (0, 1, 2)] for g in grid_pts]
    res_grid = call_tool(
        "structural_minimum_distance",
        {
            "rows": ts_rows,
            "time_col": "date",
            "lp_targets": {
                "responses": ["y"],
                "shock": "x",
                "horizons": [0, 1, 2],
                "response_units": {"y": "pct"},
                "shock_unit": "pp",
                "frequency": "QS",
                "lags": 1,
            },
            "moment_grid": {
                "parameter_names": ["scale_theta"],
                "grid_points": grid_pts,
                "grid_moments": grid_moms,
            },
        },
    )
    assert len(res_grid["grid_evaluations"]) == 5
    assert len(res_grid["theta"]) == 1
    json.dumps(res_grid, allow_nan=False)

    # Mode 3: Native DSGE .mod IRF matching
    dsge_mod = """
    var y r;
    varexo eps_g;
    parameters rho kappa_y;
    rho = 0.6;
    kappa_y = 0.8;
    model(linear);
      r = rho * r(-1) + eps_g;
      y = kappa_y * r;
    end;
    shocks;
      var eps_g; stderr 1.0;
    end;
    """
    res_dsge = call_tool(
        "structural_minimum_distance",
        {
            "targets": {
                "values": [0.8, 0.56, 0.392],
                "covariance": [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
                "labels": ["y:eps_g:h=0", "y:eps_g:h=1", "y:eps_g:h=2"],
            },
            "dsge_model": {
                "mod_text": dsge_mod,
                "parameter_names": ["rho", "kappa_y"],
                "theta0": [0.5, 0.7],
                "bounds": [[0.05, 0.95], [0.1, 2.0]],
                "shock": "eps_g",
                "responses": ["y"],
                "horizons": [0, 1, 2],
            },
        },
    )
    assert res_dsge["success"] is True
    assert res_dsge["theta"][0] == pytest.approx(0.7, abs=1e-4)
    assert res_dsge["theta"][1] == pytest.approx(0.8, abs=1e-4)
    json.dumps(res_dsge, allow_nan=False)


def test_mcp_realtime_nowcast_news_and_registry_discovery(tmp_path: Path) -> None:
    # Registry discovery
    reg_res = call_tool(
        "registry_discover_sources",
        {"kind": "vintage", "country": "MEX", "include_markdown": True},
    )
    assert reg_res["n_sources"] >= 1
    assert reg_res["n_vintage_series"] >= 1
    assert isinstance(reg_res["datasets"], (list, dict))
    json.dumps(reg_res, allow_nan=False)

    # Two-vintage real-time panel for Kalman DFM nowcast + Banbura-Modugno news
    rng = np.random.default_rng(505)
    dates = pd.date_range("2022-01-01", periods=16, freq="QS")
    factor = np.cumsum(rng.normal(0.0, 0.4, size=16))
    gdp = 2.0 + 1.0 * factor + rng.normal(0.0, 0.1, size=16)
    ip = 1.5 + 0.8 * factor + rng.normal(0.0, 0.1, size=16)
    sales = 1.0 + 0.9 * factor + rng.normal(0.0, 0.1, size=16)

    v_rows: list[dict[str, object]] = []
    # Vintage 1 (2026-01-15): last quarter GDP and IP unpublished, sales observed up to T-2
    for t in range(16):
        dt_s = dates[t].strftime("%Y-%m-%d")
        if t < 15:
            v_rows.append({"country": "MEX", "variable": "gdp", "date": dt_s, "vintage": "2026-01-15", "value": float(gdp[t])})
            v_rows.append({"country": "MEX", "variable": "ip", "date": dt_s, "vintage": "2026-01-15", "value": float(ip[t])})
            v_rows.append({"country": "MEX", "variable": "sales", "date": dt_s, "vintage": "2026-01-15", "value": float(sales[t])})
    # Vintage 2 (2026-02-15): new release for IP & sales at T-1, revision to IP at T-2, GDP at T-1 still ragged-edge
    for t in range(16):
        dt_s = dates[t].strftime("%Y-%m-%d")
        if t < 15:
            v_rows.append({"country": "MEX", "variable": "gdp", "date": dt_s, "vintage": "2026-02-15", "value": float(gdp[t])})
        ip_val = float(ip[t] + (0.25 if t == 14 else 0.0))
        v_rows.append({"country": "MEX", "variable": "ip", "date": dt_s, "vintage": "2026-02-15", "value": ip_val})
        v_rows.append({"country": "MEX", "variable": "sales", "date": dt_s, "vintage": "2026-02-15", "value": float(sales[t])})

    nc_res = call_tool(
        "realtime_nowcast_news",
        {
            "country": "MEX",
            "target_variable": "gdp",
            "rows": v_rows,
            "method": "dfm",
            "n_factors": 1,
            "p": 1,
            "decompose_news": True,
            "lang": "es",
            "include_markdown": True,
        },
    )
    assert nc_res["country"] == "MEX"
    assert nc_res["target_variable"] == "gdp"
    assert math.isfinite(nc_res["nowcast"])
    assert nc_res["news_decomposition"] is not None
    assert nc_res["news_decomposition"]["decomposition_error"] < 1e-10
    assert "Pronóstico en tiempo real" in nc_res["markdown"]
    json.dumps(nc_res, allow_nan=False)

    with pytest.raises(PermissionError):
        call_tool(
            "realtime_nowcast_news",
            {"cartridge_path": "../outside.pmz", "country": "MEX"},
            allowed_root=tmp_path,
        )


def test_mcp_end_to_end_5_tool_agentic_pipeline(tmp_path: Path) -> None:
    # End-to-end 5-tool pipeline:
    # 1. preflight_panel -> 2. lp_sensitivity_grid -> 3. dsge_solve_and_audit
    # -> 4. hank_distributional_bridge -> 5. study_run_and_compare
    rng = np.random.default_rng(606)
    T = 64
    dates = pd.date_range("2008-01-01", periods=T, freq="QS")
    shock = rng.normal(0.0, 0.01, size=T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.5 * y[t - 1] + 0.7 * shock[t] + rng.normal(0.0, 0.005)
    q1 = 0.35 * shock + rng.normal(0.0, 0.002, size=T)
    q2 = -0.35 * shock - (q1 - 0.35 * shock)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "shock": shock,
        "y": y,
        "q1": q1,
        "q2": q2,
    })
    csv_path = tmp_path / "pipeline.csv"
    df.to_csv(csv_path, index=False)

    # 1. preflight_panel
    pf = call_tool(
        "preflight_panel",
        {"data_path": "pipeline.csv", "time_col": "date"},
        allowed_root=tmp_path,
    )
    assert pf["n_errors"] == 0

    # 2. lp_sensitivity_grid
    grid_res = call_tool(
        "lp_sensitivity_grid",
        {
            "data_path": "pipeline.csv",
            "time_col": "date",
            "y": "y",
            "x": "shock",
            "estimator": "lp_hac",
            "grid": {"lags": [1, 2], "estimator": ["lp_hac", "la_lp"]},
            "base_kwargs": {"horizons": [0, 1, 2, 3]},
        },
        allowed_root=tmp_path,
    )
    assert len(grid_res["metrics"]) == 4

    # 3. dsge_solve_and_audit
    dsge_mod = """
    var y r;
    varexo eps_g;
    parameters rho;
    rho = 0.7;
    model(linear);
      r = rho * r(-1) + eps_g;
      y = 0.8 * r;
    end;
    shocks;
      var eps_g; stderr 0.01;
    end;
    stoch_simul(order=1, irf=6);
    """
    dsge_res = call_tool(
        "dsge_solve_and_audit",
        {"mod_text": dsge_mod, "order": 1, "irf_periods": 4, "audit": True},
    )
    assert dsge_res["audit"]["passed"] is True

    # 4. hank_distributional_bridge
    hank_res = call_tool(
        "hank_distributional_bridge",
        {
            "data_path": "pipeline.csv",
            "time_col": "date",
            "shock": "shock",
            "bin_cols": ["q1", "q2"],
            "groups": "htm_vs_unconstrained",
            "horizons": [0, 1, 2, 3],
            "horizon": 12,
            "n_a": 35,
        },
        allowed_root=tmp_path,
    )
    assert hank_res["conservation_audit"]["consumption_adding_up_error"] < 1e-10

    # 5. study_run_and_compare (comparing lp vs la_lp on identical estimand)
    study_df = df[["date", "shock", "y"]]
    study_csv = tmp_path / "study_ts.csv"
    study_df.to_csv(study_csv, index=False)
    base_spec = {
        "name": "jorda_lp",
        "method": "lp",
        "variables": [
            {"name": "shock", "unit": "pp", "transform": "identity", "scale": 1.0},
            {"name": "y", "unit": "pct", "transform": "identity", "scale": 1.0},
        ],
        "responses": ["y"],
        "shock": "shock",
        "frequency": "QS",
        "identification": "observed_exogenous",
        "lags": 2,
        "horizon": 3,
        "shock_size": 1.0,
    }
    la_spec = {**base_spec, "name": "mopm_la_lp", "method": "la_lp", "options": {"extra_lags": 1}}
    st_res = call_tool(
        "study_run_and_compare",
        {
            "data_path": "study_ts.csv",
            "time_col": "date",
            "specs": [base_spec, la_spec],
            "lang": "es",
            "include_markdown": True,
        },
        allowed_root=tmp_path,
    )
    assert st_res["n_studies"] == 2
    assert st_res["comparison"]["studies"] == ["jorda_lp", "mopm_la_lp"]
    assert "Estudio: jorda_lp" in st_res["studies"][0]["markdown"]
    json.dumps(st_res, allow_nan=False)

    # Incompatible estimands rejected cleanly
    var_incompat = {
        **base_spec,
        "name": "cholesky_var",
        "method": "var_cholesky",
        "identification": "recursive",
        "ordering": ["shock", "y"],
    }
    with pytest.raises(ValueError, match="unlike comparison contracts"):
        call_tool(
            "study_run_and_compare",
            {
                "data_path": "study_ts.csv",
                "time_col": "date",
                "specs": [base_spec, var_incompat],
                "compare": True,
            },
            allowed_root=tmp_path,
        )
