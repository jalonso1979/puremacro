"""Tests for unified puremacro CLI subcommands: study {run,inspect,compare,verify}, monitor, and nowcast."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

import puremacro.cli as pm_cli
from puremacro.study import StudySpec, VariableSpec


def _make_ts_csv(path: Path, n: int = 72, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-01", periods=n, freq="QS")
    shock = rng.normal(0.0, 0.5, size=n)
    ctrl = rng.normal(0.0, 0.4, size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.55 * y[t - 1] - 0.75 * shock[t] + 0.25 * ctrl[t] + rng.normal(0.0, 0.2)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "shock": shock,
        "output": y,
        "price": ctrl,
    })
    df.to_csv(path, index=False)
    return df


def _make_vintage_csv(path: Path, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=16, freq="QS")
    f = np.cumsum(rng.normal(0.0, 0.35, size=16))
    gdp = 2.0 + 1.1 * f + rng.normal(0.0, 0.08, size=16)
    igae = 1.6 + 0.9 * f + rng.normal(0.0, 0.08, size=16)
    ip = 1.2 + 0.8 * f + rng.normal(0.0, 0.08, size=16)

    rows = []
    for t in range(16):
        d_s = dates[t].strftime("%Y-%m-%d")
        if t < 15:
            rows.append({"country": "MEX", "variable": "gdp", "date": d_s, "vintage": "2026-01-10", "value": float(gdp[t])})
            rows.append({"country": "MEX", "variable": "igae", "date": d_s, "vintage": "2026-01-10", "value": float(igae[t])})
            rows.append({"country": "MEX", "variable": "ip", "date": d_s, "vintage": "2026-01-10", "value": float(ip[t])})
        if t < 15:
            rows.append({"country": "MEX", "variable": "gdp", "date": d_s, "vintage": "2026-02-10", "value": float(gdp[t])})
        rows.append({
            "country": "MEX",
            "variable": "igae",
            "date": d_s,
            "vintage": "2026-02-10",
            "value": float(igae[t] + (0.20 if t == 14 else 0.0)),
        })
        rows.append({"country": "MEX", "variable": "ip", "date": d_s, "vintage": "2026-02-10", "value": float(ip[t])})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def test_cli_top_level_imports_are_stdlib_only() -> None:
    src = Path(pm_cli.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".")[0])
    assert roots <= (set(sys.stdlib_module_names) | {"__future__"})
    assert "sqlite3" not in roots and "ssl" not in roots


def test_cli_study_run_inspect_compare_verify_bilingual_and_formats(tmp_path: Path) -> None:
    csv_path = tmp_path / "macro.csv"
    _make_ts_csv(csv_path)

    spec_lp = StudySpec(
        name="lp_baseline",
        method="lp",
        variables=(
            VariableSpec("shock", "pp"),
            VariableSpec("output", "pct"),
            VariableSpec("price", "pct"),
        ),
        responses=("output",),
        shock="shock",
        controls=("price",),
        frequency="QS",
        identification="observed_exogenous",
        lags=2,
        horizon=4,
        shock_size=0.5,
    )
    spec_la = StudySpec(
        name="la_lp_alt",
        method="la_lp",
        variables=spec_lp.variables,
        responses=("output",),
        shock="shock",
        controls=("price",),
        frequency="QS",
        identification="observed_exogenous",
        lags=2,
        horizon=4,
        shock_size=0.5,
        options={"extra_lags": 1},
    )
    spec_var = StudySpec(
        name="var_rec",
        method="var_cholesky",
        variables=spec_lp.variables,
        responses=("output",),
        shock="shock",
        ordering=("price", "shock", "output"),
        frequency="QS",
        identification="recursive",
        lags=2,
        horizon=4,
        shock_size=0.5,
    )

    spec_lp_json = tmp_path / "spec_lp.json"
    spec_la_json = tmp_path / "spec_la.json"
    spec_var_json = tmp_path / "spec_var.json"
    spec_lp_json.write_text(spec_lp.to_json(indent=2), encoding="utf-8")
    spec_la_json.write_text(spec_la.to_json(indent=2), encoding="utf-8")
    spec_var_json.write_text(spec_var.to_json(indent=2), encoding="utf-8")

    arch_lp = tmp_path / "lp.pmstudy"
    arch_la = tmp_path / "la_lp.pmstudy"
    arch_var = tmp_path / "var.pmstudy"
    out_md_es = tmp_path / "lp_es.md"
    report_dir_es = tmp_path / "report_es"

    # 1. study run (--spec JSON, --lang es, --format markdown, --save-archive, --report-dir)
    rc = pm_cli.main([
        "study", "run",
        "--data", str(csv_path),
        "--spec", str(spec_lp_json),
        "--index-col", "date",
        "--save-archive", str(arch_lp),
        "--report-dir", str(report_dir_es),
        "--lang", "es",
        "--format", "markdown",
        "-o", str(out_md_es),
        "--quiet",
    ])
    assert rc == 0
    assert arch_lp.is_file()
    md_es = out_md_es.read_text(encoding="utf-8")
    assert "Estudio: lp_baseline" in md_es
    assert "SHA-256 del registro:" in md_es
    assert "Estudio: lp_baseline" in (report_dir_es / "report.md").read_text(encoding="utf-8")

    # Run second compatible study (la_lp) in JSON format and incompatible VAR study in HTML format
    out_la_json = tmp_path / "la.json"
    assert pm_cli.main([
        "study", "run",
        "--data", str(csv_path),
        "--spec", str(spec_la_json),
        "--save-archive", str(arch_la),
        "--format", "json",
        "-o", str(out_la_json),
        "--quiet",
    ]) == 0
    la_payload = json.loads(out_la_json.read_text(encoding="utf-8"))
    assert la_payload["manifest"]["spec"]["method"] == "la_lp"

    out_var_html = tmp_path / "var.html"
    assert pm_cli.main([
        "study", "run",
        "--data", str(csv_path),
        "--spec", str(spec_var_json),
        "--save-archive", str(arch_var),
        "--lang", "es",
        "--format", "html",
        "-o", str(out_var_html),
        "--quiet",
    ]) == 0
    assert "<!DOCTYPE html>" in out_var_html.read_text(encoding="utf-8")
    assert "Estudio PureMacro: var_rec" in out_var_html.read_text(encoding="utf-8")

    # Also test study run via direct CLI flags (without --spec)
    out_flags_json = tmp_path / "flags.json"
    assert pm_cli.main([
        "study", "run",
        "--data", str(csv_path),
        "--method", "bayesian_lp",
        "--responses", "output",
        "--shock", "shock",
        "--controls", "price",
        "--frequency", "QS",
        "--identification", "observed_exogenous",
        "--lags", "2",
        "--horizon", "3",
        "--format", "json",
        "-o", str(out_flags_json),
        "--quiet",
    ]) == 0
    assert json.loads(out_flags_json.read_text(encoding="utf-8"))["manifest"]["spec"]["method"] == "bayesian_lp"

    # 2. study inspect across markdown, json, html
    for fmt, ext in (("markdown", "md"), ("json", "json"), ("html", "html")):
        ins_out = tmp_path / f"inspect.{ext}"
        assert pm_cli.main([
            "study", "inspect", str(arch_lp),
            "--lang", "en",
            "--format", fmt,
            "-o", str(ins_out),
            "--quiet",
        ]) == 0
        txt = ins_out.read_text(encoding="utf-8")
        if fmt == "json":
            assert json.loads(txt)["manifest"]["spec"]["name"] == "lp_baseline"
        elif fmt == "html":
            assert "<!DOCTYPE html>" in txt
        else:
            assert "Study: lp_baseline" in txt

    # 3. study compare (compatible lp vs la_lp succeeds; incompatible lp vs var_cholesky fails with code 1)
    for fmt, ext in (("markdown", "md"), ("json", "json"), ("html", "html")):
        cmp_out = tmp_path / f"cmp.{ext}"
        assert pm_cli.main([
            "study", "compare", str(arch_lp), str(arch_la),
            "--note", "Jorda HAC LP vs MOPM Lag-Augmented LP",
            "--lang", "es",
            "--format", fmt,
            "-o", str(cmp_out),
            "--quiet",
        ]) == 0
        txt = cmp_out.read_text(encoding="utf-8")
        if fmt == "json":
            parsed = json.loads(txt)
            assert parsed["studies"] == ["lp_baseline", "la_lp_alt"]
        elif fmt == "html":
            assert "Comparación de Estudios PureMacro" in txt
        else:
            assert "Justificación de comparación:" in txt

    assert pm_cli.main([
        "study", "compare", str(arch_lp), str(arch_var), "--quiet",
    ]) == 1

    # 4. study verify (valid pass -> 0; tampered archive -> 1)
    ver_json = tmp_path / "verify.json"
    assert pm_cli.main([
        "study", "verify", str(arch_lp), str(arch_la),
        "--format", "json",
        "-o", str(ver_json),
        "--quiet",
    ]) == 0
    v_data = json.loads(ver_json.read_text(encoding="utf-8"))
    assert v_data["passed"] is True
    assert v_data["n_archives"] == 2

    tampered = tmp_path / "tampered.pmstudy"
    with zipfile.ZipFile(arch_lp) as zin:
        members = {n: zin.read(n) for n in zin.namelist()}
    mf = json.loads(members["manifest.json"])
    mf["spec"]["shock_size"] = 999.0
    members["manifest.json"] = json.dumps(mf).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zout:
        for k, v in members.items():
            zout.writestr(k, v)
    tampered.write_bytes(buf.getvalue())

    ver_bad_md = tmp_path / "verify_bad.md"
    assert pm_cli.main([
        "study", "verify", str(tampered),
        "--lang", "es",
        "--format", "markdown",
        "-o", str(ver_bad_md),
        "--quiet",
    ]) == 1
    assert "FALLIDO" in ver_bad_md.read_text(encoding="utf-8")


def test_cli_monitor_and_nowcast_bilingual_and_formats(tmp_path: Path) -> None:
    # 1. puremacro monitor (recorded offline mode across en/es and markdown/json/html)
    for lang in ("en", "es"):
        for fmt, ext in (("markdown", "md"), ("json", "json"), ("html", "html")):
            out_file = tmp_path / f"monitor_{lang}.{ext}"
            rc = pm_cli.main([
                "monitor",
                "--mode", "recorded",
                "--no-lp",
                "--lang", lang,
                "--format", fmt,
                "-o", str(out_file),
                "--quiet",
            ])
            assert rc == 0
            body = out_file.read_text(encoding="utf-8")
            if fmt == "json":
                parsed = json.loads(body)
                assert parsed["mode"] == "recorded"
            elif fmt == "html":
                assert "<!DOCTYPE html>" in body or "<html" in body
            else:
                assert len(body) > 40

    # 2. puremacro nowcast across en/es and markdown/json/html
    v_csv = tmp_path / "mex_vintages.csv"
    _make_vintage_csv(v_csv)

    for lang in ("en", "es"):
        for fmt, ext in (("markdown", "md"), ("json", "json"), ("html", "html")):
            nc_out = tmp_path / f"nowcast_{lang}.{ext}"
            rc = pm_cli.main([
                "nowcast",
                "--country", "MEX",
                "--target", "gdp",
                "--input", str(v_csv),
                "--method", "dfm",
                "--lang", lang,
                "--format", fmt,
                "-o", str(nc_out),
                "--quiet",
            ])
            assert rc == 0
            body = nc_out.read_text(encoding="utf-8")
            if fmt == "json":
                parsed = json.loads(body)
                assert parsed["country"] == "MEX"
                assert parsed["news_decomposition"]["decomposition_error"] < 1e-10
            elif fmt == "html":
                assert "<!DOCTYPE html>" in body
                if lang == "es":
                    assert "Pronóstico en Tiempo Real" in body
            else:
                if lang == "es":
                    assert "Pronóstico macroeconómico en tiempo real" in body
                else:
                    assert "Real-Time Macroeconomic Nowcast" in body
