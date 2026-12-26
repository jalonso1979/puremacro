"""Stage-3 verification for Initiative E4:
- puremacro.runtime.store FORMAT_VERSION = 3 lossless MultiIndex row & column codec + v1/v2 compatibility
- puremacro.study 2.0 across all 14 allowlisted StudySpec methods, JSON spec I/O, estimand guards, and EN/ES reports
"""
from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from puremacro import pocket
from puremacro.narrative.signals import build_signal_draws
from puremacro.runtime import store
from puremacro.study import (
    FORMAT_VERSION,
    STUDY_METHODS,
    ScenarioSpec,
    StudySpec,
    VariableSpec,
    compare_studies,
    load_study,
    record_scenario,
    run_study,
    save_study,
)

ALL_14_METHODS = (
    "lp",
    "la_lp",
    "lp_iv",
    "bayesian_lp",
    "panel_lp",
    "panel_lp_dk",
    "panel_lp_iv",
    "cce_panel_lp",
    "lp_did",
    "distributional_lp",
    "var_cholesky",
    "proxy_svar_ar",
    "narrative_sign_svar",
    "sign_zero_arrw",
)


@pytest.fixture(scope="module")
def synthetic_ts_df() -> pd.DataFrame:
    rng = np.random.default_rng(20261225)
    T = 120
    idx = pd.period_range("1995Q1", periods=T, freq="Q")
    eps_mp = rng.normal(0.0, 1.0, size=T)
    eps_y = rng.normal(0.0, 0.7, size=T)
    eps_p = rng.normal(0.0, 0.5, size=T)

    # Ensure narrative date 2005Q1 (t=40) has a clear positive shock_0 innovation
    eps_mp[40] = 2.6

    rate = np.zeros(T)
    gdp = np.zeros(T)
    cpi = np.zeros(T)
    for t in range(1, T):
        rate[t] = 0.55 * rate[t - 1] + 0.10 * gdp[t - 1] + 1.0 * eps_mp[t]
        gdp[t] = 0.60 * gdp[t - 1] - 0.35 * rate[t - 1] - 0.45 * eps_mp[t] + eps_y[t]
        cpi[t] = 0.50 * cpi[t - 1] - 0.15 * rate[t - 1] - 0.20 * eps_mp[t] + 0.25 * eps_y[t] + eps_p[t]

    proxy_z = 1.4 * eps_mp + rng.normal(0.0, 0.35, size=T)
    q1 = 0.40 * rate + rng.normal(0.0, 0.15, size=T)
    q2 = -0.10 * rate + rng.normal(0.0, 0.15, size=T)
    q3 = -(q1 + q2) + rng.normal(0.0, 0.10, size=T)

    df = pd.DataFrame(
        {
            "rate": rate,
            "gdp": gdp,
            "cpi": cpi,
            "proxy_z": proxy_z,
            "q1": q1,
            "q2": q2,
            "q3": q3,
        },
        index=idx,
    )
    df.attrs = {"dataset": "stage3_synthetic_ts", "vintage": pd.Timestamp("2026-12-25")}
    return df


@pytest.fixture(scope="module")
def synthetic_panel_df() -> pd.DataFrame:
    rng = np.random.default_rng(7788)
    units = ("MEX", "BRA", "CHL", "COL", "PER", "USA")
    T = 40
    periods = pd.period_range("2014Q1", periods=T, freq="Q")
    treat_starts = {"MEX": 16, "BRA": 20, "CHL": 24, "COL": 999, "PER": 999, "USA": 999}

    records = []
    for u_i, iso in enumerate(units):
        fe = (u_i - 2.5) * 0.3
        z = rng.normal(0.0, 1.0, size=T)
        shock = 1.1 * z + rng.normal(0.0, 0.45, size=T)
        ctrl = rng.normal(0.0, 0.6, size=T)
        y = np.zeros(T)
        t_switch = treat_starts[iso]
        treat = np.array([1.0 if t >= t_switch else 0.0 for t in range(T)], dtype=float)
        for t in range(1, T):
            y[t] = (
                fe
                + 0.45 * y[t - 1]
                - 0.60 * shock[t]
                + 1.25 * treat[t]
                + 0.20 * ctrl[t]
                + rng.normal(0.0, 0.25)
            )
        for t in range(T):
            records.append({
                "country": iso,
                "quarter": str(periods[t]),
                "gdp": float(y[t]),
                "shock": float(shock[t]),
                "ctrl": float(ctrl[t]),
                "inst_z": float(z[t]),
                "treat": float(treat[t]),
            })
    df = pd.DataFrame(records)
    df.attrs = {"panel": "latam6_synthetic"}
    return df


# ---------------------------------------------------------------------------
# 1. FORMAT_VERSION = 3 MultiIndex Store Codec & v1/v2 Reader Compatibility
# ---------------------------------------------------------------------------


def test_store_v3_format_version_and_risk_index_draws_multiindex_roundtrip(tmp_path: Path) -> None:
    assert store.FORMAT_VERSION == 3
    assert store.SCHEMA_VERSION == 3
    assert FORMAT_VERSION == 3

    # Build a real RiskIndex with named MultiIndex columns ["source", "draw_id"]
    dates = pd.date_range("2022-01-15", periods=16, freq="MS")
    doc_rows = []
    for i, dt_val in enumerate(dates):
        doc_rows.append({"date": dt_val, "score": float(0.4 + 0.1 * (i % 5)), "alt_score": float(0.3 + 0.12 * (i % 4)), "corpus": "minutes"})
        doc_rows.append({"date": dt_val + pd.Timedelta(days=5), "score": float(0.2 + 0.15 * (i % 3)), "alt_score": float(0.25 + 0.08 * (i % 5)), "corpus": "speeches"})
    scores_df = pd.DataFrame(doc_rows)
    scores_df.index.name = "document_id"

    risk_idx = build_signal_draws(
        scores_df,
        name="mpu_test",
        country="MEX",
        language="es",
        method="keyword_count",
        corpus="banxico",
        resampling="within_period",
        n_draws=5,
        seed=42,
        frequency="Q",
        corpus_column="corpus",
        alternatives={"kernel": {"alt_v1": "alt_score"}},
    )
    draws = risk_idx.draws
    assert isinstance(draws, pd.DataFrame)
    assert isinstance(draws.columns, pd.MultiIndex)
    assert list(draws.columns.names) == ["source", "draw_id"]

    # 1a. store.dumps_frame / loads_frame lossless round-trip
    raw_bytes = store.dumps_frame(draws)
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["__puremacro_schema__"]).decode("utf-8"))
        assert meta["version"] == 3
        assert meta["column_index"]["multi"] is True
    restored = store.loads_frame(raw_bytes)
    pd.testing.assert_frame_equal(restored, draws, check_exact=True, check_column_type=True)
    assert list(restored.columns.names) == ["source", "draw_id"]
    assert store.dumps_frame(restored) == raw_bytes

    # 1b. Sliced MultiIndex columns with unused level values + MultiIndex rows (bin x horizon)
    sliced_draws = draws.iloc[:, :3]
    pd.testing.assert_frame_equal(
        store.loads_frame(store.dumps_frame(sliced_draws)),
        sliced_draws,
        check_exact=True,
    )

    panel_idx = pd.MultiIndex.from_product(
        [["MEX", "BRA"], pd.period_range("2023Q1", periods=3, freq="Q")],
        names=["country", "period"],
    )
    bin_h_cols = pd.MultiIndex.from_product(
        [["Q1", "Q5"], [0, 1, 2]],
        names=["wealth_bin", "horizon"],
    )
    dist_frame = pd.DataFrame(
        np.arange(36.0).reshape(6, 6) * 0.01,
        index=panel_idx,
        columns=bin_h_cols,
    )
    dist_frame.attrs = {"estimand": "distributional_bin_x_horizon"}
    cart_bytes = pocket.packs({"draws": draws, "dist_bin_h": dist_frame}, source="stage3_v3")
    cart = pocket.loads(cart_bytes)
    assert cart.verify()
    pd.testing.assert_frame_equal(cart.frames["draws"], draws, check_exact=True)
    pd.testing.assert_frame_equal(cart.frames["dist_bin_h"], dist_frame, check_exact=True)

    # 1c. Record inside .pmstudy v3 ScenarioResult evidence and round-trip via save_study / load_study
    sc_spec = ScenarioSpec(
        name="signal_evidence_scenario",
        model="RiskIndex draws archive test",
        variables=(VariableSpec("gdp", "pct"), VariableSpec("mpu", "sd")),
        responses=("gdp",),
        shock="mpu",
        frequency="Q",
        identification="narrative_signal",
        response_convention="y[t+h]-y[t-1]",
        horizon=2,
        shock_size=1.0,
    )
    sc_out = pd.DataFrame({"response": ["gdp", "gdp", "gdp"], "horizon": [0, 1, 2], "estimate": [-0.1, -0.2, -0.15]})
    sc_aud = pd.DataFrame([{"check": "signal_draws", "status": "passed", "detail": "Retained RiskIndex.draws MultiIndex."}])
    sc_res = record_scenario(
        sc_out,
        sc_spec,
        inputs=pd.DataFrame({"gdp": [1.0, 1.2], "mpu": [0.5, 0.8]}),
        model_source="mpu -> gdp scenario",
        parameters={"beta": -0.2},
        audits=sc_aud,
        provenance={"signal": "mpu_test"},
        evidence={"risk_draws": draws, "bin_x_horizon": dist_frame},
    )
    loaded_sc = load_study(save_study(sc_res))
    pd.testing.assert_frame_equal(loaded_sc.evidence["risk_draws"], draws, check_exact=True)
    pd.testing.assert_frame_equal(loaded_sc.evidence["bin_x_horizon"], dist_frame, check_exact=True)


def test_v1_and_v2_pmz_and_pmstudy_backward_compatibility(synthetic_ts_df: pd.DataFrame) -> None:
    # 1. Original v1 .pmz fixture remains 100% readable & verifiable
    v1_path = Path(__file__).parent / "fixtures" / "runtime_store_v1.pmz"
    cart_v1 = pocket.load(v1_path)
    assert cart_v1.verify()

    # 2. Explicit v1 and v2 store frames decode cleanly
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=pd.period_range("2020Q1", periods=2, freq="Q"))
    df.attrs = {"note": "v2_compat"}
    b_v1 = store._dumps_frame(df, schema_version=1)
    b_v2 = store._dumps_frame(df, schema_version=2)
    assert store.describe(io.BytesIO(b_v1))["version"] == 1
    assert store.describe(io.BytesIO(b_v2))["version"] == 2
    assert store.loads_frame(b_v1).attrs == {}
    loaded_v2 = store.loads_frame(b_v2)
    pd.testing.assert_frame_equal(loaded_v2, df)
    assert loaded_v2.attrs == {"note": "v2_compat"}

    # 3. Synthesize a legacy schema_version=1 .pmstudy archive (17-field spec + v2 inner frames)
    ts_sub = synthetic_ts_df[["rate", "gdp", "cpi"]].copy()
    spec = StudySpec(
        name="legacy_v1_study",
        method="lp",
        variables=(VariableSpec("rate", "pp"), VariableSpec("gdp", "pct"), VariableSpec("cpi", "pct")),
        responses=("gdp",),
        shock="rate",
        controls=("cpi",),
        frequency="Q",
        identification="observed_exogenous",
        lags=2,
        horizon=3,
        shock_size=0.25,
    )
    v3_res = run_study(ts_sub, spec)
    v3_bytes = save_study(v3_res)
    assert isinstance(v3_bytes, bytes)

    import hashlib

    with zipfile.ZipFile(io.BytesIO(v3_bytes)) as zin:
        members = {n: zin.read(n) for n in zin.namelist()}
    manifest = json.loads(members["manifest.json"])
    manifest["schema_version"] = 1
    for new_key in ("instruments", "entity_col", "time_col", "options"):
        manifest["spec"].pop(new_key, None)
    for fname in ("inputs", "data", "results", "audits"):
        fr = store.loads_frame(members[f"{fname}.npz"])
        v2_npz = store._dumps_frame(fr, schema_version=2)
        members[f"{fname}.npz"] = v2_npz
        manifest["frames"][fname] = {
            "sha256": hashlib.sha256(v2_npz).hexdigest(),
            "bytes": len(v2_npz),
        }
    enc_json = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    manifest["spec_sha256"] = hashlib.sha256(enc_json(manifest["spec"])).hexdigest()
    manifest.pop("record_sha256")
    manifest["record_sha256"] = hashlib.sha256(enc_json(manifest)).hexdigest()
    members["manifest.json"] = enc_json(manifest)

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w") as zout:
        for k, v in sorted(members.items()):
            zout.writestr(k, v)

    legacy_loaded = load_study(out_buf.getvalue())
    pd.testing.assert_frame_equal(legacy_loaded.to_frame(), v3_res.to_frame())
    assert legacy_loaded.manifest["schema_version"] == 1


# ---------------------------------------------------------------------------
# 2. All 14 Allowlisted StudySpec Methods: JSON I/O, Execution & Archive Round-Trip
# ---------------------------------------------------------------------------


def _build_all_14_cases(
    ts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, StudySpec]]:
    ts_3 = ts_df[["rate", "gdp", "cpi"]]
    v_3 = (VariableSpec("rate", "pp"), VariableSpec("gdp", "pct"), VariableSpec("cpi", "pct"))
    ts_iv = ts_df[["rate", "gdp", "cpi", "proxy_z"]]
    v_iv = (*v_3, VariableSpec("proxy_z", "pp"))
    ts_dist = ts_df[["rate", "cpi", "q1", "q2", "q3"]]
    v_dist = (
        VariableSpec("rate", "pp"),
        VariableSpec("cpi", "pct"),
        VariableSpec("q1", "share_pp"),
        VariableSpec("q2", "share_pp"),
        VariableSpec("q3", "share_pp"),
    )

    p_base = panel_df[["country", "quarter", "gdp", "shock", "ctrl"]]
    vp_base = (VariableSpec("shock", "pp"), VariableSpec("gdp", "pct"), VariableSpec("ctrl", "pct"))
    p_iv = panel_df[["country", "quarter", "gdp", "shock", "ctrl", "inst_z"]]
    vp_iv = (*vp_base, VariableSpec("inst_z", "pp"))
    p_did = panel_df[["country", "quarter", "gdp", "treat", "ctrl"]]
    vp_did = (VariableSpec("treat", "binary"), VariableSpec("gdp", "pct"), VariableSpec("ctrl", "pct"))

    return {
        "lp": (
            ts_3,
            StudySpec(
                name="s_lp", method="lp", variables=v_3, responses=("gdp",), shock="rate",
                controls=("cpi",), frequency="Q", identification="observed_exogenous",
                lags=2, horizon=3, shock_size=0.25,
            ),
        ),
        "la_lp": (
            ts_3,
            StudySpec(
                name="s_la_lp", method="la_lp", variables=v_3, responses=("gdp",), shock="rate",
                controls=("cpi",), frequency="Q", identification="observed_exogenous",
                lags=2, horizon=3, shock_size=0.25, options={"extra_lags": 1},
            ),
        ),
        "lp_iv": (
            ts_iv,
            StudySpec(
                name="s_lp_iv", method="lp_iv", variables=v_iv, responses=("gdp",), shock="rate",
                controls=("cpi",), instruments=("proxy_z",), frequency="Q",
                identification="instrumental_variables", lags=2, horizon=3, shock_size=0.25,
            ),
        ),
        "bayesian_lp": (
            ts_3,
            StudySpec(
                name="s_blp", method="bayesian_lp", variables=v_3, responses=("gdp",), shock="rate",
                controls=("cpi",), frequency="Q", identification="observed_exogenous",
                lags=2, horizon=3, shock_size=0.25, options={"prior_lambda": "ml"},
            ),
        ),
        "panel_lp": (
            p_base,
            StudySpec(
                name="s_panel_lp", method="panel_lp", variables=vp_base, responses=("gdp",), shock="shock",
                controls=("ctrl",), entity_col="country", time_col="quarter",
                frequency="Q", identification="panel_twfe_exogenous", lags=2, horizon=3, shock_size=1.0,
            ),
        ),
        "panel_lp_dk": (
            p_base,
            StudySpec(
                name="s_panel_lp_dk", method="panel_lp_dk", variables=vp_base, responses=("gdp",), shock="shock",
                controls=("ctrl",), entity_col="country", time_col="quarter",
                frequency="Q", identification="panel_twfe_exogenous", lags=2, horizon=3, shock_size=1.0,
            ),
        ),
        "panel_lp_iv": (
            p_iv,
            StudySpec(
                name="s_panel_lp_iv", method="panel_lp_iv", variables=vp_iv, responses=("gdp",), shock="shock",
                controls=("ctrl",), instruments=("inst_z",), entity_col="country", time_col="quarter",
                frequency="Q", identification="panel_twfe_iv", lags=2, horizon=3, shock_size=1.0,
            ),
        ),
        "cce_panel_lp": (
            p_base,
            StudySpec(
                name="s_cce_lp", method="cce_panel_lp", variables=vp_base, responses=("gdp",), shock="shock",
                controls=("ctrl",), entity_col="country", time_col="quarter",
                frequency="Q", identification="panel_cce_factor_exogenous", lags=1, horizon=3,
                shock_size=1.0, options={"estimator": "mean_group"},
            ),
        ),
        "lp_did": (
            p_did,
            StudySpec(
                name="s_lp_did", method="lp_did", variables=vp_did, responses=("gdp",), shock="treat",
                controls=("ctrl",), entity_col="country", time_col="quarter",
                frequency="Q", identification="staggered_did_clean_controls", lags=1, horizon=3,
                shock_size=1.0, options={"weights": "equal"},
            ),
        ),
        "distributional_lp": (
            ts_dist,
            StudySpec(
                name="s_dist_lp", method="distributional_lp", variables=v_dist,
                responses=("q1", "q2", "q3"), shock="rate", controls=("cpi",),
                frequency="Q", identification="observed_exogenous", lags=2, horizon=3,
                shock_size=0.5, options={"distribution_type": "shares", "enforce_adding_up": True},
            ),
        ),
        "var_cholesky": (
            ts_3,
            StudySpec(
                name="s_var_chol", method="var_cholesky", variables=v_3, responses=("gdp", "cpi"),
                shock="rate", ordering=("cpi", "gdp", "rate"), frequency="Q",
                identification="recursive", lags=2, horizon=3, shock_size=0.25, n_boot=12, seed=17,
            ),
        ),
        "proxy_svar_ar": (
            ts_iv,
            StudySpec(
                name="s_proxy_svar", method="proxy_svar_ar", variables=v_iv, responses=("gdp", "cpi"),
                shock="rate", instruments=("proxy_z",), ordering=("rate", "gdp", "cpi"),
                frequency="Q", identification="external_instrument", lags=2, horizon=3, shock_size=0.25,
            ),
        ),
        "narrative_sign_svar": (
            ts_3,
            StudySpec(
                name="s_narr_svar", method="narrative_sign_svar", variables=v_3, responses=("gdp",),
                shock="rate", ordering=("rate", "gdp", "cpi"), frequency="Q",
                identification="narrative_sign", lags=1, horizon=3, shock_size=1.0, seed=31,
                options={
                    "n_draws": 120,
                    "sign_restrictions": [
                        {"horizon": 0, "variable": "rate", "shock": 0, "sign": 1},
                        {"horizon": 0, "variable": "gdp", "shock": 0, "sign": -1},
                    ],
                    "narrative_restrictions": [
                        {"kind": "shock_sign", "date": "2005Q1", "shock": 0, "sign": 1},
                    ],
                },
            ),
        ),
        "sign_zero_arrw": (
            ts_3,
            StudySpec(
                name="s_arrw", method="sign_zero_arrw", variables=v_3, responses=("gdp",),
                shock="rate", ordering=("rate", "gdp", "cpi"), frequency="Q",
                identification="sign_zero", lags=1, horizon=3, shock_size=1.0, seed=41,
                options={
                    "n_draws": 25,
                    "sign_restrictions": [
                        {"horizon": 0, "variable": "rate", "shock": 0, "sign": 1},
                    ],
                    "zero_restrictions": [
                        {"horizon": 0, "variable": "cpi", "shock": 0},
                    ],
                },
            ),
        ),
    }


def test_study_methods_registry_covers_exact_14_methods() -> None:
    assert tuple(STUDY_METHODS.keys()) == ALL_14_METHODS
    assert len(STUDY_METHODS) == 14


@pytest.mark.parametrize("method", ALL_14_METHODS)
def test_all_14_study_methods_json_spec_and_archive_roundtrip(
    method: str,
    synthetic_ts_df: pd.DataFrame,
    synthetic_panel_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cases = _build_all_14_cases(synthetic_ts_df, synthetic_panel_df)
    df, spec = cases[method]

    # 1. Declarative StudySpec.to_json() / StudySpec.from_json() round-trip
    spec_json = spec.to_json(indent=2)
    rebuilt_spec = StudySpec.from_json(spec_json)
    assert rebuilt_spec == spec
    assert hash(rebuilt_spec) == hash(spec)

    # 2. Deterministic run_study + save_study + load_study round-trip
    res = run_study(df, rebuilt_spec)
    archive_bytes = save_study(res)
    assert isinstance(archive_bytes, bytes)
    loaded = load_study(archive_bytes)

    assert loaded.manifest == res.manifest
    pd.testing.assert_frame_equal(loaded.to_frame(), res.to_frame(), check_exact=True)
    pd.testing.assert_frame_equal(loaded.inputs, res.inputs, check_exact=True)
    pd.testing.assert_frame_equal(loaded.data, res.data, check_exact=True)
    pd.testing.assert_frame_equal(loaded.audits, res.audits, check_exact=True)

    # Panel studies archive 2-level named MultiIndex inputs/data losslessly
    if spec.is_panel:
        assert isinstance(loaded.inputs.index, pd.MultiIndex)
        assert list(loaded.inputs.index.names) == ["country", "quarter"]

    # Distributional LP enforces exact cross-sectional adding-up
    if method == "distributional_lp":
        piv = loaded.to_frame().pivot(index="horizon", columns="response", values="estimate")
        np.testing.assert_allclose(piv.sum(axis=1).to_numpy(), 0.0, atol=1e-11)

    # 3. Bilingual EN / ES markdown and report directory export
    md_en = loaded.to_markdown(lang="en")
    md_es = loaded.to_markdown(lang="es")
    assert f"Study: {spec.name}" in md_en and "Record SHA-256:" in md_en
    assert f"Estudio: {spec.name}" in md_es and "SHA-256 del registro:" in md_es

    rep_es = loaded.write_report(tmp_path / f"rep_{method}_es", lang="es")
    assert "Estudio:" in (rep_es / "report.md").read_text(encoding="utf-8")
    assert load_study(rep_es / "study.pmstudy").manifest == res.manifest


def test_estimand_compatibility_across_14_methods(
    synthetic_ts_df: pd.DataFrame,
    synthetic_panel_df: pd.DataFrame,
) -> None:
    cases = _build_all_14_cases(synthetic_ts_df, synthetic_panel_df)

    # Compatible time-series conditional LP estimands: lp vs la_lp vs bayesian_lp
    r_lp = run_study(*cases["lp"])
    r_la = run_study(*cases["la_lp"])
    r_blp = run_study(*cases["bayesian_lp"])
    cmp_ts = compare_studies(r_lp, r_la, r_blp)
    assert set(cmp_ts.to_frame()["method"]) == {"lp", "la_lp", "bayesian_lp"}
    assert "Estudio: s_lp" in cmp_ts.to_markdown(lang="es")

    # Compatible two-way FE panel LP estimands: panel_lp vs panel_lp_dk
    r_plp = run_study(*cases["panel_lp"])
    r_pdk = run_study(*cases["panel_lp_dk"])
    cmp_pan = compare_studies(r_plp, r_pdk)
    assert set(cmp_pan.to_frame()["method"]) == {"panel_lp", "panel_lp_dk"}

    # Incompatible estimands fail closed:
    r_lp_iv = run_study(
        synthetic_ts_df[["rate", "gdp", "cpi", "proxy_z"]],
        cases["lp_iv"][1],
    )
    r_var = run_study(*cases["var_cholesky"])
    r_cce = run_study(*cases["cce_panel_lp"])
    r_proxy = run_study(*cases["proxy_svar_ar"])

    with pytest.raises(ValueError, match="unlike comparison contracts"):
        compare_studies(r_lp, r_var)
    with pytest.raises(ValueError, match="unlike comparison contracts"):
        compare_studies(r_lp, r_lp_iv)
    with pytest.raises(ValueError, match="unlike comparison contracts"):
        compare_studies(r_plp, r_cce)
    with pytest.raises(ValueError, match="unlike comparison contracts"):
        compare_studies(
            run_study(synthetic_ts_df[["rate", "gdp", "cpi", "proxy_z"]], replace(
                cases["var_cholesky"][1],
                variables=cases["proxy_svar_ar"][1].variables,
                ordering=("cpi", "gdp", "rate", "proxy_z"),
            )),
            r_proxy,
        )
