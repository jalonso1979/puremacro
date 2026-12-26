"""Stage-3 Initiative E1 & Table 6.2 verification suite.

Covers:
1. Cross-surface SVAR identification parity:
   - ``puremacro.var.svar.svar_sign_narrative`` vs
     ``puremacro.var.identify.narrative_sign.narrative_sign_svar`` weighted
     quantiles and AD-RR (2018) ``1 / omega`` importance weights on an
     analytical 3-variable DGP (Type I ``shock_sign`` & Type II ``hd_dominance``).
   - ``svar_sign_narrative(..., zero_restrictions=...)`` passthrough to ARRW
     (2018) conditional zero manifold and ``arrw_volume_element``.
   - ``puremacro.var.svar.svar_proxy`` dynamic ``h = 0..H`` joint-HAC
     ``diagnostics["proxy_ar_set"]`` vs
     ``puremacro.var.identify.proxy_robust.proxy_svar_ar_set`` (``< 1e-12``).
2. ``puremacro.causal.synthetic_control`` deduplication onto
   ``SyntheticControlResult`` + ``return_dict=True`` ``v8.0.0`` deprecation shim.
3. Subpackage exports: ``puremacro.connectedness`` (``barunik_krehlik``,
   ``BKConnectednessResult`` Export Quintet) and ``puremacro.climate``
   (``climate_annual_lp``, ``compute_monthly_cdd_hdd``, ``compute_annual_cdd_hdd``,
   ``climate_mediation_lp``, ``monthly_dl``).
4. Table 6.2 ``DeprecationWarning``s naming ``v8.0.0`` and exact replacements on
   ``puremacro.regress.lp.lp_panel``, ``puremacro.var.identify.sign_zero``, and
   ``puremacro.trade.geary_khamis`` when ``base_equilibrium`` is omitted.
"""
from __future__ import annotations

import dataclasses
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from puremacro.causal.synthetic_control import synthetic_control as causal_scm
import puremacro.climate as climate_pkg
from puremacro.connectedness import BKConnectednessResult, barunik_krehlik
from puremacro.regress.lp import lp_panel
from puremacro.synthetic_control import (
    SyntheticControlResult,
    synthetic_control as canonical_scm,
)
from puremacro.trade.calibration import calibrate_trade_model
from puremacro.trade.data import synthetic_codes, synthetic_icio_table
from puremacro.trade.geary_khamis import (
    compute_geary_khamis,
    compute_geary_khamis_ppp,
    geary_khamis,
)
from puremacro.trade.solver import solve_trade_equilibrium
from puremacro.var.identify.arrw import arrw_volume_element
from puremacro.var.identify.narrative_sign import (
    NarrativeRestriction,
    narrative_sign_svar,
)
from puremacro.var.identify.proxy_robust import proxy_svar_ar_set
from puremacro.var.identify.sign_zero import sign_zero
from puremacro.var.svar import svar_proxy, svar_sign_narrative


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    plt.close("all")


def _simulate_analytical_3var_dgp(T: int = 360, seed: int = 2026) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate an invertible 3-variable VAR(2) with a known structural impact matrix."""
    rng = np.random.default_rng(seed)
    A1 = np.array([
        [0.45, -0.10, 0.08],
        [0.12,  0.38, -0.06],
        [-0.05, 0.14, 0.42],
    ])
    A2 = np.array([
        [0.10, 0.00, 0.00],
        [0.00, 0.08, 0.00],
        [0.00, 0.00, 0.07],
    ])
    B0_true = np.array([
        [1.00,  0.00,  0.00],
        [0.55,  0.90,  0.00],
        [-0.45, 0.30,  0.85],
    ])
    eps = rng.standard_normal((T, 3))
    # Distinct narrative events on shock 0 at rows t=80 (eps_row=78) and t=180 (eps_row=178)
    eps[80] = np.array([3.9, 0.1, -0.1])
    eps[180] = np.array([-3.7, -0.1, 0.15])

    Y = np.zeros((T, 3), dtype=float)
    for t in range(2, T):
        Y[t] = A1 @ Y[t - 1] + A2 @ Y[t - 2] + B0_true @ eps[t]

    dates = pd.date_range("1995-01-01", periods=T, freq="MS")
    df = pd.DataFrame(Y, index=dates, columns=["rate", "output", "inflation"])
    return df, eps, A1, B0_true


# ---------------------------------------------------------------------------
# 1. SVAR Identification Parity (svar_sign_narrative & svar_proxy)
# ---------------------------------------------------------------------------


def test_svar_sign_narrative_matches_narrative_sign_svar_type1_3var():
    """svar_sign_narrative matches narrative_sign_svar weighted quantiles to < 1e-12 (Type I)."""
    df, _, _, _ = _simulate_analytical_3var_dgp()
    p = 2
    horizon = 12
    n_proposals = 600
    alpha = 0.16
    seed = 77

    sign_restr = [
        (0, 0, 0, 1),
        (1, 0, 0, 1),
        (2, 0, 0, -1),
    ]
    S0 = np.zeros((3, 3), dtype=float)
    S0[0, 0] = 1.0
    S0[1, 0] = 1.0
    S0[2, 0] = -1.0

    # Residual index 78 corresponds to DataFrame row index 80 (since p = 2)
    res_svar = svar_sign_narrative(
        df,
        p=p,
        sign_restrictions=sign_restr,
        narrative_restrictions=[
            ("shock_sign", 0, 78, 1),
            ("shock_sign", 0, 178, -1),
        ],
        importance_weights=True,
        horizon=horizon,
        n_draws=n_proposals,
        max_trials=n_proposals,
        alpha=alpha,
        seed=seed,
    )
    res_id = narrative_sign_svar(
        df,
        restrictions=[
            NarrativeRestriction(kind="shock_sign", date=80, shock=0, sign=1),
            NarrativeRestriction(kind="shock_sign", date=180, shock=0, sign=-1),
        ],
        p=p,
        horizon=horizon,
        sign_matrix={0: S0},
        n_draws=n_proposals,
        ci=1.0 - alpha,
        seed=seed,
    )

    assert res_svar.diagnostics["n_accepted"] == res_id.n_narrative_accepted
    np.testing.assert_allclose(res_svar.irf, res_id.irf_median, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_svar.ci_lower, res_id.irf_lower, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_svar.ci_upper, res_id.irf_upper, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_svar.fevd, res_id.fevd_median, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_svar.B0, res_id.B, atol=1e-12, rtol=1e-12)
    assert res_svar.diagnostics["ess"] == pytest.approx(res_id.ess, rel=1e-12, abs=1e-12)


def test_svar_sign_narrative_matches_narrative_sign_svar_hd_dominance_weights():
    """AD-RR 1/omega Monte Carlo importance weights match narrative_sign_svar (< 1e-12)
    and genuinely shift quantiles relative to unweighted rotation sampling."""
    df, _, _, _ = _simulate_analytical_3var_dgp()
    p = 2
    horizon = 10
    n_proposals = 800
    n_weight_sims = 400
    alpha = 0.20
    seed = 123

    S0 = np.zeros((3, 3), dtype=float)
    S0[0, 0] = 1.0
    S0[1, 0] = 1.0

    res_weighted = svar_sign_narrative(
        df,
        p=p,
        sign_restrictions={(0, 0, 0): 1, (1, 0, 0): 1},
        narrative_restrictions=[
            ("shock_sign", 0, 78, 1),
            ("hd_dominance", 0, 78, 0),
        ],
        importance_weights=True,
        n_weight_sims=n_weight_sims,
        horizon=horizon,
        n_draws=n_proposals,
        max_trials=n_proposals,
        alpha=alpha,
        seed=seed,
    )
    res_id = narrative_sign_svar(
        df,
        restrictions=[
            NarrativeRestriction(kind="shock_sign", date=80, shock=0, sign=1),
            NarrativeRestriction(kind="hd_dominance", date=80, shock=0, variable=0),
        ],
        p=p,
        horizon=horizon,
        sign_matrix={0: S0},
        n_draws=n_proposals,
        n_weight_sims=n_weight_sims,
        ci=1.0 - alpha,
        seed=seed,
    )

    w_svar = res_weighted.diagnostics["weights"]
    w_id_norm = res_id.weights / np.sum(res_id.weights)
    np.testing.assert_allclose(w_svar, w_id_norm, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_weighted.irf, res_id.irf_median, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_weighted.ci_lower, res_id.irf_lower, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_weighted.ci_upper, res_id.irf_upper, atol=1e-12, rtol=1e-12)

    # Positive control: AD-RR Type II hd_dominance produces non-constant 1/omega weights
    assert np.std(w_svar) > 1e-4
    assert res_weighted.diagnostics["ess"] < res_weighted.diagnostics["n_accepted"]

    res_unweighted = svar_sign_narrative(
        df,
        p=p,
        sign_restrictions={(0, 0, 0): 1, (1, 0, 0): 1},
        narrative_restrictions=[
            ("shock_sign", 0, 78, 1),
            ("hd_dominance", 0, 78, 0),
        ],
        importance_weights=False,
        n_weight_sims=n_weight_sims,
        horizon=horizon,
        n_draws=n_proposals,
        max_trials=n_proposals,
        alpha=alpha,
        seed=seed,
    )
    assert res_unweighted.diagnostics["ess"] == pytest.approx(
        res_unweighted.diagnostics["n_accepted"], rel=1e-12
    )
    assert not np.allclose(res_weighted.irf, res_unweighted.irf, atol=1e-8)


def test_svar_sign_narrative_zero_restrictions_arrw_passthrough():
    """zero_restrictions projects onto ARRW manifold and weights by arrw_volume_element."""
    df, _, _, _ = _simulate_analytical_3var_dgp()
    zeros = [(0, 1), (0, 2), (1, 2)]  # recursive zero structure on B0

    res = svar_sign_narrative(
        df,
        p=2,
        sign_restrictions={(0, 0, 0): 1, (1, 1, 0): 1, (2, 2, 0): 1},
        zero_restrictions=zeros,
        narrative_restrictions=[("shock_sign", 0, 78, 1)],
        importance_weights=True,
        horizon=8,
        n_draws=40,
        max_trials=500,
        seed=91,
    )

    assert np.max(np.abs([res.B0[0, 1], res.B0[0, 2], res.B0[1, 2]])) < 1e-10
    irf_draws = res.diagnostics["accepted_irf_draws"]
    assert np.max(np.abs(irf_draws[:, 0, 0, 1])) < 1e-10
    assert np.max(np.abs(irf_draws[:, 0, 0, 2])) < 1e-10
    assert np.max(np.abs(irf_draws[:, 0, 1, 2])) < 1e-10

    vols = res.diagnostics["volume_elements"]
    assert vols is not None and len(vols) == res.diagnostics["n_accepted"]
    assert np.all(np.isfinite(vols)) and np.all(vols > 0.0)

    # Verify direct parity with arrw_volume_element on the first accepted draw
    from puremacro.var.estimate import estimate_var

    est = estimate_var(df, p=2)
    B_ols = np.vstack([np.asarray(est.c)[None, :]] + [np.asarray(a).T for a in est.A_list])
    B0_0 = res.diagnostics["accepted_B0_draws"][0]
    A0_0 = np.linalg.inv(B0_0).T
    Ap_0 = B_ols @ A0_0
    direct_vol = arrw_volume_element(A0_0, Ap_0, zeros=zeros, p=2)
    assert vols[0] == pytest.approx(direct_vol, rel=1e-12, abs=1e-12)

    # Contradictory zero and sign on the same cell must fail closed
    with pytest.raises(ValueError, match="contradictory"):
        svar_sign_narrative(
            df,
            p=2,
            sign_restrictions={(0, 1, 0): 1},
            zero_restrictions=[(0, 1)],
            n_draws=5,
            max_trials=20,
        )


@pytest.mark.parametrize("hac_mode", ["newey_west", "ehw"])
def test_svar_proxy_dynamic_ar_set_matches_proxy_svar_ar_set(hac_mode: str):
    """svar_proxy attaches h=0..H joint-HAC proxy_svar_ar_set bounds matching < 1e-12."""
    df, eps, _, _ = _simulate_analytical_3var_dgp()
    rng = np.random.default_rng(55)
    z = 0.8 * eps[:, 0] + 0.35 * rng.standard_normal(len(df))
    z[:12] = np.nan  # partial proxy availability window

    p = 2
    horizon = 14
    alpha = 0.10
    shocked_var = 0

    res = svar_proxy(
        df,
        z,
        p=p,
        shocked_var=shocked_var,
        scale=1.5,
        horizon=horizon,
        n_boot=25,
        alpha=alpha,
        seed=19,
        hac=hac_mode,
    )

    bundle = res.diagnostics["proxy_ar_set"]
    assert bundle is not None
    assert bundle["hac"] == hac_mode
    assert bundle["level"] == pytest.approx(1.0 - alpha)
    assert bundle["ar_lower"].shape == (horizon + 1, 3)
    assert bundle["ar_upper"].shape == (horizon + 1, 3)

    shock_scale = float(res.B0[shocked_var, shocked_var])
    for k, name in enumerate(df.columns):
        ref_k = proxy_svar_ar_set(
            df,
            z,
            p,
            horizon=horizon,
            target_var=k,
            normalize_var=shocked_var,
            level=1.0 - alpha,
            hac=hac_mode,
        )
        got_k = bundle["by_variable"][name]
        assert got_k is bundle["by_index"][k]
        assert got_k.set_type == ref_k.set_type
        assert got_k.first_stage_F == pytest.approx(ref_k.first_stage_F, rel=1e-13, abs=1e-12)
        np.testing.assert_allclose(bundle["unit_point"][:, k], ref_k.point, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bundle["ar_lower"][:, k], ref_k.ar_lower, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bundle["ar_upper"][:, k], ref_k.ar_upper, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bundle["dm_lower"][:, k], ref_k.dm_lower, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bundle["dm_upper"][:, k], ref_k.dm_upper, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(
            bundle["scaled_ar_lower"][:, k],
            ref_k.ar_lower * shock_scale,
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            bundle["scaled_ar_upper"][:, k],
            ref_k.ar_upper * shock_scale,
            atol=1e-12,
            rtol=1e-12,
        )


# ---------------------------------------------------------------------------
# 2. Synthetic Control Deduplication & 3. Subpackage Exports
# ---------------------------------------------------------------------------


def test_causal_synthetic_control_delegates_to_canonical_result():
    """causal.synthetic_control returns SyntheticControlResult matching canonical SCM."""
    rng = np.random.default_rng(33)
    T, n_donors, treat_time = 24, 4, 16
    donors = rng.standard_normal((T, n_donors))
    w_true = np.array([0.4, 0.3, 0.2, 0.1])
    y_treat = donors @ w_true
    y_treat[treat_time:] += 2.25
    Y_mat = np.column_stack([y_treat, donors])

    res = causal_scm(Y_mat, treated_idx=0, treat_time=treat_time, placebo=True)
    assert isinstance(res, SyntheticControlResult)
    assert res.placebo_gaps is not None
    assert res["att_post"] == pytest.approx(2.25, abs=1e-3)
    np.testing.assert_allclose(res["weights"], w_true, atol=1e-3)

    df = pd.DataFrame(Y_mat, columns=[f"unit_{j}" for j in range(n_donors + 1)])
    ref = canonical_scm(
        df,
        treated_unit="unit_0",
        pre_period=list(range(treat_time)),
        post_period=list(range(treat_time, T)),
        placebo=True,
    )
    np.testing.assert_allclose(res.weights.to_numpy(), ref.weights.to_numpy(), atol=1e-12)
    pd.testing.assert_frame_equal(res.to_frame(), res.to_dataframe())

    with pytest.deprecated_call(match=r"v8\.0\.0.*puremacro\.synthetic_control\.synthetic_control"):
        raw = causal_scm(Y_mat, treated_idx=0, treat_time=treat_time, return_dict=True)
    assert isinstance(raw, dict)
    np.testing.assert_allclose(raw["weights"], res["weights"], atol=1e-12)


def test_bk_connectedness_result_export_quintet_and_immutability():
    """BKConnectednessResult is frozen, read-only, Export-Quintet complete, and lazy-plots."""
    rng = np.random.default_rng(88)
    df = pd.DataFrame(rng.standard_normal((160, 3)), columns=["equity", "bond", "fx"])

    res = barunik_krehlik(df, var_lags=2, fevd_horizon=40, freq_bounds=(np.pi / 4, np.pi))
    assert isinstance(res, BKConnectednessResult)
    assert res.var_names == ("equity", "bond", "fx")
    assert 0.0 <= res.total_spillover <= 100.0
    assert res["total_spillover"] == res.total_spillover
    np.testing.assert_allclose(res.band_matrix.sum(axis=1), np.ones(3), atol=1e-10)
    assert abs(float(np.sum(res.net))) < 1e-10

    with pytest.raises(dataclasses.FrozenInstanceError):
        res.total_spillover = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        res.band_matrix[0, 0] = 99.0

    summary_df = res.summary()
    frame_df = res.to_frame()
    assert isinstance(summary_df, pd.DataFrame) and not summary_df.empty
    pd.testing.assert_frame_equal(frame_df, res.to_dataframe())
    assert "|" in res.to_markdown()
    assert "\\begin{tabular}" in res.to_latex()
    assert "#table(" in res.to_typst()
    fig = res.plot(show=False)
    assert fig is not None


def test_climate_subpackage_exports_empirical_estimators():
    """puremacro.climate exports degree-day, annual LP, mediation LP, and monthly DL tools."""
    expected = {
        "climate_annual_lp",
        "compute_monthly_cdd_hdd",
        "compute_annual_cdd_hdd",
        "climate_mediation_lp",
        "monthly_dl",
    }
    assert expected.issubset(set(climate_pkg.__all__))
    for sym in expected:
        assert callable(getattr(climate_pkg, sym))

    rng = np.random.default_rng(12)
    rows = []
    for reg in ("R0", "R1", "R2", "R3", "R4"):
        for yr in range(2005, 2020):
            for mo in range(1, 13):
                temp = 18.0 + 8.0 * np.sin(2.0 * np.pi * mo / 12.0) + rng.normal(0.0, 2.0)
                rows.append({
                    "region": reg,
                    "year": yr,
                    "month": mo,
                    "calendar_month": mo,
                    "temp_c": temp,
                    "log_births": 4.0 - 0.002 * max(temp - 18.0, 0.0) + rng.normal(0.0, 0.02),
                })
    monthly = climate_pkg.compute_monthly_cdd_hdd(pd.DataFrame(rows))
    dl_out = climate_pkg.monthly_dl(monthly, n_lags=2, region_col="region")
    assert "r_squared" in dl_out and dl_out["n_obs"] > 0

    annual = climate_pkg.compute_annual_cdd_hdd(monthly)
    annual["gdp_y"] = -0.001 * annual["annual_cdd"] + rng.normal(0.0, 0.05, size=len(annual))
    annual["mediator"] = 100.0 * np.exp(0.03 * (annual["year"] - 2005) + rng.normal(0.0, 0.05, size=len(annual)))
    lp_out = climate_pkg.climate_annual_lp(annual, response="gdp_y", horizons=range(0, 3), n_lags=1)
    assert set(lp_out) == {"cdd", "hdd"}
    med_out = climate_pkg.climate_mediation_lp(
        annual, mediator_col="mediator", response="gdp_y", horizons=range(0, 3), n_lags=1
    )
    assert "mediation_share_cdd" in med_out


# ---------------------------------------------------------------------------
# 4. Table 6.2 SemVer Deprecation Warnings (naming v8.0.0 & replacements)
# ---------------------------------------------------------------------------


def test_table_6_2_deprecation_warnings_name_v8_and_replacements():
    """lp_panel, sign_zero, and unanchored geary_khamis emit DeprecationWarning naming v8.0.0."""
    # 1. puremacro.regress.lp.lp_panel
    panel = pd.DataFrame({
        "unit": ["A", "A", "A", "B", "B", "B"],
        "date": [1, 2, 3, 1, 2, 3],
        "y": [1.0, 1.4, 1.2, 0.8, 1.1, 0.9],
        "shock": [0.2, -0.1, 0.3, 0.2, -0.1, 0.3],
    })
    with pytest.deprecated_call(match=r"v8\.0\.0.*puremacro\.lp\.panel_lp"):
        lp_panel(panel, y="y", shock="shock", horizons=[0])

    # 2. puremacro.var.identify.sign_zero
    with pytest.deprecated_call(match=r"v8\.0\.0.*puremacro\.var\.identify\.sign_zero_arrw"):
        sz = sign_zero([], np.eye(2), zero_constraints=[(0, 1)], sign_constraints={(0, 0): 1}, n_draws=20)
    assert sz.success is True

    # 3. puremacro.trade.geary_khamis when base_equilibrium is omitted
    countries, sectors = synthetic_codes(3, 2)
    calib = calibrate_trade_model(
        synthetic_icio_table(3, 2, seed=17),
        country_codes=countries,
        sector_codes=sectors,
    )
    eq = solve_trade_equilibrium(calib, tol=1e-10)

    with pytest.deprecated_call(match=r"v8\.0\.0.*base_equilibrium"):
        geary_khamis(eq)

    with pytest.deprecated_call(match=r"v8\.0\.0.*base_equilibrium"):
        compute_geary_khamis_ppp(pfd_sol=np.ones((3, 3)), c_sol=np.ones((3, 3)))

    # Positive control: passing explicit base_equilibrium= emits NO DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        gk_clean = compute_geary_khamis(eq, base_equilibrium=eq, calib=calib)
    dep_msgs = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not dep_msgs
    np.testing.assert_allclose(gk_clean.real_gdp_growth, 0.0, atol=1e-12)
