"""Stage 2 Partition 2 tests: per-draw nonlinear relinearization, dependent
parameter assignments, correlated shocks, mode_compute menu (0,1,3,4,5,6,8),
mode_file (.json/.npz/.mat), multi-command sequential estimation, and
Pyodide 4-package zero-subprocess contract.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from puremacro.dsge import load_mod, parse_mod
from puremacro.dsge._estimated_params import (
    _has_use_calibration,
    _merge_estimated_params_overrides,
    parse_estimated_params,
    parse_estimated_params_bounds,
    parse_estimated_params_init,
)
from puremacro.dsge._ordered_datafile import DataSchemaError, _read_estimation_data
from puremacro.dsge._ordered_estimation import _estimate, _validate_program
from puremacro.dsge._ordered_mode import _load_mode_file
from puremacro.dsge._ordered_unit_roots import _run_diffuse_dsge_filter
from puremacro.dsge.observation import make_state_space_from_varobs


PARTITION_2_PRODUCTION_FILES = (
    "puremacro/dsge/estimate.py",
    "puremacro/dsge/_gradients.py",
    "puremacro/dsge/bayesian.py",
    "puremacro/dsge/_estimated_params.py",
    "puremacro/dsge/_ordered_estimation.py",
    "puremacro/dsge/_ordered_mode.py",
    "puremacro/dsge/_ordered_posterior.py",
    "puremacro/dsge/_ordered_forecast.py",
    "puremacro/dsge/_ordered_inference.py",
    "puremacro/dsge/_ordered_sampling.py",
    "puremacro/dsge/_ordered_datafile.py",
    "puremacro/dsge/_ordered_unit_roots.py",
    "puremacro/dsge/_observed.py",
    "puremacro/dsge/_observed_matrix.py",
    "puremacro/dsge/_binding.py",
)


def _make_stmt(options: dict, index: int = 0):
    return SimpleNamespace(
        index=index,
        name="estimation",
        category="command",
        options=dict(options),
        effective_options=dict(options),
        variables=(),
        location=None,
    )


def test_nonlinear_per_draw_relinearization_and_dependent_params(tmp_path):
    """Verify nonlinear per-draw steady-state relinearization, dependent params, correlated shocks,
    estimated_params_init(use_calibration), mode_compute menu, mode_file, and NUTS/SMC ordered sampling.
    """
    nonlinear_mod = """
    var y c k;
    varexo e_a e_d;
    parameters r_ss beta rho_a alpha delta c_share_cal;
    r_ss = 2.5;
    beta = 1 / (1 + r_ss / 100);
    rho_a = 0.72;
    alpha = 0.30;
    delta = 0.05;
    c_share_cal = 0.8;

    model;
        k = (1 - delta) * k(-1) + alpha * y(-1) * exp(e_a);
        y = (k(-1)^alpha) * exp(rho_a * e_a);
        c = c_share_cal * y * exp(e_d);
    end;

    steady_state_model;
        k = (alpha / delta)^(1 / (1 - alpha));
        y = k^alpha;
        c_share_cal = beta * (1 - alpha * delta);
        c = c_share_cal * y;
    end;

    shocks;
        var e_a; stderr 0.025;
        var e_d; stderr 0.020;
        corr e_a, e_d = 0.20;
    end;

    varobs y c;

    estimated_params;
        r_ss, gamma_pdf, 2.5, 0.6;
        rho_a, beta_pdf, 0.65, 0.12;
        stderr e_a, inv_gamma_pdf, 0.025, 0.02;
        stderr e_d, inv_gamma_pdf, 0.020, 0.02;
        corr e_a, e_d, normal_pdf, 0.15, 0.20;
    end;

    estimated_params_init(use_calibration);
        rho_a, 0.68;
    end;

    estimated_params_bounds;
        corr e_a, e_d, -0.85, 0.85;
    end;
    """
    parsed = parse_mod(nonlinear_mod)
    dag = parsed["_dag"]
    object.__setattr__(dag, "_mod_source_text", nonlinear_mod)

    # Check estimated_params_init(use_calibration) & bounds merging
    assert _has_use_calibration(nonlinear_mod)
    ep = parse_estimated_params(
        nonlinear_mod, shocks=dag.shocks, varobs=dag.varobs, params=dag.parameters,
    )
    ep_init = parse_estimated_params_init(nonlinear_mod, shocks=dag.shocks, varobs=dag.varobs)
    ep_bounds = parse_estimated_params_bounds(nonlinear_mod, shocks=dag.shocks, varobs=dag.varobs)
    merged_ep = _merge_estimated_params_overrides(
        ep, ep_init, ep_bounds,
        use_calibration=True,
        calibration=dag.parameter_values,
        shock_cov=dag.shock_cov,
        shocks=dag.shocks,
    )
    assert merged_ep.by_name("r_ss").start == pytest.approx(2.5)
    assert merged_ep.by_name("rho_a").start == pytest.approx(0.68)
    assert merged_ep.by_name("CORR_e_a_e_d").start == pytest.approx(0.20)
    assert (merged_ep.by_name("CORR_e_a_e_d").lb, merged_ep.by_name("CORR_e_a_e_d").ub) == (-0.85, 0.85)

    # Simulate synthetic nonlinear first-order data around true calibration
    m_true = load_mod(nonlinear_mod)
    rng = np.random.default_rng(31415)
    ssm_true = make_state_space_from_varobs(m_true, ["y", "c"])
    T_sim = 85
    L_Q = np.linalg.cholesky(ssm_true.Q)
    a_st = np.zeros(ssm_true.T.shape[0])
    obs_mat = np.empty((T_sim, 2), dtype=float)
    for t in range(T_sim):
        eps = L_Q @ rng.standard_normal(2)
        a_st = ssm_true.T @ a_st + ssm_true.R @ eps
        obs_mat[t] = ssm_true.Z @ a_st + ssm_true.d
    dates = pd.period_range("2000Q1", periods=T_sim, freq="Q")
    df = pd.DataFrame(obs_mat, index=dates, columns=["y", "c"])

    # Contract C2 validation passes cleanly with zero issues
    stmt_mc4 = _make_stmt({"mode_compute": 4, "mh_replic": 0, "cova_compute": 1, "silent_optimizer": True})
    issues = _validate_program(dag, [stmt_mc4], data=df)
    assert issues == []

    # Test mode_compute in (1, 3, 4, 5, 6, 8)
    modes_found = {}
    for mc in (1, 3, 4, 5, 6, 8):
        st = _make_stmt({
            "mode_compute": mc,
            "mh_replic": 0,
            "cova_compute": 1,
            "silent_optimizer": True,
            "seed": 42,
        })
        fit_mc = _estimate(dag, [st], data=df)
        assert fit_mc.optimized
        assert fit_mc.log_joint >= fit_mc.initial_log_likelihood + fit_mc.initial_log_prior - 1e-6
        assert fit_mc.metadata["steady_state_residual"] < 1e-10
        modes_found[mc] = fit_mc.estimates.to_numpy()

    # Analytical L-BFGS-B (1), BFGS (3), csminwel (4), score_slices (5), Nelder-Mead (8) agree closely
    for mc in (1, 3, 5, 8):
        np.testing.assert_allclose(modes_found[mc], modes_found[4], atol=1e-3, rtol=2e-2)

    # Save mode_file in .json, .npz (allow_pickle=False), and SciPy .mat and test mode_compute=0
    fit_ref = _estimate(dag, [stmt_mc4], data=df)
    xp_ref = fit_ref.estimates.to_numpy()
    hh_ref = fit_ref.local_covariance.to_numpy()
    pnames_ref = list(fit_ref.estimates.index)

    json_mf = tmp_path / "ref_mode.json"
    json_mf.write_text(json.dumps({
        "xparam1": xp_ref.tolist(),
        "parameter_names": pnames_ref,
        "hh": hh_ref.tolist(),
    }))

    npz_mf = tmp_path / "ref_mode.npz"
    np.savez(npz_mf, xparam1=xp_ref, hh=hh_ref)

    mat_mf = tmp_path / "ref_mode.mat"
    savemat(mat_mf, {"xparam1": xp_ref[:, None], "hh": hh_ref})

    for mf_path in (json_mf, npz_mf, mat_mf):
        xp_l, hh_l, _ = _load_mode_file(mf_path, pnames_ref)
        np.testing.assert_allclose(xp_l, xp_ref, atol=1e-13)
        np.testing.assert_allclose(hh_l, hh_ref, atol=1e-13)
        st_m0 = _make_stmt({
            "mode_compute": 0,
            "mode_file": str(mf_path),
            "mh_replic": 0,
            "cova_compute": 0,
            "silent_optimizer": True,
        })
        fit_m0 = _estimate(dag, [st_m0], data=df)
        assert fit_m0.log_likelihood == pytest.approx(fit_ref.log_likelihood, abs=1e-11)

    # Test posterior sampling with RWMH (mh_replic=200) and NUTS (posterior_sampling_method='nuts')
    stmt_rwmh = _make_stmt({
        "mode_compute": 0,
        "mode_file": str(npz_mf),
        "mh_replic": 200,
        "mh_nblocks": 2,
        "mh_drop": 0.25,
        "mh_jscale": 0.8,
        "cova_compute": 0,
        "seed": 77,
        "silent_optimizer": True,
    })
    fit_rwmh = _estimate(dag, [stmt_rwmh], data=df)
    assert fit_rwmh.posterior_draws.shape == (300, 5)

    stmt_nuts = _make_stmt({
        "mode_compute": 0,
        "mode_file": str(json_mf),
        "mh_replic": 80,
        "mh_nblocks": 1,
        "mh_drop": 0.35,
        "posterior_sampling_method": "nuts",
        "cova_compute": 0,
        "seed": 77,
        "silent_optimizer": True,
    })
    fit_nuts = _estimate(dag, [stmt_nuts], data=df)
    assert len(fit_nuts.posterior_draws) == 52
    assert "No-U-Turn Sampler" in fit_nuts.metadata["sampler"]
    assert np.all(np.abs(fit_nuts.posterior_draws["CORR_e_a_e_d"]) < 0.85)


def test_multi_command_ordered_estimation_and_json_npz_datafile(tmp_path):
    """Verify multi-command sequential estimation with diffuse_filter, prefilter=1,
    .json/.npz datafiles (allow_pickle=False), Mapping[str, DataFrame], and DataSchemaError.
    """
    diffuse_mod = """
    var z p y dy dp;
    varexo e_p e_y;
    parameters rho_y gamma_p;
    rho_y = 0.55;
    gamma_p = 0.30;

    model(linear);
        y = rho_y * y(-1) + e_y;
        z = z(-1) + e_p;
        p = z + gamma_p * y;
        dy = y - y(-1);
        dp = p - p(-1);
    end;

    shocks;
        var e_p; stderr 0.02;
        var e_y; stderr 0.03;
    end;

    varobs p dy;

    estimated_params;
        rho_y, 0.50, beta_pdf, 0.55, 0.15;
        gamma_p, 0.25, normal_pdf, 0.30, 0.12;
        stderr e_p, 0.022, inv_gamma_pdf, 0.02, 0.02;
        stderr e_y, 0.028, inv_gamma_pdf, 0.03, 0.02;
    end;
    """
    parsed = parse_mod(diffuse_mod)
    dag = parsed["_dag"]
    object.__setattr__(dag, "_mod_source_text", diffuse_mod)
    m_sim = load_mod(diffuse_mod)

    rng = np.random.default_rng(2026)
    T_tot = 80
    p_path = np.empty(T_tot)
    dy_path = np.empty(T_tot)
    y_prev, z_prev = 0.0, 5.0
    for t in range(T_tot):
        ey = 0.03 * rng.standard_normal()
        ep = 0.02 * rng.standard_normal()
        y_curr = 0.62 * y_prev + ey
        z_curr = z_prev + ep
        p_curr = z_curr + 0.34 * y_curr
        p_path[t] = p_curr + 1.5  # nonzero sample level for prefilter=1
        dy_path[t] = (y_curr - y_prev) + 0.4
        y_prev, z_prev = y_curr, z_curr

    q_dates = [str(p) for p in pd.period_range("1995Q1", periods=T_tot, freq="Q")]
    df_full = pd.DataFrame({"p": p_path, "dy": dy_path}, index=pd.PeriodIndex(q_dates, freq="Q"))

    # 1. Write .json and .npz datafiles and verify loading + exact diffuse_filter + prefilter=1 parity
    json_data_path = tmp_path / "macro_obs.json"
    json_data_path.write_text(json.dumps({
        "date": q_dates,
        "p": p_path.tolist(),
        "dy": dy_path.tolist(),
    }))

    npz_data_path = tmp_path / "macro_obs.npz"
    np.savez(npz_data_path, date=np.array(q_dates), p=p_path, dy=dy_path)

    df_from_json, _ = _read_estimation_data({"datafile": "macro_obs.json"}, mod_path=tmp_path / "m.mod", varobs=("p", "dy"))
    df_from_npz, _ = _read_estimation_data({"datafile": "macro_obs.npz"}, mod_path=tmp_path / "m.mod", varobs=("p", "dy"))
    np.testing.assert_allclose(df_from_json[["p", "dy"]].to_numpy(), df_full.to_numpy(), atol=1e-14)
    np.testing.assert_allclose(df_from_npz[["p", "dy"]].to_numpy(), df_full.to_numpy(), atol=1e-14)

    # Verify pickled object .npz is strictly rejected (allow_pickle=False)
    bad_npz = tmp_path / "pickled.npz"
    np.savez(bad_npz, p=np.array([{"evil": 1}], dtype=object), dy=np.array([1.0]))
    with pytest.raises(DataSchemaError, match="allow_pickle=False"):
        _read_estimation_data({"datafile": "pickled.npz"}, mod_path=tmp_path / "m.mod", varobs=("p", "dy"))

    # Verify missing varobs raises DataSchemaError naming the missing column
    with pytest.raises(DataSchemaError, match="dy"):
        _read_estimation_data({}, data=df_full[["p"]], varobs=("p", "dy"))

    # 2. Verify dated diffuse_filter + prefilter=1 log-likelihood parity (< 1e-11) against direct state-space oracle
    stmt_diff_eval = _make_stmt({
        "datafile": "macro_obs.npz",
        "mode_compute": 0,
        "diffuse_filter": True,
        "prefilter": 1,
        "presample": 3,
        "mh_replic": 0,
        "cova_compute": 0,
        "smoother": True,
        "filtered_vars": True,
        "forecast": 4,
        "silent_optimizer": True,
    })
    fit_diff = _estimate(dag, [stmt_diff_eval], path=tmp_path / "m.mod")

    # Direct oracle at initial parameters (0.50, 0.25, 0.022, 0.028)
    from puremacro.dsge.dynare import _resolve_dynare_model
    Q_init = np.diag([0.022 ** 2, 0.028 ** 2])
    m_init = _resolve_dynare_model(
        m_sim, {"rho_y": 0.50, "gamma_p": 0.25}, shock_cov=Q_init, allow_singular=True,
    )
    ssm_init = make_state_space_from_varobs(m_init, ["p", "dy"], shock_cov=Q_init)
    ssm_init.d = np.zeros(2)
    y_demeaned = df_full.to_numpy() - df_full.to_numpy().mean(axis=0, keepdims=True)
    oracle_out = _run_diffuse_dsge_filter(y_demeaned, ssm_init, lik_init=3, smooth=True)
    oracle_scores = oracle_out["period_loglik"][3:]

    np.testing.assert_allclose(fit_diff.log_scores.to_numpy(), oracle_scores, atol=1e-11, rtol=0)
    assert abs(fit_diff.log_likelihood - float(oracle_scores.sum())) < 1e-11
    assert not fit_diff.smoothed_variables.empty
    assert len(fit_diff.forecast_mean) == 4

    # 3. Sequential multi-estimation over Mapping[str, DataFrame] (two distinct sub-samples!)
    sub1 = df_full.iloc[:45].copy()
    sub2 = df_full.iloc[35:].copy()
    data_map = {"window_early": sub1, "window_late": sub2}

    stmt_1 = _make_stmt({
        "datafile": "window_early",
        "mode_compute": 1,
        "diffuse_filter": True,
        "prefilter": 1,
        "presample": 2,
        "mh_replic": 0,
        "cova_compute": 1,
        "silent_optimizer": True,
    }, index=0)
    stmt_2 = _make_stmt({
        "datafile": "window_late",
        "mode_compute": 1,
        "diffuse_filter": True,
        "prefilter": 1,
        "presample": 2,
        "mh_replic": 0,
        "cova_compute": 1,
        "silent_optimizer": True,
    }, index=1)

    seq_res = _estimate(dag, [stmt_1, stmt_2], data=data_map)
    assert len(seq_res.step_results) == 2
    assert seq_res.step_results[0].observations.index.equals(sub1.index)
    assert seq_res.step_results[1].observations.index.equals(sub2.index)
    assert seq_res.step_results[0].optimized and seq_res.step_results[1].optimized

    # Downstream fitted model carries the final step's estimated structural parameters
    from puremacro.dsge import inspect_mod
    from puremacro.dsge._ordered_unit_roots import ordered_solved_first_order

    fitted_m = getattr(seq_res, "_fitted_model")
    assert fitted_m._params["rho_y"] == pytest.approx(seq_res.estimates["rho_y"], abs=1e-12)
    assert fitted_m._params["gamma_p"] == pytest.approx(seq_res.estimates["gamma_p"], abs=1e-12)
    stoch_opts = dict(
        inspect_mod(
            diffuse_mod + "\nstoch_simul(order=1, irf=12, ar=5, nograph);\n",
            ordered=True,
        ).statements[-1].effective_options
    )
    stoch_after = ordered_solved_first_order(fitted_m, stoch_opts, None)
    assert len(stoch_after.irfs) > 0

    # 4. Full end-to-end pm.dynare multi-command execution:
    #    stoch_simul -> estimation(diffuse_filter, prefilter=1) -> stoch_simul against .npz datafile
    import puremacro as pm

    multi_cmd_mod = tmp_path / "multi_cmd_diffuse.mod"
    multi_cmd_mod.write_text(
        diffuse_mod
        + "\nstoch_simul(order=1, irf=8, nograph);\n"
        + "estimation(datafile='macro_obs.npz', mode_compute=1, diffuse_filter, prefilter=1, presample=2, mh_replic=0, cova_compute=1, silent_optimizer, nograph);\n"
        + "stoch_simul(order=1, irf=8, nograph);\n"
    )
    e2e_res = pm.dynare(multi_cmd_mod, data=tmp_path)
    assert e2e_res.commands_executed == ("stoch_simul", "estimation", "stoch_simul")
    assert e2e_res.estimation is not None and e2e_res.estimation.optimized



def test_pyodide_four_package_import_and_zero_subprocess_contract():
    """Verify zero subprocess imports, lazy matplotlib only, and allow_pickle=False on all np.load calls."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel_path in PARTITION_2_PRODUCTION_FILES:
        path = repo_root / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel_path)

        # 1. Top-level imports: zero subprocess, zero matplotlib
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("subprocess", "matplotlib")), (
                        f"Forbidden top-level import {alias.name!r} in {rel_path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("subprocess", "matplotlib")), (
                    f"Forbidden top-level from-import {mod!r} in {rel_path}"
                )

        # 2. Anywhere in AST: zero subprocess or shutil.which, and every np.load has allow_pickle=False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("subprocess"), f"subprocess import in {rel_path}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("subprocess"), f"subprocess import in {rel_path}"
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "which":
                    if isinstance(func.value, ast.Name) and func.value.id == "shutil":
                        pytest.fail(f"Forbidden shutil.which call in {rel_path}")
                if isinstance(func, ast.Attribute) and func.attr == "load":
                    if isinstance(func.value, ast.Name) and func.value.id in ("np", "numpy"):
                        kw_map = {kw.arg: kw.value for kw in node.keywords}
                        assert "allow_pickle" in kw_map, f"np.load without allow_pickle=False in {rel_path}"
                        val_node = kw_map["allow_pickle"]
                        assert isinstance(val_node, ast.Constant) and val_node.value is False, (
                            f"np.load allow_pickle must be False in {rel_path}"
                        )
