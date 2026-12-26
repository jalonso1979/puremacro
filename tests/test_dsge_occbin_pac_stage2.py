"""Stage-2 generalized K-constraint OccBin and public puremacro.dsge.pac tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import inspect_occbin, pac, read_occbin_mod
from puremacro.dsge.inspection import inspect_mod
from puremacro.dsge.pac import (
    PACFit,
    PACSolution,
    PACTargetComponent,
    PACTargetInfo,
    estimate_pac_iterative_ols,
    estimate_pac_nls,
    inspect_pac,
    read_pac,
    run_pac,
)


THREE_CONSTRAINT_NONLINEAR_MOD = """
var x $x$ (long_name='Output gap', tex_name='x_t')
    pi $\\pi$ (long_name='Inflation', partition='nominal')
    r $r$ (long_name='Policy rate')
    r_notional (long_name='Shadow rate')
    inv (long_name='Investment')
    inv_des (long_name='Desired investment')
    credit_prem (long_name='Credit premium')
    d (long_name='Demand state');
varexo e_d (long_name='Demand shock') e_unused (long_name='Unused zero shock');
parameters beta kappa sigma phi_pi phi_x r_ss inv_ss rho_d unused_declared_param;

beta   = 0.98;
beta   = 0.99;  // repeated calibration update allowed in Stage 2
kappa  = 0.10;
sigma  = 0.50;
phi_pi = 1.50;
r_ss   = 0.015;
inv_ss = 0.20;
rho_d  = 0.70;
inv_floor_helper = 0.192;  // scalar workspace helper before model

model(bytecode);
  d = rho_d * d(-1) + e_d;
  pi = 0.80 * beta * pi(+1) + 0.20 * beta * pi(+2) + kappa * x;
  x = 0.85 * x(+1) + 0.15 * x(-2) - sigma * (r - pi(+1) - r_ss) + d + 0.10 * (inv - inv_ss) - credit_prem;
  r_notional = r_ss + phi_pi * pi + phi_x * x;
  inv_des = inv_ss * exp(0.6 * x + 0.5 * d);

  [name='taylor', relax='ZLB'] r = r_notional;
  [name='taylor', bind='ZLB']  r = 0.0;

  [name='investment_floor', relax='INV_CAP'] inv = inv_des;
  [name='investment_floor', bind='INV_CAP']  inv = inv_floor_helper;

  [name='spread_trigger', relax='SPREAD'] credit_prem = 0.0;
  [name='spread_trigger', bind='SPREAD']  credit_prem = 0.005;
end;

phi_x = 0.25;  // deferred calibration after model;

steady_state_model;
  d = 0.0;
  pi = 0.0;
  x = 0.0;
  r_notional = r_ss;
  r = r_ss;
  inv_des = inv_ss;
  inv = inv_ss;
  credit_prem = 0.0;
end;

occbin_constraints;
  name 'ZLB';     bind r < 0.0 - 1e-9;                relax r_notional > 0.0 + 1e-9;
  name 'INV_CAP'; bind inv < inv_floor_helper - 1e-9; relax inv_des > inv_floor_helper + 1e-9;
  name 'SPREAD';  bind d < -0.025;
end;

shocks;
  var e_d; stderr 0.01;
  var e_unused; stderr 0;
end;

shocks(surprise);
  var e_d; periods 1; values (-0.045);
end;

steady;
occbin_setup(simul_order=2, simul_pruning, simul_maxit=60);
occbin_solver(simul_periods=35);
occbin_graph(noconstant) x, pi, r, inv;
"""


def test_occbin_three_constraints_multilead_lag_nonzero_ss_and_pruning() -> None:
    spec = read_occbin_mod(THREE_CONSTRAINT_NONLINEAR_MOD)
    assert spec.constraint_names == ("ZLB", "INV_CAP", "SPREAD")
    assert len(spec._regimes_all) == 8  # 2^3 = 8 compiled regimes
    assert spec.simul_order == 2 and spec.simul_pruning is True
    assert spec.max_iter == 60
    assert spec.variables == ("x", "pi", "r", "r_notional", "inv", "inv_des", "credit_prem", "d")
    assert "unused_declared_param" not in spec.parameter_values

    res2 = spec.run()
    assert res2.converged
    assert res2.simul_order == 2
    assert res2.max_residual < 1e-10
    assert list(res2.path.columns) == list(spec.variables)
    assert res2.binding_history.columns.tolist() == ["ZLB", "INV_CAP", "SPREAD"]
    # At impact, all 3 constraints bind -> regime bitmask == 1 | 2 | 4 == 7
    assert res2.regimes[0] == 7
    assert res2.path["r"].min() >= -1e-10
    assert res2.path["inv"].min() >= 0.192 - 1e-10
    assert res2.graph_frame().shape == (35, 8)

    # Compare order=1 vs order=2 vs order=3 pruned OccBin
    res1 = read_occbin_mod(
        THREE_CONSTRAINT_NONLINEAR_MOD.replace("simul_order=2, simul_pruning,", "simul_order=1,")
    ).run()
    res3 = read_occbin_mod(
        THREE_CONSTRAINT_NONLINEAR_MOD.replace("simul_order=2", "simul_order=3")
    ).run()
    assert res1.converged and res3.converged and res3.simul_order == 3
    # Higher-order curvature shifts unconstrained/non-pegged variables relative to order 1
    assert not np.allclose(res2.path["inv_des"], res1.path["inv_des"])
    # Pegged variables during binding periods still hold exact bounds at all orders
    assert res3.path.loc[1, "r"] == pytest.approx(0.0, abs=1e-12)
    assert res3.path.loc[1, "inv"] == pytest.approx(0.192, abs=1e-12)


def test_occbin_piecewise_kalman_smoother_and_trailing_host_inspection(tmp_path: Path) -> None:
    smoother_src = """
    var x r r_notional;
    varexo e_x;
    parameters rho r_ss phi_x;
    rho = 0.75;
    r_ss = 0.015;
    phi_x = 0.80;

    model(linear);
      x = rho * x(-1) + e_x;
      r_notional = r_ss + phi_x * x;
      [name='policy', relax='ZLB'] r = r_notional;
      [name='policy', bind='ZLB']  r = 0.0;
    end;

    steady_state_model;
      x = 0.0;
      r_notional = r_ss;
      r = r_ss;
    end;

    occbin_constraints;
      name 'ZLB'; bind r < 0.0 - 1e-9; relax r_notional > 0.0 + 1e-9;
    end;

    shocks;
      var e_x; stderr 0.015;
    end;

    varobs x r;
    steady;
    occbin_setup(likelihood_max_kalman_iterations=30);
    calib_smoother(smoother_periods=25);
    """
    mod_file = tmp_path / "occbin_pkf.mod"
    mod_file.write_text(smoother_src, encoding="utf-8")

    # 1. Inspection without data reports DATA_REQUIRED with coverage == "complete"
    rep_missing = pm.dynare.inspect(mod_file)
    assert rep_missing.coverage == "complete"
    assert rep_missing.compatibility()["status"] == "input required"
    assert rep_missing.issues[0].code == "DATA_REQUIRED"

    # 2. Generate synthetic ZLB-hitting trajectory and run piecewise Kalman filter via pm.dynare(..., data=df)
    T = 24
    x_obs = np.zeros(T)
    r_obs = np.zeros(T)
    inno = np.zeros(T)
    inno[2] = -0.035
    inno[10] = 0.02
    for t in range(T):
        x_obs[t] = (0.75 * x_obs[t - 1] if t > 0 else 0.0) + inno[t]
        r_obs[t] = max(0.0, 0.015 + 0.80 * x_obs[t])
    obs_df = pd.DataFrame({"x": x_obs, "r": r_obs})

    rep_ready = pm.dynare.inspect(mod_file, data=obs_df)
    assert rep_ready.coverage == "complete" and rep_ready.exit_code == 0

    out = pm.dynare(mod_file, data=obs_df)
    assert out.smoother_result is not None
    assert np.isfinite(out.smoother_result.log_likelihood)
    assert any(r == 1 for r in out.smoother_result.regimes)
    np.testing.assert_allclose(out.smoother_result.filtered_states["r"].min(), 0.0, atol=1e-4)

    # 3. Trailing host assertions achieve coverage == "complete" with HOST_SCRIPT in inspect_occbin
    trailing_src = THREE_CONSTRAINT_NONLINEAR_MOD + "\nif max(abs(oo_.occbin.simul.piecewise)) > 10; error('fail'); end;\n"
    trailing_rep = inspect_occbin(trailing_src)
    assert trailing_rep.coverage == "complete"
    assert any(iss.code == "HOST_SCRIPT" for iss in trailing_rep.issues)


def test_occbin_companion_steadystate_m_sidecar(tmp_path: Path) -> None:
    mod_file = tmp_path / "sidecar_occ.mod"
    ss_file = tmp_path / "sidecar_occ_steadystate.m"
    mod_file.write_text(
        """
        var x r r_not;
        varexo e;
        parameters rho r_ss;
        rho = 0.6;
        r_ss = 0.02;
        model(linear);
          x = rho * x(-1) + e;
          r_not = r_ss + x;
          [name='tr', relax='ZLB'] r = r_not;
          [name='tr', bind='ZLB']  r = 0.0;
        end;
        occbin_constraints;
          name 'ZLB'; bind r < -1e-9; relax r_not > 1e-9;
        end;
        shocks(surprise);
          var e; periods 1; values (-0.035);
        end;
        steady;
        occbin_setup;
        occbin_solver(simul_periods=15);
        """,
        encoding="utf-8",
    )
    ss_file.write_text(
        """
        function [ys, params, check] = sidecar_occ_steadystate(ys, exo, M_, options_)
        r_ss = M_.params(2);
        x = 0;
        r_not = r_ss;
        r = r_ss;
        ys = zeros(3, 1);
        ys(1) = x;
        ys(2) = r;
        ys(3) = r_not;
        params = M_.params;
        check = 0;
        end
        """,
        encoding="utf-8",
    )
    rep = pm.dynare.inspect(mod_file)
    assert rep.coverage == "complete" and rep.exit_code == 0
    res = pm.dynare(mod_file)
    assert res.converged and res.binding_periods >= 1
    assert res.steady_state["r"] == pytest.approx(0.02)


def test_public_pac_module_target_info_complete_coverage_and_nls_vs_iterative_ols() -> None:
    assert pac.read_pac is read_pac
    assert pac.estimate_pac_nls is estimate_pac_nls
    assert pac.estimate_pac_iterative_ols is estimate_pac_iterative_ols

    # 1. Composite pac_target_info + (long_name=...) + $TeX$ + model(use_dll) + PLOTS=false + trailing dseries
    composite_src = """
    PLOTS = false;
    var z $z$ (long_name='Investment')
        x $x$ (long_name='Output')
        y $y$ (long_name='Cycle')
        v $v$ (long_name='Composite target');
    varexo u e w;
    parameters k $k$ (long_name='ECM speed') b a p;
    k = 0.25; b = 0.92; a = 0.30; p = 0.50;

    var_model(eqtags=['dx', 'cycle'], model_name=aux_var);
    pac_model(model_name=pac_comp, discount=b, auxiliary_model_name=aux_var);
    pac_target_info(pac_comp);
      target v;
      auxname_target_nonstationary v_trend;
      component y; kind ll; auxname y_stat;
      component x; growth diff(x(-1)); kind dd; auxname x_growth;
    end;

    model(use_dll);
      [name='cycle'] y = 0.4 * y(-1) + w;
      [name='dx']    diff(x) = 0.5 * diff(x(-1)) + u;
      [name='ident'] v = 0.10 + p * y + 0.8 * x;
      [name='pac_z'] diff(z) = k * (pac_target_nonstationary(pac_comp) - z(-1))
                             + a * diff(z(-1)) + pac_expectation(pac_comp) + e;
    end;

    shocks;
      var u; stderr 0.02;
      var e; stderr 0.01;
      var w; stderr 0.015;
    end;

    pac.initialize('pac_comp');
    pac.update.expectation('pac_comp');
    ds = dseries(zeros(10, 7), 2000Q1);
    sim = simul_backward_model(ds, 100);
    """
    rep_comp = inspect_pac(composite_src)
    assert rep_comp.coverage == "complete"
    assert any(iss.code == "PAC_SCRIPT" for iss in rep_comp.issues)
    assert inspect_mod(composite_src, ordered=True).coverage == "complete"

    sol_comp = read_pac(composite_src)
    assert isinstance(sol_comp, PACSolution)
    assert isinstance(sol_comp.target_info, PACTargetInfo)
    assert sol_comp.target_info.target == "v"
    assert sol_comp.target_info.auxname_target_nonstationary == "v_trend"
    assert len(sol_comp.target_info.components) == 2
    assert isinstance(sol_comp.target_info.components[0], PACTargetComponent)

    # 2. Trend-component + PAC synthetic recovery via BOTH estimate_pac_nls & estimate_pac_iterative_ols
    #    including workspace struct named `pac` (`clear pac; pac.k = ...; pac.estimate.iterative_ols(...)`)
    trend_pac_base = """
    var z (long_name='Decision') tau (long_name='Trend') x (long_name='Target');
    varexo e_z e_tau e_x;
    parameters ax px k a1 beta_d;
    ax = -0.30;
    px = 0.35;
    k = 0.32;
    a1 = 0.24;
    beta_d = 0.95;

    trend_component_model(model_name=tc, eqtags=['dx', 'rw'], targets=['rw']);
    pac_model(model_name=pm_tc, auxiliary_model_name=tc, discount=beta_d);

    model;
      [name='rw'] tau = tau(-1) + e_tau;
      [name='dx'] diff(x) = ax * (x(-1) - tau(-1)) + px * diff(x(-1)) + e_x;
      [name='dz'] diff(z) = k * (x(-1) - z(-1)) + a1 * diff(z(-1)) + pac_expectation(pm_tc) + e_z;
    end;

    shocks;
      var e_z;   stderr 0.005;
      var e_tau; stderr 0.04;
      var e_x;   stderr 0.03;
    end;

    pac.initialize('pm_tc');
    pac.update.expectation('pm_tc');
    """
    sol_tc = read_pac(trend_pac_base)
    rng = np.random.default_rng(314159)
    T = 220
    cols = list(sol_tc.transition.index)
    n_v = len(cols)
    p_lags = sol_tc.transition.shape[1] // n_v
    B = sol_tc.transition.to_numpy(dtype=float)
    D = sol_tc.impact.to_numpy(dtype=float)
    c = sol_tc.intercept.to_numpy(dtype=float)
    sd = np.sqrt(np.diag(sol_tc.shock_covariance.to_numpy(dtype=float)))

    Y = np.zeros((T, n_v), dtype=float)
    for t in range(p_lags, T):
        lags_vec = np.concatenate([Y[t - j] for j in range(1, p_lags + 1)])
        Y[t] = c + B @ lags_vec + D @ rng.normal(0.0, sd)

    panel = pd.DataFrame(Y, index=pd.period_range("1970Q1", periods=T, freq="Q"), columns=cols)

    fit_nls = estimate_pac_nls(
        sol_tc,
        "dz",
        panel,
        params_init={"k": 0.12, "a1": 0.05},
        range_slice=("1972Q1", "2024Q4"),
    )
    fit_iols = estimate_pac_iterative_ols(
        sol_tc,
        "dz",
        panel,
        params_init={"k": 0.12, "a1": 0.05},
        range_slice=("1972Q1", "2024Q4"),
    )
    assert isinstance(fit_nls, PACFit) and isinstance(fit_iols, PACFit)
    assert fit_nls.method == "nls" and fit_iols.method == "iterative_ols"
    assert fit_nls.estimates["k"] == pytest.approx(0.32, abs=0.04)
    assert fit_nls.estimates["a1"] == pytest.approx(0.24, abs=0.05)
    assert fit_iols.estimates["k"] == pytest.approx(0.32, abs=0.04)
    assert fit_iols.estimates["a1"] == pytest.approx(0.24, abs=0.05)
    assert np.isfinite(fit_nls.dw) and 1.2 < fit_nls.dw < 2.8
    assert fit_nls.r_squared > 0.80 and fit_iols.r_squared > 0.80

    # 3. Direct .mod command execution with `clear pac; pac.k = ...; pac.estimate.iterative_ols(...)`
    iols_cmd_mod = trend_pac_base + """
    clear pac;
    pac.k = 0.12;
    pac.a1 = 0.05;
    pac.estimate.iterative_ols('dz', pac, obs_panel, 1972Q1:2024Q4);
    """
    rep_iols = inspect_mod(iols_cmd_mod, ordered=True)
    assert rep_iols.coverage == "complete" and rep_iols.issues[0].code == "DATA_REQUIRED"
    run_res = run_pac(iols_cmd_mod, data=panel)
    assert run_res.commands_executed[-1] == "pac.estimate.iterative_ols"
    np.testing.assert_allclose(run_res.estimation.estimates, fit_iols.estimates, atol=1e-10)
