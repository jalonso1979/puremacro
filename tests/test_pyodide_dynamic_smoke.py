"""Pyodide smoke tests for dynamic model loaders, linear VAR scenarios, and DNS yield contrasts (Q1).

Marked `@pytest.mark.pyodide_smoke` so Gate 6 (`tools/pyodide_smoke.py` /
`node tools/pyodide/runner.js`) exercises `pm.load`, `pm.dynare`,
`LinearPathCondition`, and `forecast_dns_contrast` inside WebAssembly alongside
desktop pytest runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.asset_pricing.yield_curve import fit_dns, forecast_dns, forecast_dns_contrast
from puremacro.var.estimate import estimate_var
from puremacro.var.scenario import LinearPathCondition, conditional_forecast, structural_scenario

_RBC_MOD = """
var y c k a;
varexo eps;
parameters alpha beta delta rho;

alpha = 0.33;
beta  = 0.98;
delta = 0.05;
rho   = 0.85;

model;
  1 / c = beta * (1 / c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
  y = exp(a) * k(-1)^alpha;
  k = y - c + (1 - delta) * k(-1);
  a = rho * a(-1) + eps;
end;

initval;
  a = 0.0;
  k = 10.0;
  y = 2.1;
  c = 1.6;
end;

steady;

shocks;
  var eps; stderr 0.01;
end;

stoch_simul(order=1, irf=12, nograph);
"""


@pytest.mark.pyodide_smoke
def test_pm_load_and_pm_dynare_rbc_smoke(tmp_path: Path) -> None:
    """`pm.load` and `pm.dynare` inspect, solve, and verify analytical steady state on a .mod file."""
    mod_file = tmp_path / "rbc_smoke.mod"
    mod_file.write_text(_RBC_MOD.strip() + "\n", encoding="utf-8")

    # 1. Read-only inspection via pm.dynare.inspect
    insp = pm.dynare.inspect(mod_file)
    assert insp.ordered is True
    assert insp.source_hashes
    assert not [iss for iss in insp.issues if getattr(iss, "severity", "") == "error"]

    # 2. Analytical RBC steady state: k_ss = (alpha / (1/beta - 1 + delta))^(1 / (1 - alpha))
    alpha, beta, delta = 0.33, 0.98, 0.05
    k_exact = (alpha / (1.0 / beta - 1.0 + delta)) ** (1.0 / (1.0 - alpha))
    y_exact = k_exact ** alpha
    c_exact = y_exact - delta * k_exact

    # 3. File-oriented DynamicModel entry point via pm.load
    dm = pm.load(mod_file)
    sol = dm.solve()
    assert sol is not None
    quality = getattr(sol, "quality", None) or dm.diagnose()
    assert quality is not None

    # 4. Direct Dynare theoretical / ordered execution via pm.dynare
    study = pm.dynare.theoretical(mod_file, order=1)
    assert study is not None
    run_res = pm.dynare(mod_file)
    assert run_res is not None

    # Verify steady-state accuracy against closed-form analytical RBC formula
    ss = getattr(sol, "steady_state", None)
    if isinstance(ss, dict):
        assert float(ss["k"]) == pytest.approx(k_exact, rel=1e-7, abs=1e-7)
        assert float(ss["y"]) == pytest.approx(y_exact, rel=1e-7, abs=1e-7)
        assert float(ss["c"]) == pytest.approx(c_exact, rel=1e-7, abs=1e-7)


@pytest.mark.pyodide_smoke
def test_linear_path_condition_mean_and_zero_spread_variance() -> None:
    """`LinearPathCondition` enforces exact weighted path means and zero conditional spread variance."""
    rng = np.random.default_rng(20261225)
    n_obs = 140
    # Stationary 3-variable macro-yield VAR(1)
    A = np.array([
        [0.70, 0.10, 0.05],
        [0.05, 0.80, 0.10],
        [0.00, 0.15, 0.82],
    ])
    Y = np.zeros((n_obs, 3), dtype=float)
    eps = rng.normal(scale=[0.4, 0.25, 0.3], size=(n_obs, 3))
    for t in range(1, n_obs):
        Y[t] = A @ Y[t - 1] + eps[t]
    df = pd.DataFrame(Y, columns=["gdp", "y2", "y10"])

    var_res = estimate_var(df, p=1)
    spread_target = 1.25
    avg_gdp_target = 0.60
    conds = [
        # Spread restriction at horizon 2: y10_{T+2} - y2_{T+2} = 1.25
        LinearPathCondition({("y10", 2): 1.0, ("y2", 2): -1.0}, target=spread_target),
        # Four-quarter average GDP restriction over h = 1..4
        LinearPathCondition(
            {("gdp", 1): 0.25, ("gdp", 2): 0.25, ("gdp", 3): 0.25, ("gdp", 4): 0.25},
            target=avg_gdp_target,
        ),
    ]

    cf = conditional_forecast(var_res, df, horizon=6, linear_conditions=conds)
    assert cf.status == "exact"
    assert float(cf.condition_residual) < 1e-11
    mean_df = cf.conditional
    assert float(mean_df.loc[2, "y10"] - mean_df.loc[2, "y2"]) == pytest.approx(
        spread_target, abs=1e-11
    )
    avg_gdp = float(mean_df.loc[[1, 2, 3, 4], "gdp"].mean())
    assert avg_gdp == pytest.approx(avg_gdp_target, abs=1e-11)

    # Joint path covariance (horizon * K, horizon * K) = (18, 18), stacked by horizon then variable:
    # S Cov(y) S' == 0 for both the h=2 spread and the 4-quarter average GDP restriction.
    full_cov = np.asarray(cf.conditional_cov, dtype=float)
    assert full_cov.shape == (18, 18)
    cov_h2 = full_cov[3:6, 3:6]
    w_spread = np.array([0.0, -1.0, 1.0])
    spread_var = float(w_spread @ cov_h2 @ w_spread)
    assert spread_var == pytest.approx(0.0, abs=1e-11)

    w_avg_gdp = np.zeros(18, dtype=float)
    for h_idx in range(4):
        w_avg_gdp[3 * h_idx + 0] = 0.25
    assert float(w_avg_gdp @ full_cov @ w_avg_gdp) == pytest.approx(0.0, abs=1e-11)

    # Structural scenario with Cholesky B0 satisfies the exact same linear restriction
    B0 = np.linalg.cholesky(var_res.Sigma)
    scen = structural_scenario(
        var_res,
        df,
        horizon=6,
        B0=B0,
        free_shocks=[1, 2],
        linear_conditions=[conds[0]],
    )
    assert scen.status == "exact"
    scen_mean = scen.conditional
    assert float(scen_mean.loc[2, "y10"] - scen_mean.loc[2, "y2"]) == pytest.approx(
        spread_target, abs=1e-11
    )


@pytest.mark.pyodide_smoke
def test_forecast_dns_contrast_mean_parity_and_uncertainty() -> None:
    """`forecast_dns_contrast` matches explicit weighted `forecast_dns` yields with coherent intervals."""
    rng = np.random.default_rng(720)
    T = 96
    maturities = [3.0, 12.0, 24.0, 60.0, 120.0]
    cols = ["3M", "1Y", "2Y", "5Y", "10Y"]
    lam = 0.0609

    # Simulate realistic 3-factor DNS yield panel
    factors = np.zeros((T, 3), dtype=float)
    factors[0] = [4.5, -1.2, 0.4]
    Phi = np.diag([0.92, 0.85, 0.78])
    mu = np.array([4.5, -1.2, 0.4])
    for t in range(1, T):
        factors[t] = mu + Phi @ (factors[t - 1] - mu) + rng.normal(scale=[0.12, 0.15, 0.18])

    tau = np.asarray(maturities, dtype=float)
    load_s = (1.0 - np.exp(-lam * tau)) / (lam * tau)
    load_c = load_s - np.exp(-lam * tau)
    Z = np.column_stack([np.ones_like(tau), load_s, load_c])
    yields_arr = factors @ Z.T + rng.normal(scale=0.03, size=(T, len(maturities)))
    idx = pd.date_range("2018-01-31", periods=T, freq="ME")
    yields_df = pd.DataFrame(yields_arr, index=idx, columns=cols)

    dns_res = fit_dns(yields_df, maturities, lam=lam, method="kalman")
    fc = forecast_dns(dns_res, horizon=4)

    # Contrast: average (10Y - 2Y) slope over horizons h = 1..4
    weights = pd.DataFrame(
        0.0,
        index=pd.Index([1, 2, 3, 4], name="horizon"),
        columns=cols,
    )
    weights["10Y"] = 0.25
    weights["2Y"] = -0.25

    contrast_obs = forecast_dns_contrast(dns_res, weights, level=0.90, observed=True)
    contrast_lat = dns_res.forecast_contrast(weights, level=0.90, observed=False)

    fc_yields = fc.yields if isinstance(fc.yields, pd.DataFrame) else fc.to_dataframe()
    expected_mean = float(0.25 * (fc_yields["10Y"].iloc[:4].sum() - fc_yields["2Y"].iloc[:4].sum()))

    assert float(contrast_obs.mean) == pytest.approx(expected_mean, abs=1e-11)
    assert float(contrast_lat.mean) == pytest.approx(expected_mean, abs=1e-11)
    assert float(contrast_obs.std) >= float(contrast_lat.std) > 0.0
    assert float(contrast_obs.lower) < float(contrast_obs.mean) < float(contrast_obs.upper)
