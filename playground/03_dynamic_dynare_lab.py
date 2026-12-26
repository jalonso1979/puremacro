# %% [markdown]
# # PureMacro Lab 03: Native Pure-Python Dynare (Order-3 Perturbation, Multi-Constraint OccBin, PAC, Diffuse Unit-Root, and Local-Global `.pm` Companion)
#
# Runs 100% offline in Python or Pyodide (browser WebAssembly) under the
# 4-package scientific core (`numpy`, `scipy`, `pandas`, optional `matplotlib`)
# with zero MATLAB, Octave, or external subprocess dependencies.
#
# This lab walks through five Stage-2 Native Dynare workflows:
# 1. **Native `.mod` Inspection, Order-3 Pruned Perturbation (`Dynare3rdDR`), & Offline Parity**
# 2. **Multi-Constraint OccBin ($K = 3$, $2^3 = 8$ Regimes) with Nonzero Steady State & Pruned Order 2**
# 3. **Polynomial Adjustment Costs (`puremacro.dsge.pac`): Trend Components, NLS & Iterative OLS**
# 4. **Unit-Root DSGE Exact Koopman-Durbin Diffuse Likelihood & Finite-Difference Score**
# 5. **Unified `.mod` + `.pm` Companion: Local Perturbation vs. Global Chebyshev Time Iteration**

# %%
from __future__ import annotations

from importlib.resources import files

import numpy as np
import pandas as pd

import puremacro as pm
from puremacro.dsge import (
    Dynare3rdDR,
    audit_policy,
    make_state_space_from_varobs,
    pac,
    read_mod,
    read_occbin_mod,
    read_recursive_mod,
    solve_recursive_mod,
    verify_dynare_parity,
)
from puremacro.dsge.dynare_results import export_reference_bundle
from puremacro.state_space import kalman_filter

# %% [markdown]
# ## 1. Native `.mod` Inspection, Order-3 `Dynare3rdDR`, & Offline Parity
#
# Inspect a macro-parameterized nonlinear stochastic growth `.mod` program
# without solving, compile and solve to 3rd-order pruned perturbation
# (`Dynare3rdDR`), and verify parity against an in-memory reference payload.

# %%
RBC_ORDER3_MOD = """
var y c k a;
varexo eps_a;
parameters alpha beta delta gamma rho sigma_a;

alpha = 0.33;
beta  = 0.985;
delta = 0.025;
@#ifdef HIGH_CURVATURE
gamma = 3.0;
@#else
gamma = 1.5;
@#endif
rho     = 0.90;
sigma_a = 0.015;

model;
  c^(-gamma) = beta * c(+1)^(-gamma) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
  y = exp(a) * k(-1)^alpha;
  k = y - c + (1 - delta) * k(-1);
  a = rho * a(-1) + eps_a;
end;

steady_state_model;
  a = 0;
  k = ((1 / beta - 1 + delta) / alpha)^(1 / (alpha - 1));
  y = k^alpha;
  c = y - delta * k;
end;

shocks;
  var eps_a; stderr sigma_a;
end;

steady;
check;
stoch_simul(order=3, pruning, irf=16, nograph);
"""

rbc_nl = read_mod(RBC_ORDER3_MOD, defines={"HIGH_CURVATURE": 1})
sol_o3 = rbc_nl.solve(order=3)
dr_o3 = sol_o3.decision_rules()
assert isinstance(dr_o3, Dynare3rdDR)

ref_bundle = export_reference_bundle(sol_o3, order=3, irf_periods=12)
parity_o3 = verify_dynare_parity(rbc_nl, ref_bundle, order=3, tol=1e-10)
assert parity_o3.passed, parity_o3.summary()

o3_moments = sol_o3.theoretical_moments(lags=2)
o3_summary = pd.DataFrame(
    {
        "steady_state": dr_o3.ys,
        "pruned_mean": o3_moments.moments["Mean"],
        "pruned_std": o3_moments.moments["Std.Dev."],
        "ghs2": dr_o3.ghs2,
    }
)

# %% [markdown]
# ## 2. Multi-Constraint `.mod` OccBin ($K = 3$, $2^3 = 8$ Regimes, Pruned Order 2)
#
# Solve a 3-constraint nonlinear New-Keynesian / investment model with a
# policy-rate floor (`ZLB`), an investment contraction floor (`INV_FLOOR`), and
# an emergency fiscal stabilizer trigger (`STAB`), multi-lag habit/inertia
# `x(-2)`, nonzero steady state, and pruned second-order curvature.

# %%
THREE_CONSTRAINT_OCCBIN_MOD = """
var x $x$ (long_name='Output gap', partition='macro')
    pi $\\pi$ (long_name='Inflation')
    r $r$ (long_name='Policy rate')
    r_notional (long_name='Taylor notional rate')
    inv (long_name='Investment')
    inv_des (long_name='Desired investment')
    transfer (long_name='Stabilizer transfer')
    d (long_name='Demand state');
varexo e_d (long_name='Demand innovation');
parameters beta kappa sigma phi_pi phi_x r_ss inv_ss rho_d;

beta   = 0.99;
kappa  = 0.10;
sigma  = 0.50;
phi_pi = 1.50;
phi_x  = 0.25;
r_ss   = 0.015;
inv_ss = 0.20;
rho_d  = 0.70;

model;
  d = rho_d * d(-1) + e_d;
  pi = beta * pi(+1) + kappa * x;
  x = 0.85 * x(+1) + 0.15 * x(-2) - sigma * (r - pi(+1) - r_ss) + d + 0.10 * (inv - inv_ss) + transfer;
  r_notional = r_ss + phi_pi * pi + phi_x * x;
  inv_des = inv_ss * exp(0.6 * x + 0.5 * d);

  [name='policy_rule', relax='ZLB'] r = r_notional;
  [name='policy_rule', bind='ZLB']  r = 0.0;

  [name='inv_rule', relax='INV_FLOOR'] inv = inv_des;
  [name='inv_rule', bind='INV_FLOOR']  inv = 0.16;

  [name='fiscal_trigger', relax='STAB'] transfer = 0.0;
  [name='fiscal_trigger', bind='STAB']  transfer = 0.008;
end;

steady_state_model;
  d = 0.0;
  pi = 0.0;
  x = 0.0;
  r_notional = r_ss;
  r = r_ss;
  inv_des = inv_ss;
  inv = inv_ss;
  transfer = 0.0;
end;

occbin_constraints;
  name 'ZLB';       bind r < 0.0 - 1e-9;       relax r_notional > 0.0 + 1e-9;
  name 'INV_FLOOR'; bind inv < 0.16 - 1e-9;    relax inv_des > 0.16 + 1e-9;
  name 'STAB';      bind d < -0.025;
end;

shocks;
  var e_d; stderr 0.01;
end;

shocks(surprise);
  var e_d; periods 1; values (-0.045);
end;

steady;
occbin_setup(simul_order=2, simul_pruning, simul_maxit=60);
occbin_solver(simul_periods=30);
"""

occ_spec = read_occbin_mod(THREE_CONSTRAINT_OCCBIN_MOD)
occ_res = occ_spec.run()
assert occ_res.converged
assert occ_spec.constraint_names == ("ZLB", "INV_FLOOR", "STAB")
assert occ_res.binding_periods >= 1
assert occ_res.path["r"].min() >= -1e-10
assert occ_res.path["inv"].min() >= 0.16 - 1e-10

# %% [markdown]
# ## 3. Polynomial Adjustment Costs (`puremacro.dsge.pac`): Trend Components & Estimation
#
# Solve a nonstationary `trend_component_model` + `pac_model` specification,
# simulate an observed quarterly panel from its exact reduced-form transition,
# and compare `estimate_pac_nls` with `estimate_pac_iterative_ols`.

# %%
PAC_TREND_MOD = """
var z (long_name='Target variable')
    tau (long_name='Permanent trend')
    x (long_name='Driver');
varexo e_z e_tau e_x;
parameters a_x rho_x ec_k ar_a beta_pac;

a_x      = -0.25;
rho_x    = 0.35;
ec_k     = 0.28;
ar_a     = 0.22;
beta_pac = 0.94;

trend_component_model(model_name=tc_aux, eqtags=['eq_dx', 'eq_tau'], targets=['eq_tau']);
pac_model(model_name=pac_eq, auxiliary_model_name=tc_aux, discount=beta_pac);

model(use_dll);
  [name='eq_tau'] tau = tau(-1) + e_tau;
  [name='eq_dx']  diff(x) = a_x * (x(-1) - tau(-1)) + rho_x * diff(x(-1)) + e_x;
  [name='eq_z']   diff(z) = ec_k * (x(-1) - z(-1)) + ar_a * diff(z(-1)) + pac_expectation(pac_eq) + e_z;
end;

shocks;
  var e_z;   stderr 0.015;
  var e_tau; stderr 0.04;
  var e_x;   stderr 0.03;
end;

pac.initialize('pac_eq');
pac.update.expectation('pac_eq');
"""

pac_sol = pac.read_pac(PAC_TREND_MOD)

# Simulate 180 quarterly observations from the exact backward level transition
rng = np.random.default_rng(20261225)
T_pac = 180
var_order = list(pac_sol.transition.index)  # ['z', 'tau', 'x']
n_v = len(var_order)
n_lags_pac = pac_sol.transition.shape[1] // n_v
B_mat = pac_sol.transition.to_numpy(dtype=float)
D_mat = pac_sol.impact.to_numpy(dtype=float)
c_vec = pac_sol.intercept.to_numpy(dtype=float)
sd_shocks = np.sqrt(np.diag(pac_sol.shock_covariance.to_numpy(dtype=float)))

Y_sim = np.zeros((T_pac, n_v), dtype=float)
for t in range(n_lags_pac, T_pac):
    stacked_lags = np.concatenate([Y_sim[t - lag] for lag in range(1, n_lags_pac + 1)])
    eps_t = rng.normal(0.0, sd_shocks)
    Y_sim[t] = c_vec + B_mat @ stacked_lags + D_mat @ eps_t

pac_dates = pd.period_range("1980Q1", periods=T_pac, freq="Q")
pac_panel = pd.DataFrame(Y_sim, index=pac_dates, columns=var_order)

fit_nls = pac.estimate_pac_nls(
    pac_sol,
    "eq_z",
    pac_panel,
    params_init={"ec_k": 0.15, "ar_a": 0.05},
    range_slice=("1982Q1", "2024Q4"),
)
fit_iols = pac.estimate_pac_iterative_ols(
    pac_sol,
    "eq_z",
    pac_panel,
    params_init={"ec_k": 0.15, "ar_a": 0.05},
    range_slice=("1982Q1", "2024Q4"),
)

assert abs(fit_nls.estimates["ec_k"] - 0.28) < 0.06
assert abs(fit_iols.estimates["ec_k"] - 0.28) < 0.06

# %% [markdown]
# ## 4. Unit-Root DSGE Exact Diffuse Kalman Likelihood & Score
#
# Build a DSGE with a nonstationary random-walk technology trend
# ($A_t = A_{t-1} + \epsilon_{a,t}$) and stationary cyclical component $c_t$,
# construct its state-space representation via `make_state_space_from_varobs`,
# and evaluate exact Koopman-Durbin diffuse log-likelihood and finite-difference score.

# %%
UNIT_ROOT_MOD = """
var y_level a_trend c_cycle dy_obs;
varexo e_trend e_cycle;
parameters rho_c sig_trend sig_cycle;

rho_c     = 0.75;
sig_trend = 0.012;
sig_cycle = 0.008;

model(linear);
  a_trend = a_trend(-1) + e_trend;
  c_cycle = rho_c * c_cycle(-1) + e_cycle;
  y_level = a_trend + c_cycle;
  dy_obs  = y_level - y_level(-1);
end;

shocks;
  var e_trend; stderr sig_trend;
  var e_cycle; stderr sig_cycle;
end;

steady_state_model;
  a_trend = 0;
  c_cycle = 0;
  y_level = 0;
  dy_obs  = 0;
end;

varobs y_level dy_obs;
"""


def _unit_root_diffuse_loglik(rho_val: float, obs_matrix: np.ndarray) -> float:
    nl_ur = read_mod(UNIT_ROOT_MOD, params={"rho_c": rho_val})
    lin_ur = nl_ur.solve(order=1)
    ss_ur = make_state_space_from_varobs(
        lin_ur, ["y_level"], measurement_error={"y_level": 1e-4}
    )
    eigs = np.abs(np.linalg.eigvals(ss_ur.T))
    diffuse_idx = [i for i in range(ss_ur.T.shape[0]) if abs(ss_ur.T[i, i] - 1.0) < 1e-8]
    if not diffuse_idx and np.any(eigs > 1.0 - 1e-8):
        diffuse_idx = [0]
    kf = kalman_filter(obs_matrix, ss_ur, diffuse_states=diffuse_idx)
    return float(kf["loglik"])


rng_ur = np.random.default_rng(99)
T_ur = 80
a_tr = np.cumsum(rng_ur.normal(0.0, 0.012, size=T_ur))
c_cy = np.zeros(T_ur)
for t in range(1, T_ur):
    c_cy[t] = 0.75 * c_cy[t - 1] + rng_ur.normal(0.0, 0.008)
y_obs_ur = (a_tr + c_cy)[:, None]

ll_at_true = _unit_root_diffuse_loglik(0.75, y_obs_ur)
h_fd = 1e-4
score_rho = (
    _unit_root_diffuse_loglik(0.75 + h_fd, y_obs_ur)
    - _unit_root_diffuse_loglik(0.75 - h_fd, y_obs_ur)
) / (2.0 * h_fd)
assert np.isfinite(ll_at_true) and np.isfinite(score_rho)

# %% [markdown]
# ## 5. Unified `.mod` + `.pm` Companion: Local Perturbation vs. Global Policy Audit
#
# Load the packaged `recursive_growth.pm` companion referencing
# `recursive_growth.mod`, compare 1st- and 2nd-order local perturbation against
# global Chebyshev time iteration, and verify Euler equation residuals across
# the state domain.

# %%
ref_dir = files("puremacro.dsge").joinpath("_references")
pm_companion_path = ref_dir.joinpath("recursive_growth.pm")

k_grid, a_grid = np.meshgrid(np.linspace(0.08, 0.35, 11), np.linspace(-0.12, 0.12, 9))
eval_pts = np.column_stack([k_grid.ravel(), a_grid.ravel()])

dyn_model = pm.load(str(pm_companion_path))
policy_cmp = dyn_model.compare(
    methods=("perturbation1", "perturbation2", "global"),
    orders=(8, 4),
    points=eval_pts,
    audit_tol=1e-4,
)
policy_audit = policy_cmp.global_audit
assert policy_audit.passed

LAB_SUMMARY = {
    "order3_parity_max_abs_diff": float(parity_o3.max_dev_dr),
    "occbin_3constraint_binding_periods": int(occ_res.binding_periods),
    "pac_nls_ec_k": float(fit_nls.estimates["ec_k"]),
    "pac_iols_ec_k": float(fit_iols.estimates["ec_k"]),
    "unit_root_diffuse_loglik": float(ll_at_true),
    "global_euler_max_error": float(policy_audit.max_residual),
}
