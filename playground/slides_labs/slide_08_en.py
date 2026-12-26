# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Slides 8 Companion Lab (B2): Sticky Prices (OccBin ZLB), DMP Search & the HANK Bridge
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 8 (B2)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.dsge import read_occbin_mod
from puremacro.models import DMPParameters, dmp_steady_state
from puremacro.models.hank_fiscal import solve_hank_fiscal

# %% [markdown]
# ## 1. 3-Equation New Keynesian Model at the Zero Lower Bound (`read_occbin_mod`)

# %%
NK_ZLB_MOD = """
var x pi r r_notional d;
varexo e_d;
parameters beta kappa sigma phi_pi phi_x r_ss rho_d;
beta   = 0.99;
kappa  = 0.12;
sigma  = 1.00;
phi_pi = 1.50;
phi_x  = 0.25;
r_ss   = 0.01;
rho_d  = 0.75;

model;
  d = rho_d * d(-1) + e_d;
  pi = beta * pi(+1) + kappa * x;
  x = x(+1) - sigma * (r - pi(+1) - r_ss) + d;
  r_notional = r_ss + phi_pi * pi + phi_x * x;
  [name='taylor', relax='ZLB'] r = r_notional;
  [name='taylor', bind='ZLB']  r = 0.0;
end;

steady_state_model;
  d = 0;
  pi = 0;
  x = 0;
  r_notional = r_ss;
  r = r_ss;
end;

occbin_constraints;
  name 'ZLB'; bind r < 0.0 - 1e-9; relax r_notional > 0.0 + 1e-9;
end;

shocks;
  var e_d; stderr 0.01;
end;

shocks(surprise);
  var e_d; periods 1; values (-0.035);
end;

steady;
occbin_setup(simul_order=1, simul_maxit=40);
occbin_solver(simul_periods=16);
"""

occ = read_occbin_mod(NK_ZLB_MOD).run()
assert occ.converged and occ.binding_periods >= 1
assert float(occ.path["r"].min()) >= -1e-10

# %% [markdown]
# ## 2. Diamond–Mortensen–Pissarides (DMP) Search Steady State under Hosios Efficiency

# %%
# Hosios condition: worker bargaining power eta == matching elasticity alpha
dmp_params = DMPParameters(
    beta_bar=0.99,
    alpha=0.50,
    eta_b=0.50,
    s=0.035,
    z=0.40,
    y_bar=1.00,
    c=0.20,
    mu=0.60,
    eta=0.50,
    kappa=0.21,
)
dmp_ss = dmp_steady_state(dmp_params)
assert 0.01 < float(dmp_ss.u) < 0.25 and float(dmp_ss.theta) > 0.0

# %% [markdown]
# ## 3. Heterogeneous-Agent Fiscal Transmission (`solve_hank_fiscal`)

# %%
hank_fisc = solve_hank_fiscal(
    closure="debt_rule",
    tax_type="proportional",
    horizon=20,
    n_a=30,
    a_max=100.0,
    tol=1e-6,
)
assert hank_fisc.converged and float(hank_fisc.impact_multiplier) > 0.2

SLIDE_08_SUMMARY = {
    "zlb_binding_quarters": int(occ.binding_periods),
    "dmp_unemployment_rate": float(dmp_ss.u),
    "dmp_tightness_theta": float(dmp_ss.theta),
    "hank_fiscal_impact_multiplier": float(hank_fisc.impact_multiplier),
}
print("Slides 8 (EN) summary:", SLIDE_08_SUMMARY)
