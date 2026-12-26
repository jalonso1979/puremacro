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
# # Slides 7 Companion Lab (B1): Tobin-$q$ Capital Adjustment & the Small Open Economy
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 7 (B1)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.dsge import read_mod

# %% [markdown]
# ## 1. Schmitt-Grohé & Uribe (2003) Small Open Economy with Tobin-$q$ Adjustment Costs

# %%
SOE_TOBIN_Q_MOD = """
var y c i k d r tb_y q a;
varexo eps_a;
parameters alpha beta delta phi_k psi_d r_star d_bar rho_a sigma_a;

alpha   = 0.32;
beta    = 0.96;
delta   = 0.10;
phi_k   = 3.0;
psi_d   = 0.0015;
r_star  = 1 / beta - 1;
d_bar   = 0.50;
rho_a   = 0.85;
sigma_a = 0.015;

model;
  r = r_star + psi_d * (exp(d - d_bar) - 1);
  1 / c = beta * (1 + r) / c(+1);
  q = 1 + phi_k * (i / k(-1) - delta);
  q / c = beta * (1 / c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) + (1 - delta) * q(+1) + (phi_k / 2) * ((i(+1) / k)^2 - delta^2));
  k = (1 - delta) * k(-1) + i - (phi_k / 2) * (i / k(-1) - delta)^2 * k(-1);
  y = exp(a) * k(-1)^alpha;
  d = (1 + r(-1)) * d(-1) + c + i - y;
  tb_y = (y - c - i) / y;
  a = rho_a * a(-1) + eps_a;
end;

steady_state_model;
  a = 0;
  r = r_star;
  q = 1;
  d = d_bar;
  k = ((r_star + delta) / alpha)^(1 / (alpha - 1));
  y = k^alpha;
  i = delta * k;
  c = y - i - r_star * d;
  tb_y = (y - c - i) / y;
end;

shocks;
  var eps_a; stderr sigma_a;
end;
"""

soe = read_mod(SOE_TOBIN_Q_MOD).solve(order=2)
irf_soe = soe.irf("eps_a", horizon=20, size=0.015)
mom_soe = soe.theoretical_moments(lags=1).moments

q_impact = float(irf_soe["q"].iloc[0])
i_impact = float(irf_soe["i"].iloc[0])
assert q_impact > 0.0 and i_impact > 0.0, "Positive TFP shock raises Tobin's q and investment"
assert np.isfinite(float(mom_soe.loc["tb_y", "Std.Dev."]))

SLIDE_07_SUMMARY = {
    "tobin_q_impact": q_impact,
    "investment_impact": i_impact,
    "tb_to_y_std": float(mom_soe.loc["tb_y", "Std.Dev."]),
    "external_debt_std": float(mom_soe.loc["d", "Std.Dev."]),
}
print("Slides 7 (EN) summary:", SLIDE_07_SUMMARY)
