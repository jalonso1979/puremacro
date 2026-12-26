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
# # Slides 4 Companion Lab (A4): Economic Fluctuations, the RBC Model & Business-Cycle Wedges
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 4 (A4)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.dsge import read_mod

# %% [markdown]
# ## 1. Second-Order RBC Perturbation & Theoretical Business-Cycle Moments

# %%
RBC_LABOR_MOD = """
var y c i k n a;
varexo eps_a;
parameters alpha beta delta psi rho_a sigma_a;
alpha   = 0.33;
beta    = 0.99;
delta   = 0.025;
psi     = 1.75;
rho_a   = 0.95;
sigma_a = 0.007;

model;
  1 / c = beta * (1 / c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) * n(+1)^(1 - alpha) + 1 - delta);
  psi / (1 - n) = (1 - alpha) * (y / n) / c;
  y = exp(a) * k(-1)^alpha * n^(1 - alpha);
  i = k - (1 - delta) * k(-1);
  y = c + i;
  a = rho_a * a(-1) + eps_a;
end;

steady_state_model;
  a = 0;
  rk_ss = 1 / beta - 1 + delta;
  k_over_n = (rk_ss / alpha)^(1 / (alpha - 1));
  y_over_n = k_over_n^alpha;
  c_over_n = y_over_n - delta * k_over_n;
  w_ss = (1 - alpha) * y_over_n;
  n = (w_ss / c_over_n) / (psi + w_ss / c_over_n);
  k = k_over_n * n;
  y = y_over_n * n;
  i = delta * k;
  c = c_over_n * n;
end;

shocks;
  var eps_a; stderr sigma_a;
end;
"""

rbc = read_mod(RBC_LABOR_MOD).solve(order=2)
ys = rbc.steady_state
mom = rbc.theoretical_moments(lags=1).moments
sd_y = float(mom.loc["y", "Std.Dev."] / ys["y"])
sd_c = float(mom.loc["c", "Std.Dev."] / ys["c"])
sd_i = float(mom.loc["i", "Std.Dev."] / ys["i"])
assert sd_c < sd_y < sd_i, "Consumption smoothing and investment amplification hold"

# %% [markdown]
# ## 2. Chari–Kehoe–McGrattan (2007) Efficiency and Labor Wedges

# %%
irf_df = rbc.irf("eps_a", horizon=16, size=0.007)
# Along a pure TFP shock with zero labor tax, the labor wedge (1 - MRS / MPL) stays at 0
y_path = float(ys["y"]) + irf_df["y"].to_numpy(dtype=float)
c_path = float(ys["c"]) + irf_df["c"].to_numpy(dtype=float)
n_path = float(ys["n"]) + irf_df["n"].to_numpy(dtype=float)
k_lag = np.concatenate([[float(ys["k"])], float(ys["k"]) + irf_df["k"].to_numpy(dtype=float)[:-1]])

efficiency_wedge = np.log(y_path) - 0.33 * np.log(k_lag) - 0.67 * np.log(n_path)
mrs = 1.75 * c_path / (1.0 - n_path)
mpl = 0.67 * y_path / n_path
labor_wedge = 1.0 - mrs / mpl

assert efficiency_wedge[0] > 0.004
assert float(np.max(np.abs(labor_wedge))) < 1e-4

SLIDE_04_SUMMARY = {
    "std_c_over_std_y": sd_c / sd_y,
    "std_i_over_std_y": sd_i / sd_y,
    "impact_efficiency_wedge": float(efficiency_wedge[0]),
    "max_abs_labor_wedge": float(np.max(np.abs(labor_wedge))),
}
print("Slides 4 (EN) summary:", SLIDE_04_SUMMARY)
