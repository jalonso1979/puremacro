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
# # Slides 2 Companion Lab (A2): The Neoclassical Growth Model & Balanced-Growth Calibration
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 2 (A2)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.dsge import read_mod

# %% [markdown]
# ## 1. Balanced-Growth Calibration & Deterministic Bellman Value Iteration

# %%
alpha = 0.33
beta = 0.96
delta = 0.08
sigma = 2.0

k_ss = ((1.0 / beta - 1.0 + delta) / alpha) ** (1.0 / (alpha - 1.0))
y_ss = k_ss ** alpha
i_ss = delta * k_ss
c_ss = y_ss - i_ss

# Pure-NumPy Bellman contraction check on a compact capital grid
n_k = 120
k_grid = np.linspace(0.5 * k_ss, 1.5 * k_ss, n_k)
c_mat = (k_grid[:, None] ** alpha + (1.0 - delta) * k_grid[:, None]) - k_grid[None, :]
u_mat = np.where(c_mat > 1e-8, (np.maximum(c_mat, 1e-8) ** (1.0 - sigma) - 1.0) / (1.0 - sigma), -1e12)

v = np.zeros(n_k, dtype=float)
diffs: list[float] = []
for _ in range(180):
    v_next = np.max(u_mat + beta * v[None, :], axis=1)
    diffs.append(float(np.max(np.abs(v_next - v))))
    v = v_next
    if diffs[-1] < 1e-8:
        break

pol_idx = np.argmax(u_mat + beta * v[None, :], axis=1)
k_pol = k_grid[pol_idx]
ss_grid_idx = int(np.argmin(np.abs(k_grid - k_ss)))
assert abs(k_pol[ss_grid_idx] - k_ss) < 2.5 * (k_grid[1] - k_grid[0])
assert diffs[10] / diffs[9] <= beta + 1e-3, "Bellman operator contracts with modulus beta"

# %% [markdown]
# ## 2. Saddle-Path Transition & Second-Order Perturbation via Native `.mod`

# %%
RCK_MOD = """
var y c k i a;
varexo eps_a;
parameters alpha beta delta sigma rho_a;
alpha = 0.33;
beta  = 0.96;
delta = 0.08;
sigma = 2.0;
rho_a = 0.90;

model;
  c^(-sigma) = beta * c(+1)^(-sigma) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
  y = exp(a) * k(-1)^alpha;
  i = k - (1 - delta) * k(-1);
  y = c + i;
  a = rho_a * a(-1) + eps_a;
end;

steady_state_model;
  a = 0;
  k = ((1 / beta - 1 + delta) / alpha)^(1 / (alpha - 1));
  y = k^alpha;
  i = delta * k;
  c = y - i;
end;

shocks;
  var eps_a; stderr 0.01;
end;
"""

sol = read_mod(RCK_MOD).solve(order=2)
ys = sol.steady_state
assert abs(float(ys["k"] / ys["y"]) - k_ss / y_ss) < 1e-10
assert abs(float(ys["i"] / ys["y"]) - delta * (k_ss / y_ss)) < 1e-10

SLIDE_02_SUMMARY = {
    "k_to_y_ratio": float(ys["k"] / ys["y"]),
    "investment_share": float(ys["i"] / ys["y"]),
    "bellman_terminal_sup_norm": float(diffs[-1]),
}
print("Slides 2 (EN) summary:", SLIDE_02_SUMMARY)
