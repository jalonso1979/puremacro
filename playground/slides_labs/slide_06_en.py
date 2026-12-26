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
# # Slides 6 Companion Lab (A6): Incomplete Markets, Heterogeneous Agents & Wealth Tails
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 6 (A6)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.models import calibrate_one_asset_hank, solve_one_asset_hank

# %% [markdown]
# ## 1. Stationary Incomplete-Markets Equilibrium & Wealth Concentration

# %%
ss = calibrate_one_asset_hank(n_a=45, n_e=3, a_max=100.0, B=4.0, r=0.005)
a_grid = np.asarray(ss.asset_grid, dtype=float)
dist = np.asarray(ss.distribution, dtype=float)
wealth_mass = dist.sum(axis=1)
wealth_mass = wealth_mass / wealth_mass.sum()

cum_pop = np.cumsum(wealth_mass)
cum_wealth = np.cumsum(wealth_mass * a_grid)
total_wealth = float(cum_wealth[-1])
lorenz = np.concatenate([[0.0], cum_wealth / max(total_wealth, 1e-12)])
pop_pts = np.concatenate([[0.0], cum_pop])
wealth_gini = float(1.0 - np.sum((lorenz[:-1] + lorenz[1:]) * np.diff(pop_pts)))

htm_share = float(wealth_mass[a_grid <= a_grid[0] + 1e-8].sum())
assert 0.25 < wealth_gini < 0.95
assert abs(total_wealth - 4.0) < 1e-2

# %% [markdown]
# ## 2. Sequence-Space HANK Monetary Impulse Response

# %%
hank_irf = solve_one_asset_hank(ss, horizon=24, magnitude=-0.0025, rho=0.60)
dY_impact = float(hank_irf.paths["Y"].iloc[0])
assert dY_impact > 0.0, "Expansionary rate cut stimulates aggregate output in HANK"

SLIDE_06_SUMMARY = {
    "stationary_bond_supply": total_wealth,
    "wealth_gini": wealth_gini,
    "borrowing_constrained_share": htm_share,
    "hank_output_impact": dY_impact,
}
print("Slides 6 (EN) summary:", SLIDE_06_SUMMARY)
