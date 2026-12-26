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
# # Laboratorio Slides 6 (A6): Mercados Incompletos, Heterogeneidad y Colas de Riqueza
#
# **100 % NumPy puro / nativo en Pyodide (`< 5 s`, cero `statsmodels` o `arch`).**
# Acompaña a **Slides 6 (A6)** de *Macroeconomía Avanzada* (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.models import calibrate_one_asset_hank, solve_one_asset_hank

# %% [markdown]
# ## 1. Equilibrio Estacionario de Mercados Incompletos y Gini de Riqueza

# %%
ss = calibrate_one_asset_hank(n_a=45, n_e=3, a_max=100.0, B=4.0, r=0.005)
a_grid = np.asarray(ss.asset_grid, dtype=float)
dist = np.asarray(ss.distribution, dtype=float)
masa_riqueza = dist.sum(axis=1)
masa_riqueza = masa_riqueza / masa_riqueza.sum()

pob_acum = np.cumsum(masa_riqueza)
riq_acum = np.cumsum(masa_riqueza * a_grid)
riqueza_total = float(riq_acum[-1])
lorenz = np.concatenate([[0.0], riq_acum / max(riqueza_total, 1e-12)])
pts_pob = np.concatenate([[0.0], pob_acum])
gini_riqueza = float(1.0 - np.sum((lorenz[:-1] + lorenz[1:]) * np.diff(pts_pob)))

fraccion_restringida = float(masa_riqueza[a_grid <= a_grid[0] + 1e-8].sum())
assert 0.25 < gini_riqueza < 0.95
assert abs(riqueza_total - 4.0) < 1e-2

# %% [markdown]
# ## 2. Respuesta Impulso Monetaria en Espacio de Secuencias (HANK)

# %%
hank_irf = solve_one_asset_hank(ss, horizon=24, magnitude=-0.0025, rho=0.60)
impacto_pib = float(hank_irf.paths["Y"].iloc[0])
assert impacto_pib > 0.0, "Un recorte de tasas expande el producto agregado en HANK"

RESUMEN_SLIDE_06 = {
    "activos_liquidos_estacionarios": riqueza_total,
    "gini_riqueza": gini_riqueza,
    "fraccion_restringida_liquidez": fraccion_restringida,
    "impacto_producto_hank": impacto_pib,
}
print("Resumen Slides 6 (ES):", RESUMEN_SLIDE_06)
