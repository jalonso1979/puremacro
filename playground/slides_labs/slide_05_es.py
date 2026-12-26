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
# # Laboratorio Slides 5 (A5): Identificación Empírica de Choques Estructurales
#
# **100 % NumPy puro / nativo en Pyodide (`< 5 s`, cero `statsmodels` o `arch`).**
# Acompaña a **Slides 5 (A5)** de *Macroeconomía Avanzada* (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.datasets import load_gali1999
from puremacro.lp import lp_hac, lp_iv
from puremacro.var import fit_var, irf

# %% [markdown]
# ## 1. SVAR Recursivo sobre Productividad y Horas de Galí (1999)

# %%
gali = load_gali1999()
Y_gali = gali[["dlprod", "hours"]].to_numpy(dtype=float)
var_fit = fit_var(Y_gali, lags=4)
B0_chol = np.linalg.cholesky(var_fit.Sigma)
irf_gali = irf(var_fit.A_list, B0_chol, horizon=12)
assert irf_gali.shape == (13, 2, 2)
assert float(irf_gali[0, 0, 0]) > 0.0

# %% [markdown]
# ## 2. Proyecciones Locales de Jordà (`lp_hac`) y Conjuntos Anderson–Rubin (`lp_iv`)

# %%
rng = np.random.default_rng(202605)
T = 200
choque = rng.standard_normal(T)
instrumento_z = 0.75 * choque + 0.55 * rng.standard_normal(T)
politica_x = choque + 0.35 * rng.standard_normal(T)
producto_y = np.zeros(T, dtype=float)
for t in range(1, T):
    producto_y[t] = 0.65 * producto_y[t - 1] - 0.80 * choque[t] + 0.30 * rng.standard_normal()

df_emp = pd.DataFrame({"y": producto_y, "x": politica_x, "z": instrumento_z})
res_lp = lp_hac(df_emp, y="y", x="x", horizons=range(0, 9), n_lags=2)
res_iv = lp_iv(
    df_emp,
    y="y",
    x="x",
    z="z",
    horizons=range(0, 9),
    n_lags=2,
    weak_iv_robust=True,
    anderson_rubin=True,
)

assert float(res_lp.loc[0, "beta"]) < -0.35
assert float(res_iv.loc[0, "beta"]) < -0.45

RESUMEN_SLIDE_05 = {
    "trimestres_gali": int(len(gali)),
    "impacto_svar_dlprod": float(irf_gali[0, 0, 0]),
    "beta_impacto_lp_ols": float(res_lp.loc[0, "beta"]),
    "beta_impacto_lp_iv": float(res_iv.loc[0, "beta"]),
}
print("Resumen Slides 5 (ES):", RESUMEN_SLIDE_05)
