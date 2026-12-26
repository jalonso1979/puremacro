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
# # Slides 5 Companion Lab (A5): Empirical Identification of Structural Shocks
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 5 (A5)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.datasets import load_gali1999
from puremacro.lp import lp_hac, lp_iv
from puremacro.var import fit_var, irf

# %% [markdown]
# ## 1. Cholesky SVAR on Bundled Galí (1999) Productivity & Hours Data

# %%
gali = load_gali1999()
Y_gali = gali[["dlprod", "hours"]].to_numpy(dtype=float)
var_fit = fit_var(Y_gali, lags=4)
B0_chol = np.linalg.cholesky(var_fit.Sigma)
irf_gali = irf(var_fit.A_list, B0_chol, horizon=12)
assert irf_gali.shape == (13, 2, 2)
assert float(irf_gali[0, 0, 0]) > 0.0

# %% [markdown]
# ## 2. Jordà Local Projections (`lp_hac`) & Weak-IV Anderson–Rubin Sets (`lp_iv`)

# %%
rng = np.random.default_rng(202605)
T = 200
structural_shock = rng.standard_normal(T)
proxy_z = 0.75 * structural_shock + 0.55 * rng.standard_normal(T)
endog_policy = structural_shock + 0.35 * rng.standard_normal(T)
output_y = np.zeros(T, dtype=float)
for t in range(1, T):
    output_y[t] = 0.65 * output_y[t - 1] - 0.80 * structural_shock[t] + 0.30 * rng.standard_normal()

df_emp = pd.DataFrame({"y": output_y, "x": endog_policy, "z": proxy_z})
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

SLIDE_05_SUMMARY = {
    "gali_quarters": int(len(gali)),
    "svar_impact_dlprod": float(irf_gali[0, 0, 0]),
    "lp_ols_impact_beta": float(res_lp.loc[0, "beta"]),
    "lp_iv_impact_beta": float(res_iv.loc[0, "beta"]),
}
print("Slides 5 (EN) summary:", SLIDE_05_SUMMARY)
