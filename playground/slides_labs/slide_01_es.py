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
# # Laboratorio Slides 1 (A1): Contabilidad Nacional, Hechos de Kaldor y Filtrado Cíclico
#
# **100 % NumPy puro / nativo en Pyodide (`< 5 s`, cero `statsmodels` o `arch`).**
# Acompaña a **Slides 1 (A1)** de *Macroeconomía Avanzada* (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.cycles import baxter_king_filter, hamilton_filter, hp_filter
from puremacro.datasets import load_macro_quarterly
from puremacro.vintages import mankiw_shapiro

# %% [markdown]
# ## 1. Hechos Estilizados y Volatilidad Cíclica sobre Cuentas Trimestrales

# %%
qna = load_macro_quarterly().tail(160)
log_y = np.log(qna["real_gdp"].to_numpy(dtype=float)) * 100.0
log_i = np.log(qna["real_investment"].to_numpy(dtype=float)) * 100.0

hp_y = hp_filter(log_y, lamb=1600.0)
hp_i = hp_filter(log_i, lamb=1600.0)
ham_y = hamilton_filter(log_y, h=8, p=4)
bk_y = baxter_king_filter(log_y, low=6, high=32, K=12)

cy_hp = np.asarray(hp_y.cycle, dtype=float)
ci_hp = np.asarray(hp_i.cycle, dtype=float)
cy_ham = np.asarray(ham_y.cycle, dtype=float)
valid_ham = ~np.isnan(cy_ham)

razon_inv_pib = float((qna["real_investment"] / qna["real_gdp"]).mean())
vol_rel_inv = float(np.nanstd(ci_hp) / np.nanstd(cy_hp))
corr_hp_ham = float(np.corrcoef(cy_hp[valid_ham], cy_ham[valid_ham])[0, 1])

assert 0.05 < razon_inv_pib < 0.40
assert vol_rel_inv > 2.0, "La inversión es más volátil que el PIB en el ciclo"
assert corr_hp_ham > 0.45

# %% [markdown]
# ## 2. Revisiones de Cuentas Nacionales: Prueba Noticias vs. Ruido de Mankiw–Shapiro

# %%
rng = np.random.default_rng(202601)
crecimiento_final = rng.normal(2.2, 1.4, size=80)
innovacion_noticias = rng.normal(0.0, 0.5, size=80)
publicacion_preliminar = crecimiento_final - innovacion_noticias

ms_res = mankiw_shapiro(publicacion_preliminar, crecimiento_final, hac_lags=2)
assert np.isfinite(ms_res.beta_on_preliminary) and np.isfinite(ms_res.beta_on_final)
assert abs(ms_res.beta_on_preliminary) < 0.25

RESUMEN_SLIDE_01 = {
    "n_trimestres": int(len(qna)),
    "volatilidad_relativa_inversion": vol_rel_inv,
    "correlacion_hp_hamilton": corr_hp_ham,
    "obs_baxter_king": int(np.sum(~np.isnan(np.asarray(bk_y.cycle, dtype=float)))),
    "veredicto_mankiw_shapiro": str(ms_res.verdict),
}
print("Resumen Slides 1 (ES):", RESUMEN_SLIDE_01)
