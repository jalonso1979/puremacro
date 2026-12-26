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
# # Laboratorio Slides 3 (A3): Riesgo, Volatilidad GARCH, Growth-at-Risk e Incertidumbre
#
# **100 % NumPy puro / nativo en Pyodide (`< 5 s`, cero `statsmodels` o `arch`).**
# Acompaña a **Slides 3 (A3)** de *Macroeconomía Avanzada* (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.gar import qar
from puremacro.garch import garch11_fit
from puremacro.text import build_dtm

# %% [markdown]
# ## 1. Volatilidad Condicional GARCH(1,1) (`puremacro.garch.garch11_fit`, sin `arch`)

# %%
rng = np.random.default_rng(202603)
T = 240
omega_true, alpha_true, beta_true = 0.08, 0.14, 0.80
sigma2 = np.zeros(T, dtype=float)
ret = np.zeros(T, dtype=float)
sigma2[0] = omega_true / (1.0 - alpha_true - beta_true)
for t in range(1, T):
    sigma2[t] = omega_true + alpha_true * ret[t - 1] ** 2 + beta_true * sigma2[t - 1]
    ret[t] = np.sqrt(sigma2[t]) * rng.standard_normal()

garch_res = garch11_fit(ret)
persistencia = float(garch_res.alpha + garch_res.beta)
assert 0.5 < persistencia < 1.0

# %% [markdown]
# ## 2. Cola Izquierda Vulnerable: Growth-at-Risk (`puremacro.gar.qar`, sin `statsmodels`)

# %%
fci = np.sqrt(sigma2) - np.mean(np.sqrt(sigma2))
crecimiento_pib = 2.0 - 0.8 * fci + (0.9 + 0.6 * np.maximum(fci, 0.0)) * rng.standard_normal(T)

gar_df = qar(
    pd.Series(crecimiento_pib),
    quantiles=(0.05, 0.50, 0.95),
    horizons=(1,),
    p=1,
    controls=pd.DataFrame({"fci": fci}),
    n_boot=40,
    seed=7,
)
assert len(gar_df) >= 3

# %% [markdown]
# ## 3. Índice Narrativo de Incertidumbre en NumPy Puro (`puremacro.text.build_dtm`)

# %%
comunicados = [
    "La junta destaca elevada incertidumbre y riesgos a la baja para la actividad.",
    "La producción mantiene una expansión estable y mercado laboral equilibrado.",
    "El riesgo geopolítico y la volatilidad financiera incrementan la cautela.",
    "El consumo interno y la inversión avanzan conforme a su tendencia.",
]
dtm = build_dtm(comunicados)
vocab = dtm.term_index
terminos_riesgo = [w for w in ("incertidumbre", "riesgo", "riesgos", "volatilidad") if w in vocab]
conteos = dtm.X.toarray() if hasattr(dtm.X, "toarray") else np.asarray(dtm.X)
puntajes = conteos[:, [vocab[w] for w in terminos_riesgo]].sum(axis=1)
assert puntajes[0] > puntajes[1] and puntajes[2] > puntajes[3]

RESUMEN_SLIDE_03 = {
    "persistencia_garch": persistencia,
    "filas_gar": int(len(gar_df)),
    "impactos_incertidumbre": int(puntajes[0] + puntajes[2]),
}
print("Resumen Slides 3 (ES):", RESUMEN_SLIDE_03)
