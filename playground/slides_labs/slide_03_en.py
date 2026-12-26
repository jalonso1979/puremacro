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
# # Slides 3 Companion Lab (A3): Risk, GARCH Volatility, Growth-at-Risk & Text Uncertainty
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 3 (A3)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.gar import qar
from puremacro.garch import garch11_fit
from puremacro.text import build_dtm

# %% [markdown]
# ## 1. Conditional Macro-Financial Volatility (`puremacro.garch.garch11_fit`, zero `arch`)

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
persistence = float(garch_res.alpha + garch_res.beta)
assert 0.5 < persistence < 1.0

# %% [markdown]
# ## 2. Vulnerable Left Tail: Growth-at-Risk (`puremacro.gar.qar`, zero `statsmodels`)

# %%
fci = np.sqrt(sigma2) - np.mean(np.sqrt(sigma2))
# Tighter financial conditions depress mean growth and widen the left tail
gdp_growth = 2.0 - 0.8 * fci + (0.9 + 0.6 * np.maximum(fci, 0.0)) * rng.standard_normal(T)

gar_df = qar(
    pd.Series(gdp_growth),
    quantiles=(0.05, 0.50, 0.95),
    horizons=(1,),
    p=1,
    controls=pd.DataFrame({"fci": fci}),
    n_boot=40,
    seed=7,
)
assert len(gar_df) >= 3

# %% [markdown]
# ## 3. Pure-NumPy Central-Bank Text Uncertainty Index (`puremacro.text.build_dtm`)

# %%
corpus = [
    "Monetary policy committee notes elevated uncertainty and downside inflation risks.",
    "Output expansion remains steady with balanced labor market conditions.",
    "Heightened geopolitical risk and financial volatility cloud the growth outlook.",
    "Domestic consumption and investment grow along a stable trajectory.",
]
dtm = build_dtm(corpus)
vocab = dtm.term_index
risk_terms = [w for w in ("uncertainty", "risk", "risks", "volatility", "downside") if w in vocab]
counts = dtm.X.toarray() if hasattr(dtm.X, "toarray") else np.asarray(dtm.X)
doc_scores = counts[:, [vocab[w] for w in risk_terms]].sum(axis=1)
assert doc_scores[0] > doc_scores[1] and doc_scores[2] > doc_scores[3]

SLIDE_03_SUMMARY = {
    "garch_persistence": persistence,
    "gar_rows": int(len(gar_df)),
    "high_uncertainty_doc_hits": int(doc_scores[0] + doc_scores[2]),
}
print("Slides 3 (EN) summary:", SLIDE_03_SUMMARY)
