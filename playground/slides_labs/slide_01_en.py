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
# # Slides 1 Companion Lab (A1): National Accounts, Growth Facts & Business-Cycle Filtering
#
# **100% pure-NumPy / Pyodide-native (`< 5 s`, zero `statsmodels` or `arch`).**
# Pairs with *Advanced Macroeconomics* **Slides 1 (A1)** (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd

from puremacro.cycles import baxter_king_filter, hamilton_filter, hp_filter
from puremacro.datasets import load_macro_quarterly
from puremacro.vintages import mankiw_shapiro

# %% [markdown]
# ## 1. Long-Run Growth Ratios & Cyclical Volatility on Bundled US Quarterly Accounts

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

inv_to_gdp_ratio = (qna["real_investment"] / qna["real_gdp"]).mean()
rel_inv_vol = float(np.nanstd(ci_hp) / np.nanstd(cy_hp))
corr_hp_ham = float(np.corrcoef(cy_hp[valid_ham], cy_ham[valid_ham])[0, 1])

assert 0.05 < inv_to_gdp_ratio < 0.40
assert rel_inv_vol > 2.0, "Investment must be substantially more volatile than GDP"
assert corr_hp_ham > 0.45

# %% [markdown]
# ## 2. Real-Time National-Accounts Revisions: Mankiw–Shapiro News vs. Noise Test

# %%
rng = np.random.default_rng(202601)
true_final_growth = rng.normal(2.2, 1.4, size=80)
# Rational news benchmark: preliminary = E[final | I_t], revision orthogonal to preliminary
news_innovation = rng.normal(0.0, 0.5, size=80)
preliminary_release = true_final_growth - news_innovation

ms_news = mankiw_shapiro(preliminary_release, true_final_growth, hac_lags=2)
assert np.isfinite(ms_news.beta_on_preliminary) and np.isfinite(ms_news.beta_on_final)
assert abs(ms_news.beta_on_preliminary) < 0.25

SLIDE_01_SUMMARY = {
    "n_quarters": int(len(qna)),
    "relative_investment_volatility": rel_inv_vol,
    "hp_hamilton_cycle_corr": corr_hp_ham,
    "baxter_king_valid_obs": int(np.sum(~np.isnan(np.asarray(bk_y.cycle, dtype=float)))),
    "mankiw_shapiro_verdict": str(ms_news.verdict),
}
print("Slides 1 (EN) summary:", SLIDE_01_SUMMARY)
