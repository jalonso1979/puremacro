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
# # Laboratorio Slides 7 (B1): $q$ de Tobin, Costos de Ajuste y Economía Pequeña y Abierta
#
# **100 % NumPy puro / nativo en Pyodide (`< 5 s`, cero `statsmodels` o `arch`).**
# Acompaña a **Slides 7 (B1)** de *Macroeconomía Avanzada* (`curso/README.md`).

# %%
from __future__ import annotations

import numpy as np

from puremacro.dsge import read_mod

# %% [markdown]
# ## 1. Economía Pequeña y Abierta (Schmitt-Grohé & Uribe 2003) con $q$ de Tobin

# %%
SOE_TOBIN_Q_MOD_ES = """
var y c i k d r tb_y q a;
varexo eps_a;
parameters alpha beta delta phi_k psi_d r_star d_bar rho_a sigma_a;

alpha   = 0.32;
beta    = 0.96;
delta   = 0.10;
phi_k   = 3.0;
psi_d   = 0.0015;
r_star  = 1 / beta - 1;
d_bar   = 0.50;
rho_a   = 0.85;
sigma_a = 0.015;

model;
  r = r_star + psi_d * (exp(d - d_bar) - 1);
  1 / c = beta * (1 + r) / c(+1);
  q = 1 + phi_k * (i / k(-1) - delta);
  q / c = beta * (1 / c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) + (1 - delta) * q(+1) + (phi_k / 2) * ((i(+1) / k)^2 - delta^2));
  k = (1 - delta) * k(-1) + i - (phi_k / 2) * (i / k(-1) - delta)^2 * k(-1);
  y = exp(a) * k(-1)^alpha;
  d = (1 + r(-1)) * d(-1) + c + i - y;
  tb_y = (y - c - i) / y;
  a = rho_a * a(-1) + eps_a;
end;

steady_state_model;
  a = 0;
  r = r_star;
  q = 1;
  d = d_bar;
  k = ((r_star + delta) / alpha)^(1 / (alpha - 1));
  y = k^alpha;
  i = delta * k;
  c = y - i - r_star * d;
  tb_y = (y - c - i) / y;
end;

shocks;
  var eps_a; stderr sigma_a;
end;
"""

soe = read_mod(SOE_TOBIN_Q_MOD_ES).solve(order=2)
irf_soe = soe.irf("eps_a", horizon=20, size=0.015)
mom_soe = soe.theoretical_moments(lags=1).moments

q_impacto = float(irf_soe["q"].iloc[0])
i_impacto = float(irf_soe["i"].iloc[0])
assert q_impacto > 0.0 and i_impacto > 0.0, "Un choque positivo de PTF eleva la q de Tobin y la inversión"
assert np.isfinite(float(mom_soe.loc["tb_y", "Std.Dev."]))

RESUMEN_SLIDE_07 = {
    "impacto_q_tobin": q_impacto,
    "impacto_inversion": i_impacto,
    "std_balanza_comercial_pib": float(mom_soe.loc["tb_y", "Std.Dev."]),
    "std_deuda_externa": float(mom_soe.loc["d", "Std.Dev."]),
}
print("Resumen Slides 7 (ES):", RESUMEN_SLIDE_07)
