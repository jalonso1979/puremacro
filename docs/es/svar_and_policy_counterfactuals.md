> 🇬🇧 [English](../svar_and_policy_counterfactuals.md) · 🇪🇸 Español

# Identificación SVAR, Contrafactuales Semi-Estructurales y Puentes Estructurales

PureMacro ofrece un conjunto integrado de herramientas para la identificación
macroeconométrica moderna, contrafactuales de política robustos a la crítica de
Lucas, estimación granular y distribucional, y puentes de sensibilidad entre
modelos estructurales y momentos empíricos:

1. **Suite de Identificación SVAR (`puremacro.var.svar`)**:
   - Identificación por regímenes de volatilidad (`svar_heteroskedastic` — Rigobon 2003; Lanne y Lütkepohl 2008)
   - Identificación no gaussiana / momentos superiores (`svar_non_gaussian` — Lanne, Meitz y Saikkonen 2017; Keweloh 2021)
   - Proxy-SVAR con instrumentos externos, estadístico $F$ efectivo de Olea-Pflueger y bandas Anderson-Rubin robustas a instrumentos débiles (`svar_proxy` — Mertens y Ravn 2013; Stock y Watson 2018)
   - Restricciones de signo y narrativas con bandas a posteriori y el conjunto identificado en la estimación por MCO (`svar_sign_narrative` — Rubio-Ramírez, Waggoner y Zha 2010; Antolín-Díaz y Rubio-Ramírez 2018)
2. **Contrafactuales de Política Semi-Estructurales (`puremacro.lp.counterfactual`)**:
   - Contrafactuales de IRF robustos a la crítica de Lucas (`mckay_wolf_counterfactual` — McKay y Wolf 2023)
   - Perturbaciones Óptimas de Política (`barnichon_mesters_opp` — Barnichon y Mesters 2020, 2023)
3. **Variables Instrumentales Granulares y VAR Funcional (`puremacro.inference.giv`, `puremacro.var.functional`)**:
   - Variables Instrumentales Granulares (`estimate_giv` — Gabaix y Koijen 2024)
   - VAR Funcional / Distribucional (`estimate_functional_var` — Chang, Kim y Schorfheide 2024)
4. **Puentes Estructural–Empíricos (`puremacro.structural.bridge`, `puremacro.sovereign`)**:
   - Matriz de sensibilidad $\Lambda$ de Andrews, Gentzkow y Shapiro (2017) (`ags_sensitivity`)
   - Estimación empírica de funciones de reacción fiscal de Bohn (1998) y Ghosh et al. (2013) (`estimate_fiscal_reaction_function`, `fit_stochastic_dsa_from_data`)
   - Calibración SMM / distancia mínima de incumplimiento soberano (`calibrate_fiscal_sovereign_smm`)

---

## 1. Suite de Identificación SVAR (`puremacro.var.svar`)

```python
import numpy as np
import pandas as pd
from puremacro.var.svar import (
    svar_heteroskedastic,
    svar_non_gaussian,
    svar_proxy,
    svar_sign_narrative,
)

rng = np.random.default_rng(42)
T = 240
B0_true = np.array([[1.0, 0.2], [-0.4, 1.0]])
eps = rng.standard_t(df=5, size=(T, 2))
eps[T // 2 :, 0] *= 2.2  # Régimen de alta volatilidad en la segunda mitad
u = eps @ B0_true.T
Y = pd.DataFrame(u, columns=["output", "inflation"])

# 1a. Identificación por heterocedasticidad (solo estimaciones puntuales)
het_res = svar_heteroskedastic(Y, p=1, regime_indicator=T // 2, horizon=12)
print(het_res.summary())

# 1b. Identificación no gaussiana por momentos superiores (solo estimaciones puntuales)
ng_res = svar_non_gaussian(Y, p=1, horizon=12, method="gmm")
print(ng_res.summary())

# 1c. Instrumento externo: banda bootstrap por bloques y conjunto de Anderson-Rubin en el impacto
z = pd.Series(eps[:, 0] + rng.standard_normal(T), index=Y.index)
iv_res = svar_proxy(Y, z, p=1, shocked_var=0, horizon=12, n_boot=200, alpha=0.10)
print(iv_res.summary())

# 1d. Restricciones de signo: banda a posteriori del 68 % y conjunto identificado en MCO
sn_res = svar_sign_narrative(
    Y,
    p=1,
    horizon=12,
    sign_restrictions={(0, 0, 0): 1, (1, 0, 0): -1},
    n_draws=200,
)
print(sn_res.summary())
```

**Cuáles incluyen una banda.** `svar_heteroskedastic` y `svar_non_gaussian`
devuelven estimaciones puntuales: `ci_lower` y `ci_upper` son `None`, y sus
tablas y gráficos no muestran incertidumbre. Para los regímenes de volatilidad,
`puremacro.var.identify.hetero` estima el mismo modelo con una banda *bootstrap*
por bloques móviles:

```python
from puremacro.var.identify import hetero

regime = np.repeat([0, 1], T // 2)       # una etiqueta 0/1 por fila de Y
band = hetero(Y.to_numpy(), p=1, regime_indicator=regime, horizon=12, n_boot=200, ci=0.9)
band.lower[0], band.upper[0]             # banda del 90 % de la matriz de impacto
```

`svar_proxy` devuelve una banda percentil de nivel `1 - alpha`.
`svar_sign_narrative` devuelve los cuantiles `alpha` y `1 - alpha` de la
distribución a posteriori, de modo que su valor por defecto, `alpha=0.16`, es
una banda del 68 %; `gk_lower` y `gk_upper` acotan las respuestas entre las
rotaciones de la estimación por MCO y no contienen incertidumbre de estimación.

---

## 2. Contrafactuales de Política Semi-Estructurales (`puremacro.lp.counterfactual`)

McKay y Wolf (2023, *REStud*) demuestran que cualquier regla lineal contrafactual
puede construirse combinando las funciones de impulso-respuesta (IRF) base con
una matriz de choques de política contemporáneos y de noticias. Barnichon y
Mesters (2020, *AER*; 2023, *JPE*) utilizan esas mismas respuestas para evaluar
si la regla de política observada minimizó la pérdida cuadrática (`opp_gradient == 0`).

```python
import numpy as np
from puremacro.lp.counterfactual import (
    mckay_wolf_counterfactual,
    barnichon_mesters_opp,
)

H = 12
h_grid = np.arange(H + 1)
base_y = -0.8 * (0.75 ** h_grid)
base_i = -0.3 * (0.70 ** h_grid)

Theta_y = -0.45 * np.eye(H + 1)
Theta_i = np.eye(H + 1)

cf = mckay_wolf_counterfactual(
    baseline_target=base_y,
    baseline_instrument=base_i,
    policy_target_irfs=Theta_y,
    policy_instrument_irfs=Theta_i,
    rule_target_weights=1.5,
)
print(cf.summary())

# Respuesta de la brecha objetivo a una perturbación unitaria de política, con la forma de base_y
policy_y = -0.45 * (0.60 ** h_grid)
opp = barnichon_mesters_opp(target_gaps=base_y, policy_irfs=policy_y, beta=0.99)
print(opp.summary())
```

---

## 3. Variables Instrumentales Granulares y VAR Funcional (`puremacro.inference.giv`, `puremacro.var.functional`)

```python
import numpy as np
from puremacro.inference.giv import estimate_giv

rng = np.random.default_rng(7)
T, N = 120, 15
shares = (np.arange(1, N + 1, dtype=float) ** -1.1)
shares /= shares.sum()
shocks = rng.normal(0.0, 1.0, size=(T, N))
X_t = shocks @ shares
Y_t = 1.5 * X_t + rng.normal(0.0, 0.1, size=T)

giv = estimate_giv(shocks, shares, Y_t, endog_macro=X_t, n_factors=1)
print(giv.summary())
```

---

## 4. Sensibilidad Estructural ($\Lambda$) y Puentes Soberanos Empíricos

```python
import numpy as np
from puremacro.structural.bridge import MomentTargets, fit_structural, ags_sensitivity

G = np.array([[2.0, 0.5], [0.2, 1.5], [1.0, 1.0]])
targets = MomentTargets(
    values=np.array([2.0, -1.0, 0.4]),
    covariance=np.diag([0.04, 0.09, 0.16]),
    labels=("debt_pct", "spread_mean_pct", "spending_pct"),
)
fit = fit_structural(lambda th: G @ th, targets, theta0=[0.5, -0.5], parameter_names=("beta", "d0"))
sens = ags_sensitivity(fit)
print(sens.summary())
```
