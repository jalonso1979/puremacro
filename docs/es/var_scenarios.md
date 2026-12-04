> 🇬🇧 [English](../var_scenarios.md) · 🇪🇸 Español

# Pronósticos condicionales VAR y escenarios estructurales

El módulo `puremacro.var.scenario` implementa pronósticos condicionales
gaussianos (Waggoner y Zha, 1999) y análisis de escenarios estructurales
(Antolín-Díaz, Petrella y Rubio-Ramírez, 2021, *Journal of Monetary Economics*)
a partir de cualquier resultado `VarEstimateResult` estimado mediante
`puremacro.var.estimate.estimate_var` (`fit_var`).

Todo el código de esta página se ejecuta sin conexión con datos simulados y un panel mensual de Estados Unidos incluido en el paquete. Ejecute los bloques en orden dentro de una misma sesión de Python.

---

## 1. Marco econométrico

Considérese un modelo $\text{VAR}(p)$ en forma reducida estimado hasta el
período $T$:

$$y_t = c + \sum_{l=1}^p A_l y_{t-l} + u_t, \qquad u_t = B_0 \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, I_n)$$

Al apilar los observables futuros en el horizonte $H$,
$y = (y_{T+1}', \dots, y_{T+H}')' \in \mathbb{R}^{nH}$, y las perturbaciones
estructurales $\varepsilon = (\varepsilon_{T+1}', \dots, \varepsilon_{T+H}')' \in \mathbb{R}^{nH}$,
se obtiene:

$$y = \mu + M \varepsilon$$

donde $\mu$ es el pronóstico incondicional base (`var_forecast`) y $M$ es la
matriz triangular inferior por bloques cuyo bloque $(h, s)$ ($1 \le s \le h \le H$)
es $\Phi_{h-s} B_0$, con matrices de media móvil de Wold $\Phi_0 = I_n$ y
$\Phi_k = \sum_{j=1}^{\min(k, p)} \Phi_{k-j} A_j$.

### 1.1 Restricciones exactas e inversión de norma mínima

Las filas de $S \in \mathbb{R}^{k \times nH}$ pueden seleccionar una coordenada o combinar varias fechas y variables mediante ponderaciones. Las condiciones $S y = f$ implican

$$R \varepsilon = r, \qquad R := S M, \quad r := f - S \mu$$

Al particionar las perturbaciones futuras en trayectorias fijadas $P$, choques
impulsores libres $F$ y choques no impulsores $N$, se obtiene
$R_F \varepsilon_F = \tilde{r}$ con $\tilde{r} = r - R_P \bar{\varepsilon}_P$.
Cuando $R_F$ tiene rango de fila completo, la esperanza condicional de norma
mínima de las perturbaciones es (Waggoner y Zha, 1999):

$$\varepsilon_F^* = R_F'(R_F R_F')^{-1} \tilde{r}, \qquad \varepsilon_N^* = 0$$

y la trayectoria media condicional es $\mathbb{E}[y \mid S y = f] = \mu + M \varepsilon^*$.

### 1.2 Covarianza condicional y choques impulsores frente a no impulsores

- **Todos los choques libres (`free_shocks=None`):** la covarianza condicional
  coincide con el complemento de Schur gaussiano exacto:
  $$\operatorname{Cov}(y \mid S y = f) = M \big(I_{nH} - R'(RR')^{-1} R\big) M'$$
  que es invariante ante rotaciones ortogonales $B_0 \mapsto B_0 Q$.
- **Subconjunto de choques impulsores (`free_shocks=...`):** bajo el enfoque de
  Antolín-Díaz, Petrella y Rubio-Ramírez (2021) (`non_driving="unconditional"`,
  por defecto), los choques no impulsores conservan su distribución
  incondicional $\mathcal{N}(0, I_N)$ mientras los choques impulsores se ajustan
  en $-R_F^+ R_N \varepsilon_N$ para mantener $S y = f$:
  $$\operatorname{Cov}(y \mid S y = f, \text{APR}) = M_F (I_F - R_F^+ R_F) M_F' + (M_N - M_F R_F^+ R_N)(M_N - M_F R_F^+ R_N)'$$
  Indique `non_driving="zero"` si desea fijar determinísticamente a cero
  también la varianza de los choques no impulsores.

### 1.3 Diagnósticos de plausibilidad / modestia

Para evaluar si un escenario exige perturbaciones históricamente extremas
(Leeper y Zha, 2003; Antolín-Díaz, Petrella y Rubio-Ramírez, 2021),
`ConditionalForecastResult.modesty` calcula:

- `kl_divergence`: la entropía relativa entre la distribución desplazada en
  media $\mathcal{N}(\varepsilon^*, I_{nH})$ y la distribución incondicional
  $\mathcal{N}(0, I_{nH})$:
  $$D_{\mathrm{KL}}\big(\mathcal{N}(\varepsilon^*, I_{nH}) \,\big\|\, \mathcal{N}(0, I_{nH})\big) = \frac{1}{2} \|\varepsilon^*\|_2^2$$
- `q`: la calibración binomial de Antolín-Díaz, Petrella y Rubio-Ramírez (2021)
  / McCulloch (1989) que iguala
  $D_{\mathrm{KL}}(\mathcal{B}(nH, 0.5) \parallel \mathcal{B}(nH, q)) = \mathrm{KL}$:
  $$q = \frac{1}{2}\left(1 + \sqrt{1 - \exp\!\left(-\frac{2 \, \mathrm{KL}}{n H}\right)}\right) \in [0.5, 1.0]$$
  donde $q = 0.5$ indica un escenario indistinguible del pronóstico
  incondicional y $q \to 1$ advierte de una secuencia de choques extrema.

### 1.4 Verificación de rango y factibilidad

Antes de invertir $R_F$, tanto `conditional_forecast` como
`structural_scenario` examinan los valores singulares de $R_F$ y el residuo de
proyección, y **nunca** recurren silenciosamente a mínimos cuadrados:

Una solución `exact` tiene rango fila completo. Una solución `rank_deficient` cumple restricciones redundantes y consistentes. En 7.0.0rc1, el resultado `infeasible` también cubre el caso en el que los choques permitidos pueden alcanzar la media objetivo pero no compensar cada realización de los demás choques. Consulte `condition_residual` para el error máximo en la media y `non_driving_residual` para la mayor carga residual de un choque no conductor de una desviación estándar. Ambos se expresan en las unidades originales de las restricciones.

Por ejemplo, dos restricciones que fijen la misma tasa en 1 % y 2 % son incompatibles, por grande que sea el choque necesario para alcanzar otra meta de PIB. Si las ecuaciones son consistentes, pero la aritmética de punto flotante no permite reproducir la trayectoria con la precisión requerida, el programa lanza `ValueError`.

---

## 2. Inicio rápido: pronósticos incondicionales y condicionales

```python
import numpy as np
import pandas as pd
from puremacro.var.estimate import estimate_var
from puremacro.var.scenario import (
    var_forecast,
    conditional_forecast,
    structural_scenario,
)

# 1. Simular un VAR(2) estacionario de 3 variables: PIB, inflación y tasa
rng = np.random.default_rng(42)
T, n = 220, 3
A1 = np.array([[0.55, 0.10, -0.08], [0.08, 0.50, -0.04], [0.12, 0.20, 0.60]])
A2 = np.array([[-0.10, 0.02, 0.01], [0.02, -0.08, -0.02], [-0.04, 0.03, 0.08]])
c = np.array([0.4, 0.2, 0.5])
Sigma = np.array([[0.8, 0.2, -0.1], [0.2, 0.5, 0.15], [-0.1, 0.15, 0.7]])
L = np.linalg.cholesky(Sigma)

Y = np.zeros((T, n))
for t in range(2, T):
    Y[t] = c + A1 @ Y[t - 1] + A2 @ Y[t - 2] + L @ rng.standard_normal(n)

df = pd.DataFrame(Y, columns=["gdp", "cpi", "rate"])
fit = estimate_var(df, p=2)

# 2. Pronóstico incondicional de referencia
unc = var_forecast(fit, df, horizon=6)
print(unc.round(3))

# 3. Pronóstico condicional: mantener la tasa en 2.0 durante 3 trimestres
cond = conditional_forecast(
    fit,
    df,
    horizon=6,
    conditions={("rate", 1): 2.0, ("rate", 2): 2.0, ("rate", 3): 2.0},
    bands=(0.68, 0.90),
)
print(cond.summary())
```

---

## 3. Escenarios estructurales con choques identificados

Para atribuir una trayectoria condicional exclusivamente a un subconjunto de
choques estructurales —o fijar trayectorias explícitas de choques— utilice
`structural_scenario`:

```python
# Matriz estructural de Cholesky (orden gdp -> cpi -> rate)
B0 = np.linalg.cholesky(fit.Sigma)

# Escenario A: alcanzar la senda de tasa únicamente mediante choques monetarios ("rate")
scen_mp = structural_scenario(
    fit,
    df,
    horizon=6,
    conditions={("rate", 1): 2.0, ("rate", 2): 2.0, ("rate", 3): 2.0},
    B0=B0,
    free_shocks=["rate"],
)
print("KL escenario monetario:", round(scen_mp.modesty["kl_divergence"], 4),
      "q APR:", round(scen_mp.modesty["q"], 4))

# Escenario B: combinar un choque monetario fijado de 1.5 d.e. en h=1 con meta de inflación
scen_combo = structural_scenario(
    fit,
    df,
    horizon=6,
    conditions={("cpi", 2): float(unc.loc[2, "cpi"] - 0.3)},
    B0=B0,
    free_shocks=["cpi", "gdp"],
    shock_paths={("rate", 1): 1.5},
)
tidy = scen_combo.to_frame()
print(tidy.head(6))
```

## 4. Condicionar el pronóstico a una media trimestral

En 7.0.0rc1, cada `LinearPathCondition` fija una suma ponderada de observaciones futuras. Puede combinarla con `conditions` tanto en `conditional_forecast` como en `structural_scenario`. Los pesos de signos opuestos definen diferenciales o variaciones entre fechas.

¿Cuánto habría cambiado el pronóstico de desempleo de diciembre de 2019 al conocer la tasa media de fondos federales de 2020 T2? Estimamos un VAR(6) hasta diciembre y usamos la media observada de abril a junio como información adicional. Las tasas se expresan en puntos porcentuales.

```python
from puremacro.datasets import load_macro_monthly
from puremacro.var import LinearPathCondition, conditional_forecast, fit_var

panel = load_macro_monthly()[["unemployment_rate", "fed_funds"]]
history = panel.loc["1985-01":"2019-12"]
model = fit_var(history, p=6)
target = panel.loc["2020-04":"2020-06", "fed_funds"].mean()
average = LinearPathCondition({("fed_funds", h): 1 / 3 for h in (4, 5, 6)}, target)
scenario = conditional_forecast(model, history, 6, linear_conditions=[average])

assert scenario.status == "exact"
assert np.isclose(scenario.conditional.loc[4:6, "fed_funds"].mean(), target)
print(scenario.unconditional.loc[6, "unemployment_rate"],
      scenario.conditional.loc[6, "unemployment_rate"],
      panel.loc["2020-06", "unemployment_rate"])
```

En los datos incluidos (420 meses de estimación), conocer la media trimestral de 0,06 % eleva el pronóstico de desempleo de junio de 3,80 % a 4,11 %. El valor observado fue 11,0 %. El VAR puede asignar tasas distintas a cada mes, incluso una tasa negativa en junio. El ejercicio utiliza datos revisados y una media conocida a posteriori. Para estimar el efecto causal de una intervención monetaria se necesitarían supuestos de identificación adicionales.
