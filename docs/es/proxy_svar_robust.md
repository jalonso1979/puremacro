> 🇬🇧 [English](../proxy_svar_robust.md) · 🇪🇸 Español

# Inferencia Proxy-SVAR Robusta a Instrumentos Débiles (`proxy_svar_ar_set`)

`puremacro.var.identify.proxy_robust.proxy_svar_ar_set` calcula conjuntos de confianza de Anderson–Rubin (AR) robustos a instrumentos débiles para funciones de impulso-respuesta (FIR) estructurales en modelos Proxy-SVAR, mediante la inversión cuadrática por el método delta de **Montiel Olea, Stock y Watson (2021, *Journal of Econometrics*)**.

Los intervalos bootstrap estándar o del método delta para SVAR con instrumentos externos fallan cuando el instrumento está débilmente correlacionado con el choque estructural objetivo: el estimador puntual queda sesgado hacia los cocientes de covarianza de MCO y las bandas normales o bootstrap sufren una subcobertura severa. El conjunto de confianza AR de Montiel Olea–Stock–Watson mantiene su cobertura nominal de manera uniforme tanto con instrumentos fuertes como con instrumentos débiles o irrelevantes.

---

## 1. Planteamiento Econométrico

Considérese un $\text{VAR}(p)$ en forma reducida con $n$ variables e intercepto:

$$Y_t = c + \sum_{\ell=1}^{p} A_\ell Y_{t-\ell} + u_t, \qquad \Gamma := \mathbb{E}[u_t z_t],$$

donde $z_t$ es un instrumento externo escalar correlacionado con el choque estructural de interés y ortogonal al resto de perturbaciones. Bajo la **normalización de efecto unitario** respecto a la variable $i_0 = \text{normalize\_var}$, la respuesta estructural de la variable $k = \text{target\_var}$ en el horizonte $h \ge 0$ ante un choque que eleva en una unidad a $i_0$ en el impacto es:

$$\lambda_{k,h} = \frac{e_k' C_h(A) \Gamma}{e_{i_0}' \Gamma},$$

donde $C_h(A)$ denota la matriz de media móvil de Wold de forma reducida en el horizonte $h$ ($C_0(A) = I_n$).

### Inversión Cuadrática de Anderson–Rubin

Contrastar $H_0: \lambda_{k,h} = \lambda$ equivale a contrastar la condición de momento:

$$m_{k,h}(A, \Gamma; \lambda) = e_k' C_h(A) \Gamma - \lambda (e_{i_0}' \Gamma) = 0.$$

A partir de la matriz de covarianzas HAC conjunta de Newey–West (o Eicker–Huber–White) $\hat{V}_\theta$ de $(\text{vec}(\hat{A})', \hat{\Gamma}')'$, el estadístico de Wald AR evaluado en $\lambda$ es:

$$\text{AR}_{k,h}(\lambda) = \frac{\big(\hat{d}_{1,h} - \lambda \hat{d}_0\big)^2}{\hat{v}_{11,h} - 2 \lambda \hat{v}_{10,h} + \lambda^2 \hat{v}_{00}},$$

donde $\hat{d}_{1,h} = e_k' C_h(\hat{A}) \hat{\Gamma}$, $\hat{d}_0 = e_{i_0}' \hat{\Gamma}$, y los términos $\hat{v}_{ij,h}$ provienen del gradiente analítico de $e_k' C_h(A) \Gamma$. Invertir $\text{AR}_{k,h}(\lambda) \le \chi^2_{1, \text{level}}$ conduce a la desigualdad cuadrática escalar:

$$a_h \lambda^2 + b_h \lambda + c_h \le 0,$$

cuyo conjunto solución en cada horizonte $h$ pertenece exactamente a una de cuatro geometrías:

| `set_type` | Condición | Geometría |
|---|---|---|
| `"bounded"` | $a_h > 0,\ \Delta_h \ge 0$ | Intervalo cerrado finito $[r_{\text{left}}, r_{\text{right}}]$ |
| `"union_of_rays"` | $a_h < 0,\ \Delta_h > 0$ (o $a_h = 0, b_h \neq 0$) | Unión no acotada $(-\infty, r_{\text{left}}] \cup [r_{\text{right}}, +\infty)$ |
| `"real_line"` | $a_h \le 0,\ \Delta_h \le 0$ ($b_h = 0, c_h \le 0$ si $a_h = 0$) | Toda la recta real $(-\infty, +\infty)$ |
| `"empty"` | $a_h > 0,\ \Delta_h < 0$ (o $a_h = b_h = 0, c_h > 0$) | Conjunto vacío $\emptyset$ |

En $h = 0$ con $k \neq i_0$, esta cuadrática coincide exactamente con el conjunto de Anderson–Rubin de IV exactamente identificado (`puremacro.lp.iv` / `puremacro.inference.weak_iv`) aplicado sobre la regresión de residuos de forma reducida.

---

## 2. Inicio Rápido Ejecutable (Sin Conexión)

El siguiente ejemplo compara las bandas normales del método delta frente a los conjuntos de confianza AR robustos con un instrumento fuerte y uno débil:

```python
import numpy as np
import pandas as pd
from puremacro.var.identify.proxy_robust import proxy_svar_ar_set

rng = np.random.default_rng(42)
T, p = 250, 1
A_true = np.array([[0.75, 0.10], [-0.10, 0.75]])
B_true = np.array([[1.0, 2.0], [0.8, -2.0]])

eps = rng.standard_normal((T + 50, 2))
u = eps @ B_true.T
Y = np.zeros((T + 50, 2))
for t in range(1, T + 50):
    Y[t] = A_true @ Y[t - 1] + u[t]
df = pd.DataFrame(Y[50:], columns=["tasa_politica", "producto"])

# Instrumento externo fuerte
z_strong = 1.5 * eps[50:, 0] + rng.standard_normal(T)
res_strong = proxy_svar_ar_set(
    df, z_strong, p=p, horizon=8, target_var=1, normalize_var=0, level=0.95
)
print(res_strong.summary())

# Instrumento externo débil (AR advierte identificación débil)
z_weak = 0.10 * eps[50:, 0] + rng.standard_normal(T)
res_weak = proxy_svar_ar_set(
    df, z_weak, p=p, horizon=8, target_var=1, normalize_var=0, level=0.95
)
print("F primera etapa (fuerte):", round(res_strong.first_stage_F, 2), "estado:", res_strong.status)
print("F primera etapa (débil) :", round(res_weak.first_stage_F, 2), "estado:", res_weak.status)
print(res_weak.to_frame(digits=3)[["h", "point", "dm_lower", "dm_upper", "set_type"]].head())
```

---

## 3. Referencia de API y `ProxyARSetResult`

```text
proxy_svar_ar_set(
    Y,
    z,
    p,
    *,
    horizon=20,
    target_var=0,
    normalize_var=0,
    level=0.95,
    hac="newey_west",
    bandwidth=None,
) -> ProxyARSetResult
```

### Parámetros Principales

| Parámetro | Descripción |
|---|---|
| `Y` | Arreglo o `DataFrame` `(T, n)` de series endógenas del VAR (solo valores finitos). |
| `z` | Instrumento externo (puede incluir `NaN` fuera de la ventana disponible). Una Series con fechas se empareja por fecha con un DataFrame `Y` con fechas; en otro caso la longitud debe ser `T` o `T - p`. |
| `p` | Orden de rezagos del VAR (`p >= 1`). |
| `horizon` | Horizonte máximo de la FIR `H >= 0` (devuelve `H + 1` horizontes `0..H`). |
| `target_var` | Índice `k` de la variable respuesta (`0 <= k < n`). |
| `normalize_var` | Índice `i0` de la variable de normalización en el denominador (`0 <= i0 < n`). |
| `level` | Nivel de confianza nominal en `(0, 1)` (por defecto `0.95`). |
| `hac` | `"newey_west"` (núcleo Bartlett HAC; por defecto) o `"ehw"` (Eicker–Huber–White con rezago 0). |
| `bandwidth` | Ancho de banda entero no negativo; `None` selecciona `min(T_z - 1, floor(4 * (T_eff / 100)^(2/9)))` para Newey–West y `0` para EHW. |

### Atributos y Métodos de `ProxyARSetResult`

| Miembro | Descripción |
|---|---|
| `point`, `se`, `dm_lower`, `dm_upper` | Estimaciones puntuales de efecto unitario, errores estándar HAC y bandas normales del método delta. |
| `ar_lower`, `ar_upper` | Cotas externas AR (`-inf`/`+inf` si no es acotado, `nan` si es vacío). |
| `endpoints`, `intervals` | Raíces cuadráticas ordenadas `(r_left, r_right)` e intervalos cerrados disjuntos por horizonte. |
| `set_type`, `status` | Clasificación por horizonte (`"bounded"`, `"union_of_rays"`, `"real_line"`, `"empty"`) y `status` global. |
| `a`, `b`, `c` | Coeficientes cuadráticos de $a_h \lambda^2 + b_h \lambda + c_h \le 0$. |
| `first_stage_F` | Estadístico $F$ efectivo de Olea–Pflueger (2013) sobre `normalize_var`. |
| `Gamma`, `A_list`, `vcov` | $\hat{\Gamma}$ estimado, matrices del VAR y covarianza HAC conjunta de $(\text{vec}(\hat{A}), \hat{\Gamma})$. |
| `.contains(h, val)`, `.ar_stat(h, val)` | Prueba de pertenencia al conjunto y evaluación del estadístico AR de Wald. |
| `.summary()`, `.to_frame()`, `.plot()` | Resumen textual, `DataFrame` ordenado y figura en escala de grises con importación perezosa. |
| `.to_markdown()`, `.to_latex()`, `.to_typst()` | Exportación de tablas listas para publicación. |

---

## Referencias

- Anderson, T.W. y Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. *Annals of Mathematical Statistics*, 20(1), 46–63.
- Montiel Olea, J.L., Stock, J.H. y Watson, M.W. (2021). Inference in structural vector autoregressions identified with an external instrument. *Journal of Econometrics*, 225(1), 74–97.
- Newey, W.K. y West, K.D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Olea, J.L.M. y Pflueger, C. (2013). A robust test for weak instruments. *Journal of Business & Economic Statistics*, 31(3), 358–369.
