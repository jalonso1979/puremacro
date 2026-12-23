> 🇬🇧 [English](../bayesian_lp.md) · 🇪🇸 Español

# Proyecciones Locales Bayesianas

`puremacro.lp.bayesian` implementa las **Proyecciones Locales Bayesianas (BLP)** desarrolladas por **Ferreira, Miranda-Agrippino y Ricco (2023/2025, *The Review of Economics and Statistics*)**.

Las proyecciones locales convencionales (Jordà 2005) estiman las funciones de respuesta al impulso directamente horizonte a horizonte sin imponer una ley de movimiento paramétrica de tipo VAR, lo que las hace robustas frente a errores de especificación dinámica. Sin embargo, en tamaños muestrales macroeconómicos habituales, las regresiones irrestrictas horizonte a horizonte presentan una elevada varianza muestral y oscilaciones erráticas en horizontes medianos y largos. Por el contrario, un modelo VAR iterado reduce sustancialmente la varianza al explotar restricciones entre ecuaciones, pero introduce sesgo si el proceso generador de datos real no coincide exactamente con un VAR de orden finito.

Las Proyecciones Locales Bayesianas tienden un puente entre ambos enfoques mediante una **distribución a priori conjugada informativa centrada en la proyección iterada de un VAR**:
- Cuando el parámetro de contracción $\lambda_h \to 0$, la media a posteriori converge a la **función de respuesta al impulso implícita del VAR**.
- Cuando $\lambda_h \to \infty$ (prior difusa), la estimación a posteriori reproduce exactamente la **proyección local MCO sin restricciones** (`puremacro.lp.lp_hac`).
- Con `prior_lambda="ml"` (valor por defecto), cada horizonte $h$ selecciona $\lambda_h$ de manera guiada por los datos maximizando la **verosimilitud marginal en forma cerrada** multiplicada por la hiperprior Gamma del artículo.

---

## 1. Especificación econométrica

Para cada horizonte $h \in \{0, 1, \dots, H\}$, la regresión directa de proyección local es

$$y_{t+h} - y_{t-1} = X_t' b_h + u_{t+h}^{(h)}, \qquad u_{t+h}^{(h)} \mid \sigma_h^2 \sim \mathcal{N}(0, \sigma_h^2),$$

donde $X_t = [1,\; x_t,\; x_{t-1}, y_{t-1}, w_{t-1},\; \dots,\; x_{t-p}, y_{t-p}, w_{t-p},\; w_t]'$ reúne la constante, el choque contemporáneo $x_t$, $p$ rezagos de $(x, y, w)$ y los controles contemporáneos $w_t$. El coeficiente de $x_t$ ($b_{h,1}$) corresponde a la respuesta al impulso $\beta_h$.

### Prior conjugada Normal–Inversa-Gamma

En cada horizonte $h$, los parámetros $(b_h, \sigma_h^2)$ reciben una distribución a priori conjugada Normal–Inversa-Gamma:

$$\sigma_h^2 \sim \mathcal{IG}\!\left(\frac{\underline{\nu}_h}{2},\; \frac{\underline{s}_h}{2}\right), \qquad b_h \mid \sigma_h^2 \sim \mathcal{N}\!\left(\underline{b}_h,\; \sigma_h^2 \lambda_h^2 \underline{\Omega}_h\right),$$

donde:
- $\underline{b}_h$ se obtiene iterando hacia adelante un VAR($p_{\text{var}}$) auxiliar en forma reducida sobre $[w_t', x_t, y_t]'$ (estimado en una submuestra inicial reservada cuando `training_fraction` es positiva, o en toda la muestra cuando `training_fraction=0.0`) y condicionando en $(w_t, x_t)$ bajo el orden recursivo $[w_t', x_t, y_t]'$.
- $\underline{\Omega}_h$ es una matriz diagonal tipo Minnesota invariante a escala, normalizada por las varianzas residuales de modelos AR($p_{\text{var}}$) univariantes con decaimiento cuadrático $1/\ell^2$ por rezago, de modo que reescalar $y \mapsto c \cdot y$ multiplica la FRI exactamente por $c$ manteniendo invariante el óptimo $\lambda_h$ de verosimilitud marginal.
- $\underline{\nu}_h = 4$ y $\underline{s}_h = (\underline{\nu}_h - 2)\hat{\sigma}_{h,\text{var}}^2$ igualan la varianza condicional del error de pronóstico a $h$ pasos implícita en el VAR.

### Verosimilitud marginal e inferencia a posteriori

Al integrar analíticamente $(b_h, \sigma_h^2)$ se obtiene la verosimilitud marginal exacta en forma de distribución $t$ multivariante:

$$Y_h \mid \lambda_h \sim t_{\underline{\nu}_h}\!\left(X_h \underline{b}_h,\;\; \frac{\underline{s}_h}{\underline{\nu}_h}\left(I_{T_h} + \lambda_h^2 X_h \underline{\Omega}_h X_h'\right)\right).$$

Con `prior_lambda="ml"`, `bayesian_lp` maximiza $\log p(Y_h \mid \lambda_h) + \log p(\lambda_h)$ por horizonte mediante una malla logarítmica en $[10^{-4}, 10^4]$ seguida de un refinamiento escalar acotado. La hiperprior $p(\lambda_h)$ es la densidad Gamma del artículo: moda 0.4 y una desviación estándar que crece según una curva logística desde cerca de 0.11 en $h=0$ hasta 0.5 en horizontes largos. La distribución a posteriori marginal de $b_h \mid Y_h$ es una $t$ multivariante con $\overline{\nu}_h = \underline{\nu}_h + T_h$ grados de libertad, lo que entrega medias, errores estándar e intervalos de credibilidad en forma cerrada sin necesidad de MCMC (con extracción opcional de simulaciones independientes mediante `n_draws > 0`).

### Qué hace que las bandas sean honestas

Tres decisiones del artículo evitan que las bandas de credibilidad sean demasiado estrechas. Son los valores por defecto cuando `prior_lambda="ml"`:

1. **Una submuestra inicial reservada.** El VAR de la prior se estima con el primer 20% de las observaciones (más si el VAR tiene muchos coeficientes) y la proyección local con el resto. Si ambos usaran la misma muestra, la media a priori ya ajustaría los datos con los que se contrasta, y la verosimilitud marginal empujaría $\lambda_h$ hacia cero. `training_fraction=0.0` todavía lo permite, con una advertencia.
2. **La hiperprior Gamma.** Mantiene $\lambda_h$ lejos de cero. Con `hyperprior="flat"` el máximo puede quedar en el borde de la malla, donde la banda casi no tiene ancho; en ese caso la función emite una advertencia y asigna `status="lambda_at_grid_edge"`.
3. **Una varianza a posteriori HAC.** Los residuos de una regresión a $h$ pasos están autocorrelacionados, algo que la distribución a posteriori conjugada ignora. `posterior_variance="hac"` suma sus autocovarianzas, con pesos de Bartlett, a la escala a posteriori $\overline{s}_h$ (ecuaciones 17-18 del artículo).

Con un `prior_lambda` numérico, los valores por defecto son la muestra completa y la varianza conjugada (`posterior_variance="nig"`), de modo que la banda está condicionada a la contracción que usted eligió; use `posterior_variance="hac"` para corregirla.

Comprobamos las bandas al 90% por defecto en 600 simulaciones por diseño de un VAR(2) bivariado con choque observado:

| Raíz mayor | $T$ | $h=0$ | $h=1$ | $h=4$ | $h=8$ | $h=12$ | $h=20$ |
|---|---|---|---|---|---|---|---|
| 0.80 | 200 | 0.90 | 0.93 | 0.97 | 0.99 | 1.00 | 1.00 |
| 0.80 | 400 | 0.90 | 0.94 | 0.98 | 0.99 | 1.00 | 1.00 |
| 0.98 | 200 | 0.89 | 0.92 | 0.97 | 0.97 | 0.93 | 0.83 |
| 0.98 | 400 | 0.90 | 0.95 | 0.99 | 1.00 | 0.98 | 0.95 |

Las bandas son conservadoras en horizontes medianos. Con datos muy persistentes todavía pueden quedarse cortas en horizontes largos, porque el VAR de la prior hereda el sesgo de muestra pequeña de los estimadores autorregresivos.

Hasta la versión 7.1.1 los valores por defecto eran la muestra completa, sin hiperprior y con la varianza conjugada, y las bandas resultaban cientos de veces más estrechas de lo debido. Para reproducir aquellos números, use `training_fraction=0.0, hyperprior="flat", posterior_variance="nig"`.

---

## 2. Ejemplo rápido de uso

```python
import numpy as np
import pandas as pd
from puremacro.lp.bayesian import bayesian_lp

# Datos sintéticos de un VAR(2) con una variable de control
rng = np.random.default_rng(42)
T = 180
w = np.zeros(T)
x = np.zeros(T)
y = np.zeros(T)
for t in range(2, T):
    w[t] = 0.4 * w[t - 1] + 0.5 * rng.standard_normal()
    x[t] = 0.3 * x[t - 1] + 0.2 * w[t] + 0.7 * rng.standard_normal()
    y[t] = 0.6 * y[t - 1] - 0.15 * y[t - 2] + 0.45 * x[t] + 0.2 * x[t - 1] + 0.4 * rng.standard_normal()

fechas = pd.date_range("1980-01-01", periods=T, freq="QS")
y_ser = pd.Series(y, index=fechas, name="producto")
x_ser = pd.Series(x, index=fechas, name="choque")
controles = pd.DataFrame({"inflacion": w}, index=fechas)

# BLP empírico-bayesiana con selección de lambda_h por verosimilitud marginal
res = bayesian_lp(
    y_ser,
    x_ser,
    horizons=12,
    lags=4,
    controls=controles,
    prior_lambda="ml",
    training_fraction=0.2,
    n_draws=500,
    seed=123,
)

print(res.summary())
print(res[["h", "beta", "se", "lo", "hi", "lambda", "var_irf"]].head())
```

---

## 3. Interpolación entre la prior VAR y LP MCO

Fijar `prior_lambda` permite interpolar suavemente entre la proyección implícita del VAR (`prior_lambda -> 0`) y la proyección local MCO sin restricciones (`prior_lambda -> inf`):

```python
from puremacro.lp import lp_hac

res_var = bayesian_lp(y_ser, x_ser, horizons=8, lags=2, controls=controles, prior_lambda=1e-6)
res_ols = bayesian_lp(y_ser, x_ser, horizons=8, lags=2, controls=controles, prior_lambda=1e8)
ref_jorda = lp_hac(pd.DataFrame({"y": y_ser, "x": x_ser, "w": w}, index=fechas), y="y", x="x", controls=["w"], horizons=range(9), n_lags=2)

print("Diferencia máx. frente a prior VAR (lambda=1e-6):", np.max(np.abs(res_var.point - res_var.var_irf)))
print("Diferencia máx. frente a LP MCO    (lambda=1e8) :", np.max(np.abs(res_ols.point - ref_jorda.point)))
```

---

## 4. Especificación de la API

```text
bayesian_lp(
    y,
    shock,
    *,
    horizons=20,
    lags=4,
    controls=None,
    prior_lambda="ml",
    var_prior_lags=None,
    training_fraction=None,
    n_draws=0,
    seed=0,
    alpha=0.10,
    n_lags=None,
    horizon=None,
    ci=None,
    allow_index_gaps=False,
    hyperprior="gamma",
    posterior_variance=None,
) -> BayesianLPResult
```

### Interfaz de resultados (`BayesianLPResult`)

`BayesianLPResult` hereda de `LPResult` (`pandas.DataFrame`) y expone:
- **Columnas**: `h`, `beta` (media a posteriori de la FRI), `se` (desviación estándar a posteriori), `lo`, `hi` (bandas de credibilidad marginales $t$ de Student), `lambda` ($\lambda_h$), `log_ml` ($\log p(Y_h \mid \lambda_h)$), `var_irf` (FRI a priori del VAR), `t`.
- **Atributos**: `status`, `lambda_h`, `log_ml` (total), `log_ml_by_horizon`, `var_irf`, `ols_beta`, `var_prior_lags`, `training_fraction`, `n_train`, `hyperprior`, `posterior_variance`, `n_obs`, `draws` (forma `(n_draws, H_num)` cuando `n_draws > 0`), `prior_by_horizon`, `var_coefs`.
- **Métodos**: `.summary()`, `.to_frame()`, `.plot()`, `.to_markdown()`, `.to_latex()`, `.to_typst()`.
