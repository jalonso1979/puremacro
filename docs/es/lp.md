> 🇬🇧 [English](../lp.md) · 🇪🇸 Español

# Proyecciones Locales (LP)

Las Proyecciones Locales (Jordà 2005) estiman funciones de respuesta al impulso mediante una secuencia de regresiones directas e independientes para cada horizonte $h = 0, 1, \dots, H$:

$$y_{t+h} - y_{t-1} = \alpha_h + \beta_h x_t + \gamma_h' w_t + \sum_{l=1}^p \Gamma_{h,l} w_{t-l} + \varepsilon_{t+h}$$

donde $x_t$ representa el choque estructural o la variable de política, $w_t$ denota el vector de controles (que entran contemporáneamente y con $p$ retardos, junto con $p$ retardos de $y_t$ y $x_t$) y $\beta_h$ traza directamente el valor de la función de respuesta al impulso en el horizonte $h$.

A diferencia de los modelos VAR estructurales, que iteran hacia adelante un modelo lineal a un paso:
- **No acumulan errores de especificación** a través de los horizontes sucesivos.
- **Incorporan de forma natural no linealidades**, asimetrías y efectos dependientes del estado económico.
- **Permiten inferencia robusta y flexible** mediante errores estándar HAC de Newey-West o de Driscoll-Kraay sin requerir estacionariedad estricta de matrices compañeras.

En `puremacro 2.0`, todos los estimadores de proyecciones locales devuelven un objeto unificado **`LPResult`**, que opera como un DataFrame de Pandas a la vez que proporciona métodos integrados de graficación (`.plot()`) y exportación para publicaciones (`.to_latex()`, `.to_typst()`, `.to_markdown()`).

Los bloques de código de esta página se construyen unos sobre otros: ejecutados en orden, la página completa corre tal cual.

---

## 1. Inicio rápido: LP-HAC para series individuales

Para estimar respuestas al impulso con errores estándar de Newey-West consistentes ante heterocedasticidad y autocorrelación:

```python
import numpy as np
import pandas as pd
from puremacro.lp import lp_hac

# Conjunto de datos sintético: respuesta del producto ante un choque
rng = np.random.default_rng(42)
T = 200
shock = rng.standard_normal(T)
output = np.cumsum(0.6 * shock + 0.4 * rng.standard_normal(T))
df = pd.DataFrame({"gdp": output, "shock": shock})

# Estimar proyección local hasta el horizonte 12 con 4 retardos de control
res = lp_hac(df, y="gdp", x="shock", horizon=12, lags=4, ci=0.90)

# Resumen formateado (con indicadores de significancia)
print(res.summary())

# Inspeccionar estimaciones y errores estándar
print(res[["h", "beta", "se", "lo", "hi"]].head())

# Graficar la FRI con bandas de confianza en una línea
res.plot(title="Respuesta del PIB ante Choque Estructural")
```

### El objeto `LPResult`

| Propiedad / Método | Descripción |
|---|---|
| `res.point` | Estimaciones puntuales $\hat{\beta}_h$ como vector NumPy de forma `(H+1,)` |
| `res.se` | Errores estándar HAC $\hat{\text{se}}(\hat{\beta}_h)$ (todo NaN en estimadores que solo reportan bandas, como `lp_quantile`) |
| `res.ci_lower` | Cota inferior del intervalo de confianza al nivel especificado |
| `res.ci_upper` | Cota superior del intervalo de confianza |
| `res.t_stat` | $\hat{\beta}_h / \hat{\text{se}}$ (NaN donde no hay error estándar) |
| `res.horizons` | Arreglo de horizontes evaluados `[0, 1, ..., H]` |
| `res.labels` | `[]` para resultados de un solo coeficiente; `['H', 'L']` / `['pos', 'neg']` en resultados por régimen o signo |
| `res.attrs["specification"]` / `res.metadata` | Diccionario reconstruible con la procedencia completa de la especificación (variables, instrumentos, controles, rezagos, horizontes, estimando, núcleo/ancho de banda HAC, `N` y fechas muestrales por horizonte, y alertas de instrumentos débiles; se conserva al recortar el DataFrame) |
| `res.plot()` | Genera el gráfico de la FRI con bandas de confianza sombreadas (una línea y banda por régimen en resultados por régimen; una línea por cuantil en `lp_quantile`) |
| `res.summary()` | Resumen tabular autodescriptivo con metadatos de rezagos/controles/EE/muestra, indicadores de significancia (`***` p<0,01, `**` p<0,05, `*` p<0,10, con la misma distribución $t$ o normal que las bandas) y advertencia explícita al pie cuando `mop_f < mop_cv_10` o `first_stage_f < 10` |
| `res.to_markdown()` | Renderiza la tabla formateada para Quarto, GitHub o notas de investigación |
| `res.to_latex()` | Genera un entorno `\begin{tabular}` limpio para LaTeX |
| `res.to_typst()` | Genera un bloque `#table(...)` nativo para Typst |

En los resultados por régimen o signo (`lp_state_dep`, `lp_state_dep_iv`, `lp_asymmetric`, `lp_garch_state`) la tabla lleva un coeficiente por etiqueta (`beta_H`/`beta_L`, `beta_pos`/`beta_neg`) y `res.point`, `res.se`, `res.ci_lower`, `res.ci_upper` y `res.t_stat` devuelven un DataFrame indexado por `h` con una columna por etiqueta.

### Hasta dónde confiar en las bandas en horizontes largos

`lp_hac`, `lp_state_dep` y `lp_iv` presentan bandas de Newey-West con $h+1$ rezagos y valores críticos normales. Son asintóticas y, con series persistentes, resultan demasiado estrechas en horizontes largos. Proporción de 600 muestras simuladas de un VAR(2) bivariado, con choque observado, en que la banda nominal al 90% contiene la respuesta verdadera:

| Función | Raíz mayor | $T$ | $h=0$ | $h=1$ | $h=4$ | $h=8$ | $h=12$ | $h=20$ |
|---|---|---|---|---|---|---|---|---|
| `lp_hac` | 0.80 | 200 | 0.86 | 0.89 | 0.88 | 0.84 | 0.84 | 0.83 |
| `la_lp` | 0.80 | 200 | 0.87 | 0.88 | 0.89 | 0.87 | 0.88 | 0.88 |
| `lp_hac` | 0.98 | 200 | 0.85 | 0.86 | 0.85 | 0.79 | 0.74 | 0.66 |
| `la_lp` | 0.98 | 200 | 0.84 | 0.86 | 0.87 | 0.82 | 0.77 | 0.71 |
| `lp_hac` | 0.98 | 400 | 0.87 | 0.88 | 0.87 | 0.83 | 0.80 | 0.76 |
| `la_lp` | 0.98 | 400 | 0.87 | 0.86 | 0.89 | 0.86 | 0.83 | 0.81 |

`la_lp` agrega rezagos de las variables como controles y no necesita corrección HAC (Montiel Olea y Plagborg-Møller 2021); es la mejor opción para las respuestas de series persistentes más allá de unos pocos periodos. No elimina el sesgo de muestra pequeña de la estimación, así que lea con cautela un resultado marginal a dos o cinco años con cualquiera de las dos funciones. `lp_state_dep` se comportó como `lp_hac` en las mismas muestras.

---

## 2. Proyecciones locales con variables instrumentales (`lp_iv`)

Cuando la variable de intervención $x_t$ es endógena (por ejemplo, la tasa de interés de política monetaria reaccionando contemporáneamente al estado de la economía), el estimador de MCO sufre sesgo por variables omitidas.

`lp_iv` implementa mínimos cuadrados en dos etapas (MC2E / 2SLS) utilizando un instrumento externo $z_t$ (como sorpresas de alta frecuencia o registros narrativos):

$$\text{Etapa 1: } x_t = \pi_{0,h} + \pi_{1,h} z_t + \text{controles} + v_{t,h}$$
$$\text{Etapa 2: } y_{t+h} - y_{t-1} = \alpha_h + \beta_h \hat{x}_t + \text{controles} + \varepsilon_{t+h}$$

El bloque siguiente amplía primero el conjunto sintético con las columnas ilustrativas que usa el resto de la página (una tasa de política endógena movida por una sorpresa de alta frecuencia, dos controles, gasto público movido por un instrumento de noticias militares y una tasa de desempleo en porcentaje):

```python
from puremacro.lp import lp_iv

# Columnas ilustrativas para los ejemplos restantes (sintéticas, con la semilla anterior)
df["hf_monetary_surprise"] = rng.standard_normal(T)
df["fedfunds"] = 0.7 * df["hf_monetary_surprise"] + 0.5 * rng.standard_normal(T)
df["inflation"] = rng.standard_normal(T)
df["commodity_prices"] = rng.standard_normal(T)
df["military_news"] = rng.standard_normal(T)
df["gov_spending"] = 0.6 * df["military_news"] + 0.5 * rng.standard_normal(T)
df["unemployment_rate"] = 6.0 + 1.5 * rng.standard_normal(T)   # porcentaje

res_iv = lp_iv(
    df,
    y="gdp",
    x="fedfunds",
    z="hf_monetary_surprise",
    controls=["inflation", "commodity_prices"],
    horizon=16,
    lags=4,
    ci=0.90,
)

print("Estadísticos F de primera etapa:", res_iv["first_stage_f"].values)
res_iv.plot(title="LP-IV: Transmisión Monetaria vía Instrumento Externo")
```

### Diagnósticos de instrumentos débiles (3.4.0)

`z` admite una secuencia además de un nombre único, y cada fila de LP-IV incorpora ahora el **estadístico F efectivo de Montiel Olea y Pflueger (2013)** junto con sus valores críticos:

| Columna | Significado |
|---|---|
| `first_stage_f` | Con **un** instrumento, el cuadrado del estadístico t de la primera etapa (sin cambios respecto de la 3.3.0). Con **dos o más**, coincide con `mop_f`, porque un F de Wald conjunto y robusto es el único escalar razonable en ese caso |
| `mop_f` | El F efectivo de MOP, $\hat{\pi}' (Z'Z) \hat{\pi} \; / \; \operatorname{tr}\!\big((Z'Z)^{-1} \hat{\Omega}_{zz}\big)$, con el mismo ancho de banda Newey-West $L = h + 1$ que los errores HAC del horizonte |
| `mop_cv_10`, `mop_cv_20` | Valores críticos al nivel del 5 % para un sesgo de Nagar del 10 % y del 20 % en el peor de los casos |

Los valores críticos se calculan a partir de la forma cerrada de MOP en lugar de leerse de una tabla:

$$\text{cv}(K, \tau, \alpha) = \frac{\chi^2_{K, \, 1-\alpha}(K / \tau)}{K}$$

es decir, el cuantil $1 - \alpha$ de una $\chi^2$ no central con $K$ grados de libertad y parámetro de no centralidad $K / \tau$, dividido por $K$. Para un único instrumento con $\alpha = 0{,}05$ esto reproduce los valores publicados por MOP: **23,11** ($\tau = 10\%$) y **15,06** ($\tau = 20\%$), además de 37,42 al 5 % y 12,04 al 30 %:

```python
from puremacro.lp.iv import mop_critical_values   # no reexportado en puremacro.lp

mop_critical_values(1)                  # (23.10851121160664, 15.061552535779715)
mop_critical_values(1, tau=(0.05, 0.30))  # (37.417561545697716, 12.045036998377999)
mop_critical_values(2)                  # (19.294343449962533, 12.172075007359934)
```

Para $K \ge 2$ el valor crítico *completo* de MOP depende de los datos (sustituye $K$ por unos grados de libertad efectivos estimados a partir de la covarianza HAC de la primera etapa). Lo que reportan `mop_cv_10` y `mop_cv_20` es la reducción con $W = I$, exacta para $K = 1$ y punto de referencia en los demás casos.

### Conjuntos de confianza de Anderson-Rubin

`anderson_rubin=True` (alias `weak_iv_robust=True`) añade `ar_lo`, `ar_hi` y `ar_set_type`. El conjunto $\{\beta_0 : AR(\beta_0) \le \chi^2_{K,\,1-\alpha}\}$ se invierte **en forma cerrada** — el límite $AR(\pm\infty)$ determina si las colas quedan rechazadas, y los extremos son raíces de Brent de $AR - \text{cv}$ — en lugar de leerse sobre una malla fija, de modo que un intervalo alejado de la estimación puntual de MC2E no se trunca silenciosamente:

| `ar_set_type` | El conjunto es | Cómo leerlo |
|---|---|---|
| `bounded` | $[\,$`ar_lo`, `ar_hi`$\,]$ | el intervalo habitual; los instrumentos identifican $\beta$ |
| `unbounded_rays` | $(-\infty,$ `ar_hi`$\,] \cup [\,$`ar_lo`$, \infty)$, con `ar_lo` > `ar_hi` | identificación débil: no existe un intervalo acotado |
| `all_real` | $(-\infty, \infty)$; `ar_lo` = $-\infty$, `ar_hi` = $+\infty$ | los instrumentos no dicen nada sobre $\beta$ |
| `empty` | $\varnothing$; ambos extremos NaN | todo candidato queda rechazado: normalmente un modelo mal especificado o sobreidentificado |

```python
# Dos instrumentos para un regresor endógeno
df["hf_surprise_2"] = 0.4 * df["hf_monetary_surprise"] + 0.6 * rng.standard_normal(T)
df["fedfunds2"] = (0.5 * df["hf_monetary_surprise"] + 0.5 * df["hf_surprise_2"]
                   + 0.5 * rng.standard_normal(T))

res_weak = lp_iv(
    df,
    y="gdp",
    x="fedfunds2",
    z=["hf_monetary_surprise", "hf_surprise_2"],
    controls=["inflation"],
    horizon=4,
    lags=4,
    ci=0.90,
    weak_iv_robust=True,
)

print(res_weak[["h", "beta", "mop_f", "mop_cv_10", "ar_lo", "ar_hi", "ar_set_type"]].round(4))
#    h    beta     mop_f  mop_cv_10   ar_lo   ar_hi ar_set_type
# h
# 0  0  0.0115  238.0877    19.2943 -0.0967  0.1123     bounded
# 1  1  0.1049  229.4756    19.2943 -0.0479  0.2764     bounded
# 2  2  0.1415  228.8576    19.2943 -0.0408  0.3303     bounded
# 3  3  0.0729  228.2393    19.2943 -0.1292  0.2407     bounded
# 4  4  0.0952  233.6795    19.2943 -0.1213  0.2832     bounded
```

La versión con aumento de rezagos es la misma superficie bajo otro estimador de varianza. `la_lp` incorporó `z=`, `anderson_rubin=` y `weak_iv_robust=`, y `la_lp_iv` es la grafía «con instrumento primero» del mismo estimador (`res.method == "la_lp_iv"`); ambos se exportan desde `puremacro.lp`:

```python
from puremacro.lp import la_lp_iv

res_la = la_lp_iv(
    df, y="gdp", x="fedfunds", z="hf_monetary_surprise",
    horizon=4, lags=4, ci=0.90, weak_iv_robust=True,
)
```

El aumento de rezagos (Montiel Olea y Plagborg-Møller 2021, *Econometrica* 89(4), 1789–1823) controla por un rezago más de cada serie de los que necesita la proyección local sin aumentar. Así, los *scores* de la regresión no están serialmente correlacionados, y el error estándar simple **de Eicker-Huber-White (HC0)** es válido en todos los horizontes, uniformemente en la persistencia de los datos (su §2.1 y su Proposición 1). MOPM lo demuestran para proyecciones locales por MCO. `la_lp_iv` lo traslada a LP-IV y emplea White — no HAC — en todas partes: en la segunda etapa, en `mop_f` y en el conjunto AR (`lags = 0` es el caso Bartlett de cero rezagos). Allí `first_stage_f` coincide con `mop_f` sea cual sea el número de instrumentos.

**Número de rezagos.** `la_lp` y `la_lp_iv` incluyen `p_aug = n_lags + extra_lags` rezagos de `x` e `y`, y `control_lags` rezagos de cada control (por defecto `p_aug`), con el mismo `p_aug` en todos los horizontes. El valor por defecto `extra_lags=1` es el único rezago adicional de MOPM. En un VAR(p), su proyección local controla por p rezagos de todas las series, uno más que los p − 1 rezagos que necesita la representación de la proyección local (§4.1, p. 20). Por eso `n_lags = p − 1` reproduce exactamente su especificación. Un `n_lags` mayor es la elección conservadora, y MOPM señalan que no tiene coste de eficiencia asintótica (§6, p. 28). Ninguna fuente recomienda `p + h` rezagos. La especificación de rezagos queda registrada en el resultado:

```python
from puremacro.lp import la_lp

res_ols = la_lp(df, y="gdp", x="fedfunds", horizon=8, lags=4, ci=0.90)
print(res_ols.attrs["extra_lags"], res_ols.attrs["p_aug"])
# 1 5
```

> **Cambio posterior a 4.3.0.** Antes, el valor por defecto era `extra_lags = max(horizons)` rezagos en todos los horizontes. Por eso la estimación en un `h` dado dependía del mayor horizonte solicitado, `horizons=[0]` no recibía ningún aumento y los controles recibían solo `n_lags` rezagos. Para reproducir exactamente los resultados anteriores, pase `extra_lags=max(horizons), control_lags=n_lags`.

> **No se admite agrupamiento (*clustering*).** Ni `lp_iv` ni `la_lp_iv` aceptan un argumento `cluster=`, y ningún estadístico de instrumentos débiles de esta página es robusto a agrupamiento: la varianza es Newey-West HAC en `lp_iv` y White en `la_lp_iv`. La inferencia de panel robusta a agrupamiento reside en `panel_lp` / `panel_lp_dk` (§ Proyecciones locales para paneles), que **no** calculan `mop_f` ni conjuntos AR. Las funciones `olea_pflueger_f`, `anderson_rubin_test` y `msw_bands` de `puremacro.inference.weak_iv` aceptan `lags=` (Bartlett-HAC, idéntico a `lp_iv` cuando `lags=h+1`), `olea_pflueger_f` acepta además `controls=` y `cluster=`, e `instrument_influence` diagnostica si unas pocas observaciones dominan la variación de primera etapa $\sum \tilde{z}_t^2$.


---

## 3. Proyecciones locales dependientes del estado (`lp_state_dep`)

La transmisión de la política económica puede variar según el régimen del ciclo (recesión frente a expansión):

$$y_{t+h} - y_{t-1} = \beta_h^H F(s_t) x_t + \beta_h^L (1 - F(s_t)) x_t + F(s_t)(\alpha_h^H + \Gamma_h^H w_t) + (1 - F(s_t))(\alpha_h^L + \Gamma_h^L w_t) + \varepsilon_{t+h}$$

donde $F(s_t) \in [0, 1]$ es el peso del régimen alto:

- **Umbral discreto (`transition="threshold"`)**: $F(s_t) = \mathbb{I}\{s_t > c\}$.
- **Transición suave (`transition="logistic"`, por defecto)**: $F(s_t) = \frac{1}{1 + \exp(-\gamma (s_t - c) / \sigma_s)}$, con $\sigma_s$ la desviación típica muestral del estado, de modo que $\gamma$ es la velocidad de transición en desviaciones típicas de $s_t$.

El corte $c$ es el argumento `threshold` **en la escala original de la variable de estado**: `threshold=6.5` sobre una tasa de desempleo en porcentaje significa 6,5 %. Por defecto (`threshold=None`) la partición se hace en la media muestral del estado. Un corte que deja todas las observaciones en un solo régimen lanza un `ValueError` que indica el rango del estado, en lugar de una regresión singular.

Por defecto (`interact="all"`) la constante y todos los controles —los rezagos de `x`, `y` y de cada control, y los controles contemporáneos, apilados en $w_t$— se interactúan con $F(s_t)$: cada régimen tiene su propio intercepto y sus propios coeficientes de control, como en Ramey y Zubairy (2018, ec. 2); con un umbral, las estimaciones puntuales coinciden con una regresión por régimen. `interact="intercept"` deja interceptos por régimen y controles comunes; `interact="none"` agrupa ambos, como hacía la función antes de esta opción, y sesga $\beta^H$ y $\beta^L$ cuando el nivel del resultado, la media del choque o la dinámica de los controles difieren entre regímenes ([issue #217](https://github.com/jalonso1979/puremacro/issues/217)). Cada fila trae además `diff_HL`, `se_diff_HL` y `p_diff_HL` (prueba HAC de $\beta^H = \beta^L$) y los tamaños efectivos `n_eff_H`, `n_eff_L`.

El estado entra por defecto tal como está fechado en `df` (`state_lag=0`): Ramey–Zubairy y Auerbach–Gorodnichenko lo fechan en $t-1$, así que pase `state_lag=1` (o una columna ya rezagada) para desplazar el estado un periodo antes de evaluar $F(s_{t-\text{state\_lag}})$. En `lp_state_dep_iv`, cada fila incluye además los estadísticos F condicionales de primera etapa de Sanderson y Windmeijer (2016) (`cond_f_H`, `cond_f_L`). Como los rezagos se construyen desplazando filas, para excluir un periodo ponga `x` (o el instrumento) en `NaN` en lugar de borrar las filas.

```python
from puremacro.lp import lp_state_dep

res_regime = lp_state_dep(
    df,
    y="gdp",
    x="gov_spending",
    state="unemployment_rate",   # state_var= es un alias
    threshold=6.5,               # 6,5 % de desempleo, escala original
    horizon=12,
    lags=4,
)
print(res_regime.summary())          # una fila por horizonte y régimen, con indicadores
print(res_regime.point.head())       # DataFrame con columnas H y L
res_regime.plot(title="Multiplicadores Fiscales según el Nivel de Desempleo")
```

---

## Multiplicadores acumulados (cumulative=True)

Ramey y Zubairy (2018) definen el multiplicador fiscal en el horizonte $h$ como una integral, $\sum_{j=0}^{h} y_{t+j} / \sum_{j=0}^{h} g_{t+j}$. Con `cumulative=True`, `lp_iv` y `lp_state_dep_iv` lo estiman en una sola llamada para toda la lista de horizontes. En el horizonte $h$ la variable de resultado es la suma de ventana $\sum_{j=0}^{h} (y_{t+j} - y_{t-1})$ y el regresor endógeno es la suma de ventana $\sum_{j=0}^{h} x_{t+j}$. El instrumento permanece fechado en $t$. El coeficiente es el multiplicador integral, y el resultado lleva `is_cumulative=True` y "(cumulative)" en la etiqueta del método. En $h=0$ el resultado es idéntico bit a bit al de `cumulative=False`.

El coeficiente coincide con la forma $\sum y_{t+j}$ de Ramey y Zubairy solo cuando $y_{t-1}$ está entre los controles, mediante `n_lags >= 1` o una columna de rezago explícita. Con `n_lags=0` y sin rezago de $y$, el estimando es distinto.

Para excluir un periodo (por ejemplo la Segunda Guerra Mundial, como hacen Ramey y Zubairy), fije $y$, $x$ y el instrumento en NaN en ese periodo, conserve las filas y reconstruya las columnas de controles ya rezagadas. No elimine filas: las sumas de ventana exigen un índice temporal regular, así que un índice de fechas o periodos irregular produce un error. Los índices que no son fechas ni periodos (por ejemplo enteros) no se verifican.

```python
from puremacro.examples.ramey_zubairy_2018_multipliers import RZ_CONTROLS, load_rz_data
from puremacro.lp import lp_iv, lp_state_dep_iv

rz = load_rz_data()
lin = lp_iv(rz, y="y", x="g", z="newsy", horizons=[7, 15], n_lags=0,
            controls=RZ_CONTROLS, cumulative=True)
st = lp_state_dep_iv(rz, y="y", x="g", z="newsy", state="slack_l", horizons=[7, 15],
                     n_lags=0, controls=RZ_CONTROLS, transition="threshold",
                     threshold=0.5, cumulative=True)
print(lin[["beta", "lo", "hi", "mop_f"]].round(2))
print(st[["beta_H", "beta_L", "first_stage_f_H", "first_stage_f_L", "p_diff_HL"]].round(2))
```

---

## 4. Proyecciones locales para paneles (`panel_lp`, `panel_lp_dk` y `panel_lp_iv`)

Estime proyecciones locales sobre paneles de datos con efectos fijos bidireccionales y errores estándar agrupados por unidad (`panel_lp`), robustos a correlación espacial y temporal mediante Driscoll y Kraay (1998) (`panel_lp_dk`, o `panel_lp(..., cov_type="driscoll-kraay")`), o MC2E/2SLS bidireccional exacto por horizonte (`panel_lp_iv`, con residuos estructurales 2SLS y errores estándar agrupados por entidad).

El panel puede ser un DataFrame **largo** cuyas columnas identifican la unidad y el periodo (`unit_col=` / `time_col=`), o un DataFrame ya indexado por un `MultiIndex` `(unidad, tiempo)` cuyos niveles se nombran con `entity_level=` / `time_level=`:

```python
from puremacro.lp import panel_lp, panel_lp_dk

# Panel largo: una fila por (country, quarter)
countries = [f"C{i}" for i in range(8)]
quarters = list(pd.period_range("2000Q1", periods=60, freq="Q"))
panel_df = pd.DataFrame({
    "country": np.repeat(countries, len(quarters)),
    "quarter": quarters * len(countries),
})
panel_df["monetary_shock"] = rng.standard_normal(len(panel_df))
panel_df["investment"] = -0.4 * panel_df["monetary_shock"] + rng.standard_normal(len(panel_df))

res_panel = panel_lp(
    panel_df,
    y="investment",
    x="monetary_shock",
    unit_col="country",
    time_col="quarter",
    horizon=12,
    cov_type="driscoll-kraay",
)
print(res_panel.summary())

# Mismas estimaciones con panel_lp_dk sobre un panel ya indexado por (country, quarter)
res_dk = panel_lp_dk(
    panel_df.set_index(["country", "quarter"]),
    y="investment", x="monetary_shock",
    entity_level="country", time_level="quarter",
    horizon=12,
)
assert np.allclose(res_panel.point, res_dk.point)
assert np.allclose(res_panel.se, res_dk.se)
```

### Orden de las filas y periodos ausentes

Todos los estimadores de panel ordenan el índice `(unidad, tiempo)` antes de aplicar los desplazamientos temporales, de modo que el orden de las filas no altera el resultado.

Los rezagos y los horizontes se miden en periodos, no en filas. Si a un país le falta 2003T2, se descartan las observaciones que necesitan ese trimestre, y el resultado es el mismo tanto si su fila no existe como si contiene `NaN`. Un periodo que ninguna unidad observa produce un error: agréguelo con valores `NaN` o use `allow_index_gaps=True` para contar filas. (`cce_panel_lp` rechaza los huecos en índices con fechas, salvo con `allow_index_gaps=True`. `lp_iv_lewbel`, `estimate_distributional_lp` y `spatial_lp` solo advierten.)

La comprobación reconoce fechas, periodos, números igualmente espaciados y códigos de calendario como 201012, 20101231 o 20104, también guardados como texto. En un panel de días hábiles, los feriados no cuentan como huecos. Las etiquetas que no contienen una fecha, como `ola 3`, se toman como consecutivas.

### Pocas unidades: corrección de muestra finita

Con un puñado de países, los errores agrupados sin corregir son demasiado pequeños. Por defecto, estos estimadores multiplican la varianza por un factor de muestra finita y usan valores críticos $t$:

| Errores | Factor de la varianza | $K$ cuenta | Grados de libertad de la $t$ |
|---|---|---|---|
| agrupados por unidad (`panel_lp`, `panel_lp_iv`, `cce_panel_lp`, `lp_did`) | $\frac{G}{G-1}\cdot\frac{N-1}{N-K}$ | pendientes, constante, efectos de periodo | $G-1$ |
| Driscoll-Kraay, Conley (`panel_lp_dk`, `panel_lp`) | $\frac{N}{N-K}$ | pendientes, efectos de unidad y de periodo | $T-1$ |
| Mean Group (`mean_group_panel_lp`, CCE-MG) | ninguno | | unidades $-\,1$ |

$G$ es el número de unidades, $T$ el de periodos y $N$ el de observaciones. La primera fila es la convención de `xtreg, fe vce(cluster)` de Stata, de `reghdfe` y de `fixest` de R; el factor de Driscoll-Kraay es el de `linearmodels`. `small_sample_correction=False` devuelve los errores sin corregir y los valores críticos normales de las versiones hasta la 7.1.1.

Hay tres estimadores de panel sin corregir: `lp_iv_lewbel`, `estimate_distributional_lp` y `spatial_lp` conservan los valores críticos normales, así que conviene leer sus bandas con cautela cuando hay pocas unidades o pocos periodos. `lp_panel_regime_interaction` aplica el factor $N/(N-K)$, pero sus valores críticos también son normales.

La corrección ayuda, pero no vuelve exactas las bandas. En 600 paneles simulados de 8 unidades y 60 trimestres, con una respuesta verdadera de $0.8^h$, las bandas nominales al 90% cubrieron:

| Bandas | $h=0$ | $h=2$ | $h=4$ | $h=8$ |
|---|---|---|---|---|
| agrupadas, corregidas | 0.91 | 0.86 | 0.82 | 0.78 |
| agrupadas, sin corregir | 0.82 | 0.76 | 0.70 | 0.66 |
| Driscoll-Kraay, corregidas | 0.91 | 0.85 | 0.82 | 0.77 |
| Driscoll-Kraay, sin corregir | 0.88 | 0.81 | 0.77 | 0.71 |

Lo que falta en los horizontes largos es sobre todo sesgo: en un panel corto, los efectos de unidad acercan a cero la respuesta estimada de una variable persistente. Más unidades no lo eliminan; solo lo hacen más periodos. En `lp_did` también importa el número de unidades tratadas: con 5 tratadas de un total de 10, las bandas nominales al 90% cubrieron 0.67 en $h=0$ y 0.72 en $h=3$ (0.57 y 0.61 sin la corrección). El ancho de banda del núcleo de Driscoll-Kraay se fija con `time_lags=`, y `result.metadata` registra el tipo de errores, el ancho de banda y el número de unidades, periodos y observaciones en cada horizonte.

### Efectos comunes correlacionados: agrupado (CCEP) frente a Mean Group (CCE-MG)

Cuando factores globales no observados $f_t$ afectan tanto al resultado como al choque, utilice `cce_panel_lp` (Pesaran, 2006), que amplía la proyección local con promedios transversales $\bar{z}_t$:

- **`estimator="pooled"` (predeterminado, CCEP)**: Estima MCO agrupado con efectos fijos por unidad ampliado con medias transversales contemporáneas $(\bar{y}_t, \bar{x}_t, \bar{w}_t)$ y errores estándar agrupados por entidad (`cov_type="cluster"`). Es adecuado bajo proyecciones homogéneas de cargas factoriales; `LPResult.metadata` registra `estimator="cce_panel_lp"`, `cce_estimator="cce_pooled"` y `factor_loadings="homogeneous"`.
- **`estimator="mean_group"` (Pesaran CCE-MG)** (o `from puremacro.lp.cce import cce_mg_panel_lp`): Estima regresiones LP individuales de serie temporal por unidad ampliadas con promedios transversales específicos del horizonte $(\overline{\Delta_h y_t}, \bar{x}_t, \bar{x}_{t-1}, \dots, \bar{w}_t, \dots)$, absorbiendo **cargas factoriales heterogéneas** $\lambda_i' f_t$ que sesgan CCEP cuando $\lambda_{y,i}$ se correlaciona con los regresores. Devuelve la pendiente media entre unidades y el error estándar no paramétrico de Pesaran (2006, ec. 56) (`cov_type="pesaran_mg"`), añade la columna `n_entities_used` y registra `estimator="cce_mean_group"`, `cce_estimator="cce_mean_group"` y `factor_loadings="heterogeneous"` en `LPResult.attrs["specification"]` / `LPResult.metadata`.
- **Suficiencia muestral y cronología**: Las unidades con menos de `min_obs` observaciones válidas (por defecto `max(10, k_regs + 2)`) o diseños con rango deficiente se excluyen con una advertencia explícita y se registran en `attrs["specification"]["excluded_entities_by_horizon"]` (sin descartes silenciosos). Como condicionar en $(\overline{\Delta_h y_t}, \bar{x}_t)$ vuelve algebraicamente idénticas las pendientes cuando $N \le 2$, CCE-MG exige al menos 3 entidades válidas por horizonte (lanzando `ValueError` en caso contrario). Ambos estimadores validan duplicados en el índice, valores no finitos y regularidad temporal salvo `allow_index_gaps=True`.

```python
from puremacro.lp import cce_panel_lp
from puremacro.lp.cce import cce_mg_panel_lp

# Panel con cargas factoriales heterogéneas correlacionadas lambda_i * f_t
n_u, n_t = 12, 40
f_common = np.cumsum(rng.normal(0.0, 0.5, size=n_t))
lam_x = np.linspace(0.4, 2.2, n_u)
lam_y = 2.0 * lam_x
cce_frames = []
for i in range(n_u):
    ex_i = rng.normal(0.0, 0.6, size=n_t)
    x_i = lam_x[i] * f_common + ex_i
    y_i = 0.5 * ex_i + lam_y[i] * f_common + rng.normal(0.0, 0.3, size=n_t)
    cce_frames.append(pd.DataFrame({
        "code": f"U{i:02d}",
        "date": pd.date_range("2010-01-01", periods=n_t, freq="QS"),
        "y": y_i,
        "x": x_i,
    }))
cce_panel = pd.concat(cce_frames, ignore_index=True).set_index(["code", "date"])

# CCE agrupado (cargas homogéneas) vs Pesaran (2006) CCE-MG (cargas heterogéneas)
res_ccep = cce_panel_lp(cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1)
res_ccemg = cce_panel_lp(
    cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1, estimator="mean_group"
)
res_ccemg_alias = cce_mg_panel_lp(cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1)
assert res_ccep.metadata["cce_estimator"] == "cce_pooled"
assert res_ccemg.metadata["factor_loadings"] == "heterogeneous"
assert np.allclose(res_ccemg["beta"], res_ccemg_alias["beta"])
```

---

## 5. Firmas estandarizadas y alias de parámetros

Todos los estimadores exportados por `puremacro.lp` (incluidos `lp_state_dep` y `lp_did`) aceptan los argumentos modernos siguientes, solo por palabra clave, además de los nombres heredados:

| Parámetro moderno | Alias heredado | Valor por defecto | Descripción |
|---|---|---|---|
| `lags` | `n_lags` | `2` — salvo `la_lp` y `smooth_lp` (`4`) y `lp_did` (`0`) | Número de retardos de control incluidos en la proyección (en `lp_did`: variaciones retardadas del resultado $\Delta y_{i,t-k}$ añadidas como controles) |
| `horizon` | `horizons` | `20`, es decir $h = 0 \dots 20$ — salvo `lp_iv_lewbel` y `lp_did` (`12`) | Horizonte máximo de proyección (calcula $h = 0 \dots H$) |
| `ci` | `alpha` | `0.90` — salvo `smooth_lp` (`0.95`) | Cobertura del intervalo de confianza (p. ej. `ci=0.95` $\leftrightarrow$ `alpha=0.05`) |

`ci` y `alpha` deben ser probabilidades en $(0, 1)$: pasar un porcentaje por error (`ci=90`) o `alpha=1.5` lanza un `ValueError` en lugar de producir bandas NaN en silencio. Pasar simultáneamente un parámetro canónico y su alias con valores distintos (por ejemplo `n_lags=4, lags=1` o `alpha=0.05, ci=0.90`) lanza `ValueError` en lugar de sobrescribir uno en silencio. `lp_state_dep` acepta además `state_var=` como alias de `state=`.

### Contratos de índice cronológico y procedencia de especificación

Cuando `df` (o una `Series`) tiene un `DatetimeIndex` o `PeriodIndex`, `lp_hac`, `lp_iv`, `estimate_distributional_lp` y `estimate_quantile_lp` verifican la regularidad cronológica antes de desplazar filas:

- **Fechas duplicadas, desordenadas o invertidas** lanzan `ValueError` de inmediato (sugiriendo `df = df.sort_index()`).
- **Saltos temporales (huecos)** lanzan `ValueError` por defecto para evitar que `.shift(-h)` y `.shift(lag)` crucen trimestres o meses omitidos en silencio. Para excluir un episodio, fije las series en `NaN` conservando las filas, o pase `allow_index_gaps=True` en `lp_hac` / `lp_iv` no acumulados únicamente cuando las columnas rezagadas/adelantadas ya hayan sido preconstruidas (`cumulative=True` exige siempre espaciado sin huecos).
- **Valores `±np.inf`** lanzan `ValueError` indicando la columna y la fecha afectadas; `NaN` sigue representando observaciones faltantes omitidas por horizonte.

```python
# Inspeccionar la procedencia completa de la especificación en LPResult
spec = res.attrs["specification"]
assert spec["estimator"] == "lp_hac"
assert spec["n_lags"] == 4 and spec["bandwidth_rule"] == "h + 1"
```
