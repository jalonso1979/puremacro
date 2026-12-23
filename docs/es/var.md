> 🇬🇧 [English](../var.md) · 🇪🇸 Español

# Modelos VAR y FAVAR

`puremacro.var` ajusta un modelo de vectores autorregresivos (VAR) en forma reducida y aborda la cuestión fundamental que la forma reducida no puede dilucidar por sí misma: *cuál* de las innovaciones correlacionadas corresponde a cada perturbación estructural.

Todos los esquemas de identificación en `puremacro.var.identify` parten de la misma forma reducida y se diferencian exclusivamente en las restricciones económicas supuestas — un ordenamiento recursivo, neutralidad de largo plazo, patrones de signo, un instrumento externo o cambios en la varianza residual. Esta intercambiabilidad de la API permite que la elección metodológica obedezca a fundamentos teóricos y no a dificultades de implementación.

Todo el código de esta página se ejecuta de forma estrictamente local y sin conexión a internet.

```python
from puremacro.var import lag_select
from puremacro.var.identify import cholesky

Y = ...                                   # ndarray (T, n), filas ordenadas temporalmente
p = lag_select(Y, maxlags=8, ic="bic")
res = cholesky(Y, p=p, horizon=20, n_boot=500, ci=0.9, seed=0)
print(res.summary())
res.irf_point[4, 1, 0]                    # respuesta de la variable 1 en h=4 al choque 0
```

## 1. La forma reducida

`fit_var(Y, p)` estima el modelo por MCO con constante. Devuelve una dataclass congelada `VarEstimateResult`:

| Atributo | Dimensión | Descripción |
|---|---|---|
| `A_list` | lista de `p` matrices `(n, n)` | Matrices de coeficientes $A_1 \dots A_p$ |
| `c` | `(n,)` | Vector de constantes |
| `Sigma` | `(n, n)` | Matriz de covarianzas residual con corrección por grados de libertad $T - p - 1 - np$ |
| `resid` | `(T - p, n)` | Residuos estimados de forma reducida |
| `X` | `(T - p, 1 + np)` | Matriz de diseño con la constante en la columna 0 |

`lag_select(Y, maxlags=8, ic="bic")` selecciona el número de retardos minimizando el criterio de información elegido (`"aic"`, `"hq"` o `"bic"`; cualquier otro nombre produce un error). El criterio usa la covarianza de máxima verosimilitud $\hat\Sigma_p = U'U/N$, no la `Sigma` corregida por grados de libertad, y evalúa todos los órdenes con las mismas $N = T - $`maxlags` observaciones, de modo que coincide con `VAR.select_order` de statsmodels para los órdenes de 1 a `maxlags` (statsmodels considera además el orden 0). Los datos faltantes producen un error y los órdenes que la muestra no permite estimar se descartan con un aviso. En muestras cortas conviene elegir `maxlags` con cuidado: cuando el orden más largo deja pocos grados de libertad residuales, los tres criterios lo eligen sea cual sea el orden verdadero. `lag_select` avisa si su elección deja menos de `3n` e indica un `maxlags` adecuado. `companion(A_list)` calcula la matriz compañera e `is_stable(A_list)` comprueba la condición de estabilidad $\max |\lambda_i| < 1$.

---

## 2. Esquemas de identificación estructural (`var.identify.*`)

### Cholesky (`cholesky` / `cholesky_svar`)
Identificación recursiva mediante factorización de Cholesky de la matriz de covarianzas: $\Sigma = B_0 B_0'$. Requiere justificar económicamente el ordenamiento causal contemporáneo de las variables:

```python
from puremacro.var.identify import cholesky_svar

res_chol = cholesky_svar(Y, p=2, horizon=20, n_boot=500, ci=0.90)
res_chol.plot(target_idx=0, shock_idx=0)
```

### Blanchard–Quah (`bq_svar`)
Identificación por restricciones de largo plazo (Blanchard y Quah 1989), imponiendo que perturbaciones transitorias (ej. choques de demanda) no tengan impacto acumulado sobre variables no estacionarias en el largo plazo (ej. PIB):
$$C(1) = (I - A_1 - \dots - A_p)^{-1} B_0$$
donde $C(1)$ se restringe a ser triangular inferior una vez que la variable `permanent_var_idx` se coloca primero.

**Qué respuestas se devuelven acumuladas depende de cómo entró cada columna, y lo indica `cumulate=`.** El VAR debe ser estacionario: una variable con raíz unitaria entra en primeras diferencias y una estacionaria puede entrar en niveles. Acumular a lo largo del horizonte la respuesta de una variable diferenciada da la respuesta de su nivel. Acumular una variable que ya está en niveles da la suma corrida de su respuesta, que converge a $((I - \sum A_i)^{-1} B_0)_{i\cdot}$ en lugar de volver a cero: un efecto permanente que la identificación descarta.

| especificación | columnas de `Y` | `cumulate` | `irf_point[h, i, j]` |
|---|---|---|---|
| Blanchard–Quah (1989) | `[100·Δlog PNB, tasa de desempleo]` | `[0]` | fila 0: % de desviación del nivel del PNB; fila 1: desviación de la tasa de desempleo, en puntos |
| Galí (1999), horas en diferencias | `[100·Δlog productividad, 100·Δlog horas]` | `True` (por defecto) | ambas filas: % de desviación del nivel |
| horas en niveles (la crítica CEV) | `[100·Δlog productividad, log horas]` | `[0]` | fila 1: desviación del log de las horas, sin acumular |
| respuestas brutas de las columnas tal como entraron | cualquiera | `False` | ninguna fila acumulada |

Blanchard y Quah definen $X = (\Delta Y, U)'$ con $Y$ el logaritmo del PNB y $U$ el *nivel* de la tasa de desempleo, y obtienen el efecto sobre el nivel de $Y$ tras $k$ periodos como la suma parcial de las respuestas de $\Delta Y$ (NBER WP 2737, 1988, p. 3); sus gráficas muestran el log del producto y la propia tasa de desempleo. Para su sistema:

```python
import numpy as np
from puremacro.var.identify import bq_svar

# pnb, desempleo: sus series trimestrales de PNB real y tasa de desempleo (%)
Y = np.column_stack([100 * np.diff(np.log(pnb)), desempleo[1:]])   # (Δ log PNB, U)
res = bq_svar(Y, p=4, horizon=40, permanent_var_idx=0, cumulate=[0])
res.irf_point[:, 0, 1]   # log PNB (%) tras el choque de demanda: vuelve a 0
res.irf_point[:, 1, 1]   # tasa de desempleo (puntos) tras el choque de demanda: vuelve a 0
```

`cumulate=True` es el valor por defecto y el comportamiento de todas las versiones anteriores (todas las filas acumuladas), correcto cuando todas las columnas están diferenciadas; es incorrecto para el propio sistema $(\Delta y, u)$ de BQ. Una lista de índices, o una máscara booleana de longitud `n`, acumula solo esas filas. La misma transformación se aplica a cada réplica bootstrap antes de tomar los percentiles, de modo que `irf_lower` e `irf_upper` son bandas del objeto pedido. No aplique `cumsum` de nuevo a una fila acumulada, ni `np.diff` a bandas acumuladas para recuperar una variable en niveles (la diferencia de dos cuantiles no es un cuantil): use `cumulate=`.

### Restricciones de signo (`sign_restrictions`)
Implementa el algoritmo de rotación ortogonal QR de Rubio-Ramírez, Waggoner y Zha (2010):

```python
from puremacro.var.identify import sign_restrictions

# Restricciones de signo por horizonte: {h: [signo por variable]}, con
# +1 (positivo), -1 (negativo) y 0 (sin restricción). Todas se refieren al
# choque de la columna 0; aquí, un choque de oferta: PIB sube, inflación baja
restricciones = {
    0: [+1, -1],   # en el impacto
    1: [+1, -1],   # un período después
}

res_signs = sign_restrictions(Y, restrictions=restricciones, p=2, horizon=20, n_draws=5000)
```

**Qué contiene la banda.** Cada extracción toma un VAR de la distribución a posteriori Normal–Wishart inversa y una rotación uniforme de Haar, de modo que la banda recoge la incertidumbre de estimación y la anchura del conjunto identificado (Uhlig 2005; Rubio-Ramírez, Waggoner y Zha 2010). Se estrecha al crecer la muestra, pero solo hasta el conjunto identificado. Con `bayes_draws=False` el VAR queda fijo en su estimación por MCO y solo se rota: el resultado son cuantiles *dentro del conjunto identificado estimado*, no una banda de confianza ni de credibilidad. Es casi igual de ancha con 80 observaciones que con 800 y, pasados los primeros horizontes, puede ser varias veces más estrecha que la banda a posteriori. `narrative_sign_svar` y `svar_sign_narrative` tienen la misma opción y el mismo valor por defecto.

En `svar_sign_narrative`, `alpha` es la probabilidad de *cada* cola: el valor por defecto, `alpha=0.16`, devuelve los percentiles 16 y 84, una banda del 68 %. `gk_lower` y `gk_upper` son la menor y la mayor respuesta entre las rotaciones de la estimación por MCO: una estimación del conjunto identificado, sin incertidumbre de estimación.

Para restricciones de signo combinadas con ceros en el impacto, utilice
`puremacro.var.identify.sign_zero(A_list, Sigma, ...)`. Recibe
`sign_constraints={(i, j): +1 o -1}` y `zero_constraints=[(i, j)]`; omita una
entrada para no restringirla. El valor cero en el diccionario de signos es
inválido. Solo admite restricciones contemporáneas y no utiliza `A_list`.

Cada columna se orienta una sola vez según todos sus signos; antes de declarar
éxito se comprueban todos los signos y ceros, la ortogonalidad y la covarianza.
La tolerancia de los ceros es relativa a la desviación estándar residual de cada
variable. Si no encuentra una solución devuelve `success=False`, `B0=None` y
`Q=None`. La proyección secuencial puede perder soluciones factibles: agotar los
sorteos no demuestra inviabilidad. Coordenadas, signos, número de sorteos o
covarianzas inválidos generan un error. Revise matrices aceptadas por versiones
anteriores cuando varios signos restringían la misma columna.

**`B0` es un punto del conjunto identificado, no una estimación.** La búsqueda
devuelve la primera rotación admisible y, con `rng=None`, parte siempre de la
misma semilla: las llamadas repetidas coinciden aunque nada fije la matriz. Otra
semilla da otra `B0` con la misma verosimilitud. Para presentar resultados use
`sign_zero_arrw` ([muestreador ARRW](var_arrw.md)), que extrae la forma reducida
y la rotación y devuelve respuestas con bandas.

Para cotas que no dependan de la a priori sobre las rotaciones y que incluyan
la incertidumbre de estimación, utilice `gk_robust_bands` o
`gk_robust_bands_from_gibbs` (Giacomini y Kitagawa 2021).

### SVAR con Proxy / Instrumentos externos (`proxy_svar`)
Identifica el choque estructural mediante una variable instrumental externa $z_t$ correlacionada con el choque de interés y ortogonal a las demás perturbaciones estructurales (Mertens y Ravn 2013, Stock y Watson 2018):

```python
from puremacro.var.identify import proxy_svar

res_proxy = proxy_svar(Y, p=2, instrument_series=z, horizon=20)
print("Estadístico F de primera etapa:", res_proxy.first_stage_F)
```

**Dé un calendario a las dos series.** Si `Y` es un DataFrame y el instrumento una Series, ambos con `DatetimeIndex` o `PeriodIndex`, se emparejan por fecha: el instrumento puede empezar antes o terminar después que los datos, las etiquetas de inicio y de fin de mes son equivalentes y los períodos sin valor cuentan como datos faltantes. Las etiquetas semanales o fiscales de un `PeriodIndex` se emparejan con las fechas que caen dentro de cada período, los datos diarios se emparejan por día y los datos con varias filas por día, por marca de tiempo. Las fechas trimestrales y anuales se interpretan como trimestres y años naturales; para períodos fiscales use un `PeriodIndex` como `Q-JAN`. Sin dos calendarios se emparejan por posición, y entonces el instrumento debe tener `T` valores (uno por fila) o `T − p` (uno por residuo); cualquier otra longitud produce un error. De lo contrario, un instrumento que termina después que los datos quedaría asociado a los meses equivocados y solo lo delataría un `first_stage_F` muy bajo. `n_proxy_obs` cuenta las fechas utilizadas. `Instrument.to_proxy_svar`, `svar_proxy` y `proxy_svar_ar_set` siguen la misma regla.

Las bandas de confianza emplean por defecto `bootstrap="mbb"`, el *moving-block bootstrap* centrado por posición dentro del bloque de Jentsch y Lunsford (2019, 2022) sobre pares conjuntos `(resid, z)` con longitud de bloque por defecto `block_size = min(max(1, T_eff - 1), max(1, int(5.03 * T_eff**0.25)))`. También admite `bootstrap="iid"` (remuestreo i.i.d. por pares, `block_size=1`) y `bootstrap="wild"` (que conserva el *wild bootstrap* de Rademacher heredado emitiendo un `UserWarning` por su inconsistencia para la covarianza conjunta `(u_t, z_t)` en SVAR con proxy). Los instrumentos disponibles solo en una submuestra rellenados con `NaN` se admiten de forma nativa: el VAR se estima con la muestra completa `T - p` y la covarianza con el instrumento y el estadístico $F$ de primera etapa utilizan las fechas válidas.

`puremacro.var.svar.svar_proxy` identifica el mismo choque, pero lo coloca en la columna `shocked_var` y añade conjuntos de Anderson–Rubin en el impacto. Acepta los mismos argumentos `bootstrap=` y `block_size=`, con el mismo valor por defecto, `"mbb"`; el nivel de la banda es `alpha` (`alpha=0.10` da una banda del 90 %).

### Máxima participación en la varianza y noticias (`identify_maxshare`)
Identifica choques que maximizan la contribución a la varianza del error de pronóstico de una variable objetivo en horizontes específicos (Barsky y Sims 2011, Francis et al. 2014).

### BVAR con a priori de Minnesota (`puremacro.var.bvar`)
Hay dos posteriores, y difieren en lo que puede hacer el factor de contracción cruzada λ₂. `minnesota_posterior` resuelve una regresión mixta de Theil–Goldberger por ecuación, de modo que respeta λ₂ (0,5 por defecto); devuelve solo la media posterior. `minnesota_gibbs`, `minnesota_optimal_lambda` y la verosimilitud marginal que usa este último emplean la a priori conjugada Normal–Wishart inversa, construida con las observaciones ficticias de Bańbura, Giannone y Reichlin (2010, ec. 5): primeros rezagos propios centrados en 1, desviación típica a priori $\lambda_1 \sigma_i / (k^{\lambda_3} \sigma_j)$. Su covarianza $\Psi \otimes \Omega_0$ da a todas las ecuaciones la misma forma a priori, así que solo admite λ₂ = 1: el artículo impone la a priori "bajo la condición de que ϑ = 1" (ECB WP 966, p. 11). Estas funciones usan λ₂ = 1 por defecto y, si se pide otro valor, emiten un aviso y usan 1; con λ₂ = 1 la media posterior exacta de Gibbs (`A_mean`) coincide con la de `minnesota_posterior`. En puremacro 4.3.0 y anteriores su bloque de observaciones ficticias centraba el primer rezago propio de todas las variables salvo la última en λ₂ (0,5 por defecto) en lugar de 1, de modo que la posterior dependía del orden de las columnas.

---

## 3. Inferencia y bandas de confianza bootstrap

`puremacro.var` proporciona cuatro algoritmos de remuestreo para construir bandas de confianza consistentes:

1. **Bootstrap residual estándar**: Remuestreo aleatorio con reemplazo de los residuos centrados.
2. **Wild Bootstrap**: Multiplica los residuos por perturbaciones Rademacher ($\pm 1$) o normales, preservando la heterocedasticidad condicional.
3. **Block Bootstrap**: Remuestreo de bloques temporales contiguos para preservar dependencia serial residual.
4. **Moving Block Bootstrap**: Remuestreo por bloques superpuestos.

**Datos persistentes: `bias_correct=True`.** Todas estas bandas son intervalos percentiles de coeficientes reestimados. MCO subestima las raíces autorregresivas altas y el bootstrap repite ese sesgo alrededor de una estimación que ya lo tiene, de modo que con tipos de interés, inflación o deuda la banda queda demasiado baja a partir de los primeros horizontes. Es una propiedad de los intervalos percentiles en muestras pequeñas (Kilian 1998), no de un esquema concreto. `cholesky_svar`, `proxy_svar` y `bootstrap_bands` aceptan `bias_correct=True`, que calcula el intervalo corregido de Kilian (1998); por defecto se mantiene el intervalo sin corregir.

```python
from puremacro.var.identify import cholesky_svar

res = cholesky_svar(Y, p=4, horizon=20, ci=0.9, bias_correct=True, n_pilot=500)
```

En 400 muestras simuladas de un VAR(2) bivariante con 200 observaciones, una banda nominal del 90 % cubrió la respuesta verdadera de la segunda variable con esta frecuencia:

| raíz mayor | `bias_correct` | `h = 4` | `h = 12` | `h = 20` |
|---|---|---|---|---|
| 0,98 | `False` | 0,87 | 0,50 | 0,39 |
| 0,98 | `True` | 0,89 | 0,87 | 0,89 |
| 0,80 | `False` | 0,88 | 0,74 | 0,77 |
| 0,80 | `True` | 0,90 | 0,91 | 0,92 |

`irf_point` es la estimación por MCO en ambos casos, así que en horizontes largos puede quedar cerca del borde inferior de la banda corregida.

`bootstrap_bands(..., band="sup-t")` devuelve bandas simultáneas (Montiel Olea y Plagborg-Møller 2019), $\hat\theta \pm c \cdot sd$, centradas en la estimación muestral. Su nivel es asintótico: con una raíz de 0,98, 200 observaciones y una banda nominal del 90 %, la trayectoria completa hasta `h = 20` quedó dentro entre el 64 % y el 76 % de las veces en una simulación, y entre el 85 % y el 88 % con `bias_correct=True`.

---

## 4. VAR aumentado con factores (FAVAR)

`puremacro.var.favar` aplica el marco de Bernanke, Boivin y Eliasz (2005) para incorporar información macroeconómica de cientos de series temporales en un sistema VAR compacto:

```python
from puremacro.var import favar

res_favar = favar(
    panel_macro,          # DataFrame (T, N) de series informativas
    tasa_politica,        # Serie (T,) de la variable de política
    n_factors=3,
    p=2,
    horizon=20,
    ci=0.90,
)
print(res_favar.summary())
res_favar.plot()
```
