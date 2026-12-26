> 🇬🇧 [English](../dynare_posterior.md) · 🇪🇸 Español

# ¿Cuánto cambia la persistencia estimada de la inflación con la distribución a priori?

[Descargar el cuaderno](tutorials/dynare_posterior.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

El [ejercicio de máxima verosimilitud](dynare_estimation_workflow.md)
estima una persistencia trimestral de 0.878. ¿Cuánto cambia la estimación si
la media a priori es 0.60? ¿Pueden dos programas coincidir en la verosimilitud
marginal y compartir el mismo error de aproximación?

Instala esta versión de desarrollo con `python -m pip install -e .` en la
raíz del repositorio. Las celdas funcionan sin conexión. Solo necesitas
Octave y Dynare para repetir la comparación externa.

## 1. Asigna distribuciones a priori a tres magnitudes económicas

Usa la inflación trimestral observada del deflactor del PIB de EE. UU.,
medida como 100 veces la diferencia de logaritmos. Los datos proceden
de los [archivos de réplica de Smets y Wouters](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
Ajustamos una autorregresión a esa serie. La ecuación es
\(y_t=(1-\rho)\mu+\rho y_{t-1}+e_t\), con innovaciones gaussianas de
desviación estándar \(\sigma\). La muestra termina en 2004T4. Los momentos
a priori son supuestos elegidos para el ejercicio.

```python
import numpy as np
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
program = """var infl;
varexo e;
parameters rho mu;
rho=.55; mu=.7;
model(linear);
    infl=(1-rho)*mu + rho*infl(-1) + e;
end;
shocks;
    var e; stderr .4;
end;
varobs infl;
estimated_params;
    rho,.55,beta_pdf,.60,.15;
    mu,.7,normal_pdf,.70,.30;
    stderr e,.4,inv_gamma_pdf,.30,.15;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=1,first_obs=41,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=data)
assert report.exit_code == 0, report.summary()
print(report.statements[-1].effective_options)
```

Lee la línea de `rho` de izquierda a derecha. El optimizador empieza en
0.55. La distribución beta tiene media 0.60 y desviación estándar 0.15.
Si omites el valor inicial, el programa parte de la media a priori. Los
dos últimos números de cada fila son momentos de la cantidad nombrada.
En el caso de `stderr e` se refieren a \(\sigma\). La distribución gamma
inversa de tipo 1 implica que \(\sigma^2\) sigue una gamma inversa. La
densidad de \(\sigma\) incorpora el jacobiano \(2\sigma\).

La fila 41 de los datos corresponde a 1976T1. De las 116 filas seleccionadas,
cuatro actualizan el filtro inicializado en la distribución estacionaria.
El cálculo de la verosimilitud comienza en 1977T1. Tratamos esas primeras
cuatro observaciones como historia fija. Aplicamos la distribución a priori
declarada al producto de las 112 densidades condicionales restantes.

## 2. Separa el ajuste a las observaciones de la información a priori

```python
def estimate(source):
    model = load_mod(source, command_mode="ordered")
    return model.execute_mod_commands(ordered=True, data=data).estimation

fit = estimate(program)
print(fit.summary())
print(fit.curvature)
print(fit.metadata["score_rank"], fit.metadata["support_distance_sd"])
assert len(fit.log_scores) == 112
assert fit.log_joint > fit.initial_log_likelihood + fit.initial_log_prior
np.testing.assert_allclose(fit.log_joint, fit.log_scores.sum() + fit.log_prior)
np.testing.assert_allclose(fit.curvature @ fit.local_covariance, np.eye(3), atol=1e-9)
```

La moda de la persistencia se desplaza hacia 0.60 y queda en 0.853. En
ese punto el logaritmo de la verosimilitud es aproximadamente −12.5163.
Sumar el logaritmo de la densidad a priori, 1.3435, da −11.1728 para
el logaritmo de la densidad conjunta. Cada densidad a priori normalizada
entra una sola vez. Para obtener la densidad posterior todavía hace falta
normalizar la densidad conjunta.

La matriz hessiana \(H\) del negativo del logaritmo de la densidad conjunta
en la moda mide la curvatura local. `local_sd` es la raíz cuadrada del
elemento correspondiente de la diagonal de \(H^{-1}\). Describe la
aproximación gaussiana local. La aproximación de Laplace al logaritmo de la
verosimilitud marginal es

\[
\log p(y\mid\hat\theta)+\log p(\hat\theta)
+\frac{d}{2}\log(2\pi)-\frac{1}{2}\log\det H .
\]

| Cantidad | PureMacro | Dynare 7.2 en Octave 11.3 |
| --- | ---: | ---: |
| Persistencia | 0.853196 | 0.853200 |
| Media trimestral | 0.780208 | 0.780219 |
| Desviación estándar de la innovación | 0.268440 | 0.268443 |
| Logaritmo de la densidad conjunta | −11.172765 | −11.172765 |
| Logaritmo de la verosimilitud marginal por Laplace | −17.615136 | −17.615086 |

La diferencia entre programas en la última fila es de unos 0.00005 puntos
logarítmicos. Las tolerancias de optimización y el cálculo numérico de las
hessianas pueden afectar los últimos dígitos. Ambos programas utilizan la
misma aproximación local.

## 3. Mide el error de aproximación

En este modelo podemos integrar la verosimilitud de otra manera. Para cada
\((\rho,\mu)\), llama \(Q\) a la suma de cuadrados de los residuos de los
\(n\) trimestres que entran en la verosimilitud. Si la distribución a priori
de \(\sigma^2\) tiene parámetro de forma \(\nu/2\) y escala \(s/2\), al
integrar respecto de ella obtenemos

\[
p(y\mid\rho,\mu)=
\frac{\Gamma((\nu+n)/2)}{\Gamma(\nu/2)}
\frac{s^{\nu/2}}{\pi^{n/2}(s+Q)^{(\nu+n)/2}}.
\]

Usa los dos momentos a priori para recuperar \(s,\nu\). El último paso
promedia esta expresión con respecto a las distribuciones beta y normal
mediante integración numérica determinista. Los nodos representan valores
de los parámetros. Las observaciones permanecen fijas.

```python
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, roots_hermitenorm, roots_jacobi

y = fit.observations.infl.to_numpy()
n = len(y) - 4
second = .30**2 + .15**2

def gap(v):
    return (.5*np.log((v-2)*second/2) + gammaln((v-1)/2)
            - gammaln(v/2) - np.log(.30))

nu = brentq(gap, 2.001, 20)
s = (nu-2)*second
k = .60*.40/.15**2 - 1
a, b = .60*k, .40*k

def integrated(order):
    r, wr = roots_jacobi(order, b-1, a-1)
    m, wm = roots_hermitenorm(order)
    rho, mu = (r[:, None]+1)/2, .70+.30*m
    residual = y[4:, None, None] - rho*y[3:-1, None, None] - (1-rho)*mu
    q = (residual**2).sum(axis=0)
    density = (gammaln((nu+n)/2) - gammaln(nu/2) - n*np.log(np.pi)/2
               + nu*np.log(s)/2 - (nu+n)*np.log(s+q)/2)
    weights = (wr/wr.sum())[:, None] * (wm/wm.sum())
    return logsumexp(density, b=weights)

reference = integrated(128)
np.testing.assert_allclose(integrated(96), reference, rtol=0, atol=1e-8)
print(reference, reference - fit.laplace_log_marginal_likelihood)
```

La integral da −17.584369. La aproximación de Laplace queda unos 0.031
puntos logarítmicos por debajo. Ese error supera ampliamente la diferencia
entre programas. La verificación aprovecha la forma particular de la
autorregresión. En un modelo DSGE más grande podría hacer falta otro método
de integración.

## 4. Cambia una distribución a priori e interpreta la comparación

```python
alternative = estimate(program.replace("rho,.55,beta_pdf,.60,.15;", "rho,beta_pdf,.80,.10;"))
print(alternative.estimates)
delta = alternative.laplace_log_marginal_likelihood - fit.laplace_log_marginal_likelihood
print(delta)
```

La persistencia se acerca a 0.873. El logaritmo de la verosimilitud marginal
sube cerca de 1.93 según la aproximación de Laplace. Ambas especificaciones
usan las mismas observaciones, unidades e historia. Probar otra distribución
a priori después de ver los datos convierte la comparación en un ejercicio
de sensibilidad. El código de cuadratura usa los momentos originales.
Recalcula los parámetros de la beta antes de comprobar la alternativa.

## 5. Interpreta las cadenas de la posterior

Conserva la ecuación de inflación y la serie observada. Cada una de las dos
cadenas intenta 120 propuestas de caminata aleatoria. Al descartar la primera
mitad quedan 60 extracciones por cadena. Este ejercicio corto permite examinar
los índices y los diagnósticos. Para sacar conclusiones sobre la persistencia de
la inflación hacen falta cadenas más largas.

```python
study = program.replace("estimation(", "set_dynare_seed(417);\nestimation(")
study = study.replace("mh_replic=0", "mh_replic=120,mh_nblocks=2,mh_drop=.5,mh_jscale=.85,forecast=4")
sample = estimate(study)
print(sample.chain_diagnostics)
print(sample.posterior_summary)
assert len(sample.posterior_draws) == 120
assert list(sample.posterior_draws.loc[1].index) == list(range(61, 121))
```

`sample.estimates` sigue mostrando la **moda**. El resumen combina las
extracciones conservadas de ambas cadenas, incluidas las repeticiones tras
rechazar una propuesta. Compara la desviación estándar posterior `sd` con
`mcse_mean`, el error estándar de Monte Carlo de la media estimada. Los
cuantiles `q025` y `q975` delimitan un intervalo del 95% con colas iguales.
Antes de usar las estimaciones, revisa las tasas de aceptación, el estadístico
`rhat` de cadenas divididas y rangos normalizados, el tamaño efectivo de la
muestra en el centro y en las colas y la trayectoria de cada cadena. Con una
sola cadena no puedes evaluar la concordancia entre cadenas. Una cadena muy
corta o constante puede dejar diagnósticos sin calcular. Ningún estadístico
aislado demuestra convergencia.

### ¿Cómo influye la incertidumbre sobre los parámetros?

La opción `forecast=4` se aplicó a cada extracción conservada. Verifica
el primer horizonte directamente con la ecuación de inflación.

```python
last = sample.observations.infl.iloc[-1]
draws = sample.posterior_draws
next_inflation = draws.mu + draws.rho * (last - draws.mu)
variance = (draws.SE_e ** 2).mean() + next_inflation.var(ddof=0)
np.testing.assert_allclose(sample.forecast_mean.loc[1, "infl"], next_inflation.mean())
np.testing.assert_allclose(sample.forecast_std.loc[1, "infl"] ** 2, variance)
print(sample.forecast_mean.join(sample.forecast_std.add_suffix("_sd")))
```

En cada extracción se fija el estado terminal y se integran los futuros
choques gaussianos de forma analítica. La varianza total suma el promedio
de las varianzas condicionales y la varianza de las medias condicionales.
El programa conserva los dos primeros momentos. Para obtener cuantiles de
la mezcla posterior haría falta un cálculo adicional.

Si solicitas `smoother` o `filtered_vars`, las trayectorias también promedian
las esperanzas condicionales de todas las extracciones conservadas. Con
`mh_replic=0` se evalúan en la moda. El campo `metadata["path_parameters"]`
identifica el caso. Las contribuciones a la log verosimilitud,
`forecasts` y `score_holdout` siguen evaluándose en la moda.
Revisa el [ejemplo con error de medición](dynare_estimation_workflow.md)
para interpretar las fechas y las bandas.

## 6. ¿Cambia la persistencia si observas directamente la productividad?

Ejecuta este ejemplo opcional desde la raíz del repositorio que contiene
`curso/`. Usa el archivo original de Dynare con su semilla y su ruta relativa
al CSV. Solo cambia la definición de una macro. La primera rama observa el
producto y la eficiencia de la inversión. La segunda sustituye el producto
por una medición directa de la productividad total de los factores. Las
[reglas para leer datos](dynare_estimation_workflow.md) se aplican a la
inspección y a la ejecución.

```text
from pathlib import Path
import puremacro as pm
from puremacro.dsge import inspect_mod

root = Path("curso")
source = root / "modelos/a4_estimacion_tecnologias.mod"
for settings in ({}, {"PTF_OBSERVADA": 1}):
    report = inspect_mod(source, ordered=True, data=root, defines=settings)
    assert report.exit_code == 0, report.summary()
    fit = pm.load(source, defines=settings).run(data=root).estimation
    print(fit.observations.columns, fit.metadata["source_hashes"])
    print(fit.chain_diagnostics)
    print(fit.posterior_summary.loc[["rho_a", "rho_q"]])
    print(fit.estimates["rho_q"], fit.laplace_log_marginal_likelihood)
```

La muestra abarca 288 trimestres de EE. UU., de 1948T1 a 2019T4. El programa
`curso/scripts/evidencia_rbc_a4.py` extrae con el filtro HP los ciclos del
logaritmo del PIB real por persona (`GDPC1/CNP16OV`), del negativo del logaritmo
del precio relativo de la inversión (`PERIC`) y del crecimiento acumulado
de la productividad de Fernald ajustada por utilización (`dtfp_util / 400`).
Las observaciones permanecen fijas. Las extracciones corresponden a los
parámetros del modelo y las desviaciones estándar de los choques.

Con 18 000 propuestas por cadena, dos cadenas y un descarte del 50%, una
ejecución de PureMacro dio medias posteriores de 0.842 y 0.967 para `rho_a`
y `rho_q` al observar el producto y de 0.690 y 0.874 al observar la
productividad. La elección de las mediciones cambia la persistencia atribuida
a ambos choques. Las estimaciones dependen de los datos, las distribuciones
a priori y el modelo. En la primera rama la moda de `rho_q` ronda 0.978.
Su cercanía a uno vuelve dudosa la aproximación gaussiana simétrica. El
muestreo respeta el soporte a priori y se omite la estimación de Laplace.

En una ejecución independiente con Dynare 7.2 y Octave 11.3 sobre los mismos
archivos, el logaritmo de la densidad conjunta en la moda difirió de PureMacro
en menos de 0.000011 en ambas ramas. La mayor diferencia entre las medias
posteriores fue de unas 0.067 desviaciones estándar posteriores de Dynare.
Difieren las secuencias aleatorias y los pasos del optimizador. Los valores de
referencia están en `tests/fixtures/dynare_technology_posterior.json`. Para
reproducirlos con el modelo original, usa una carpeta de salida nueva.

```bash
python tools/reference_validation/export_dynare_technology.py technology-review --dynare /path/to/dynare/matlab
```

## Alcance y diagnósticos

- Usa un modelo estacionario de primer orden declarado como `model(linear)`
  o `model`. Para ecuaciones no lineales elige entre
  [niveles y logaritmos](dynare_estimation_workflow.md). Usa una declaración `varobs` y un bloque
  `estimated_params` completo con distribuciones a priori propias e
  independientes. El comando final `estimation` acepta `mode_compute=8` con
  `cova_compute=1` para Nelder–Mead en niveles o `mode_compute=4` para
  `csminwel` con parámetros estandarizados por la distribución a priori.
  La opción 5 alterna pasos conjuntos basados en las derivadas por fecha
  con búsquedas unidimensionales y verifica por separado la curvatura
  posterior. Las opciones 4 y 5 suponen `cova_compute=1` si se omite. Son
  implementaciones de PureMacro. El valor predeterminado `mh_replic=0`
  devuelve la moda y la covarianza local sin extraer muestras.
- Un `mh_replic` positivo fija el número de propuestas por cadena. PureMacro
  usa por omisión `mh_nblocks=2`, descarta las primeras
  `floor(mh_drop * mh_replic)` de cada cadena con `mh_drop=0.5` y multiplica
  la covarianza local por el cuadrado de `mh_jscale`. La escala predeterminada
  es 2.38 dividido entre la raíz del número de parámetros estimados.
  Una única instrucción `set_dynare_seed` con un entero antes de la estimación
  elige secuencias independientes de NumPy (semilla cero por omisión).
  Las cadenas se ejecutan en serie desde perturbaciones admisibles de la
  moda con el doble de la desviación estándar de la propuesta. La escala
  permanece fija. Se rechazan propuestas inválidas. El límite es de 32
  millones de valores de parámetros entre todas las propuestas y cadenas.
  `nograph` y `nodisplay` son coherentes con la ejecución sin gráficos.
  `nodiagnostic` oculta las tablas de diagnóstico en el resumen. Siguen
  disponibles en el resultado.
- Se admiten `normal_pdf`, `beta_pdf`, `gamma_pdf`, `inv_gamma_pdf` e
  `inv_gamma1_pdf`. Al indicar `Inf` para la desviación estándar de la
  gamma inversa, los grados de libertad internos son dos. La búsqueda
  usa la media finita como escala numérica. Para comprobar la curvatura
  emplea escalas locales de una primera matriz hessiana. Los dos parámetros
  de forma de la beta y el de la gamma deben exceder uno para un estudio
  de moda interior. Con muestreo se permite una beta con un polo en la
  frontera. Se emite una advertencia y se omite la evidencia de Laplace. Las desviaciones estándar de los choques y del
  error de medición requieren soporte positivo. El cálculo conserva el
  soporte natural completo de cada distribución. Se rechazan las cotas
  explícitas, los desplazamientos, los parámetros de propuesta, las
  correlaciones y los bloques que mezclan filas con y sin distribución
  a priori. Cada modelo evaluado debe ser estacionario y tener matrices de
  covarianza de los errores de pronóstico no singulares. El método no
  corrige la masa a priori de modelos sin solución estacionaria.
- El programa exige curvatura positiva definida y bien condicionada después
  de reescalar la diagonal. Rechaza cambios relativos mayores a 0.001 en la
  curvatura al reducir a la mitad el paso numérico, una norma del gradiente
  ajustada por curvatura mayor a 0.0001 y, cuando solo se estima la moda,
  una frontera del soporte a menos de tres desviaciones estándar locales.
  Con muestreo, en este último caso se usa la curvatura solo para proponer
  movimientos y `laplace_log_marginal_likelihood` devuelve `None`.
  Los fallos quedan registrados en
  `ModExecutionError.results.invocations`. Estas comprobaciones no descartan
  modas múltiples. Una distribución a priori puede aportar curvatura incluso
  si las observaciones no identifican todos los parámetros. Revisa el rango
  de las derivadas de las contribuciones por fecha y varía los valores
  iniciales.

Para repetir la comparación con Dynare desde el repositorio, usa una carpeta
nueva e indica la ubicación de `dynare.m`. El exportador guarda los datos
históricos, el modelo, los resultados nativos, el registro de ejecución y un
resumen numérico.

```bash
python tools/reference_validation/export_dynare_posterior.py posterior-review --dynare /path/to/dynare/matlab
```
