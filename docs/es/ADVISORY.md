> 🇬🇧 [English](../ADVISORY.md) · 🇪🇸 Español

# Avisos de corrección

Se emite un aviso de corrección cuando una versión publicada de
puremacro devolvió un **número equivocado** — no un fallo, no una función
ausente, sino una respuesta bien formada y falsa. La distinción importa
porque un fallo se denuncia solo y un número equivocado no: acaba en un
cuadro, en una figura, en un dictamen.

Cada aviso nombra las versiones afectadas, la condición exacta bajo la
cual el error **se anula** (para que pueda descartar su propia estimación
sin volver a correrla) y qué hacer.

---

## 2026-12-22 — Correcciones en DSGE, programación dinámica, VAR, proyecciones locales y finanzas, corregidas en la próxima versión posterior a 7.1.1, versiones hasta 7.1.1

**Corregido en la próxima versión posterior a 7.1.1** (véase `CHANGELOG.md` para la lista
completa, los valores por defecto que cambian y la forma de recuperar cada cálculo anterior).
Los cuadros nombran las funciones que devolvieron un número incorrecto, o un intervalo
que no significaba lo que decía, junto con la condición que lo provocaba y la condición
bajo la cual un resultado anterior se sostiene. Las letras (a), (b) y (c) se refieren al
mismo caso en todas las columnas de una fila. Los tamaños de los errores provienen de
modelos de prueba y simulaciones, y serán distintos en otros modelos. Una fila que no
indica la primera versión se aplica a las versiones hasta 7.1.1.

Si usa solo unas cuantas funciones, busque sus nombres en esta página. Un resultado cuya
función no aparece, o que cumple la condición de la tercera columna, no tiene que
recalcularse por este aviso.

### Solución y momentos de modelos DSGE

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `solve(order=2)`, `solve(order=3)`, `solve_dynare_2nd_order`, `solve_dynare_3rd_order` y todo lo que se calcula con ellas | Variables medidas en unidades muy distintas que pertenecen al mismo bloque oscilatorio (raíces complejas), por ejemplo deuda en millones y una tasa de interés. Los términos de curvatura y las medias corregidas por riesgo eran incorrectos desde una razón entre unidades de alrededor de 1e3 en tercer orden y 1e4 en segundo orden. | Soluciones de primer orden y modelos cuyas variables tienen magnitudes parecidas. | Vuelva a resolver. Para comprobar un resultado en una versión anterior, reescale las variables a magnitudes parecidas y compare. |
| `load_mod` y `build_dynare`: niveles en unidades muy grandes | Un rezago que entra en un cociente, como `Y/Y(-1)`, se ignoraba cuando el nivel superaba alrededor de 1e10, y desde alrededor de 1e7 cuando el crecimiento tiene un coeficiente pequeño en su ecuación. | Niveles inferiores a alrededor de un millón. | Recalcule las respuestas y los momentos de tasas de crecimiento en modelos con niveles en moneda o en personas. Los solucionadores de noticias, OccBin y Ramsey no usan el nuevo escalamiento. |
| Estados estacionarios numéricos: `steady()`, `read_mod(...).steady()`, `find_steady_state`, `load_mod` con un archivo sin bloque `steady_state_model`, `build(..., guess=...)`, `build_dynare(..., guess=...)`, y un bloque `steady_state_model` o un valor de `steady_state=` incorrectos | Una ecuación con términos minúsculos, como una ecuación de Euler en `c^(-gamma)`, cumplía una tolerancia absoluta con un capital equivocado. Los términos son minúsculos cuando los niveles están en unidades grandes, y también con niveles de orden diez cuando la aversión al riesgo es alta: `c^(-gamma)` es 1e-12 con un consumo de 48 y gamma 7. En un modelo de crecimiento con un valor inicial hasta 30% alejado, `read_mod(...).steady()` daba un resultado incorrecto sin mensaje en la mayoría de los casos con capital superior a alrededor de 1e6 con gamma 2 y de 1e4 con gamma 4, y con un producto cercano a 1e9 con gamma 1. Con la utilidad marginal escrita como variable del modelo y un consumo de 48, era incorrecto en 2 de 150 casos con gamma 7 y en los 150 con gamma 10, con un capital de hasta 8 veces su valor. El tamaño a partir del cual ocurría depende de la función: `find_steady_state` daba un resultado incorrecto en hasta 4% de los casos con una utilidad marginal de 0.001, con un capital hasta 29% alejado de su valor; `steady()`, `load_mod` y `build_dynare`, en alrededor de 0.1% con 1e-4 y en más de 1% a partir de alrededor de 3e-6; `read_mod(...).steady()`, a partir de alrededor de 1e-8; `build`, que se detenía con un error en la mayoría de los casos por debajo de 1e-4, a partir de alrededor de 1e-9. | En el estado estacionario el menor término de las ecuaciones, que suele ser la utilidad marginal `c^(-gamma)`, es mayor que alrededor de 0.01. O bien el estado estacionario proviene de fórmulas exactas. | Vuelva a calcular el estado estacionario. Todas las funciones que buscan o comprueban un estado estacionario juzgan ahora cada ecuación por el tamaño de sus propios términos, y un error o un aviso lo indica cuando alguna no se cumple. |
| Órdenes 2 y 3 mediante comandos `.mod`, `LinearModel.stoch_simul` o `LinearModel.solve` | Modelos en los que un rezago entra solo de forma no lineal, como `z*w(-1)` o `v(-1)^2`. El término se omitía y sus medias, varianzas y respuestas eran cero. | Toda variable rezagada tiene además una primera derivada distinta de cero en el estado estacionario, o el modelo se resolvió directamente con `load_mod(order=2)` o `build_dynare(order=2)`. | Vuelva a ejecutar y compare los estados de la solución con las variables que aparecen con `(-1)`. |
| `load_mod`, `build_dynare` y `NonlinearModel.solve` con una lista `states=` explícita | Una variable rezagada que no estaba en la lista perdía su persistencia, sin ningún mensaje. | No se pasó `states=`, o la lista incluía todas las variables que entran con rezago. | Omita `states=` o complete la lista. La llamada nombra ahora en un aviso las variables que faltan. |
| Soluciones de segundo y tercer orden de archivos con adelantos no lineales de dos o más periodos | El archivo ejecuta además un comando de previsión perfecta o `simul`. Se perdía la varianza condicional del pago conjunto, de modo que las medias y los términos de riesgo eran incorrectos. La corrección de 7.1.1 no llegaba a estos archivos. | El archivo no tiene comandos deterministas, no tiene adelantos no lineales más allá de `(+1)`, o se resuelve en primer orden. | Vuelva a ejecutar la parte estocástica. Las trayectorias deterministas no cambian. |
| `theoretical_moments()`, `ergodic_moments()` y las tablas de momentos de `stoch_simul` | Estados en unidades muy distintas: tablas de tercer orden desde una razón de alrededor de 1e3, tablas de segundo orden con `pruning=True` desde alrededor de 1e5, y tablas de primer orden de modelos con diez o más estados cuyas unidades abarcan alrededor de 1e12. | Los estados tienen magnitudes parecidas, por ejemplo desviaciones logarítmicas. Las reglas de decisión y las simulaciones no tenían este defecto. | Recalcule las tablas. En una versión anterior, compárelas con una simulación larga de `simulate()`. |
| `theoretical_moments()`, `stoch_simul`, `ergodic_moments()` y las pérdidas no condicionales de reglas de política (`lq_commitment`, `discretionary_policy`); el inicio del filtro en `estimate_dsge`, en el suavizador y en los filtros de partículas | Modelos en los que dos estados siempre se mueven juntos y la regla tiene coeficientes grandes que se compensan, por ejemplo una cantidad de tierra y su valor como garantía. Con coeficientes de alrededor de 700, la varianza era incorrecta en el cuarto dígito, o en el tercero con una raíz de 0.98; con 7,000 podía ser la mitad de su valor, y con 70,000 era cercana a cero o negativa. Con coeficientes menores que 100 seguía siendo incorrecta, hasta en 20%, cuando una raíz era mayor que 0.999. En el modelo de Kiyotaki y Moore (1997) la varianza del multiplicador era 50.5 en lugar de 81.7, y su media en segundo orden era -150.5 en lugar de 0.28. SciPy mostraba el aviso "An ill-conditioned matrix detected" solo en algunos de estos casos. | Los coeficientes de `decision_rules()` son menores que alrededor de 100, a lo sumo una raíz de la solución tiene un módulo mayor que alrededor de 0.9 y ninguna tiene uno mayor que alrededor de 0.999 (`check()` muestra las raíces). Las reglas de decisión de primer orden y las respuestas al impulso no tenían este defecto. | Vuelva a calcular los momentos, las pérdidas o la estimación. En una versión anterior, compare las varianzas con una simulación larga de `simulate()`. Las medias en segundo orden pueden seguir siendo incorrectas, y un aviso indica ahora el tamaño del error. Las verosimilitudes siguen siendo imprecisas con coeficientes mayores que alrededor de 10,000: escriba el modelo con uno solo de los dos estados antes de estimarlo. |
| Soluciones de tercer orden de `load_mod(order=3)`, `build_dynare(order=3)`, `solve(order=3)`, `solve_third_order()` y `solve_dynare_3rd_order`, con sus `decision_rules()`, `irf`, `girf` y `simulate` | Los mismos modelos: dos estados siempre se mueven juntos y la regla tiene coeficientes grandes que se compensan. Los términos de tercer orden eran incorrectos sin ningún aviso: en el cuarto dígito con coeficientes de alrededor de 3,000, en 0.5% con 20,000 y en 4% con 40,000. En el modelo de Kiyotaki y Moore (1997), con coeficientes de 900,000, la tercera derivada de la tierra respecto al choque era 5.7e15 en lugar de 1.1e12. Los términos de primer y segundo orden eran correctos. | Los coeficientes de `decision_rules()` son menores que alrededor de 1,000; los términos de tercer orden son entonces correctos hasta el sexto dígito. | Vuelva a resolver el modelo. Los términos se calculan igual que antes, pero un aviso indica ahora el tamaño de su error, medido al resolver el modelo otra vez con el estado estacionario y las derivadas de las ecuaciones movidos en su último dígito. Si aparece, no use respuestas ni simulaciones de tercer orden de ese modelo: escríbalo con uno solo de los dos estados. |
| `check()` (`dsge.check` y el método de un modelo resuelto) | Modelos resueltos con `strict=False` en los que el número de raíces explosivas es correcto pero falla la condición de rango, por ejemplo una regla de política demasiado débil junto con un proceso de choques explosivo. El cuadro decía "unique stable equilibrium" aunque no había solución estable, o había varias. | El modelo se resolvió con el valor por defecto `strict=True`, que rechaza estos modelos, o `model.is_determinate`, que lee el resultado del solucionador, es verdadero. | Vuelva a ejecutar `check()`. Dynare señala los mismos modelos con "The rank condition is NOT verified". |
| `bayesian_irf()`, `prior_predictive()`, `check()` e `interactive_irf()` con un modelo resuelto con `qz_criterium=` | Una raíz entre uno y el valor que usted pasó. Estas funciones usaban su propio umbral, así que contaban la raíz como explosiva y dejaban fuera las extracciones que la tenían. En una prueba, `determinacy_rate` de `bayesian_irf()` era 0.33 en lugar de 1, y `check()` decía que el modelo no tiene solución estable. | No se pasó `qz_criterium=` a `load_mod`, `build_dynare` ni `solve`. | Vuelva a ejecutar. Estas funciones usan ahora el umbral del modelo. |
| `model.solution.residual` de un modelo de `load_mod` o `build_dynare`, y `diagnose_perturbation()` | El primero siempre era 0.0, cualquiera que fuera la precisión de la solución. Los residuos de la segunda cambiaban con las unidades del modelo. | Usted no usó estos números para juzgar una solución. | Vuelva a leerlos. |
| `gensys()` | (a) Un choque que mueve una raíz explosiva a la que no llegan los errores de expectativas: `eu` podía ser `(1, 1)`, con coeficientes de alrededor de 1e16. (b) Variables en unidades muy distintas, con cada ecuación en las unidades de su variable. Con unidades que difieren en un factor de alrededor de 1e6, un coeficiente podía ser la mitad de su valor aunque `eu` fuera `(1, 1)`: 0.5 en lugar de 1 en `x = 0.5*x(+1) + 0.4*z(+1) + e`, `z = 0.3*x(+1) + 0.5*z(+1) + e`. Con unidades de 1e3 y 1e-3, el mismo modelo, que tiene una sola solución estable, se señalaba como `(1, 0)`. | (a) Los elementos de `G` e `Impact` tienen tamaños habituales. (b) Las variables tienen magnitudes parecidas. `klein_solve`, `build` y `load_mod` no usan `gensys()`. | Vuelva a resolver. `eu = (0, 0)` indica ahora que no existe una solución estable, siempre que las unidades sean a lo sumo alrededor de 1e5 veces mayores o menores que unas comparables. |
| `ergodic_mean()`, `stochastic_steady_state()`, `risk_decomposition()` y `theoretical_moments(fevd_horizons=...)` con horizontes finitos, en soluciones de segundo y tercer orden | Modelos con raíz unitaria, como una tecnología que sigue un paseo aleatorio o un nivel de precios. Los niveles mostraban medias y varianzas del orden de 1e13 a 1e15, y las medias de las tasas de crecimiento podían ser incorrectas (0.036 en lugar de 0.625 en un ejemplo). | Todas las raíces de la transición de primer orden están dentro del círculo unitario. | Descarte las medias ajustadas por riesgo calculadas antes para modelos con raíz unitaria. Los niveles son ahora NaN, y las tasas de crecimiento y los cocientes constantes son exactos. Escriba en logaritmos las variables con tendencia: la diferencia logarítmica de una variable aproximada en niveles no es estacionaria más allá del primer orden. |
| `theoretical_moments().correlation`, la misma tabla de `stoch_simul`, y las correlaciones, la asimetría y la curtosis de `stoch_simul(periods=...)` | Variables que son constantes en el modelo. Sus correlaciones provenían del error de redondeo. (a) Un cociente cuyos términos se cancelan, como la participación del trabajo con tecnología Cobb-Douglas, en soluciones de segundo orden: 0.95 con el producto en un ejemplo. También una variable construida con una constante así, como el cuadrado de la brecha entre ese cociente y su valor, o esa brecha multiplicada por otra variable, con `pruning=True`: 0.02 con el producto y 0.13 con el capital en dos ejemplos. (b) Un proceso cuyo choque tiene `stderr 0` mientras otros choques están activos: cualquier valor hasta 1, en la mayoría de las calibraciones de un modelo neokeynesiano pequeño en segundo orden, en alrededor de la mitad en primer orden con `hp_filter` o `bandpass_filter`, y en unas cuantas en primer y tercer orden sin filtro. (c) La muestra simulada de una variable así: su asimetría y su curtosis eran error de redondeo en cualquier orden, y en primer orden la correlación de la participación del trabajo con el producto era 1.0 en un ejemplo. | La variable se mueve. Una constante muestra una desviación estándar de alrededor de 1e-16 o menor; la brecha entre dos variables que siempre son iguales puede mostrar 1e-8 de la desviación estándar de estas. | Ignore las correlaciones, la asimetría y la curtosis de esas variables. Ahora son NaN en cualquier orden y con filtros, y la desviación estándar de una variable a la que no llega ningún choque es exactamente cero. |
| Descomposiciones de varianza de una variable que no se mueve: `fevd`, `fevd_result`, `compute_fevd` y las tablas de `theoretical_moments()` y `stoch_simul` | El error de redondeo se presentaba como participaciones en la varianza. (a) Solo choques de varianza cero pueden mover la variable: 0 y 100%. (b) Un cociente cuyos términos se cancelan, como la participación del trabajo con tecnología Cobb-Douglas: 99.9 y 0.1% en un ejemplo. | La variable se mueve: su desviación estándar no es de alrededor de 1e-16 o menor. | Considere indefinidas esas filas. Ahora son NaN. |
| `girf()`, `irf()` y `stoch_simul(order=3).irfs` en soluciones de tercer orden | Respuestas posteriores al periodo de impacto de variables que se mueven sobre todo en tercer orden, como las primas de riesgo o por plazo. Estaban subestimadas, hasta alrededor de 60% en los ejemplos examinados. | Respuestas de primer y segundo orden, y el periodo de impacto en cualquier orden. | Recalcule. `future_shocks="zero"` en `girf()` o `irf()` reproduce los números anteriores. Dynare define de otro modo las respuestas de tercer orden y no coincide con ninguna de las dos versiones. |
| `stoch_simul` con `hp_filter` o `bandpass_filter` en orden 2 o 3 | Los momentos teóricos y simulados no se filtraban. Incluye un comando `stoch_simul(hp_filter=1600);` de un archivo `.mod` ejecutado con `ordered=True`, cuyo orden omitido es 2. También se ignoraba `simul_replic`. | `order=1`, o no se pidió ningún filtro. | Recalcule con `order=1`, o con `periods` mayor que cero para obtener momentos simulados filtrados. En un ejemplo RBC, la desviación estándar del producto sin filtrar era 1.96 veces la filtrada. |
| `theoretical_moments(hp_filter=...)`, `theoretical_moments(bandpass_filter=...)` y `stoch_simul` con estas opciones en primer orden | Modelos con raíces complejas persistentes. Los errores de los filtros HP y pasa-banda podían tener cualquier signo. Para un ciclo de 20 trimestres, la varianza HP era demasiado baja en 0.8% con módulo 0.98, 12% con 0.99, 40% con 0.995 y 73% con 0.998. Para un ciclo de 8 trimestres era 28% demasiado alta con 0.99. | Ninguna raíz compleja tiene un módulo superior a alrededor de 0.97. El modelo de Smets y Wouters no está afectado. | Recalcule los momentos filtrados, sobre todo si se usaron para igualar momentos de los datos. |
| Descomposición de varianza obtenida con `hp_filter` o `bandpass_filter` | La fila `Infinity` repartía la varianza sin filtrar. | El modelo tiene un solo choque, o no se usó ningún filtro. | Recalcule la tabla. El choque dominante puede cambiar. |
| Archivos sin varianza declarada para los choques: comandos `stoch_simul`, `calib_smoother` y `shock_decomposition`, y momentos, filtros u órdenes 2 y 3 en Python | Todos los choques tenían desviación estándar 1 sin que se avisara, así que las medias, las varianzas y las correcciones por riesgo tenían una escala arbitraria. | El archivo declara las varianzas, o se pasó `sigma=` o `shock_cov=`. Las respuestas de primer orden de `irf()` no cambian. | Declare las varianzas. Para conservar varianzas unitarias, pase `shock_cov=np.eye(n)` o `sigma=1.0`. |
| `sigma=` en `fevd`, `fevd_result`, `theoretical_moments`, `stoch_simul`, `shock_decomposition` o `execute_mod_commands` | (a) Un diccionario que nombra solo algunos choques: los demás recibían desviación estándar 1 en lugar de su valor declarado. (b) `calib_smoother` ejecutado por `execute_mod_commands(sigma=...)` con su valor por defecto `ordered=False`: se ignoraba `sigma=`, mientras que `shock_decomposition` sí lo usaba en la misma llamada. | (a) El diccionario nombraba todos los choques, o `sigma` era un número o se omitió. (b) No se pasó `sigma=`, o se usó `ordered=True`. | Vuelva a ejecutar. Para cambiar un tamaño y conservar una correlación declarada, pase la covarianza completa con `shock_cov=`: con `sigma=` los choques no están correlacionados, ni antes ni después de esta corrección. |
| Valores de parámetros leídos de archivos `.mod` (`load_mod`, `read_mod`, `pm.load`) | (a) Un parámetro derivado de otro que se reasigna más adelante usaba el valor posterior, las varianzas de los choques usaban los valores del final del archivo, y una asignación que no podía evaluarse se descartaba sin avisar. (b) Un nombre mal escrito en `params=` se ignoraba y se devolvía el modelo de referencia. | (a) Cada parámetro se asigna una sola vez, en orden de dependencia. (b) Todos los nombres de `params=` son parámetros del modelo. | Revise los archivos que asignan un parámetro dos veces y compare los parámetros y la covarianza de los choques con `M_.params` y `M_.Sigma_e` en Dynare. Los nombres desconocidos producen ahora un error. |
| `load_mod`, `read_mod`, `load_hank_mod`, `pm.load` y todo lo que se calcula con el modelo, con un archivo cuyo bloque `steady_state_model` asigna un parámetro | Un bloque que calcula un parámetro para alcanzar una meta, como `chi = (1-al)*y/n^2/c;` para que las horas sean un tercio. Las ecuaciones y el bloque `shocks` usaban el valor declarado antes del modelo, sin ningún mensaje. En un modelo de crecimiento las horas eran 0.989 en lugar de 0.333, y la desviación estándar del producto era 0.0131 en lugar de 0.0044. Los niveles pueden ocultar el error: con un coeficiente de política de 2 en el bloque y de 1.5 declarado, la respuesta de impacto de la inflación era 1.00 en lugar de 0.67. | Todos los nombres del lado izquierdo del bloque son variables o auxiliares, no nombres de la instrucción `parameters`. En caso contrario, el valor declarado es exactamente el que calcula el bloque, y ningún parámetro se cambió después ni se estimó. | Vuelva a ejecutar. El parámetro tiene ahora el valor del bloque con cualquier conjunto de parámetros, como en Dynare. Para cambiarlo, cambie los parámetros con los que se calcula: `load_mod`, `read_mod`, `load_hank_mod`, `solve`, `steady`, `find_steady_state`, la estimación y las funciones que varían parámetros, como `osr` y `bayesian_irf`, producen un error si se le da un valor al propio parámetro. |
| Archivos `.mod` con un bloque `observation_trends`, leídos con `load_mod` o `read_mod` | El bloque se omitía sin ningún mensaje, así que `estimate`, `smoother`, `forecast` y la descomposición de choques no usaban ninguna tendencia. Un parámetro que solo usa ese bloque conservaba su distribución a priori como distribución a posteriori. | El archivo no tiene ese bloque, o se pasó `observation_trends=`. | Pase el `observation_trends=` que ahora da el aviso y vuelva a ejecutar. Su tendencia vale cero en la primera fila de los datos; la de Dynare vale ahí una pendiente. |
| Archivos `.mod` en los que `varexo` y sus nombres no terminan con `;`, leídos con `load_mod` o `read_mod` | La instrucción que sigue, en la misma línea o en la siguiente, se leía como más choques. Con `parameters` o una asignación como `rho = 0.9;` ahí, esos parámetros se volvían choques iguales a cero y las respuestas eran incorrectas; un aviso los listaba como choques sin varianza. | `model.shocks` contiene solo los choques del modelo. | Agregue el `;` y vuelva a ejecutar. El archivo se detiene ahora con un error que da la línea. |
| `solve(shock_cov=...)` en un modelo ya resuelto, con `order=1` o sin `order` | Siempre. `load_mod`, `build_dynare` y `build` devuelven un modelo resuelto, así que la primera llamada también estaba afectada. También lo estaba una llamada sobre el resultado de un `solve()` anterior, como `read_mod(ruta).solve().solve(shock_cov=...)`. La covarianza nueva se ignoraba sin aviso, así que los momentos, las participaciones de varianza y las simulaciones usaban la declarada. En un ejemplo, una varianza era 5.3 en lugar de 21.1. | La covarianza se pasó a `load_mod` o `build_dynare`; o `solve` se llamó sobre el objeto que devolvió `read_mod` o `pm.load`, no sobre el resultado de un `solve()` anterior; o la llamada también pasó `params=`; o el orden era 2 o 3. | Vuelva a ejecutar. |

### Trayectorias no lineales y restricciones ocasionalmente activas

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| Cotas sin su ecuación: `solve_perfect_foresight`, `simulate_surprise_shocks`, `extended_path`, `solve_transition`, `solve_announced_path` | `mcp_bounds` sin `mcp_equations` ni etiquetas. La ecuación que se relajaba dependía del orden de las variables, así que una cota inferior de la tasa de interés podía relajar la curva IS, y un límite de endeudamiento, la restricción presupuestaria. La trayectoria convergía y sus diagnósticos no mostraban nada. | El resultado tiene `converged` igual a `True`, y la ecuación se etiquetó y se leyó con `mcp=True`, se pasó `mcp_equations`, o la posición de la variable coincidía por casualidad con la ecuación correcta. Sin convergencia la trayectoria era incorrecta incluso con etiquetas, sobre todo en `simulate_surprise_shocks` y con un `y_init` alejado del estado estacionario. | Vuelva a resolver con la etiqueta o con `mcp_equations`; el error enumera las filas candidatas. En un ejemplo neokeynesiano, el producto en la fecha 1 era -0.0007 en lugar de -0.252. |
| `mcp=True` sin nada que imponer: `solve_perfect_foresight`, `extended_path`, `simulate_surprise_shocks` | Modelos sin etiquetas `[mcp]` y sin cotas, y toda llamada a `extended_path` que dependía de las etiquetas. La trayectoria sin restricciones se devolvía como si estuviera restringida. | Se pasaron cotas, o se usó `solve_transition`. | Revise `binding_periods` en los resultados guardados: un diccionario vacío significa que no se impuso ninguna cota. Vuelva a resolver con etiquetas o cotas. |
| `simulate_surprise_shocks` con `baseline_shocks`, o sobre un modelo de `load_mod` con un nivel exógeno distinto de cero en `initval` | Todos los planes terminaban en el estado estacionario declarado y no en el que corresponde a la última fila de la base. El error es grande con planes cortos (consumo de 0.512 en lugar de 0.582 en la fecha 1 con 10 fechas) y pequeño con 100 fechas. Los modelos de `load_mod` partían además del estado estacionario en cero. | No se pasó ninguna base y las variables exógenas valen cero en reposo, se pasaron `y_ss` y `y_init`, o el estado estacionario declarado se cumple en la última fila de la base. | Vuelva a ejecutar sin `y_ss`, o pase el `y_ss` de `model.steady(exo_values=...)`. |
| Arreglos de choques en `solve_perfect_foresight` | Arreglos con exactamente `periods+2` filas: se descartaban la primera y la última, así que un choque en la fecha 1 desaparecía y los demás se adelantaban una fecha. Sin `periods`, los arreglos de 102 filas tenían el mismo problema y los más largos se cortaban en 100 fechas. | El arreglo tenía exactamente `periods` filas, o dos filas de frontera a propósito. | Pase una fila por fecha, con la fila 0 para la fecha 1, y vuelva a ejecutar. `solve_stacked_newton_krylov` conserva el recorte documentado. |
| Choques y estados con etiquetas: solucionadores de trayectorias, `LinearModel.simulate`, simulaciones podadas, descomposición de choques, solucionadores OccBin, `shock_sequence` en la verosimilitud OccBin diferenciable y `shock_tail` en `solve_transition` | Un DataFrame o una Series cuyas etiquetas no siguen el orden de declaración: los valores iban a otro choque o a otro estado. Los nombres de choque desconocidos en `LinearModel.simulate_surprise_shocks`, en el diccionario `sigma` de `extended_path` o en `BlockDAG.impulse_responses` se omitían. | Las etiquetas seguían el orden declarado, o se usaron arreglos sin etiquetas en ese orden. | Compare el orden de las columnas con `model.shocks`, y el de un estado etiquetado con `model.states`. Vuelva a ejecutar si difieren. |
| `extended_path` | (a) Más filas de choques que `periods + burn`: se devolvían las últimas fechas, numeradas 1, 2, 3 y así sucesivamente. (b) Sin estado estacionario declarado, o con una variable exógena cuyo nivel en reposo no es cero: se usaba cero como estado estacionario, o cada plan esperaba que ese nivel cayera a cero después de la fecha corriente. (c) Se aceptaba cualquier `order` distinto de 0, sin ningún efecto. | (a) Exactamente `periods` o `periods + burn` filas, o choques generados internamente. (b) Se pasó `y_ss`, o el modelo tiene un bloque `steady_state_model` o proviene de `load_mod` y sus variables exógenas valen cero en reposo. | Vuelva a ejecutar. Escriba un nivel exógeno como un parámetro más una innovación. Describa los resultados obtenidos con (c) como trayectorias de equivalencia cierta. |
| `SimpleBlock` y `BlockDAG`: respuestas lineales | Bloques con más de `max_lag` rezagos o `max_lead` adelantos (2 por defecto), por ejemplo un promedio de cuatro trimestres. Los términos adicionales faltaban en el jacobiano y en todas las respuestas de equilibrio general. | Ningún bloque usaba más de dos rezagos o adelantos, o `max_lag` y `max_lead` los cubrían. | Recalcule las respuestas al impulso, las matrices de medias móviles y las verosimilitudes que usan esos bloques. |
| `BlockDAG.solve_nonlinear_transition` y `solve_hank_nonlinear_transition` con un `SolvedBlock` | Las variables del bloque resuelto se quedaban en su respuesta lineal mientras el resultado indicaba convergencia. | El grafo no tiene ningún `SolvedBlock`. | Vuelva a ejecutar las transiciones no lineales de grafos con bloques resueltos. |
| `solve_hank_nonlinear_transition` | (a) Un `BlockDAG` propio con una variable exógena cuyo estado estacionario no es cero, como una productividad igual a 1: la trayectoria no lineal usaba la desviación como si fuera el nivel. (b) Una secuencia de choques sin nombre, con el valor por defecto `shock_var='r'`, en un modelo donde `r` no es exógena, incluida la demostración integrada: el choque se descartaba y la trayectoria era plana. | (a) Todas las variables exógenas valen cero en reposo; `linear_paths` era correcto. (b) `shocks` era un diccionario con el nombre de una variable exógena, o `shock_var` indicaba una. | Vuelva a ejecutar. En (b), pase un diccionario o indique la variable en `shock_var`. |
| `decompose_news` | Participaciones interpretadas como la importancia de las noticias. Todos los componentes tenían varianza unitaria, así que las participaciones dependían de `max_lead`. | Las participaciones se interpretaron como la propagación de innovaciones del mismo tamaño. `news_irf` no está afectada. | Pase `news_std` con desviaciones estándar estimadas. |
| Restricciones ocasionalmente activas cuya variable es una tasa nocional que el modelo restringido reemplaza, como `i_notional < -i_ss` con `i` fija en su cota: `solve_occbin`, `solve_pruned_occbin`, `solve_multiconstraint_occbin`, `solve_nonlinear_occbin`, `solve_differentiable_occbin` | La restricción se liberaba en cuanto se activaba, así que la tasa quedaba por debajo de su cota o el episodio era demasiado corto. El resultado tenía `converged=False`, salvo en `solve_differentiable_occbin`, que informaba `converged=True`: en 26 ejemplos neokeynesianos su producto de la fecha 1 se desviaba 1% en la mediana y 5% como máximo, y la tasa llegaba a quedar 0.18 por debajo de una cota de -1. En un ejemplo, `solve_multiconstraint_occbin` dio una caída del producto de 2.21 en la fecha 1 en lugar de 3.13. `solve_occbin` y `solve_pruned_occbin` acertaban en algunos modelos y fallaban en otros con suavizamiento de la tasa de interés, hábitos o indexación: en uno de ellos el producto cayó 5.21 en lugar de 5.93 y la tasa quedó por debajo de su cota. | La restricción se puso sobre la tasa misma. Un resultado de las cuatro primeras funciones también se mantiene si tenía `converged=True`; uno de `solve_differentiable_occbin`, no. | Vuelva a resolver. Una restricción sobre la tasa nocional da ahora la misma trayectoria que una sobre la tasa. |
| `solve_nonlinear_occbin` con `order=2` u `order=3` y choques después de la primera fecha | En una trayectoria que nunca llega a la cota, los choques posteriores llegaban como sorpresas. `solve_occbin`, y la propia `solve_nonlinear_occbin` cuando se alcanza la cota, los toman como conocidos en la fecha 1. En un ejemplo la trayectoria se desvió hasta 0.013, frente a 0.0002 con `solve_occbin`. | Todos los choques están en la fecha 1, la restricción se activa en alguna fecha, o `order=1`. | Vuelva a resolver. En un modelo no lineal la curvatura sigue siendo aproximada cuando hay choques posteriores, y una advertencia lo dice; `solve_perfect_foresight` con `mcp_bounds` da la trayectoria exacta. |
| `solve_differentiable_occbin` con una restricción que sigue activa en la última fecha | La trayectoria supone que la restricción deja de estar activa justo después de `horizon`, y aun así `converged` valía `True`. | El último elemento de `weights` es menor que 0.5, y la restricción se puso sobre la tasa misma, no sobre una tasa nocional. | Vuelva a resolver con un `horizon` más largo. En este caso `converged` vale ahora `False`. |
| `solve_occbin`, `solve_pruned_occbin`, `solve_multiconstraint_occbin`, `solve_differentiable_occbin`, `solve_nonlinear_occbin` y `piecewise_kalman_filter` con un modelo restringido no lineal que tiene un estado estacionario propio | Las ecuaciones restringidas se linealizaban en ese estado estacionario y no en el del modelo de referencia. La trayectoria convergía sin ningún mensaje. En un ejemplo el producto en la fecha 1 fue -0.473 en lugar de -0.444. | El modelo restringido es lineal en sus variables, o su estado estacionario es el del modelo de referencia. | Vuelva a resolver. |
| `OccBinConstraint` con un umbral en niveles, por ejemplo `threshold=0` para una cota en cero | Los umbrales son desviaciones del estado estacionario, así que 0 significa que la restricción está activa siempre que la tasa esté por debajo de su estado estacionario. Ningún mensaje lo decía, y la guía de estimación con cota inferior cero sugería un nivel. | El umbral era `-i_ss`, o el estado estacionario de la variable es cero. | Vuelva a resolver o a estimar con el umbral como desviación. Ahora una advertencia da los dos números cuando el umbral no es el valor en que el modelo restringido fija la variable. |
| `solve_perfect_foresight` después de un cambio permanente | Choques que conservan un valor nuevo hasta la última fecha, sin `y_end=` ni `endval`. La trayectoria tiene que terminar entonces en el estado estacionario anterior. En un modelo de crecimiento con una productividad 10% mayor para siempre, el capital era 40.6 en la fecha 95 de 100, y su nuevo estado estacionario es 32.7. | Las variables exógenas regresan a sus valores iniciales, o `y_end=` o `endval` daban el nuevo estado estacionario. | Pase el nuevo estado estacionario en `y_end=`, por ejemplo el de `find_steady_state(model, exo_values=...)`, y vuelva a ejecutar. El cálculo no ha cambiado; la llamada ahora avisa. |
| Argumentos sin efecto: los solucionadores OccBin, `find_steady_state`, y `girf()` y `simulate()` de soluciones de tercer orden | Se ignoraban sin ningún mensaje: (a) los choques posteriores a la fecha `horizon` en un solucionador OccBin; (b) un nombre en `exo_values=` de `find_steady_state` que el modelo no tiene; (c) un argumento mal escrito de `girf()`; (d) `sigma=` en `simulate()` para los choques que usted pasa, cuyo tamaño no cambiaba. (e) Además, `find_steady_state` devolvía el punto donde se detenía su búsqueda aunque ese punto no fuera un estado estacionario. | (a) `shock_sequence` tiene a lo sumo `horizon` filas. (b) Los nombres son los del modelo. (c) y (d) Los argumentos se escribieron como están documentados, y no se pasó `sigma=` junto con `shocks=`. (e) Las ecuaciones del modelo se cumplen en el punto devuelto. | Corrija el argumento y vuelva a ejecutar. Estas llamadas ahora avisan o producen un error. |

### Estimación e inferencia de modelos DSGE

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| NUTS: `estimate_dsge(method="nuts")`, `model.estimate(method="nuts")`, `puremacro.dsge.estimate` (su método por defecto), `nuts_sample`, `nuts_step` | Desviaciones estándar a posteriori, intervalos de credibilidad y probabilidades de cola, demasiado grandes en una proporción que crece con el tamaño del paso. Las varianzas eran alrededor de 3 a 12% mayores con la adaptación por defecto en los modelos de prueba. R-hat y las divergencias no mostraban nada. | Las medias a posteriori se movieron hasta alrededor de 5% de una desviación estándar a posteriori cuando la posterior es asimétrica. Los resultados de Metropolis, SMC y partículas no están afectados. | Vuelva a ejecutar todas las estimaciones con NUTS y sustituya las dispersiones reportadas. |
| `method=` en `model.estimate`, `puremacro.dsge.estimate` y `estimate_dsge` | Cualquier nombre distinto de `"kalman"`, `"nuts"`, `"piecewise_kalman"` y `"particle_smc"`, como `"ml"` o `"mle"`. La llamada ejecutaba la estimación bayesiana con Metropolis sin avisar, así que sus números son estadísticas de la posterior y no estimaciones de máxima verosimilitud. | `method` era uno de esos cuatro nombres o no se pasó. | Interprete el resultado como `method="kalman"`. La llamada ahora se detiene y muestra los nombres. |
| Opciones de `model.estimate`, `puremacro.dsge.estimate` y `estimate_dsge` | Llamadas con `method="kalman"` o `method="nuts"`, los métodos por defecto de estas funciones, y una opción mal escrita, como `measurment_error=` o `draws=`, o una opción de otro método. La opción se ignoraba sin ningún mensaje y se usaba su valor por defecto, así que la llamada estimaba otro modelo o ejecutaba otro número de extracciones. | Todas las opciones que se pasaron son argumentos de la función u opciones del método. | Vuelva a ejecutar la llamada y lea sus avisos. Cada opción sin efecto aparece con el nombre válido más cercano. |
| `observed_vars=` en `model.estimate` | Ejecuciones con `method="kalman"`, el método por defecto, o con `method="nuts"` sin restricción, cuando la lista difiere de `varobs` en el archivo. El argumento se ignoraba y la estimación usaba `varobs`. | Se pasó `varobs=`, se llamó a `puremacro.dsge.estimate`, o las dos listas coinciden. | Vuelva a estimar. |
| `initial_params` en `model.estimate` y `puremacro.dsge.estimate` | Ejecuciones con `method="kalman"`, o con `method="nuts"` sin restricción. El argumento se ignoraba: la búsqueda de la moda partía de los valores iniciales declarados o de las medias a priori, y con `mode_compute="none"` ese punto se reportaba como la moda. | No se pasó `initial_params`, se llamó directamente a `estimate_dsge`, o el método era `"piecewise_kalman"`, `"particle_smc"` o NUTS con una restricción. Si la búsqueda llegó de todos modos a la misma moda, solo cambió el punto de partida. | Vuelva a ejecutar si dependía de los valores iniciales o si aportó la moda. |
| `log_mdd("laplace")` y `model_comparison` (su método por defecto) después de `estimate_dsge` o `model.estimate` | (a) Ejecuciones con `mode_compute="none"`, ejecuciones que partían de la moda y ejecuciones cuyo hessiano falló o no era definido positivo: el valor se construía con las varianzas a priori, entre 3 y 11 puntos logarítmicos de más en los ejemplos revisados. (b) Datos en decimales con una desviación estándar del choque inferior a alrededor de 0.001: 0.15 puntos logarítmicos de menos con 0.0006 y 0.75 con 0.0005 en los ejemplos, sin ningún aviso. | La búsqueda de la moda se movió, no apareció ningún aviso sobre la búsqueda ni sobre el hessiano, y todas las desviaciones estándar estimadas superaban alrededor de 0.002. | Vuelva a ejecutar. Si la llamada avisa de que la moda no es estacionaria, continúe con `initial_params=res.mode`. El número anterior es `laplace_mdd(res.log_post_mode, res.mode_hessian_inv)`. |
| `log_mdd` (Laplace y media armónica) con distribuciones a priori acotadas | Comparaciones entre modelos con distribuciones a priori truncadas de forma distinta, o entre estos valores y la evidencia de SMC. Difieren en el logaritmo de la masa a priori dentro de las cotas: 0.69 cuando se recorta la mitad de la masa y 0.93 con las distribuciones a priori SW07 incluidas en el paquete. | Las cotas recortan menos de 0.1% de la masa a priori, todos los modelos comparten distribuciones a priori y cotas, o lo que se busca es la convención de Dynare. | Pase `normalize_prior=True` en todos los modelos que compare, o conserve el valor por defecto en todos. |
| Moda que encuentran la búsqueda por omisión de `estimate_dsge` y `model.estimate`, `estimate_sw07()` y `mode_compute="csminwel"` | La búsqueda por omisión se detenía después de 100 iteraciones, con un aviso. Con una raíz unitaria y datos en logaritmos sin multiplicar por 100 también podía detenerse antes de la moda, sin aviso. `estimate_sw07()` se quedaba 0.3 puntos logarítmicos por debajo, y `"csminwel"`, 437 en un modelo cuyos parámetros tenían tamaños muy distintos, con un aviso. | Las extracciones de la distribución a posteriori no tienen este defecto. Para la moda misma no hay una condición sencilla. | Vuelva a ejecutar si informa la moda, los errores estándar en la moda o `log_mdd("laplace")`. |
| `identification()`: las líneas bajo "NULL SPACE PARAMETER COMBINATIONS" en `summary()` | Se imprimían como ecuaciones. En un modelo en el que solo importa `a + b`, el texto era `0.7071 * a - 0.7071 * b = 0`, que se lee como `a = b`. Los números son la dirección en la que los parámetros pueden moverse juntos sin cambiar la solución. | Usted usó los rangos, `is_identified` o la tabla de parámetros, o leyó la línea como una dirección. | Lea los números como un cambio conjunto, o vuelva a ejecutar. |
| `estimate_dsge` y `nuts_sample` ejecutados con varias semillas | Las semillas consecutivas reutilizaban cadenas completas, así que se sobrestimaban la concordancia entre ejecuciones y el tamaño muestral efectivo conjunto. | Una sola ejecución, o semillas separadas por al menos `n_chains`. | Repita la comparación. Cada ejecución individual de Metropolis era válida. |
| `estimate_dsge_bayesian`: `mode_se` | Parámetros cuya desviación estándar a posteriori es inferior a alrededor de 0.001 o superior a alrededor de 1000: 3% de menos con 0.0001, sin aviso, y entre 11 y 15 veces menor alrededor de 1000. | Desviaciones estándar a posteriori entre alrededor de 0.001 y 500. Las cadenas se generan correctamente en todos los casos. | Vuelva a ejecutar si reporta `mode_se`. |
| `estimate_hank_whittle`: `se` y `vcov` | Desviaciones estándar de los choques en unidades pequeñas: con 60 observaciones, el error estándar era 1% menor de lo debido para un choque de 0.001 y 28% menor para 0.0002. | Parámetros del orden de 0.01 o mayores. Las estimaciones mismas no están afectadas. | Vuelva a ejecutar si reporta errores estándar de choques pequeños. |
| `mdd_se` de `smc_estimate`, `SMCSampler`, `smc_sample` y `estimate_dsge(method="particle_smc")` | El error estándar de la verosimilitud marginal estaba subestimado entre alrededor de 1.5 y 11 veces. La verosimilitud marginal no está sesgada, pero es menos precisa de lo que se reportaba. | La verosimilitud marginal y las extracciones se sostienen; no conserve ningún error estándar anterior. La cifra anterior era cercana solo cuando se había ajustado el tamaño de paso de HMC o de Langevin; con los tamaños de paso por defecto era 1.7 veces (HMC) y 4 veces (Langevin) menor de lo debido en una prueba con dos parámetros. | Vuelva a ejecutar, o repita con varias semillas y use su dispersión. Lea con cautela los factores de Bayes de pocos puntos logarítmicos obtenidos con una sola ejecución. |
| `smc_estimate` con una verosimilitud propia | Una verosimilitud que producía un error en todas las extracciones devolvía la distribución a priori como si fuera la posterior, con una verosimilitud marginal de alrededor de -700 por etapa de temperado. | La posterior difiere visiblemente de la distribución a priori y la verosimilitud marginal no es un múltiplo de -700. | Vuelva a ejecutar. Ahora el error se muestra. |
| Filtros de partículas: `particle_filter`, `tempered_particle_filter`, `bootstrap_particle_filter`, `estimate_dsge(method="particle_smc")` | (a) `measurement_error` omitido o incompleto, también cuando el archivo declara `var y; stderr s;`, que no se usaba: la log-verosimilitud es la de un modelo con ruido añadido (15% de la desviación estándar de cada serie, o 0.1 para un nombre que falta) y no es comparable con una verosimilitud de Kalman sin error de medida. (b) `particle_filter` llamado varias veces con la misma matriz de covarianza: en cada llamada se le sumaba la constante de regularización (1e-6 por defecto). (c) Cualquier llamada: `ridge` se sumaba a las varianzas de los errores de medida en las unidades de los datos, 1e-6 en `particle_filter`, `tempered_particle_filter` y `particle_smc` (una desviación estándar de 0.001) y 1e-4 en `bootstrap_particle_filter` (0.01). Con desviaciones estándar declaradas de 0.0005, la log-verosimilitud era 316.5 en lugar de 338.6, el valor de Kalman. | (a) Se indicó `measurement_error` para todas las series observadas. (b) Se pasó un diccionario o un vector de desviaciones estándar, o la matriz se usó una sola vez. (c) Las desviaciones estándar declaradas son mayores que 0.01, o que 0.1 en `bootstrap_particle_filter`: las varianzas eran entonces menos de 1% mayores de lo debido. | (a) Pase `measurement_error` de forma explícita y recalcule los dos lados de cualquier comparación. (b) Construya de nuevo la matriz y recalcule. (c) Vuelva a ejecutar. Ahora no se suma nada, salvo a una serie declarada con error cero y a errores exactamente relacionados entre sí; a estos se les suma una fracción de sus varianzas. |
| `SMCSampler` con un modelo y datos | Cualquier llamada: a cada serie observada se le sumaba un error de medida con varianza 1e-4 (una desviación estándar de 0.01, en las unidades de los datos), además de `measurement_error`, y al menos 1e-5 cualquiera que fuera `ridge`. Los datos en decimales son los más afectados. Con dos series en milésimas (desviaciones estándar de 0.0017 y 0.0011), la log-verosimilitud era 530 puntos menor de lo debido y casi plana: la media a posteriori de un coeficiente autorregresivo era 0.68, cerca de su media a priori de 0.70, cuando el valor exacto es 0.75. Con las mismas series en centésimas era 0.765. | Las series y los choques tienen desviaciones estándar de alrededor de 1 o más: en la misma prueba la posterior no cambió, y la log-verosimilitud y la verosimilitud marginal eran hasta 0.6 puntos menores de lo debido (menos de 0.01 cuando los errores de medida declarados son de 0.1 o más). Una verosimilitud propia pasada como `log_lik` no está afectada. | Vuelva a estimar. Ahora no se suma nada, salvo que el modelo no tenga verosimilitud tal como se declaró: menos choques y errores de medida que series observadas, o series exactamente relacionadas entre sí, como los términos de una identidad. En ese caso la llamada avisa y suma la misma varianza que antes, así que esos resultados no cambian. Para añadir error de medida, declárelo en `measurement_error`. |
| `SMCSampler` con un modelo con raíz unitaria, o con `measurement_error` dado como arreglo | (a) El modelo resuelto tiene una raíz sobre el círculo unitario en todas las extracciones, como ocurre con una tecnología de caminata aleatoria, cualesquiera que sean las series observadas. (b) `measurement_error` era un arreglo y no un diccionario. En ambos casos ninguna extracción tenía verosimilitud, así que la posterior devuelta era la distribución a priori y la log-verosimilitud marginal era -700 por etapa de temperado, sin ningún error. En una prueba de (a) con 10 etapas el valor reportado era -7000, y la desviación estándar a posteriori de un coeficiente era 0.16, como en su distribución a priori, en lugar de 0.06. | (a) El modelo es estacionario en todas las extracciones. (b) `measurement_error` era un diccionario o no se pasó. La log-verosimilitud marginal no es entonces un múltiplo de -700. | Vuelva a estimar. (a) El primer estado de una extracción con raíz unitaria es ahora difuso, como en `model.estimate`. Su verosimilitud marginal depende de esa elección, así que no la compare con la de otro modelo; la llamada lo avisa. (b) Ahora se lee un vector de desviaciones estándar en el orden de `varobs`; un arreglo con otra forma produce un error. |
| Filtros de partículas y `method="particle_smc"` con modelos log-lineales de `build()` | Datos en logaritmos. Se usaba como constante el nivel del estado estacionario, de modo que eran incorrectos la verosimilitud, los valores filtrados y cualquier posterior calculada con ellos. En el modelo de prueba la log-verosimilitud era -4000 en lugar de 104. | El modelo proviene de `load_mod` o `build_dynare`, como todas las soluciones de segundo y tercer orden, o de `build(linearize='level')`, o se pasó `prefilter=True` a `particle_filter` o `tempered_particle_filter` con datos centrados. `method="particle_smc"` ignoraba `prefilter=True`: vea su fila más abajo. | Pase logaritmos y vuelva a ejecutar. Si construyó los datos como el nivel del estado estacionario más una desviación logarítmica, use el logaritmo del estado estacionario más esa desviación. |
| Bloques `estimated_params` leídos por `load_mod` | `inv_gamma_pdf`, `inv_gamma1_pdf` o `inv_gamma2_pdf` con un tercer parámetro distinto de cero, y distribuciones gamma o gamma inversa con un cuarto parámetro: la distribución a priori se truncaba donde Dynare la desplaza o ignora el valor. | Esos campos están vacíos o el tercero es 0, como en la mayoría de los archivos, incluido el de SW07 que trae el paquete. | Vuelva a estimar. Para conservar la distribución truncada, declare los valores como `LB` y `UB`. |
| Archivos `.mod` con error de medida calibrado: `smoother()`, `forecast()`, `estimate()`, `identification()`, `shock_decomposition()` | Se ignoraba `var y; stderr s;` para una variable observada, así que los choques suavizados, los pronósticos, las verosimilitudes y las posteriores diferían de los de Dynare. | El archivo no calibra ningún error de medida, o se pasó `measurement_error=` a mano. Para la estimación con `method="piecewise_kalman"`, vea su propia fila más abajo. | Vuelva a ejecutar. Pase `measurement_error={}` para reproducir los números anteriores. |
| `estimate_dsge_var` | (a) Un `hat_lambda` cercano a 5, o al extremo inferior del intervalo de búsqueda, se reportaba como óptimo. (b) Todo resultado con intercepto para modelos log-lineales de `build()`: la media a priori usaba el nivel del estado estacionario. | `hat_lambda` es interior y el modelo está en niveles. | Vuelva a ejecutar. Si la llamada avisa, amplíe `lambda_bounds`. |
| `model.estimate` y `LinearModel.estimate` con la búsqueda de la moda por defecto | Parámetros que cambian el estado estacionario de una variable observada. La búsqueda no veía esa parte de su efecto, así que la moda reportada era incorrecta, muchas veces sin aviso. Un parámetro que solo entra en el estado estacionario, como la media de una serie, podía quedarse en su valor inicial: en una prueba con una autorregresión, la media se quedó en 0.80 en lugar de 0.93. También afecta a una persistencia o a un factor de descuento cuando el modelo tiene una constante: con `x = c + rho*x(-1) + e` y `c` fija, la moda de `rho` fue 0.976 en lugar de 0.904. El error es mayor con datos en decimales, hasta unos 100 puntos logarítmicos en las pruebas. | Ningún parámetro estimado cambia el estado estacionario de una variable observada, por ejemplo porque los datos y el modelo están en desviaciones de la media, o la búsqueda no usó derivadas (`mode_compute="simplex"` o `"cmaes"`). | Vuelva a estimar siempre que un parámetro estimado entre en el estado estacionario de una variable observada, aunque su moda difiera de su valor inicial. |
| `model.estimate` y `SMCSampler` con un modelo de `.mod` o `build_dynare` con raíz unitaria | Se observa un nivel que contiene la raíz unitaria (el logaritmo del producto, un nivel de precios) y algún parámetro estimado cambia el estado estacionario de alguna variable, como el crecimiento medio o la inflación media. El nivel que la raíz unitaria deja libre se movía de una extracción a otra, así que la verosimilitud de un vector de parámetros dependía de los vectores evaluados antes. En un modelo de prueba la constante del producto observado pasó de 0 a 591 en 12 extracciones. | Solo se observan tasas de crecimiento y otras variables estacionarias, o ningún parámetro estimado cambia un estado estacionario. | Vuelva a estimar. |
| `model.estimate`, `puremacro.dsge.estimate` y `estimate_dsge` con la búsqueda de la moda por defecto (`mode_compute="lbfgs"`): `mode`, y el suavizador, el pronóstico, la descomposición y `log_mdd("laplace")` evaluados ahí | La búsqueda podía reportar sus valores iniciales como la moda, o detenerse entre ellos y la moda. Ocurría cuando el primer paso de la búsqueda, de longitud uno en las unidades de los parámetros, llegaba a valores en los que el modelo no tiene solución, sobre todo en modelos con raíz unitaria. Con 100 veces el logaritmo del PIB y la inflación en un modelo de tendencia y ciclo, la moda reportada fueron los valores iniciales, 14 puntos logarítmicos por debajo de la moda, en 8 de 13 niveles de los datos entre 0 y 1200; en dos de ellos sin ningún aviso. La búsqueda también podía detenerse sobre una cresta entre dos parámetros muy correlacionados, donde ningún paso en uno solo gana nada: en el mismo modelo, con datos de 1966 a 2004, reportó un choque de tendencia de 0.53 en lugar de 0.21, 0.39 puntos logarítmicos por debajo de la moda, sin aviso. | `mode_compute="csminwel"` o `"cmaes"` dieron la misma moda. Un máximo en cada parámetro en `mode_check` no descarta una cresta. Una cadena que mezcló bien es válida sin importar dónde empezó. | Vuelva a estimar. Si la llamada avisa que la moda reportada no es un máximo, use `mode_compute="csminwel"`. |
| `mode_hessian_inv` y `log_mdd("laplace")` después de `estimate_dsge`, `model.estimate` o `puremacro.dsge.estimate`, en un modelo con raíz unitaria | Datos en decimales. El filtro de un modelo con raíz unitaria parte de una varianza de 1e6, lo que deja la verosimilitud con una precisión de alrededor de 1e-6, y la curvatura en la moda se tomaba con pasos demasiado cortos para eso. En un modelo de crecimiento con tecnología de paseo aleatorio y el logaritmo del producto en decimales, la desviación estándar de una persistencia fue de 0.09 a 0.18, según el orden de la línea `var`, frente a 0.26 a 0.36. En un paseo aleatorio más una autorregresión quedó entre 20% por debajo y 14% por encima. | El modelo es estacionario. Con los mismos datos en porcentaje, el paseo aleatorio más una autorregresión fue correcto hasta cuatro dígitos. Las extracciones son válidas: esta matriz solo escala la propuesta. | Vuelva a estimar si reporta `mode_hessian_inv` o un valor de Laplace. |
| `load_mod`, `read_mod(file).steady()`, `find_steady_state`, `solve(params=...)` y `steady(params=...)` con un modelo que tiene una raíz unitaria y ningún bloque `steady_state_model` | Los niveles de `initval` no son el estado estacionario exacto, o unos parámetros nuevos lo cambian. El solucionador movía entonces también la variable con la raíz unitaria, en una cantidad que dependía del orden de la línea `var`, así que eran incorrectos todos los niveles que dependen de ella, y con ellos las respuestas y los momentos. Con el estado estacionario escrito con cuatro decimales en `initval`, `load_mod(file)` daba un producto de 0.521 o de 0.481, según ese orden, en lugar de 0.544. En un modelo de crecimiento en el que la tecnología es una caminata aleatoria, un factor de descuento de 0.985 en lugar de 0.99 daba un producto de 6.96 cuando la tecnología se declaraba primero, y el valor correcto es 5.68. | El modelo no tiene raíces unitarias, o el archivo tiene un bloque `steady_state_model`. En los demás casos revise `steady_state`: el resultado se mantiene si toda variable con raíz unitaria tiene el nivel que le da `initval`, que es cero si `initval` no la nombra. | Vuelva a calcular. La variable con la raíz unitaria conserva ahora el nivel de `initval`, también cuando cambian los parámetros, y un aviso la nombra. |
| `kalman_score`, `build_state_space_sensitivities`, `compute_decision_rule_derivatives` y `loglik_and_grad` de `wrap_differentiable_model(model)`, con un modelo que tiene términos `STEADY_STATE()` | La derivada respecto de un parámetro que cambia el estado estacionario omitía su efecto a través de `STEADY_STATE()`. En un modelo neokeynesiano con la brecha del producto en la regla de política, la derivada respecto del factor de descuento fue -16,913 en lugar de 74,026. | Las ecuaciones no contienen `STEADY_STATE()`, o el parámetro no cambia el estado estacionario que hay dentro. La verosimilitud era correcta. NUTS usa este gradiente solo para proponer, así que perdía eficiencia, pero el gradiente no sesgaba sus extracciones (sí se aplica la primera fila de esta tabla). | Vuelva a calcular las derivadas y los gradientes, y todo lo que se construyó con ellos, como una matriz de información o una búsqueda que los usara. |
| `model.estimate`, `puremacro.dsge.estimate`, `SMCSampler`, `identification` y `prior_predictive` cuando un parámetro estimado aparece en el bloque `shocks`, como `se` en `var e; stderr se;` | Siempre. El choque conservaba su desviación estándar calibrada en todas las extracciones, así que la distribución a posteriori de `se` era la distribución a priori y los demás parámetros absorbían la diferencia. En una prueba con una autorregresión, la persistencia fue 0.63 en lugar de 0.71 y la desviación estándar 1.00 en lugar de 0.26. Lo mismo ocurría con los parámetros de una varianza, una correlación o un error de medición calibrado. `bayesian_irf` se ve afectada a través de las extracciones de una estimación así. | El bloque `shocks` contiene números o parámetros que no se estiman, o la desviación estándar se estima con `stderr e` en `estimated_params`. | Vuelva a estimar. |
| `model.estimate`, `SMCSampler` e `identification` cuando el archivo declara `corr a, b = c;` y estima `stderr a` o `stderr b` | La covarianza del par se mantenía en su valor declarado, así que la correlación cambiaba con cada extracción. Con `corr a, b = 0.4` y una desviación estándar que pasa de 0.5 a 0.9, la correlación usada era 0.22. Dynare mantiene 0.4. | El archivo no declara correlaciones entre choques, o no estima la desviación estándar de un choque correlacionado. Con `method="kalman"`, y con `method="nuts"` sin restricción, los resultados que estiman además algún `corr` se mantienen. Con `method="piecewise_kalman"`, `method="particle_smc"` o una restricción ocurre lo contrario: se mantienen los resultados que no estiman ningún `corr` y cambian los que estiman alguno. | Vuelva a estimar. |
| `estimate_dsge(method="particle_smc")` y `model.estimate(method="particle_smc")` con un error de medida estimado (`stderr` de una variable observada) | Siempre. El valor estimado nunca llegaba al filtro: su distribución a posteriori era la distribución a priori, y los demás parámetros absorbían el ruido. Además, la misma `seed` daba un resultado distinto en cada ejecución. | No se estima ningún error de medida. El resultado era entonces válido, aunque no se podía repetir. | Vuelva a estimar. |
| `model.estimate(method="particle_smc")` y `puremacro.dsge.estimate(..., method="particle_smc")` con `prefilter=True`, `observation_trends` o `ridge` | Siempre. Las opciones se descartaban sin ningún aviso. Los datos centrados se comparaban con el estado estacionario del modelo, y los datos con tendencia con un modelo que no la tiene, así que los demás parámetros absorbían la diferencia. En una prueba con una media de 3, la log-verosimilitud de los datos centrados en la persistencia verdadera era -254 en lugar de -31. | No se pasó ninguna de las tres, o la única fue `prefilter=True` y el estado estacionario de todas las variables observadas es cero. | Vuelva a estimar. |
| `estimate_dsge(method="particle_smc")` y `puremacro.dsge.estimate` con una solución de segundo o tercer orden | Siempre. Todas las partículas se evaluaban con la solución en la calibración, así que la distribución a posteriori de los parámetros del modelo era su distribución a priori. | El modelo era de primer orden, o `estimate_dsge` recibió `observation_eq=` con una función que resuelve de nuevo el modelo. Las llamadas directas a `particle_filter` no están afectadas. | Vuelva a estimar. |
| `SMCSampler` con `priors=` para `SE_<choque>`, `CORR_<choque>_<choque>` o `ME_<variable>` | El bloque `estimated_params` del archivo no incluye ese nombre, o el modelo proviene de `build()`. El nombre se ignoraba: su distribución a posteriori era su distribución a priori, y los demás parámetros absorbían la diferencia. | Las distribuciones a priori son las del archivo, o solo nombran parámetros de las ecuaciones. | Vuelva a estimar. |
| `prior_predictive()`, `identification()`, `SMCSampler` y `model_diagnostics()` con un modelo que perdió su bloque `estimated_params` | (a) Todo modelo resuelto con `read_mod(file).solve()`. (b) Modelos de `load_mod(file)` cuando el bloque contiene algo que el lector no puede leer, como una expresión en una distribución a priori. `prior_predictive()` extraía cada parámetro calibrado de una distribución uniforme que abarca 15% a cada lado de su valor, `SMCSampler` usaba distribuciones a priori por defecto para unos cuantos parámetros, `identification()` evaluaba parámetros que el archivo no estima, y `model_diagnostics()` no contaba un error de medida estimado. En una prueba con una autorregresión, la desviación estándar predictiva a priori fue 0.80 (5 a 95%: 0.68 a 0.95) en lugar de 0.79 (0.60 a 1.04). | El modelo proviene de `load_mod` y `prior_predictive()` muestra en `param_names` los parámetros del bloque, o se pasó `priors=` o `params=`. | Vuelva a ejecutar. Un aviso señala ahora el bloque que no se puede leer y las distribuciones a priori que nadie indicó. |
| Bloques `estimated_params_init` y `estimated_params_bounds`: `model.estimate`, `prior_predictive`, `SMCSampler`, `identification` | Siempre. Ambos bloques se ignoraban. (a) La posterior y las extracciones de las distribuciones a priori podían quedar fuera de las cotas declaradas. (b) La búsqueda de la moda partía de otro punto. (c) `identification()` no evaluaba un parámetro sin distribución a priori en su valor inicial de `estimated_params_init`. | El archivo no tiene ninguno de los dos bloques, o sus cotas no excluyen ninguna parte de la posterior y la búsqueda llegó a la misma moda. Para (c), todos los parámetros estimados tienen distribución a priori: Dynare evalúa entonces la media a priori, como lo hacía `identification()`. | Vuelva a ejecutar. |
| `identification()`: `collinearity_r2`, `strength` y `normalized_strength`, y las tablas `*_collinearity` | (a) El modelo no está identificado (un rango menor que el número de parámetros). El R² de los parámetros ajenos a la combinación no identificada contaba el error de redondeo como una explicación más, así que era demasiado alto, `strength` era demasiado bajo, y ambos cambiaban con la versión de las bibliotecas numéricas. En un modelo neokeynesiano con siete parámetros, el R² de uno de ellos era 0.995 en lugar de 0.876. (b) El efecto de un parámetro sobre los momentos es menor que cerca de 1e-12, como con choques de desviación estándar cercana a 1e-6: el R² se reportaba como 0. | (a) Todos los criterios tienen rango completo. (b) Los choques tienen el tamaño habitual en logaritmos, decimales o porcentaje. Los rangos, los valores singulares y las combinaciones no identificadas no cambian. | Vuelva a ejecutar. Un caso sigue sin ser confiable: un parámetro de la combinación no identificada cuya `sensitivity` es menor que cerca de una millonésima de la mayor. Deje ese parámetro fuera de `params`. |
| `piecewise_kalman_filter`, y `estimate_dsge` y `model.estimate` con `method="piecewise_kalman"` | (a) Cualquier error de medida: declarado en el archivo, dado en `measurement_error=` o estimado, por su nombre o mediante un parámetro del bloque `shocks`. Nunca llegaba al filtro. Uno estimado devolvía su distribución a priori y los choques absorbían el ruido: en una prueba la desviación estándar de un choque fue 2.09 en lugar de 0.95. (b) Datos en niveles: se leían como desviaciones del estado estacionario, así que los parámetros del estado estacionario no tenían efecto y los demás se ajustaban. (c) Una restricción sobre una tasa nocional: los episodios terminaban demasiado pronto, sin ninguna advertencia. (d) Cualquier muestra en la que la restricción se activa: el régimen se verificaba con el estado anterior a los datos de la fecha. La verosimilitud fue incorrecta en 6 de 48 muestras simuladas, por entre 0.2 y 21 puntos logarítmicos, y en 4 de las 6 el resultado tenía `converged=True`. (e) Una tasa de política observada sin error de medida: cada fecha en la cota sumaba alrededor de 11.7 puntos logarítmicos. (f) `piecewise_kalman_filter` llamado sin `Q`: todos los choques tenían varianza 1, sin importar lo que declara el archivo. | No se cumple ninguna de las condiciones: sin error de medida, datos como desviaciones del estado estacionario, una restricción sobre la tasa misma, una tasa en su cota que no se observa, `Q` dada y una restricción que nunca se activa en la muestra. Cuando se activa, nada en el resultado anterior indica si (d) lo cambió. | Vuelva a estimar todo modelo cuya restricción se active en la muestra, aunque el planteamiento fuera correcto, con los datos en las unidades del modelo o con `prefilter=True` si son desviaciones. No compare verosimilitudes entre versiones si se observa la tasa en su cota. |
| `estimate_dsge` y `model.estimate` con `method="piecewise_kalman"`: otras opciones | (a) `constraint=` (una restricción, no un diccionario): la verosimilitud era la de `method="nuts"`, que condiciona en los choques que usted pasa y no da ningún papel a sus varianzas. (b) Parámetros que mueven el estado estacionario de la tasa acotada: la cota se quedaba en su valor inicial en desviaciones, así que se movía en niveles. | (a) Se usó `constraints={...}`. (b) Ningún parámetro estimado cambia el estado estacionario de la tasa. | Vuelva a estimar. |
| `method="nuts"` con `constraint=` en `estimate_dsge`, `model.estimate` y `puremacro.dsge.estimate` | (a) No se pasó un modelo restringido: el que se construía por omisión leía el umbral como un nivel y reemplazaba la primera ecuación con la tasa, por lo general la ecuación de Euler en lugar de la regla de política. (b) Los datos en niveles se leían como desviaciones. (c) El error de medida, declarado o dado, se ignoraba y se usaba `sigma_meas`, 0.05 por omisión. (d) Choques en muchas fechas: la trayectoria suave a menudo no convergía, y la verosimilitud se calculaba con ella sin ningún mensaje. Así ocurrió en 19 de 30 muestras simuladas de 60 fechas, con valores del producto sin sentido. (e) Una muestra que termina en la cota: el episodio se cortaba en la última fecha. (f) Una restricción sobre una tasa nocional que el modelo restringido reemplaza: la verosimilitud provenía de la trayectoria de `solve_differentiable_occbin`, que era incorrecta en ese caso. | (a) `m_constrained_dict` u `occbin_regimes` contenía el modelo restringido. (b) Los datos eran desviaciones del estado estacionario. (c) El modelo no declara ninguno y no se dio ninguno. (d) `solve_differentiable_occbin` con los mismos choques y los parámetros estimados da `converged=True`. (e) La restricción no está activa en la última fecha. (f) La restricción se puso sobre la tasa misma. | Vuelva a estimar. Para (d), use `method="piecewise_kalman"`. `prefilter=True` lee los datos como desviaciones. Un error pide el modelo restringido cuando no es claro qué ecuación hay que reemplazar. |

### Suavizado, descomposición y pronósticos condicionales

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `model.smoother`, `model.forecast(data=...)`, `kalman_filter`, `kalman_smoother` | Más series observadas que choques y errores de medida, o una serie que es una identidad de otras. La log-verosimilitud era producto de una regularización numérica. Si los datos contradicen la identidad, también lo eran los choques suavizados, los estados y los pronósticos. Si la cumplen, los choques suavizados perdían precisión con datos en unidades pequeñas, como tasas de crecimiento en decimales. | Hay a lo sumo tantas series como choques y ninguna es una identidad de otras, o se incluyó error de medida. Con datos del orden de uno que cumplen la identidad, los choques suavizados eran precisos. | Elimine series, añada choques o pase `measurement_error`. Los datos contradictorios producen ahora `ValueError`; con datos compatibles se devuelven los estados suavizados con un aviso. No use la log-verosimilitud de un modelo así, en ninguna versión: no está definida. |
| `SmootherResult.shock_decomposition` | Ejecuciones cuyo suavizador usó `measurement_error`, `prefilter`, `observation_trends` o `shock_cov`. Las contribuciones provenían de un segundo suavizador sin esas opciones. | El suavizador usó sus opciones por defecto y el modelo es estacionario y está en niveles. | Llame de nuevo a `sm.shock_decomposition()`. Para los números de las opciones por defecto, llame a `compute_shock_decomposition(model, data)`. |
| `compute_shock_decomposition`, `model.shock_decomposition` y `shock_groups_decomposition` | (a) Datos en logaritmos para un modelo log-lineal de `build()` o sus `decision_rules()`: se usaba como constante el nivel del estado estacionario, y una constante espuria se atribuía a los choques y a la condición inicial. (b) Series redundantes que se contradicen: el reparto de la discrepancia dependía de las unidades de cada serie. | (a) El modelo proviene de `load_mod`, `build_dynare` o `build(linearize='level')`. (b) No hay series redundantes, o los datos cumplen la identidad exactamente. | (a) Pase logaritmos y vuelva a ejecutar. (b) Vuelva a ejecutar y revise la columna `residual`. Las series contradictorias se reparten ahora la discrepancia en proporción a su propia varianza; `measurement_error=` fija el reparto de forma explícita. |
| `to_markdown()`, `to_latex()` y `to_typst()` de una descomposición de choques | Llamadas sin variable. La tabla es la de la primera variable de la instrucción `var`, sea observada o no, y nada en ella nombraba la variable. | Se pasó la variable, o la primera variable del modelo es la que se quería. | Compruebe a qué variable pertenece una tabla guardada: `to_frame(nombre)` tiene los mismos números. Los números no han cambiado; la tabla empieza ahora con el nombre. |
| `puremacro-dynare` con `--shock-decomp` o `--data`, y el comando `shock_decomposition` de un archivo `.mod` | (a) `--shock-decomp` con un CSV sin columna de fechas, y `--data` con un CSV así cuando el archivo del modelo no declara `varobs`: la primera serie se leía como fechas y quedaba fuera, así que las contribuciones provenían de las demás series. (b) Un CSV o `data=` con columnas de variables del modelo que no están en `varobs`: `--shock-decomp` y `shock_decomposition` las usaban como series observadas. (c) Un CSV cuyas líneas terminan en una coma que el encabezado no tiene, con cualquiera de las dos opciones: cada serie recibía los valores de la siguiente y la última quedaba vacía. También afecta a `calib_smoother`. (d) El cuadro de `--shock-decomp`: mostraba solo la primera variable del modelo y no decía cuál era. | (a) La primera columna contiene fechas u otras etiquetas, o su encabezado está vacío, como lo escribe `DataFrame.to_csv`. (b) Las únicas variables del modelo que contiene el archivo son las de `varobs`. (c) Las líneas tienen tantas comas como el encabezado. (d) Usted leyó el cuadro como la descomposición de la primera variable de `var`. | Vuelva a ejecutar con el mismo archivo. En el cuadro anterior, compare la columna `actual` con sus datos y la primera columna con sus fechas. |
| Suavizador, pronóstico y descomposición de choques de modelos con raíces unitarias | Los choques suavizados al inicio de la muestra y el reparto de una variable con tendencia entre la condición inicial y los choques. La descomposición cambiaba además con las unidades de los datos. Las medias de los pronósticos se movían ligeramente. | El modelo es estacionario. En muestras largas, los choques suavizados posteriores a los primeros 50 periodos, aproximadamente, eran cercanos. | Vuelva a ejecutar. La log-verosimilitud del suavizador es ahora la difusa exacta y no es comparable con los valores anteriores ni con la que usa `estimate()`. |
| `SmootherResult.states` y `filtered_states` leídos como series en la fecha t, y `smoothed_states.csv` de la línea de comandos | Modelos de `load_mod` o `build_dynare`. Los valores corresponden al periodo anterior. | El modelo proviene de `build()`, o solo se usaron `shocks` y `smoothed_obs`. | Use `smoothed_variables` y `updated_variables`, y `terminal_state` como `x0` de un pronóstico condicional. |
| `model.forecast(variables=...)` con `measurement_error` | La banda de una variable observada omitía su error de medida salvo que se omitiera `variables` o que listara exactamente las series observadas. | Se omitió `variables` o coincidía con la lista de series observadas en el mismo orden, o no había error de medida. | Vuelva a ejecutar para obtener la banda más ancha. |
| `conditional_forecast` de modelos DSGE | (a) Modelos de `build()`: todos los resultados de los modelos log-lineales y las fechas de los estados en modelos en logaritmos y en niveles. (b) Bandas y trayectorias simuladas cuando `controlled_shocks` nombra solo algunos choques, o con `method='minimum_energy'`: subestimaban la incertidumbre, 1.69 en lugar de 2.98 para una variable en el primer horizonte. | (a) El modelo proviene de `load_mod` o `build_dynare`. (b) Se controlan todos los choques con el método por defecto. Las trayectorias medias eran correctas. | (a) Vuelva a ejecutar con objetivos expresados como valores de la variable, por ejemplo `1.10 * model.steady_state['c']`. (b) Vuelva a ejecutar; omita `controlled_shocks` para obtener la anchura anterior de Waggoner y Zha. |
| Suavizador, pronóstico, descomposición y `estimate` con `prefilter=True` y `observation_trends` | Datos pasados como `data - data.mean()`. La media de la tendencia quedaba en los datos, así que los choques suavizados y la verosimilitud eran incorrectos, sin ningún mensaje. | A los datos se les restó la media en torno a la tendencia, o solo se usó una de las dos opciones con datos centrados. | Con `trend = slope * t` para t = 0, 1, ..., pase `(data - trend) - (data - trend).mean() + trend` y vuelva a ejecutar. El cálculo no ha cambiado; la llamada ahora avisa. |

### Política óptima y cambios de régimen

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| Elección de la regla de política en `discretionary_policy`, `lq_commitment`, `optimal_policy` y `ramsey_model` | Modelos en los que otra ecuación contiene el instrumento, como `i_ann = 4*i`, `rl = i` o `i = rl`, o en los que el instrumento solo se reporta y la regla fija otra tasa. El planificador sustituía la ecuación equivocada, así que las pérdidas y las respuestas podían ser incorrectas con `converged=True`. | La regla de política es la única ecuación sin expectativas que contiene el instrumento y este entra en el resto del modelo, o se indicó en `policy_eq` la fila correcta. | Vuelva a ejecutar los modelos afectados. Si un error enumera ecuaciones candidatas, pase `policy_eq` con la etiqueta o la fila de la regla, o etiquétela `[name='Policy rule']`. Páselo en todo caso cuando una regla sin etiqueta reaccione a variables esperadas. |
| Pérdidas escritas como texto en `optimal_policy`, y ponderaciones en `discretionary_policy`, `lq_commitment` y `osr` | Texto con nombres de parámetros, un factor común, notación científica, `**`, productos como `x*x`, divisiones, una ponderación después del cuadrado, una meta escrita como `(x + 0.05)^2` o `(0.05 - x)^2`, o términos rezagados: se resolvía otra función de pérdida sin avisar. Cuando una variable tenía dos términos, como en `pi^2 + 0.5*x^2 + 0.5*x^2`, solo se conservaba el último. Una ponderación sobre una variable que no está en el modelo se descartaba. | Cada término se escribió como `x^2`, `0.25*x^2` o `0.25*(x - 0.05)^2`, con un número decimal simple al frente; los términos se unieron con `+`; y cada variable tiene un solo término y está en el modelo. O bien la pérdida era un diccionario cuyos nombres están todos en el modelo. | Vuelva a ejecutar. Para términos de suavizamiento, defina `di = i - i(-1)` en el modelo y pondere `di`, o use `ramsey_model`. |
| `ramsey_model`, `LinearModel.ramsey_policy`, y `load_mod` con archivos que tienen `planner_objective` | Modelos no lineales u objetivos de bienestar: las respuestas y el estado estacionario eran incorrectos. Texto `.mod` que contiene la regla de política: la regla se conservaba. También los objetivos con adelantos o rezagos, las llamadas sin `instruments=` cuando el instrumento está en el objetivo, y un `planner_discount` que nombra un parámetro desconocido, que se convertía en 0.99. | El modelo es lineal, la pérdida es cuadrática y está centrada en el estado estacionario, y el texto no tenía regla de política o se pasó un modelo cargado con el instrumento identificado. | Vuelva a ejecutar. Para problemas no lineales pase el texto `.mod` o un modelo cargado a partir de él. La aproximación lineal-cuadrática anterior no se conserva como opción. |
| `inflation_bias` de `discretionary_policy` y `optimal_policy` | Modelos cuya curva de Phillips no es `pi = beta*pi(+1) + kappa*x` con el factor de descuento del planificador y un parámetro `kappa` igual a su pendiente: pendientes compuestas, inflación rezagada, otros términos en la curva, un parámetro `kappa` con otro significado, o nombres de variables poco convencionales, para los que se usaban valores inventados. Un `y_star` negativo daba cero. | La curva es la estándar con el factor de descuento del planificador, su pendiente es el parámetro `kappa`, `slope_pc`, `kap` o `pc_slope` o se pasó en la llamada, ambas variables tienen nombres convencionales y ponderación, no hay nada más en la pérdida, y `y_star` es positivo. | Vuelva a ejecutar. Pase `inflation_var` y `output_var` si un aviso los pide. Para reproducir un valor anterior, pase `kappa=` con la pendiente que se usó. |
| `lq_commitment`: pérdida | Los problemas del planificador sin solución estable única devolvían una pérdida de cero. | La pérdida no era cero. | La pérdida es ahora NaN, con un aviso. Añada las ponderaciones que determinan la economía. |
| `osr` | Las reglas cuya pérdida sigue bajando a medida que crecen los coeficientes se reportaban como convergidas con coeficientes muy grandes. Con cotas, Nelder-Mead podía detenerse en una esquina que no era el óptimo. Una covarianza en `optim_weights` se descartaba. | El óptimo es interior, o está en una cota con una pérdida que no mejora al reiniciar la búsqueda, y ninguna covarianza tiene ponderación. | Repita las búsquedas que usaron cotas o devolvieron coeficientes muy grandes. Fije cotas para el rango que pueda aplicarse. |
| `solve_ms_dsge` y `MSDSGEResult` | (a) `ergodic_cov` y las desviaciones estándar de `summary()` con interceptos distintos de cero, iguales o no entre regímenes: las varianzas estaban subestimadas o eran cero. (b) Los modelos indeterminados se reportaban como estables sin ninguna señal, y algunos modelos sin rezagos endógenos, como inestables. (c) `simulate()` generaba choques de varianza unitaria fuera cual fuera la covarianza con la que se resolvió el modelo. | (a) Todos los interceptos son cero; las medias, `T`, `R` y las respuestas al impulso eran correctas. (b) `determinacy` indica `'determinate'` y la ejecución anterior había convergido. (c) El modelo se resolvió con choques no correlacionados de varianza unitaria, o se pasó `shock_cov` a `simulate()` mismo; pasarlo a `solve_ms_dsge` no bastaba. | Recalcule las varianzas, las simulaciones y las pérdidas basadas en ellas, y lea `MSDSGEResult.determinacy`. En un modelo indeterminado, las respuestas reportadas son una elección entre muchas. |
| `solve_ms_dsge` a partir de un archivo `.mod` | Archivos con constantes (por ejemplo, una meta que cambia de régimen), varianzas declaradas distintas de uno, regímenes numerados desde 0 o con nombre, parámetros cambiantes mal escritos, o parámetros cambiantes que solo entran a través de otro parámetro: esa información se ignoraba. | El modelo es lineal y sin constantes, los regímenes son listas o están numerados desde 1, todo parámetro cambiante está en alguna ecuación, y los choques tienen varianza unitaria. | Vuelva a ejecutar. Los resultados se refieren ahora a los niveles de las variables. Si un aviso indica que un parámetro cambiante no está en ninguna ecuación, liste los parámetros que se calculan con él. |

### Programación dinámica y agentes heterogéneos

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `dp.Model` y archivos `.mod` de programación dinámica con `crra(c, gamma)` y `method="vfi"` o `"policy_iteration"` | Ingresos en unidades monetarias con gamma mayor que 2: consumo desde aproximadamente 1e3 con gamma 4 o 5, 1e5 con gamma 3 y 1e6 con gamma 2.5. Las decisiones de ahorro eran arbitrarias. Con gamma 4 e ingreso de 5e4, los activos medios eran 64% (VFI) y 30% (iteración de políticas) menores de lo debido, y `validate()` no detectaba nada. | El ingreso está normalizado alrededor de uno, o gamma es 2 o menos (comprobado hasta ingresos de 3e7). Las políticas de EGM no tenían este defecto. | Vuelva a resolver, o divida el ingreso y la malla de activos entre el ingreso típico. |
| Reglas de paro de `VFIProblem`, `Case2Problem`, `solve_vfi`, `solve_egm`, `solve_dcegm`, `EpsteinZinProblem`, `firm_value_with_exit` y los métodos de `dp` que los usan | Modelos cuyos valores o consumo están muy por debajo de uno en sus propias unidades. Con una recompensa `c^(1-gamma)/(1-gamma)`, gamma 4 e ingreso de 5e4, el solucionador se detenía tras una iteración con activos en cero. EGM con ingreso de 1e-6 erraba los activos medios en 2.1%, y el valor de un problema de Epstein-Zin era 2% demasiado alto. | Los valores y el consumo son del orden de uno o mayores, o `tol` ya se había ajustado al tamaño de la utilidad. | Vuelva a resolver. Una tolerancia ajustada a mano sigue funcionando. |
| Problemas de los hogares en tiempo continuo: `method="hjb"`, `solve_hjb_achdou` | Ingresos grandes con gamma mayor que uno, desde alrededor de 100 con gamma 4, 1e3 con gamma 3 y 1e5 con gamma 2, e ingresos cercanos a 1e-6 con gamma de uno o menos. Con gamma 4 e ingreso de 5e4, el consumo se desviaba hasta 99% y todos los hogares terminaban en el tope de la malla, con `converged=True`. Con gamma 2 el error era de 4e-4 con 5e4 y total con 1e8. | El ingreso está normalizado alrededor de uno. La calibración por defecto devuelve los mismos números. | Vuelva a resolver o normalice el ingreso. |
| Colocación de Bellman, colocación con splines y elementos finitos con la utilidad CRRA integrada | Curvatura mayor que uno con capital en unidades grandes. Con curvatura 4 y capital de alrededor de 1e5, el capital del periodo siguiente se desviaba aproximadamente entre 10 y 40% con `converged=True`. | El capital y el producto son del orden de uno, la utilidad es logarítmica y el capital es superior a alrededor de 0.01, o se usó el método de Euler y `converged` es `True`. | Vuelva a resolver. |
| EGM con un solo activo cuando el tope de la malla restringe a los hogares: `solve_egm`, `dp` con `method="egm"` | Los hogares llegan al tope de la malla y ahorraban demasiado cerca de él. Con un tope de 3 veces el ingreso, los activos medios eran 1.26 en lugar de 1.12 y 15% de los hogares estaba en el tope, en lugar de 9%. `dp_sequence_jacobian` y `dp_nonlinear_transition` parten de la misma política y también estaban afectadas. | La política queda por debajo del último nodo. `validate()` ya fallaba cuando no era así. | Amplíe la malla por arriba. Si el tope es intencional, vuelva a resolver. |
| `dp.AR1` con su método por defecto (Tauchen), `ar1(...)` en archivos `.mod` y `vfi.tauchen` con pocos estados | Procesos persistentes con muy pocos estados. Con rho 0.9 y 5 estados, la desviación estándar es 27% mayor de lo debido y la persistencia es 0.93. Los activos en relación con el ingreso eran 69% mayores en un modelo de hogares, y la tasa de interés de Aiyagari era 3.03% en lugar de 3.43%. | Se usó `method="rouwenhorst"`. Agregar estados ayuda poco a poco: con 15 estados y rho 0.9, o 30 y rho 0.98, la desviación estándar sigue siendo 3% mayor de lo debido, y los activos medios eran 11% y 35% mayores en un modelo de hogares con tasa de interés fija. | Cambie a `method="rouwenhorst"` y vuelva a resolver. Los números del método por defecto no han cambiado; ahora avisa cuando la desviación estándar difiere en más de 5% o la persistencia en más de 10% de 1 - rho. |
| Mallas de activos demasiado cortas: cualquier modelo de `dp` (Krusell-Smith incluido), `krusell_smith`, `solve_aiyagari_continuous`, `solve_aiyagari_endogenous`, `solve_aiyagari_continuous_hjb`, los ejemplos de hogares de `puremacro.vfi` y los modelos HANK de un activo con una malla corta elegida por usted (`solve_hank_sequence_space`, `HANKModel`, `load_hank_mod`, `solve_hank_bridge`) | Más de 0.1% de los hogares en el último nodo, lo que distorsiona las medias, la desigualdad y los precios aunque la validación no lo detectaba. Con sus valores por defecto, `solve_aiyagari_continuous()` tiene ahí 4.1% y da r = 1.98% en lugar de 1.75%, y `solve_aiyagari_endogenous()` tiene 3.5% y da r = 3.08% en lugar de 2.74%. Un archivo `.mod` HANK con `n_a = 40` y `a_max = 25` tiene ahí 2.9% y da unos activos de los hogares de 6.8 en lugar de 5.8, mientras que la respuesta del producto en el impacto es casi la misma (0.34% y 0.35%). Estos números no han cambiado, salvo los de `solve_aiyagari_endogenous`, que son los corregidos de la fila siguiente; las funciones ahora avisan. | La masa en el último nodo de activos es despreciable, como en `solve_aiyagari_continuous_hjb` con sus valores por defecto. | Revise `sol.distribution[-1].sum()`, `sol.equilibrium.mass_at_a_max` o la clave `mass_at_a_max`, y amplíe la malla por arriba. Si `beta*(1+r)` es igual o mayor que uno, ninguna malla es suficiente. |
| `solve_aiyagari_endogenous` | Todos los resultados. Se tomaban como solución cuatro vueltas entre la condición de trabajo y el presupuesto, así que las horas no cumplían la condición. Con los valores por defecto eran hasta un tercio menores de lo debido para algunos hogares, el trabajo era 0.865 en lugar de 0.934 y el capital 5.48 en lugar de 5.95; la tasa de interés, 3.04%, estaba cerca de la correcta, 3.08%. Con `frisch=0.8` y una malla larga (`a_max=80`, `Na=360`) la tasa era 2.41% en lugar de 2.72%. | Nunca. | Vuelva a resolver. Los resultados coinciden ahora con los de un algoritmo distinto, basado en mallas endógenas. |
| `FEMProblem(method="euler")`: `value()` | El valor de la política se iteraba 100 veces como máximo, muy pocas cuando el factor de descuento está cerca de uno. En un modelo de crecimiento trimestral (`beta=0.99`, depreciación de 2.5%) el error llegaba a 0.2, 4% de su rango. | `beta` es 0.96 o menor: el error era entonces menor que 0.05% del rango. La política no cambia, y `method="bellman"` era correcto. | Vuelva a resolver si comparó valores o calculó bienestar. |
| `dmp_irf` con salarios rígidos | `psi` mayor que cerca de 0.8. Las vueltas entre salarios y desempleo se movían en un ciclo, y se devolvía como respuesta la que se alcanzaba tras `fp_max_iter` de ellas. Con `psi=0.85`, la mayor respuesta del desempleo era de 0.21 puntos logarítmicos en lugar de 0.03. | `psi` es 0.8 o menor y los demás parámetros son cercanos a los del ejemplo: las trayectorias eran entonces correctas hasta 1e-5. | Vuelva a ejecutar. La función ahora avisa. Si lo hace, reduzca `fp_damping` y aumente `fp_max_iter` hasta que deje de hacerlo: `fp_damping=0.1` con `fp_max_iter=2000` converge con `psi=0.9`. |
| `transition()` de las economías declaradas en un archivo `.mod` (modelos `economy`): la verificación terminal | Activos medidos en unidades pequeñas, como millones, con un horizonte corto. La verificación comparaba una brecha absoluta de activos con `tail_tol`, así que podía aceptar una trayectoria que no había llegado a su distribución terminal. En unidades grandes la misma trayectoria fallaba con un error. | La trayectoria se resolvió con un ingreso por hogar de alrededor de uno, o `terminal_asset_gap` es pequeña frente al consumo por periodo. | Vuelva a resolver. La brecha cuenta ahora como proporción del consumo por periodo. Aumente `periods` si la función informa que la trayectoria no llegó a su valor terminal. |
| `solve_hank_sequence_space` y `MonetaryTransmissionSimulator` con sus valores por defecto, y el archivo incluido `hank_ssj.mod` | Con 50 nodos de activos, los activos de los hogares en el estado estacionario, la deuda pública (6.56 en lugar de 5.82) y la tasa impositiva eran 13% mayores de lo debido. La participación en la riqueza del 10% superior era 28.5% en lugar de 24.7%, y la de la mitad inferior, 17.0% en lugar de 19.9%. | `n_a` era 200 o más, o solo se usaron respuestas al impulso o la PMC agregada con los parámetros por defecto (cambian alrededor de 1% o menos). Con gamma 4, la respuesta de la inflación cambió 8%. | Recalcule los niveles del estado estacionario y las participaciones en la riqueza. Con el nuevo valor por defecto, la participación del 1% superior sigue siendo alrededor de 5% mayor de lo debido; aumente `n_a` si la reporta. `n_a=50` reproduce los valores anteriores. |
| `HANKModel.simulate` y `solve_hank_bridge` con el cierre integrado | (a) Las variables declaradas distintas de `Y`, `C`, `r`, `pi` e `i` volvían con respuestas y estado estacionario iguales a cero. (b) Si el bloque omitía `n_a` o `a_max`, las respuestas provenían de una malla de 50 nodos y el estado estacionario de una de 100. | (a) Solo se leyeron `Y`, `C`, `r`, `pi` e `i`, o se usó `closure="model"`. (b) Se declararon tanto `n_a` como `a_max`. | Descarte las respuestas planas de otras variables. Use `closure="model"` para resolver sus propias ecuaciones. |

### VAR y SVAR

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `var.svar_proxy` | 6.2.0 a 7.1.1. (a) `ci_lower` y `ci_upper` con `n_boot > 0`: la banda en el impacto era demasiado estrecha. Una banda nominal de 90% cubrió el impacto verdadero alrededor de 14% de las veces en simulaciones con 200 observaciones. (b) `fevd` con `scale` distinto de 1 o -1: las participaciones crecían con el tamaño del choque reportado. (c) `ar_ci_lower` y `ar_ci_upper` con `scale` negativo salían en orden inverso. | (a) `n_boot=0`; las respuestas puntuales, `B0` y la F de primera etapa no están afectadas. (b), (c) `scale=1.0`, el valor por defecto. | Recalcule las bandas con el valor por defecto `bootstrap='mbb'`, y la descomposición de varianza. En (c), intercambie las dos cotas. |
| `sign_restrictions` (`sign_restriction_svar`) y `narrative_sign_svar`: bandas y medianas; también a través de `fit_svar_country` y `fit_per_country` de `teaching.svar_panel` con `scheme='sign'` | 0.92.0 a 7.1.1, con sus valores por defecto. Las bandas dejaban el VAR fijo en su estimación por MCO y no contenían incertidumbre de estimación. Pasados los primeros horizontes, pueden ser varias veces más estrechas de lo debido. | Se llamó a `narrative_sign_svar` con `bayes_draws=True`, o la banda se reportó como cuantiles dentro del conjunto identificado en la estimación por MCO. | Recalcule con los valores por defecto. `bayes_draws=False` reproduce los números anteriores; repórtelos como cuantiles de las rotaciones, no como una banda de confianza ni de credibilidad. |
| `var.svar_sign_narrative` | 6.2.0 a 7.1.1. (a) La banda dejaba el VAR fijo en su estimación por MCO, como las anteriores. (b) Cubría 1 - `alpha` de las extracciones, aunque `alpha` se documentaba como la probabilidad de cada cola: el valor por defecto era una banda de 84% descrita como de 68%. (c) `gk_lower` y `gk_upper` se describían como cotas robustas a la distribución a priori de Giacomini y Kitagawa. Son las respuestas extremas entre las rotaciones de la estimación por MCO, sin incertidumbre de estimación. | La banda se reportó como cuantiles de las rotaciones con cobertura 1 - `alpha`, y `gk_lower` y `gk_upper` como una estimación del conjunto identificado. | Recalcule con los valores por defecto. Si pasó `alpha` para obtener una cobertura de 1 - `alpha`, pase la mitad de ese valor: 0.05 para 90%, 0.16 para 68%. Para cotas con incertidumbre de estimación, use `gk_robust_bands` o `gk_robust_bands_from_gibbs`. |
| `proxy_svar`, `Instrument.to_proxy_svar`, `NarrativeInstrument.to_proxy_svar`, `svar_proxy`, `proxy_svar_ar_set` y `mean_group_svar` con un instrumento: todos los resultados | 0.92.0 a 7.1.1, cuando el instrumento no terminaba en el mismo periodo que los datos, o tenía la misma longitud pero otras fechas. `svar_proxy` y `proxy_svar_ar_set` solo admitían el segundo caso. Los últimos valores del instrumento se emparejaban con los residuos por posición. Una F de primera etapa cercana a cero es la señal habitual. | El instrumento tenía un valor por fila de los datos, o por residuo, para los mismos periodos. | Pase los datos como DataFrame y el instrumento como Series, ambos con `DatetimeIndex` o `PeriodIndex`, y vuelva a estimar. No pase el `z.values` de `aggregate_to_period(method='gk2015')`: esa serie llega un periodo más allá del último anuncio. |
| `var.lag_select` y `select_lag_bic` | 0.92.0 a 7.1.1. AIC y HQ elegían demasiado pocos rezagos. BIC cambia sobre todo en muestras cortas, cuando el número de variables por `maxlags` se acerca al número de observaciones. Con valores faltantes se devolvía el orden 1, y un nombre de criterio mal escrito o en mayúsculas devolvía la elección de BIC. | El orden se fijó a mano, o la versión actual devuelve el mismo orden con sus datos. | Vuelva a seleccionar el orden y estime de nuevo si cambia. Si `lag_select` avisa sobre los grados de libertad de los residuos, use el `maxlags` menor que sugiere: en muestras muy cortas los criterios favorecen rezagos largos sea cual sea el orden verdadero. |
| `var.vecm.fit_vecm` y `var.vecm.johansen` | 0.92.0 a 7.1.1. (a) Residuos de `fit_vecm` con `r` menor que el número de variables: eran los del VAR sin restringir, iguales para todo `r`. (b) Cualquiera de las dos funciones con `p=1`: el resultado era el de un VAR con dos rezagos. | (a) Solo se usaron `alpha`, `beta` o `Pi`. (b) `p >= 2`. | Recalcule las covarianzas, las respuestas al impulso y las pruebas de diagnóstico basadas en los residuos, y repita las pruebas con `p=1`. `coint_johansen` de statsmodels con `k_ar_diff=0` no es una referencia válida para ese caso. |
| `bootstrap_bands` | 0.92.0 a 7.1.1. (a) `bias_correct=True`: no se corregían los coeficientes reestimados. Con una raíz de 0.98 y 200 observaciones, una banda nominal de 90% cubría 67% en el horizonte 20, frente a 89% ahora. (b) `band='sup-t'`: la banda se centraba en la mediana del bootstrap, así que la trayectoria completa quedaba dentro menos veces de lo indicado. | La banda puntual por defecto, sin corrección de sesgo. | Recalcule las bandas. Con datos persistentes y unos cientos de observaciones añada `bias_correct=True`, porque la banda por defecto sigue cubriendo menos que su nivel nominal. |
| `tvp_var_sv_fit`: `A_draws` y todo lo que se calcula con ellos | Intervalos de credibilidad de los coeficientes contemporáneos, alrededor de tres veces más estrechos de lo debido en un ejemplo. Un `W_prior_scale` distinto de 0.01 no tenía efecto sobre la posterior. | Hay una sola variable y `W_prior_scale` se dejó en 0.01. | Vuelva a ejecutar. |
| Volatilidades de `bvar_sv` y `tvp_var_sv_fit` | Series en unidades pequeñas. La desviación estándar condicional de `bvar_sv` era alrededor de 5% mayor de lo debido con innovaciones de desviación estándar 0.005, 12% con 0.002 y 48% con 0.001. | Las innovaciones tienen una desviación estándar superior a alrededor de 0.01 para `bvar_sv` y de 0.1 para `tvp_var_sv_fit`, por ejemplo tasas de crecimiento en porcentaje. | Vuelva a ejecutar con todas las series en escalas comparables, porque las distribuciones a priori están en las unidades de los datos. Para los muestreadores TVP, exprese los datos en porcentaje. |
| `var.identify.proxy.proxy_svar`: la matriz `B` | Datos en unidades pequeñas, como rendimientos diarios en decimales, o residuos muy correlacionados, como los rendimientos en decimales de bonos de plazos cercanos. Algunas columnas de `B` quedaban en cero y `B B'` no era igual a la covarianza residual. | Usó solo el choque identificado y sus respuestas, que eran correctos, o ninguna columna de `B` es cero. | Recalcule las descomposiciones históricas y todo uso de las demás columnas de `B`. |
| `estimate_var` y todo lo que se construye con ella, `granger_causality`, `fit_vecm`, `engle_granger`, `fm_ols`, y los VAR bayesianos, de parámetros variables, globales, con umbral y con cambios de régimen de Markov | Una variable mucho mayor que otra o que la constante, como el PIB en pesos o en millones de rupias junto a una tasa de interés. Se perdía un coeficiente sin aviso. Esto empezaba con un nivel de alrededor de 1e9 en datos mensuales con 12 rezagos, y de alrededor de 1e7 en muestras diarias largas. En un ejemplo, un estadístico de Granger era -60 en lugar de 2.6. `engle_granger` y `fm_ols` casi siempre daban un error en su lugar. | Todas las variables están en logaritmos, tasas o porcentaje, o ninguna variable pasa de alrededor de un millón (de alrededor de 100,000 en muestras diarias con 20 o más rezagos). | Vuelva a ejecutar. En una versión anterior, divida la variable grande entre una constante. |
| `var.regime.tvar_fit`: umbral, retardo y todo lo que se estima por régimen | 0.92.0 a 7.1.1, con dos o más variables. El umbral minimizaba la suma de residuos al cuadrado de todas las ecuaciones, así que lo decidían las variables con los números más grandes. Pasar una variable de porcentaje a decimales movió el umbral en cerca de la mitad de las muestras simuladas de 200 observaciones. | Hay una sola variable, o la versión actual devuelve el mismo umbral y el mismo retardo con sus datos. | Vuelva a estimar. `criterion='rss'` reproduce los números anteriores. |
| `var.regime.tvecm_fit`: umbral y todo lo que se estima por régimen | 0.92.0 a 7.1.1. (a) El umbral dependía de las unidades de las variables, como en `tvar_fit`. (b) `delay=d` usaba el término de corrección de error de d+1 periodos antes en lugar de d. Con un retardo verdadero de uno, el error medio del umbral era de 1.20 en lugar de 0.51 en simulaciones. (c) Con `p` de 2 o más, `Sigma_low` y `Sigma_high` eran menores de lo debido porque su divisor no contaba las diferencias rezagadas: 4% con dos variables, `p=2` y 50 observaciones en el régimen. `girf` toma de ellas el tamaño de los choques. | Nunca en el caso (b). En el caso (c), con `p=1`. | Vuelva a estimar. `delay=d + 1, criterion='rss'` reproduce un resultado anterior con `delay=d`, salvo las covarianzas del caso (c). |
| `non_gaussian_svar` (`var.identify.non_gaussian`) y `svar_non_gaussian(method="fastica")` | La búsqueda de los choques independientes podía terminar en un ciclo entre dos matrices, y se devolvía la última. Con tres choques de una distribución t con 5 grados de libertad esto ocurrió en 5% de las muestras de 200 observaciones, y un choque quedaba por lo común a 8 grados de la solución; con 100 observaciones y 8 grados de libertad, en 25% de las muestras y a 16 grados. | `svar_non_gaussian` con su método por defecto. Para los demás, muestras largas con choques lejos de la normal: la búsqueda no entró en un ciclo en ninguna de 200 muestras simuladas de 500 observaciones. | Vuelva a estimar. Un aviso indica ahora cuando la búsqueda no converge. |

### Proyecciones locales, pruebas y evaluación de pronósticos

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `tests.unit_root.pp_test` | Todos los estadísticos, valores-p y decisiones de Phillips-Perron. El error es grande cuando los residuos están autocorrelacionados, y cambiaba con las unidades de la serie. | El estadístico y la decisión con `lags=0`. El valor-p era incorrecto con cualquier valor de `lags`. | Recalcule todos los resultados de Phillips-Perron. No confíe en los rechazos anteriores: en un ejemplo el estadístico era -2.85 y el valor correcto es -0.55. |
| `p_value` de `adf_test`, `dfgls_test`, `ng_perron_test`, `kpss_test` y `zivot_andrews_test`, las medianas de `data.preflight_panel`, y los valores-p de las tablas de `teaching.integration_checks.unit_root_table` y `uncertainty.diagnostics.build_diagnostics` | Interpolaciones lineales entre tres valores críticos, con un piso de 0.005 y un techo de 0.5. Un valor-p verdadero de 0.78 se imprimía como 0.29. | Usó el estadístico o el campo `decision`. Con datos completos y con variación no cambian para KPSS, ni para ADF salvo en las muestras cortas de la fila siguiente; para DF-GLS vea la fila sobre su `decision`. | Recalcule los valores-p que reporte, promedie o use en una corrección por pruebas múltiples. Para KPSS y Zivot-Andrews lea `p_value_note`: 0.10 puede significar mayor que 0.10. Para DF-GLS con tendencia y menos de unas 200 observaciones use `decision`. |
| `adf_test`, `dfgls_test` y `ng_perron_test` con rezagos automáticos, `data.preflight_panel`, que usa la primera, y `zivot_andrews_test`: muestras cortas | Menos de 23 observaciones con el valor predeterminado `max_lag=8`, o menos de 14 en `zivot_andrews_test`. Podían usarse tantos rezagos que la regresión ajustaba la serie casi exactamente, y el estadístico no tenía significado. Para una caminata aleatoria de 20 observaciones, `adf_test` con tendencia dio -1e12 y `reject`; el resultado correcto es -2.0 y `accept`. En ese diseño cambió alrededor de una de cada seis decisiones. | `lag_used` es a lo sumo `(T - 7) / 2` con `T` observaciones; con 23 observaciones o más esto siempre se cumple con el valor predeterminado de `max_lag`. Para `zivot_andrews_test`, había 14 observaciones o más con el valor predeterminado de `max_lag`. | Vuelva a ejecutar y compare con `lags=1`. Con 20 a 30 observaciones, el rezago automático todavía hace que `adf_test` rechace una raíz unitaria verdadera de 10 a 20% de las veces al nivel de 5%; `zivot_andrews_test` con tendencia, de 9 a 15%. |
| `kpss_test`, `zivot_andrews_test`, `bai_perron`, `bai_perron_regression` y `quandt_andrews_supF` con datos faltantes, y `adf_test`, `dfgls_test`, `ng_perron_test` y `kpss_test` con una serie que no varía | El estadístico era NaN o infinito y aun así las pruebas daban una respuesta: la decisión era `accept`, el número de quiebres era cero y el valor-p de `quandt_andrews_supF` era 1. | No faltaba ningún dato y la serie varía. | Complete o recorte los datos faltantes y vuelva a ejecutar. Estas funciones ahora producen un error, y la decisión para una serie constante es `undefined`. |
| `var.vecm.engle_granger`: `adf_p` | El valor-p era una aproximación normal. Bajo la hipótesis nula rechazaba 7% de las veces al 5% y 14% al 10%. | Usó el estadístico t con valores críticos de cointegración. | Recalcule. La evidencia de cointegración al 5% o al 10% puede desaparecer. |
| `lp.bayesian_lp` con los valores por defecto o con `prior_lambda='ml'` | Bandas de credibilidad, errores estándar y estimaciones puntuales. Con los valores por defecto las bandas eran cientos de veces más estrechas de lo debido y casi nunca contenían la respuesta verdadera. Con `prior_lambda='ml'` y una fracción de entrenamiento también eran demasiado estrechas. | `prior_lambda` era un número. | Descarte las bandas publicadas y las afirmaciones de significancia que provengan de estas llamadas y vuelva a estimar. `training_fraction=0.0, hyperprior='flat', posterior_variance='nig'` reproduce los números anteriores. Las nuevas bandas todavía pueden quedarse cortas a 20 periodos con datos muy persistentes. |
| Estimadores de panel: `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `mean_group_panel_lp`, `cce_panel_lp` (periodos enteros), `lp_panel_regime_interaction`, `lp_did`, `lp_iv_lewbel`, `estimate_distributional_lp` (panel), `spatial_lp`, `regress.lp.lp_panel`; y las funciones que los llaman: `cce_mg_panel_lp`, `pooled_with_dk_se`, `run_experiment(method='panel_lp')` de `puremacro.experiment` y de `puremacro.teaching.experiment`, `teaching.panel_lm.panel_lp`, `cum_irf_block_bootstrap`, `run_empirical_structural_workbench`, y los comandos `puremacro lp-grid` y `puremacro workbench` con datos de panel | A una unidad le faltan filas dentro de su muestra: un rezago o un horizonte saltaba el hueco, lo que cambia las estimaciones y los errores estándar. En simulaciones con 15% de las filas ausentes, la respuesta en el horizonte 6 era 0.12 en lugar de 0.18. | El panel está balanceado, o sus observaciones faltantes son filas con NaN. En ese caso las estimaciones se sostienen; para sus errores estándar vea la fila sobre pocas unidades o pocos periodos. | Vuelva a estimar los paneles con filas ausentes. `allow_index_gaps=True`, en las funciones que lo admiten, reproduce el conteo anterior por filas. |
| `climate_annual_lp`, `climate_mediation_lp`, `monthly_dl`, `make_dl_lags` | (a) A una región le faltan filas; `climate_annual_lp` y `climate_mediation_lp` también se ven afectadas cuando hay filas con NaN. En una simulación, el coeficiente del rezago 3 de `monthly_dl` era 0.26 en lugar de 0.42. (b) `monthly_dl` sin `region_col` tomaba rezagos solo dentro del año calendario y perdía los primeros meses de cada año. | Todas las regiones tienen una fila completa en cada periodo y, para `monthly_dl`, se indicó `region_col`. Para los errores estándar de `climate_annual_lp` y `climate_mediation_lp` vea la fila sobre pocas unidades o pocos periodos. | Vuelva a estimar. En `climate_annual_lp`, agregue como filas con NaN un año que ninguna región observa, o pase `allow_index_gaps=True` para contar filas. |
| `panel_lp`, `panel_lp_dk`, `mean_group_panel_lp`, `lp_panel`, `lp_per_country`, `monthly_dl` y `make_dl_lags` con filas repetidas | Dos filas para la misma unidad y el mismo periodo, que pueden aparecer al unir tablas. Las dos entraban en la regresión, y el rezago de una era la otra. En una simulación con 11% de las filas repetidas, la respuesta de impacto de `panel_lp` era 0.90 en lugar de 0.97. | Ninguna fila está repetida: `df.duplicated([unidad, periodo]).any()` es `False`, o `df.index.duplicated().any()` si están en el índice. | Elimine o agregue las filas repetidas y vuelva a ejecutar. Estas funciones ahora producen un error. |
| `puremacro.uncertainty`: `lp_per_country`, `lp_state_dependent`, `derive_innovation_shock`, `build_innovation` | Países con periodos faltantes: los rezagos contaban filas. En una simulación, la respuesta del estado bajo en el horizonte 4 era 0.44 en lugar de 0.21. Las filas con NaN afectaban también a las dos funciones de innovaciones. | La serie de cada país está completa entre su primera y su última fecha. | Reconstruya las innovaciones y vuelva a estimar. Las observaciones que siguen a un periodo faltante ya no tienen innovación. |
| `puremacro preflight`, `lp-grid`, `workbench`, `compare-irfs` y `scorecard` en la línea de comandos, y las herramientas de `puremacro-mcp` que leen un CSV | Las líneas del archivo terminan en una coma (o un tabulador, en un TSV) que el encabezado no tiene. Cada columna recibía los valores de la siguiente y la última quedaba vacía, así que las estimaciones usaban otras variables y no las solicitadas. | Las líneas tienen tantas comas como el encabezado, o el cuadro provino de Python, JSON o Parquet. | Vuelva a ejecutar con el mismo archivo. |
| `run_macro_monitor`: proyecciones locales | Falta `y` o `x` en algún mes o trimestre: la fila se eliminaba y los rezagos la saltaban. | El panel tiene varios países y no le faltan valores de `y` ni de `x`. En ese caso las respuestas se sostienen; para sus bandas vea la fila sobre pocas unidades o pocos periodos. | Vuelva a ejecutar el monitor. |
| Errores estándar, bandas y asteriscos de significancia de `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `cce_panel_lp`, `cce_mg_panel_lp`, `mean_group_panel_lp`, `lp_did`, `climate_annual_lp`, `climate_mediation_lp`, `pooled_with_dk_se`, `run_experiment(method='panel_lp')` de `puremacro.experiment`, las proyecciones de panel de `run_empirical_structural_workbench`, `puremacro lp-grid` y `puremacro workbench`, y las proyecciones locales de `run_macro_monitor` | Pocas unidades o pocos periodos. Con 8 unidades y 60 trimestres, las bandas agrupadas nominales de 90% cubrían 82% en el impacto y 70% en el horizonte 4. Las bandas de LP-DiD con 5 unidades tratadas de 10 cubrían 57% en el impacto. Los estadísticos F de primera etapa de `panel_lp_iv` eran demasiado grandes. | Las estimaciones no cambian. Las bandas son ahora más anchas en todos los casos: alrededor de 2% o menos con 100 unidades y 120 periodos, 5% con 40 unidades, 11% con 20 y 32% con 8. En `panel_lp_dk` también importa el número de periodos: alrededor de 7% con 30 periodos, sea cual sea el número de unidades. | Recalcule, sobre todo con menos de unas 30 unidades. La cobertura mejora a 91% y 82% en el primer ejemplo y a 67% en el segundo, así que las bandas de LP-DiD con pocas unidades tratadas siguen siendo demasiado estrechas. `lp_iv_lewbel`, `estimate_distributional_lp` y `spatial_lp` siguen sin corrección. `small_sample_correction=False` reproduce los números anteriores en `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `cce_panel_lp`, `cce_mg_panel_lp`, `mean_group_panel_lp` y `lp_did`; `pooled_with_dk_se`, `climate_annual_lp`, `climate_mediation_lp`, `run_experiment` y `run_macro_monitor` no tienen este argumento. |
| Estadísticos de primera etapa y de instrumentos débiles: `mop_f` y las cotas de Anderson-Rubin de `lp_iv` y `la_lp_iv`, `first_stage_f` de `la_lp_iv` y de `lp_iv` con varios instrumentos, `cond_f_H` y `cond_f_L` de `lp_state_dep_iv`, y sus `first_stage_f_H` y `first_stage_f_L` con `transition='logistic'`; y `olea_pflueger_f`, `anderson_rubin_test` e `instrument_influence` con controles | Una variable con un nivel grande en la regresión: el PIB en niveles junto a una tasa, 100 veces el logaritmo del PIB junto a una tasa en decimales, o 100 veces el logaritmo del PIB en unidades de la moneda (alrededor de 3,000), aun junto a tasas en porcentaje. Los números eran incorrectos sin aviso, en algunas muestras por más de 100%. Con `transition='threshold'`, `cond_f_H` y `cond_f_L` podían ser incorrectos en cualquier unidad. | Los coeficientes, los errores estándar y sus bandas eran correctos. Salvo con un umbral, los estadísticos se sostienen si todas las variables están en logaritmos con las tasas en decimales, o si todas son tasas y tasas de crecimiento en porcentaje. Las regresiones con 100 veces logaritmos deben ejecutarse de nuevo. Con un umbral e `interact='all'`, `cond_f_H` y `cond_f_L` se sostienen si son iguales a `first_stage_f_H` y `first_stage_f_L`, como debe ser. | Vuelva a ejecutar. Un instrumento que parecía fuerte puede ser débil, y al revés. |
| `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `lp_panel`, `lp_did`, `cragg_donald_f`, `kleibergen_paap_f` y `olea_pflueger_f` con una variable que los efectos fijos o los controles explican por completo; también a través de `pooled_with_dk_se`, `climate_annual_lp`, `climate_mediation_lp`, `run_experiment(method='panel_lp')`, `run_empirical_structural_workbench` y `run_macro_monitor`, que llaman a las dos primeras | Un choque, control o instrumento sin variación propia, como un choque constante dentro de cada país junto a efectos de país. El resultado podía provenir del error de redondeo, sin aviso. Con un solo choque el error estándar era enorme; con dos instrumentos, la F de la primera etapa fue la mitad de su valor en un ejemplo. | Cada choque, control e instrumento tiene variación que los efectos fijos y los controles no explican. | Vuelva a ejecutar. Estas funciones ahora emiten un error que indica la posición de la variable; elimínela. |
| `mean_group_panel_lp`, `cce_panel_lp`, `cce_mg_panel_lp`, `smooth_lp`, `bai_perron_regression`, `quandt_andrews_supF`, `romer_romer_clean` y `monthly_dl` con variables en niveles | (a) `mean_group_panel_lp` dejaba fuera, sin aviso, a los países cuyas variables tenían tamaños muy distintos, como el PIB en miles de millones junto a una tasa. (b) En las demás funciones se perdía un coeficiente cuando una variable era muy grande, como el PIB en unidades de la moneda junto a una tasa. | (a) `n_entities_used` es igual al número de países con al menos `min_obs` periodos. (b) Todas las variables están en logaritmos, tasas o porcentaje. | Vuelva a ejecutar. |
| `forecast.diebold_mariano`, `forecast.giacomini_white`, `forecast.klic_amisano_giacomini` | Estadísticos y valores-p con `h > 1`. Con errores traslapados, las pruebas rechazaban la igualdad de precisión entre 8 y 10% de las veces a un nivel nominal de 5%. | `h = 1`. | Recalcule las comparaciones a varios pasos, sobre todo las que tienen valores-p entre 0.01 y 0.10. `kernel='bartlett'` reproduce los números anteriores. |
| `forecast.mcs.model_confidence_set`, `nowcast.combine.model_confidence_set`, `nowcast.combine.rank_weight` | Bastaba una pérdida faltante para que `forecast.mcs` conservara todos los modelos con un valor-p de 1. La función de nowcast daba ponderación cero a todos los modelos, y `rank_weight` colocaba en último lugar al modelo con el valor faltante. | Las pérdidas, los pronósticos y los valores realizados estaban completos. | Busque NaN en los datos, elimine los periodos afectados para todos los modelos y vuelva a ejecutar. |
| `forecast.combine_forecasts` y `nowcast.bates_granger`, `nowcast.inverse_mse`: ponderaciones y pronóstico combinado | 0.92.0 a 7.1.1. (a) Bates-Granger: se sumaba una constante de 1e-10 a los errores al cuadrado, fuera cual fuera su unidad, lo que acerca las ponderaciones a la igualdad. Para tres pronósticos de la varianza de los rendimientos diarios del peso en decimales, las ponderaciones eran 0.95, -0.28 y 0.32 en lugar de 1.49, -0.71 y 0.22. (b) Inverso del error cuadrático medio: un piso de 1e-12 hacía parecer iguales a los modelos con errores menores. | (a) Las raíces del error cuadrático medio de los pronósticos superan cerca de 0.01, o cerca de 0.001 cuando la correlación entre los errores de dos modelos cualesquiera es menor que 0.99. Los pronósticos puntuales en porcentaje siempre lo cumplen. (b) Todas las raíces del error cuadrático medio superan 1e-6. | Vuelva a ejecutar. Multiplicar pronósticos y errores por 100 (por 10,000 si son varianzas) antes de la llamada da las ponderaciones correctas también en las versiones anteriores. |
| `forecast.mcs.model_confidence_set` con pérdidas en unidades muy pequeñas | 0.93.0 a 7.1.1. Las diferencias entre modelos menores que 1e-12 contaban como empates, así que modelos que debían rechazarse seguían en el conjunto con un valor-p de 1. Con errores al cuadrado de pronósticos de la varianza de rendimientos en decimales, los valores-p eran incorrectos con una volatilidad de 0.3% diario, y el propio conjunto con 0.2% o menos. Cuando dos modelos son casi iguales, como dos variantes de GARCH, los valores-p eran incorrectos con cualquier volatilidad: 1.00 en lugar de 0.79 con 2% diario. | Las pérdidas son errores, o errores al cuadrado, de pronósticos en porcentaje o en niveles. Con pérdidas en otras unidades, el resultado se mantiene si la misma llamada con las pérdidas multiplicadas por 1e8 devuelve los mismos valores-p. | Vuelva a ejecutar, o multiplique las pérdidas por una constante como 1e8, que da el conjunto correcto también en las versiones anteriores. |
| `forecast.diebold_mariano`, `giacomini_white`, `klic_amisano_giacomini`, `crps_gaussian`, `crps_ensemble`, `combine_forecasts`, `losses_from_forecasts`, `forecast_penalized`, y las combinaciones y puntuaciones de `nowcast`: entradas con fechas | Dos Series o tablas de igual longitud con fechas distintas, o con las mismas fechas en otro orden, se emparejaban fila por fila sin ningún mensaje. En un ejemplo, el valor-p de Diebold-Mariano era 0.67 en lugar de 0.08. | Todas las entradas tenían las mismas fechas en el mismo orden, o eran arreglos que usted había alineado. | Compare los índices de sus entradas. Si difieren, reúnalas en una sola tabla, elimine las filas incompletas y vuelva a ejecutar; las funciones producen ahora un error. |
| `forecast.crps_gaussian` con una desviación estándar de cero | 0.92.0 a 7.1.1. La puntuación era 0, un pronóstico perfecto, en lugar del error absoluto. | Todos los `sigma` eran positivos. `nowcast.crps_gaussian` no está afectada. | Vuelva a ejecutar. |
| `forecast.forecast_penalized`: `selected_features`, `summary()`, `to_frame()` y `plot()` | Coeficientes menores que 1e-5 en las unidades de los datos, por ejemplo un crecimiento en decimales explicado por variables en miles. Predictores que estaban en el modelo aparecían como no seleccionados. | Usó solo `forecast`, `coefficients` u `optimal_lambda`, que eran correctos, o la variable objetivo y los predictores están en unidades similares. | Tome los predictores con `coefficients` distintos de cero, o vuelva a ejecutar. |
| `tests.breaks.bai_perron`, `tests.breaks.bai_perron_regression`, `uncertainty.bai_perron_breaks` | El número de quiebres seleccionado. Los valores críticos bajaban al añadir quiebres, se ignoraba `alpha` y no se tenía en cuenta el número de regresores; entre 11 y 13% de las muestras con un solo quiebre verdadero recibía un segundo. | Fijó `force_m`, o usó las fechas de quiebre para un número de quiebres elegido por usted. `quandt_andrews_supF` no está afectada. | Repita la selección. Para series persistentes use `hac_lags='auto'`, porque la prueba por defecto supone errores no correlacionados; ahora avisa. |
| `cointegration_modern.phillips_ouliaris`: `z_t` y `z_alpha` | Todos los `z_t`, y todos los `z_alpha` salvo con `lags=0`. El error es grande cuando los residuos tienen correlación serial. En simulaciones sin cointegración y con 250 observaciones, una prueba al 5% no rechazó nunca cuando los cambios de las series tenían una autocorrelación de 0.5, y rechazó en 80% de las muestras cuando era de -0.5. | `z_alpha` con `lags=0`. Con `lags=0`, `z_t` estaba demasiado cerca de cero por un factor de alrededor de 1 - 1/(2T): 0.2% con 250 observaciones. | Repita todas las pruebas. Los estadísticos corregidos coinciden con los de `arch`. Con una autocorrelación negativa fuerte, la propia prueba sigue rechazando con demasiada frecuencia. |
| `dfgls_test`: `decision` y valores críticos | Una constante con cualquier número de observaciones, o una tendencia con menos de 50. Los valores críticos eran los de una muestra muy larga. Con una constante y 40 observaciones, una prueba al 5% rechazaba una raíz unitaria verdadera 12% de las veces. | La decisión anterior no rechazaba la raíz unitaria, o la prueba usó una tendencia y 50 observaciones o más. El estadístico no cambia, salvo en las muestras cortas de la fila sobre rezagos automáticos; ahí no se sostiene ninguna decisión anterior. Para el valor-p vea la fila sobre los valores-p. | Compare el estadístico con los nuevos valores críticos. |
| `OLSResult.f_test` y `ols(...).f_test` | (a) Errores estándar agrupados en dos dimensiones, o errores estándar HAC con `kernel='uniform'` o con una función propia. La covarianza de las restricciones podía tener valores propios negativos. La F era entonces negativa con un valor-p de 1, o positiva y sin significado. (b) Pruebas conjuntas de coeficientes de variables de tamaños muy distintos, como el PIB en millones y una tasa: uno de ellos quedaba fuera, no siempre con un aviso. | (a) Los errores se agruparon en una dimensión, o no se agruparon y se usó el kernel de Bartlett por defecto. (b) Se probó un solo coeficiente, o las variables probadas están en logaritmos, tasas o porcentaje. | Vuelva a ejecutar. En (a) el resultado ahora es NaN con un aviso; pruebe menos restricciones, agrupe en una sola dimensión o use el kernel por defecto. |
| `synthetic_control` en `puremacro.synthetic_control` y en `puremacro.causal`: pesos, brecha y resultados de placebo | El resultado toma valores de alrededor de 1 o menores, o mayores que cerca de 200. La búsqueda de los pesos de los donantes se detenía antes de tiempo en el primer caso y fallaba en el segundo. Con resultados cercanos a 1,000, el error de ajuste previo al tratamiento era por lo común 5 veces el mínimo posible, y un efecto de 1 se desviaba hasta 7.2 en `puremacro.synthetic_control` y 1.7 en `puremacro.causal`. Con resultados cercanos a 1 se desviaba hasta 0.02 en `puremacro.causal`, y cerca de 0.1, hasta 0.8. | El resultado toma valores entre cerca de 5 y 200, como un índice o un porcentaje: un efecto de 1 era entonces correcto hasta tres decimales. | Vuelva a ejecutar. Los pesos son ahora los mismos en cualquier unidad. |
| `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `estimate_distributional_lp`, `spatial_lp` y `spatial_did` con efectos de entidad y de periodo; `panel_lp_sigma_iv`, `panel_lp_two_shocks` y `panel_lp_level_vs_sigma` de `puremacro.teaching.garch_iv` con `fe="two-way"` | (a) Paneles en los que cada entidad se observa solo en unos cuantos de muchos periodos, como una encuesta rotativa. Las medias de entidades y periodos se quitaban 200 o 500 veces como máximo, lo que ahí no basta. Con cada entidad observada en 6 de 60 periodos, la respuesta de `panel_lp` un periodo después era 0.25 en lugar de 0.11. (b) Las tres funciones de `teaching.garch_iv` las quitaban una sola vez, lo que es incorrecto en cualquier panel no balanceado: en un panel rotativo el coeficiente era 0.86 en lugar de 0.50. | El panel está balanceado. En (a), también un panel con huecos dispersos, en el que la mayoría de las entidades se observa en la mayoría de los periodos. | Vuelva a estimar. El resultado es ahora igual al de la regresión con una variable indicadora por entidad y por periodo. |

### Finanzas, sorpresas y deuda

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `portfolio.optimize_portfolio` y `markowitz_frontier` con rendimientos y `cov` | La unidad de `cov` se deducía de su tamaño. Una covarianza por periodo mucho mayor que la de la muestra (ventanas de tensión, pronósticos de volatilidad) se leía como anual, y una covarianza anual de una muestra tranquila, como por periodo. La volatilidad y la razón de Sharpe se desviaban en un factor de sqrt(`periods_per_year`), y las ponderaciones de Kelly diferían de las que implica la covarianza. | No se pasó ninguna covarianza, los rendimientos esperados se pasaron como vector, o la covarianza por periodo era cercana a la de la muestra. | Vuelva a ejecutar. Una covarianza que acompaña a rendimientos es ahora por periodo. Si la suya es anual, pase `cov_units='annual'`; sin esa opción el resultado sería ahora incorrecto, con un aviso en la mayoría de los casos. |
| `portfolio.optimize_portfolio(method='risk_parity')` | Activos que casi se compensan entre sí (correlación cercana a -1) o más activos que observaciones. El solucionador se detenía antes de tiempo sin avisar y las contribuciones al riesgo no eran iguales; algunas eran negativas. | La covarianza estaba bien condicionada. Para comprobar un resultado anterior sin cotas activas, todas las `risk_contributions` son 1/N. | Vuelva a ejecutar si las `risk_contributions` del resultado anterior difieren de 1/N. |
| `portfolio.optimize_portfolio(method='max_sharpe')` y el portafolio de tangencia de `markowitz_frontier` | Resultados con razón de Sharpe negativa. La búsqueda podía detenerse en un óptimo local, en algunos casos aunque un activo superaba la tasa libre de riesgo. | La razón de Sharpe reportada era positiva. | Vuelva a ejecutar todos los casos con `sharpe_ratio` negativo. |
| `portfolio.optimize_portfolio` con un rendimiento objetivo, sin covarianza, o con `method='hrp'` | (a) Un objetivo fuera del rango alcanzable devolvía el portafolio de esquina más cercano. (b) Con rendimientos esperados sin `cov` se usaban una volatilidad de 20% y correlación cero para todos los activos. (c) `method='hrp'` ignoraba `rf` en la razón de Sharpe, e ignoraba `cov` cuando se pasaban rendimientos. | (a) El objetivo era alcanzable. (b) Se proporcionó una covarianza o rendimientos. (c) `rf=0` y sin `cov`. | Compruebe si `expected_return` coincide con el objetivo que pidió, y vuelva a ejecutar. Los casos (a) y (b) producen ahora un error. |
| Funciones de portafolio con una covarianza o una vista con etiquetas | Un DataFrame de covarianzas cuyos activos estaban en otro orden que los rendimientos o los rendimientos esperados, o una matriz `P` de Black-Litterman dada como DataFrame o Series en otro orden. Se ignoraban las etiquetas y las filas se leían por posición. | Las etiquetas seguían el orden de los activos, o los datos eran arreglos sin etiquetas. | Vuelva a ejecutar. Las etiquetas se emparejan ahora por nombre, y una covarianza con filas y columnas en distinto orden produce un error. |
| `portfolio.black_litterman` | (a) `cvar_95` en todas las llamadas: con datos mensuales era alrededor de 3.4 veces menor de lo debido. (b) `expected_return`, `volatility` y `sharpe_ratio` estaban en la unidad de los datos aunque se documentaban como anuales. | (a) Los datos eran anuales y se quería un CVaR mensual. (b) Los datos eran anuales. En ambos casos, solo se usaron las ponderaciones o los rendimientos posteriores de `metadata`. | Vuelva a ejecutar. Pase `periods_per_year` (12 para datos mensuales, 1 para anuales) para obtener estadísticos anualizados. |
| Funciones de portafolio llamadas sin `periods_per_year` con datos que no son mensuales | `optimize_portfolio`, `markowitz_frontier`, `hierarchical_risk_parity`, `backtest_portfolio`, `simulate_wealth_glidepath`, `all_weather_portfolio` y `factor_attribution` anualizaban con 12. La volatilidad diaria era menor de lo debido en un factor de sqrt(21), y el rebalanceo `'quarterly'` ocurría cada tres filas. | Los datos eran mensuales o se pasó `periods_per_year`. | Vuelva a ejecutar. La frecuencia de los datos con fechas se reconoce ahora. Para arreglos sin fechas, pase `periods_per_year`. |
| `portfolio.backtest_portfolio`: ponderaciones y rendimientos faltantes | Un activo con el nombre mal escrito se descartaba y las demás ponderaciones se reescalaban para sumar uno. También se reescalaban las ponderaciones que suman menos de uno. Un rendimiento faltante daba una razón de Sharpe de 0.0. | Todos los nombres coincidían, las ponderaciones sumaban uno y no faltaba ningún rendimiento. | Vuelva a ejecutar. La ponderación restante es ahora efectivo que rinde `rf`; divida las ponderaciones entre su suma si quería invertir todo. |
| `portfolio.factor_attribution`, `classify_macro_quadrants`, `all_weather_portfolio` y la referencia (`benchmark`) del backtest | Dos entradas con fechas, de igual longitud pero con fechas distintas: las filas se emparejaban por posición. Los valores faltantes de crecimiento o inflación se clasificaban como `'deflationary_bust'`. | Las entradas compartían las mismas fechas y no tenían valores faltantes. | Vuelva a ejecutar. Las fechas se emparejan ahora. Las fechas guardadas como texto no: convierta el índice con `pd.to_datetime`. Lo mismo vale para `puremacro.asset_pricing`, donde un `PeriodIndex` necesita además `.to_timestamp()`. |
| `hfi.jk_median_target` | Todos los resultados. La función devolvía `(rate - asset)/sqrt(2)` y `(rate + asset)/sqrt(2)`, fueran cuales fueran los datos. | Nunca. | Vuelva a ejecutar, y vuelva a estimar cualquier VAR que haya usado estos choques como instrumentos. |
| `fetch.yahoo.fetch_realized_vol` (`rv_m` y `rv_q` en `build_panel`) | Todos los valores eran mayores de lo debido en un factor igual a la raíz cuadrada de los días de negociación del periodo: alrededor de 4.6 veces en datos mensuales y 8 en trimestrales. | El nivel no importaba. Los usos estandarizados, como el índice compuesto de incertidumbre, solo se vieron afectados a través del número de días de negociación. | Vuelva a descargar la serie. Una corrección aproximada divide los valores anteriores entre la raíz cuadrada del número de rendimientos diarios de cada periodo. |
| `hfi.gk2015_surprise`: conteo de días | Sorpresas construidas como decía la documentación, contando el día del anuncio como restante: el factor de escala era T/(T-d+1) en lugar de T/(T-d), así que las sorpresas eran menores de lo debido, 6% para el 16 de diciembre de 2008. | Se pasaron los días posteriores al anuncio. | Pase `days_in_month` menos el día del anuncio. Para los últimos siete días de un mes, pase `next_month_pre` y `next_month_post`. La función no puede detectar el conteo anterior. |
| `hfi.aggregate_to_period` y `hfi.jk_poor_man` | Una sorpresa faltante contaba como cero, igual que un periodo sin anuncio. | No faltaba ninguna sorpresa. | Vuelva a ejecutar. Elimine antes los anuncios faltantes si quiere que cuenten como ausencia de anuncio. |
| `sovereign.fit_stochastic_dsa_from_data` y el informe soberano con datos propios | Todas las proyecciones: el crecimiento, la tasa de interés y el balance primario partían de sus medias muestrales, no de la última observación. Un VAR estimado con radio espectral de 0.98 o más se reescalaba a 0.95 sin avisar. Las filas a ambos lados de datos faltantes se trataban como consecutivas. | La última observación era cercana a la media muestral, el VAR era claramente estacionario y ninguna fila estaba incompleta. `simulate_stochastic_dsa` con parámetros explícitos no está afectada. | Vuelva a ejecutar y lea los nuevos avisos. `initial_state='mean'` reproduce el punto de partida anterior. |
| `connectedness.spillover_index` | Todos los valores usaban un paso de pronóstico más del pedido. La diferencia es grande en horizontes cortos (27.1 en lugar de 21.1 a un paso en un caso simulado) y disminuye lentamente cuando las series son persistentes. Con una raíz máxima del VAR de 0.98 o 0.99, el índice total cambió hasta en unos 2 puntos a 10 pasos, 0.9 a 20 y 0.5 a 30, y las transmisiones netas cercanas a cero cambiaron de signo. Los paneles con filas faltantes dentro de la muestra tenían además rezagos falsos. | No faltaba ninguna fila dentro de la muestra, el horizonte era de 20 o más y la raíz máxima del VAR es de 0.9 o menos: en simulaciones, los índices cambiaron a lo sumo alrededor de 0.1 puntos y ninguna transmisión neta cambió de signo. Con una raíz máxima de 0.7 o menos, lo mismo vale desde 10 pasos. | Vuelva a ejecutar si el horizonte era corto, las series son persistentes o faltaban filas. `fevd_horizon=H+1` reproduce un valor anterior en H. |
| `gar.fit_skewt_to_quantiles`, y el crecimiento en riesgo calculado con su ajuste | La búsqueda se detenía a menudo antes de tiempo, con una asimetría cercana a cero. Para los cuantiles -4, 0.5, 2.4, 3.9 y 6.5 daba una asimetría de -0.03 en lugar de -0.91 y una pérdida esperada al 5% de -7.1 en lugar de -8.7. | No hay una condición sencilla: 43 de 60 conjuntos aleatorios de cuantiles tenían un ajuste peor que el óptimo, y `success` no distingue los buenos. | Vuelva a ajustar todos los conjuntos. Las medidas de la cola son las más afectadas. |
| `gar.skewt_cdf`, `gar.skewt_ppf` y `SkewTFit.expected_shortfall` | Error numérico con cualquier número de grados de libertad. La pérdida esperada se cortaba a 30 unidades de escala y salía entre 1.4 y 4.6% menor en la cola de 5%, y entre 4 y 12% menor en la de 1%, con 2.5 a 3 grados de libertad. | El ajuste tiene cuatro o más grados de libertad y un error de cerca de 1.5% en la pérdida esperada no le importa. Las probabilidades de cola muy pequeñas pueden desviarse 5%. | Recalcule la pérdida esperada. |
| `volatility.garch_midas` (`midas.garch_midas`): `theta`, `w2`, `tau`, `sigma` y el resto del ajuste | 1.0.0 a 7.1.1. La búsqueda podía detenerse antes del máximo de la verosimilitud y aun así reportar `converged=True`. (a) Rendimientos en decimales con la volatilidad realizada como determinante (sin `x_lf`): `theta` se quedaba en 0 y `w2` en su valor inicial, como si la volatilidad realizada no tuviera efecto de largo plazo. (b) Rendimientos en porcentaje: la búsqueda podía terminar en un máximo inferior, a veces con el signo contrario de `theta`; ocurrió en 16 de 48 muestras simuladas cortas con la volatilidad realizada y en 6 de 48 con un determinante externo. (c) Rendimientos en decimales y un determinante externo con desviación estándar cercana a uno: `theta` era cercano, pero `w2` se quedaba cerca de su valor inicial. (d) Un determinante externo en unidades pequeñas, como un crecimiento en decimales: `theta` se quedaba en 0, en las 12 muestras simuladas con rendimientos en decimales y en 5 de ellas con rendimientos en porcentaje. (e) Un determinante externo en unidades grandes: `w2` se quedaba cerca de su valor inicial y, cuando la desviación estándar del determinante era de alrededor de 1,000 o más, `theta` era un número enorme sin significado y `loglik` era de alrededor de -1e10. (f) En los primeros `L` periodos, `tau` y `sigma` se calculaban con un determinante igual a cero: con un determinante cercano a 5, `sigma` era ahí entre 16% y 30% menor de lo debido en 12 muestras simuladas. | De (a) a (e): solo cuando el `loglik` del resultado anterior es igual al `loglik` de la versión actual con los mismos datos. `converged` no lo indica. (f): en los periodos posteriores a los primeros `L`, o cuando el determinante empieza cerca de cero. | Vuelva a ajustar todos los modelos. Al comparar unidades, `theta` para la volatilidad realizada es por unidad al cuadrado de los rendimientos: con rendimientos en decimales es 10,000 veces el valor en porcentaje. |
| `volatility.bekk_fit` | 0.92.0 a 7.1.1. Rendimientos en decimales, o series en unidades muy distintas: la búsqueda se detenía cerca de sus valores iniciales con `converged=True`. Con una volatilidad diaria de alrededor de 0.1%, la log-verosimilitud era entre 3 y 10 unidades menor de lo debido, y `A` y `B` seguían en 0.22 y 0.95 en la diagonal. | Las series tienen desviaciones estándar cercanas a uno, como los rendimientos en porcentaje. `ccc_fit`, `dcc_fit` y `garch11_fit` no están afectadas. | Vuelva a ejecutar. |
| Cuadros impresos de `midas.u_midas`, `midas.beta_midas` y `volatility.garch_midas` | Los coeficientes pequeños aparecían como 0.000 o 0.0000, por ejemplo los de un crecimiento en decimales sobre una variable en miles. | Usted leyó los coeficientes en los atributos del resultado, o ningún coeficiente aparecía como cero. | Vuelva a imprimir el cuadro. |
| `datasets.load_macro_quarterly`: columna `gdp_growth_annualized` | La descripción decía que era la inflación. Es el crecimiento del PIB real a tasa anual, y la tabla no tiene ninguna serie de precios. | Usted la usó como crecimiento del PIB. | Vuelva a estimar todo modelo que la haya usado como inflación. Para precios use `load_macro_monthly`. |

---

## 2026-12-22 — `forecast_penalized` dependía de las unidades de la variable objetivo, versiones 1.1.0 a 5.2.0

**Corregido en 5.4.2.** `forecast.forecast_penalized` estandarizaba los
predictores pero no la variable objetivo, mientras que la parte ridge de la red
elástica, los pesos adaptativos y la rejilla de penalizaciones tienen una escala
fija. Por eso los mismos datos en porcentaje y en decimales podían dar otra
penalización, otro conjunto de predictores y otro pronóstico. Ahora también se
estandariza la variable objetivo, de modo que el resultado no depende de sus
unidades, y `optimal_lambda` se refiere a datos estandarizados.

Medido en 5.2.0 con 120 observaciones y 30 predictores simulados, de los que
importan cuatro, multiplicando la variable objetivo por 0.001, 0.01, 1 y 100 y
dividiendo el pronóstico por el mismo número: la red elástica con
`alpha=0.5, adaptive=False` tenía 9, 6, 16 y 30 coeficientes distintos de cero y
pronosticaba 3.55, 3.54, 3.34 y 2.89; ahora tiene 9 y pronostica 3.49 en los
cuatro casos.
Con los argumentos por defecto el pronóstico iba de 3.22 a 3.65; ahora es 3.65
en los cuatro.

| Superficie | Condición afectada | No afectada cuando | Recomendación |
|---|---|---|---|
| `forecast_penalized`: `forecast`, `coefficients`, `selected_features`, `optimal_lambda` | La desviación estándar de la variable objetivo no es cercana a uno, y `0 < alpha < 1` o `adaptive=True`. Los argumentos por defecto cumplen la segunda condición. | La variable objetivo tenía una desviación estándar de uno. En el ejemplo anterior, el Lasso simple (`alpha=1, adaptive=False`) y la ridge simple (`alpha=0, adaptive=False`) daban el mismo pronóstico, salvo el Lasso con una desviación estándar de alrededor de 0.003; el Lasso adaptativo daba el mismo pronóstico con una desviación estándar de uno o más. | Vuelva a ejecutar con 5.4.2 o posterior. En una versión anterior, divida la variable objetivo por su desviación estándar antes de la llamada y multiplique después por ella el pronóstico y los coeficientes. |

---

## 2026-11-12 — Correcciones econométricas, estructurales y de procedencia de datos en 6.4.0, versiones hasta 6.3.0

**Corregido en la [versión 6.4.0 publicada](https://pypi.org/project/puremacro/6.4.0/)** (véase `CHANGELOG.md` para el detalle completo).
Once condiciones de números incorrectos o sustitución silenciosa en conectores de datos,
proyecciones locales, solucionadores estructurales e inferencia con IV débiles/bootstrap
quedan corregidas en 6.4.0:

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| Listas deterministas `shocks; ... values` en `.mod` | Literales con signo separados por espacios (`values .02 -.01 -.01;`) o expresiones entre paréntesis sucesivas se sumaban en un único escalar | Especificaciones separadas por comas, entre corchetes o de un solo periodo | Vuelva a ejecutar escenarios deterministas multiperiodo con valores con signo separados por espacios. |
| `var.identify.sign_zero` | La orientación de columnas y la verificación conjunta de restricciones de signo/cero/ortogonalidad podían aceptar una columna que violaba una restricción | Identificación de Cholesky pura o casos verificados externamente | Vuelva a verificar matrices de impacto de signo/cero aceptadas previamente. |
| BLS LAUS (`fetch.bls` / paneles laborales estatales y por condado) | Los códigos de medida `04` (desempleo) y `06` (fuerza laboral) estaban intercambiados | Empleo (`05`) y tasa de desempleo (`03`) | Reconstruya los paneles LAUS guardados y las series derivadas de fuerza laboral desde los insumos crudos. |
| Descargas de transición energética (`fetch.energy`) | Países faltantes o fallos de descarga de Ember sustituían en silencio datos de prueba del repositorio | Uso explícito de `csv_path` fuera de línea o descargas completas en vivo | Vuelva a descargar tablas guardadas de transición energética que pudieran contener filas implícitas de prueba. |
| `dsge._sylvester.solve_generalized_sylvester_order3` | La perturbación de tercer orden con bloques de Schur estables reales (`1x1`) y complejos conjugados (`2x2`) omitía `T1[0,0] * T2[0,0]` en ternas `(1,1,2)` | Perturbación de primer o segundo orden, o tercer orden con eigenvalores puramente reales | Vuelva a resolver modelos DSGE de tercer orden con raíces complejas y revise `diagnose_perturbation`. |
| `sovereign.dsa.simulate_stochastic_dsa` | El modo predeterminado `frequency="quarterly"` con `exact_compounding=True` dividía tasas porcentuales entre `100` en lugar de `/400` trimestral (APR) o `(1 + r/100)**0.25 - 1` | `exact_compounding=False` o simulaciones anuales | Vuelva a ejecutar trayectorias trimestrales de DSA con capitalización exacta; pase `frequency="annual"` para horizontes anuales. |
| `inference.weak_iv.kleibergen_paap_f` y `narrative.validate.weak_iv_summary` | Con múltiples regresores endógenos ($k > 1$) no se formaba el estadístico de Wald de rango reducido (`rk`) de Kleibergen y Paap (2006); `weak_iv_summary` mezclaba controles parcializados y sin parcializar | Un único endógeno ($k = 1$) en `kleibergen_paap_f` sin controles exógenos en `weak_iv_summary` | Recalcule estadísticos $F$ de Kleibergen–Paap multiendógenos y cuadros resumen de IV débiles. |
| Inicialización de previas en `inference.smc` / `dsge.bayesian` | Las previas acotadas recortaban simulaciones fuera de rango con `np.clip`, concentrando masa puntual en `lb`/`ub` | Previas no acotadas o con masa despreciable fuera de `[lb, ub]` | Vuelva a ejecutar SMC cuando la masa previa cerca de `lb`/`ub` sea relevante. |
| `var.identify.proxy.proxy_svar` | El bootstrap wild predeterminado bajo covarianza en forma reducida $\Sigma_u$ no escalar distorsionaba la amplitud asintótica de las bandas (Jentsch y Lunsford 2019) | IRF puntuales o covarianza escalar homocedástica | Reestime bandas de confianza de proxy-SVAR con el modo predeterminado `bootstrap="mbb"`. |
| `trade.optimal_tariffs.evaluate_national_welfare(..., metric="geary_khamis")` | Vectores de estado crudos, el deflactor de `XN` y los precios de referencia contrafactuales no se anclaban a $\pi^{\text{base}}$ ni a precios de comprador de inversión | Métricas de bienestar distintas de Geary–Khamis | Recalcule comparaciones contrafactuales de PIB real Geary–Khamis suministrando `base_equilibrium`. |
| `lp.panel_lp_iv` | Empleaba un regresor ajustado en dos etapas en lugar de 2SLS genuino con efectos fijos bidireccionales por horizonte y residuos estructurales de segunda etapa | LP de panel lineal (`panel_lp`) y `lp_iv` de series de tiempo | Reestime regresiones LP-IV de panel para obtener estimadores 2SLS con efectos fijos bidireccionales y errores agrupados por entidad. |

---

## 2026-10-22 — `STEADY_STATE()` usaba valores de la trayectoria, reproducido en 5.4.2

**Corregido en la [versión 5.5.0 publicada](https://pypi.org/project/puremacro/5.5.0/).** En una trayectoria no lineal, `STEADY_STATE(expr)`
podía evaluar la expresión con los valores corrientes de la trayectoria aunque
su derivada se trataba como cero. Una regla como
`tax = rate * STEADY_STATE(output)` podía cambiar su referencia al cambiar la
producción. La convergencia del solucionador no demostraba que se hubieran
resuelto las ecuaciones pretendidas.

Vuelva a ejecutar los cálculos afectados de previsión perfecta, MCP, choques
sorpresa, extended path y OccBin con la corrección. Los modelos sin este operador
no están afectados por este defecto concreto. La referencia ahora permanece
fija al evaluar la trayectoria y los jacobianos. Se rechazan variables exógenas
dentro del operador, igual que en Dynare.

Las asignaciones terminales también conservan su significado: un bloque
`endval` de `.mod` fija valores literales de frontera; seguido de `steady`, o
con la opción admitida `endval_steady`, solicita resolver un equilibrio terminal.
Los casos de referencia ejecutados en Dynare distinguen valores terminales de
3 y 2. En llamadas de Python, `y_end` explícito tiene prioridad; un `endval`
con sólo valores exógenos solicita resolver el estado estacionario terminal.

Véanse la [incidencia #177](https://github.com/jalonso1979/puremacro/issues/177) y
los [casos de referencia versionados](https://github.com/jalonso1979/puremacro/tree/main/tests/fixtures/dynare_issue_177).

---

## 2026-10-03 — la tabla ICIO incluida en las versiones hasta 4.8.1 colocaba mal la demanda final del resto del mundo, todas las versiones hasta 4.8.1

**No es un defecto del solucionador; es un segundo defecto de los datos
incluidos, hallado al reconstruirlos. La tabla no se distribuye desde 5.0.**

Al reconstruir la tabla multipaís incluida a partir de la edición pública de la
OCDE aparecieron dos defectos de indexación en la agregación que la había
producido, además de la fuente dañada registrada el 2026-09-22. En el bloque que
reensambla la tabla alrededor del país resto del mundo (ROW), las ventas de
demanda final de ROW a los demás países se escribían en el bloque intermedio,
dejando vacío el bloque de demanda final de ROW, y las celdas de impuestos y
valor agregado de las propias columnas de demanda final de ROW se escribían en
sus filas de flujos. Toda cifra derivada de esa tabla hereda ambos defectos.
Las versiones 4.6.0 a 4.8.1 distribuían además una segunda tabla, construida a
partir de la edición limpia OCDE 2020 con la agregación corregida
(`source="oecd2020"`); 5.0 no distribuye ninguna de las dos.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `load_icio_data()` sin `source=`, o con `source="legacy"`, versiones hasta 4.8.1 | Cualquier cifra calculada con la tabla devuelta | `source="oecd2020"` (4.6.0 a 4.8.1) | Desde 5.0, `load_icio_data()` devuelve una tabla reconstruida a partir de la edición OCDE ICIO 2019 comprobada por MD5 (véase [la nota de datos de comercio](spatial_and_trade_ge.md)); vuelva a calcular con ella o con una tabla nativa. `source="legacy"` lanza `ValueError`. |
| Los lectores nativos (`load_oecd_icio_granular`, `puremacro.trade.mrio.read_oecd_native`) | Ninguna: leen los archivos nativos por etiquetas | — | Sin cambios. |

---

## 2026-10-02 — Grados de libertad de la posterior de Σ en `minnesota_gibbs`, versiones 0.92.0 a 4.4.0

**Corregido después de 4.4.0** (véase la sección Unreleased de `CHANGELOG.md`).
Bańbura, Giannone y Reichlin (2010; ECB WP 966, p. 12, ec. 7) añaden la
previa impropia `|Ψ|^-(n+3)/2` a las observaciones ficticias, lo que da
`Ψ | Y ~ iW(Σ̃, T_d + 2 + T - k)`. `minnesota_gibbs` usaba `T_d + T - k`. La
media posterior de Σ, `Σ̃ / (ν - n - 1)`, era por tanto demasiado grande en el
factor `(ν - n + 1)/(ν - n - 1)`: 5.3% en un VAR(1) de 3 variables con 39
observaciones, 1.0% con 3 variables, 4 rezagos y 200 trimestres. Los
coeficientes simulados heredan la escala a través de `Σ ⊗ (X*'X*)⁻¹`, así que
su dispersión posterior era demasiado amplia en cerca de la mitad de ese
porcentaje. La media posterior de los coeficientes (`A_mean`,
`intercept_mean`), `minnesota_posterior` y la verosimilitud marginal de
`minnesota_optimal_lambda` no se ven afectadas.

| Superficie | Condición afectada | No afectada cuando | Recomendación |
|---|---|---|---|
| `Sigma_draws`, `nu_post` y bandas posteriores de `A_draws`/`intercept_draws` de `minnesota_gibbs` | siempre | estimaciones puntuales de `A_mean`/`intercept_mean` | Vuelva a correr; el efecto decrece como `2/(T + T_d - k - n)`. |

### ¿Le afecta?

```python
T, n = Y.shape                              # sus datos y el orden de rezagos p
nu_old = (T - p) + (n * p + n + 1) - (n * p + 1)   # T + T_d - k que usaba 4.4.0
(nu_old - n + 1) / (nu_old - n - 1) - 1     # sobreestimación relativa de E[Σ | Y]
```

### Qué hay que volver a correr

- Bandas de credibilidad de respuestas al impulso, pronósticos y
  descomposiciones de varianza calculadas con simulaciones de
  `minnesota_gibbs`, sobre todo con muestras cortas o sistemas grandes.

---

## 2026-10-02 — Los solvers de splines y Smolyak ignoraban `gamma` y resolvían utilidad logarítmica en sus métodos de Bellman, versiones 3.3.0 a 4.4.0

**Corregido después de 4.4.0** (véase la sección Unreleased de `CHANGELOG.md`).
Tres errores relacionados en el modelo de crecimiento incorporado de
`puremacro.vfi.splines` y `puremacro.vfi.smolyak`, verificados con la ecuación
de Euler del modelo CRRA escrita a mano:

1. Ambos leían solo `params["sigma"]`. `params={"gamma": 2}` (la grafía de
   `CollocationProblem`, `FEMProblem` y los motores discretos) resolvía en
   silencio utilidad logarítmica: residuo de Euler 0.151 (splines) y 0.0345
   (Smolyak, 2 capitales) en la política devuelta, que informaba
   `converged=True`.
2. El solver de Bellman con splines (`method="bellman"`) usaba utilidad
   logarítmica con cualquier curvatura: residuo 0.151 con `sigma=2`.
3. `solve_smolyak(method="bellman")` iteraba sobre la política cerrada
   `k'_m = alpha_m beta Y` de utilidad logarítmica con depreciación total y la
   devolvía con `converged=True` para cualquier `sigma`, `gamma`, `delta` o
   `return_fn` (residuo 0.0345 con `sigma=2`). Ahora lanza
   `NotImplementedError` fuera de ese caso.

| Superficie | Condición afectada | No afectada cuando | Recomendación |
|---|---|---|---|
| splines y Smolyak con `method="euler"` | `params` tiene `gamma` y no `sigma` | se da `sigma`, o curvatura 1 | Vuelva a correr con la versión corregida, o pase `sigma`. |
| splines con `method="bellman"` | `sigma` (o `gamma`) ≠ 1 | utilidad logarítmica | Vuelva a correr con la versión corregida. |
| `solve_smolyak(method="bellman")` | `sigma`/`gamma` ≠ 1, `delta` ≠ 1 o un `return_fn` | utilidad logarítmica con depreciación total | Use `method="euler"`. |

### ¿Le afecta?

```python
p = problem.params
curv = p.get("sigma", p.get("gamma", 1.0))
("gamma" in p and "sigma" not in p and curv != 1.0) \
    or (problem.method == "bellman" and (curv != 1.0 or p.get("delta", 1.0) != 1.0))   # True → vuelva a correr
```

### Qué hay que volver a correr

- Políticas, funciones de valor, valores marginales y gradientes IFT de estos
  solvers con utilidad no logarítmica (y, para Bellman con Smolyak,
  depreciación parcial).

---

## 2026-10-02 — `vif` con datos en niveles y constante, versiones 2.6.0 a 4.3.0

**Corregido en 4.4.0.** `inference.collinearity.vif` reproducía
`variance_inflation_factor` de statsmodels operación por operación, incluidas
sus regresiones auxiliares sobre los niveles sin centrar. Cuando la media de
los regresores es grande respecto a su dispersión, esas regresiones sufren una
cancelación catastrófica y el VIF pierde dígitos, o todos. Con una columna
constante explícita el VIF es exactamente invariante a desplazar cualquier
columna, así que las columnas no constantes se calculan ahora con datos
centrados; el resultado coincide con la aritmética racional exacta hasta
`0.33 * eps * max VIF` en diseños de prueba con medias de hasta `1e9`.

Medido en 4.3.0 (statsmodels devuelve los mismos números): tres regresores
normales estándar desplazados a media `1e7` daban 1.007122 frente a un exacto
de 1.007165 (`4e-5` relativo); una tasa de interés junto a un PIB en yenes
(escala `2e15`) daba 0.053, imposible porque todo VIF es al menos 1 (exacto:
1.005); y diseños aleatorios desplazados erraban hasta en 99%.

| Superficie | Condición afectada | No afectada cuando | Recomendación |
|---|---|---|---|
| `vif` | `exog` tiene una columna constante explícita y regresores cuya media es grande respecto a su desviación estándar (datos en niveles) | los regresores tienen media cercana a cero o se centran antes de la llamada; el VIF de la propia columna constante; diseños sin columna constante | Vuelva a correr con 4.4.0. En los diseños afectados los valores ahora difieren de statsmodels, que conserva el error. |

### ¿Le afecta?

```python
X  # su diseño, con una columna constante
abs(X[:, 1:].mean(axis=0) / X[:, 1:].std(axis=0)).max()   # por encima de ~1e5 → vuelva a correr
```

El error de 4.3.0 crece con esa razón: por debajo de `4e-12` relativo hasta
`1e5`, `3e-8` en `1e6`, `1e-4` en `1e7`, y más cuando los regresores además
son casi colineales o tienen tendencia (el ejemplo del PIB arriba).

### Qué hay que volver a correr

- **Cualquier diagnóstico de colinealidad con datos en niveles** (PIB, índices
  de precios, población) calculado con `vif` y un intercepto. Los datos
  centrados o en tasas de crecimiento no se vieron afectados.

---

## 2026-10-02 — `solve_trade_equilibrium(method="quasi_condensed")` informaba `converged=True` con un residuo grande, versiones 4.2.0 a 4.4.0

**Corregido después de 4.4.0.** La rama `quasi_condensed` de
`solve_trade_equilibrium` tomaba su indicador de convergencia del solucionador
cuasi condensado (flexible) pero su residuo, flujos y precios del
posprocesamiento heredado, evaluado con una convención de precios que la
solución cuasi condensada no usa. El indicador y el residuo informado no
coincidían: en una calibración de prueba 2x2 con un arancel del 25% y
`tol=1e-10`, 4.4.0 devolvía `converged=True` con `max_residual` 0.0487
(`residual_norm` 0.155); con `sigma_y=0.5`, 0.498. Desde 5.0 el método
pertenece solo al solucionador flexible:
`solve_trade_equilibrium(method="quasi_condensed")` lanza un error que nombra
`solve_flexible_trade_equilibrium(..., method="quasi_condensed")`.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `solve_trade_equilibrium(..., method="quasi_condensed")` | cualquier llamada | — | `x_sol` era la solución cuasi condensada y el indicador era correcto para ese modelo; los campos de residuo y los flujos no. Vuelva a calcular con `solve_flexible_trade_equilibrium`. |
| igual, con `sigma_y > 0` o una `config` activa | flujos, precios, IPC, términos de intercambio | — | Describían el modelo heredado, no el resuelto. |
| igual, con `fiscal_closure`/`recycling_params`/`sigma`/`capacity_margins` | la solución ignoraba el ajuste | el ajuste estaba en su valor por defecto | El equilibrio devuelto no era solución del modelo pedido. |

`solve_flexible_trade_equilibrium` nunca usó esta rama; sus propios
`converged` y `residual_norm` eran coherentes.

### ¿Le afecta?

```python
res = solve_trade_equilibrium(calib, ..., method="quasi_condensed")   # 4.2.0 to 4.4.0
res.converged and res.max_residual > res.metadata["tol"]   # True → the flag and residual disagreed
```

### Qué hay que volver a correr

- Cualquier tabla construida con los flujos, precios, IPC o términos de
  intercambio de un resultado de
  `solve_trade_equilibrium(..., method="quasi_condensed")`.

---

## 2026-10-02 — Las propiedades de flujos de `FlexibleTradeEquilibriumResult` ignoraban el modelo resuelto, versiones 4.2.0 a 4.4.0

**Corregido después de 4.4.0.** Las propiedades `exports`, `imports`, `cpi`,
`terms_of_trade`, `gdp` y `gdp_fc` de un resultado de
`solve_flexible_trade_equilibrium` evaluaban las ecuaciones de flujos heredadas
Cobb-Douglas/Leontief en `x_sol` sin aranceles, fuera cual fuera la llamada.
Medido en 4.4.0, en una calibración de prueba 2x2 con un arancel del 25% a los
insumos intermedios del país B:

- ruta heredada (configuración por defecto): exportaciones `[60.73, 68.94]`
  frente a `[60.73, 69.19]` de `solve_trade_equilibrium` con los mismos
  argumentos;
- ruta cuasi condensada, configuración por defecto: exportaciones
  `[55.87, 63.12]` frente a `[56.73, 64.26]` de una solución de Newton del
  mismo modelo;
- ruta cuasi condensada, `sigma_trade=5`: exportaciones `[58.20, 59.86]` frente
  a los flujos bilaterales resueltos `[62.15, 58.26]`.

`cpi`, `terms_of_trade` y `gdp`/`gdp_fc` coincidían en los dos casos con la
configuración por defecto; con una configuración activa el IPC y los términos
de intercambio heredados describían otro modelo, y con `variable_markups=True`
`gdp` omitía los beneficios de los márgenes. Las propiedades describen ahora el
modelo resuelto.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `exports`, `imports` | cualquier arancel; cualquier configuración activa en la ruta cuasi condensada | sin aranceles y con la configuración por defecto en la ruta heredada | Vuelva a calcular. |
| `cpi`, `terms_of_trade` | configuración flexible activa | configuración por defecto | Vuelva a calcular. |
| `gdp` | `variable_markups=True` | sin márgenes | Vuelva a calcular. |
| `welfare_decomposition` | — | siempre: conservó su aproximación y sus valores históricos | Sin cambios (sigue siendo una aproximación). |

### ¿Le afecta?

```python
res = solve_flexible_trade_equilibrium(calib, ...)   # 4.2.0 to 4.4.0
tariffs = any(v is not None for v in res.metadata["tariff_inputs"].values())
tariffs or bool(res.metadata["active_flexible_settings"])   # True → re-run
```

### Qué hay que volver a correr

- Volúmenes de comercio, saldos comerciales y efectos en los términos de
  intercambio leídos de estas propiedades en escenarios arancelarios o con
  ajustes flexibles activos.

---

## 2026-09-30 — choques de margen de Smets-Wouters (2007), datos incluidos y objetivos de replicación, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0** (véase la sección Unreleased de `CHANGELOG.md`).
Lo encontró la revisión de cuadernos del 30 de septiembre, como todas las
entradas fechadas el 2026-09-30. En la evidencia de Smets-Wouters (2007)
coincidían tres errores distintos.

1. En el modelo programado a mano (`dsge.smets_wouters`), los procesos de
   margen de precios y salarios eran `spinf_t = crhopinf*spinf_{t-1} + epinf_{t-1}`
   y lo mismo para `sw`/`ew`: sin término MA y con un trimestre de retraso.
   SW07 (ECB WP 722, pp. 14-15) y el `.mod` de Pfeifer incluido tienen
   `+ epinf_t - cmap*epinf_{t-1}`. Por eso `cmap` y `cmaw` nunca entraban en el
   modelo, `estimate_sw07` devolvía su distribución a priori como posterior, y
   las respuestas a `epinf`/`ew` eran erróneas incluso con `cmap = cmaw = 0`.
   Con la calibración del `.mod`, la respuesta de la inflación a un choque
   unitario `epinf` en los trimestres 0-2 era 0.932, 1.416, 0.255; es 1.177,
   0.307, -0.060. Los otros cinco choques eran correctos.
2. El `_sw07_data.csv` incluido medía las horas como `log(HOANBS/pop)`, 1/100
   del `100*log(horas medias NFB x empleo / pob)` de SW07, y el consumo y la
   inversión como PCE encadenado e inversión con existencias, en lugar de PCE
   nominal e inversión fija deflactados por el deflactor del PIB (correlación
   con las series del propio SW: horas 0.950, crecimiento de la inversión
   0.624). Toda verosimilitud sobre los datos incluidos está afectada, tanto con
   el modelo nativo como con `sw07_pfeifer.mod`.
3. Los objetivos de replicación -1673.72, -1686.09 y -2524.36 (log posterior y
   verosimilitudes marginales de Laplace y de media armónica) eran salidas de
   puremacro citadas como cuadros 1 y 2 de SW07, y el caso de la "moda"
   comparaba la mejor de 200 extracciones MCMC con las **medias** a posteriori
   del cuadro 1a. Además, los casos leían su fixture de `tests/fixtures`, así
   que fallaban en una rueda instalada (desde 2.6.0).

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `solve_sw07`, `smets_wouters._shock_irf` y todo lo construido sobre ellos | Respuestas, FEVD o descomposiciones con `epinf` o `ew` | Los otros cinco choques (`ea`, `eb`, `eg`, `eqs`, `em`) | Volver a correr. Las respuestas de los siete choques coinciden ahora con la solución del `.mod` hasta 1e-12. |
| `estimate_sw07`, `sw07_observation.make_state_space` | Siempre: cambiaron el modelo y los datos | Nunca | Volver a estimar. No compare log posteriores ni verosimilitudes marginales antiguas con las nuevas. |
| `_sw07_data.csv` con `sw07_pfeifer.mod` (cuadernos 41 y 42) | Cualquier estimación, suavizado, descomposición de choques o verosimilitud marginal sobre los datos incluidos | Sus propios datos | Volver a correr con el archivo reconstruido. |
| Casos de replicación `dsge_estimation` (2.6.0 a 4.3.0) | Siempre | Nunca | Los objetivos se etiquetan ahora como valores de regresión de puremacro (-822.04, -902.83, -908.03); el caso de la moda compara una moda optimizada con la columna Mode del cuadro 1 (13 parámetros, todos a menos de 6.2%). |

### ¿Le afecta?

```python
import pandas as pd
from importlib.resources import files
d = pd.read_csv(files("puremacro.dsge") / "_sw07_data.csv", comment="#")
d["log_hours"].std()   # cerca de 0.046: los datos de 4.3.0; cerca de 2.9: los reconstruidos
```

Cualquier número de SW07 calculado con los datos de 4.3.0, y cualquier
respuesta de SW07 a un choque de margen del modelo nativo, está afectado.

### Qué hay que volver a correr

- **Cualquier estimación, verosimilitud marginal, suavizado o descomposición de
  choques de SW07** sobre los datos incluidos, nativa o con el `.mod`.
- **Cualquier respuesta, FEVD o descomposición de `solve_sw07`** con `epinf` o
  `ew`.
- **Cualquier cita de -1673.72, -1686.09 o -2524.36 como resultados de SW07.**
  Con las correcciones, la moda a posteriori optimizada sobre los datos
  incluidos tiene log posterior -822.04 y log densidad marginal de Laplace
  -902.83. El -905.8 del propio SW07 (cuadro 2) se calcula sobre 1966-2004 con
  1956:1-1965:4 como muestra de entrenamiento; desde 4.6.0 `sw07_laplace_mdd`
  reproduce ese cálculo sobre los datos de los autores (presample e
  inicialización difusa) y da -932.3, y Dynare 8 sobre los archivos públicos de
  replicación y la moda de los autores da -923.1 con las opciones del archivo
  (puremacro en el mismo punto: -922.4). Ninguno reproduce el -905.8 impreso,
  que sigue sin ser un objetivo comparable (véase `docs/replication.md`).
- **En este repositorio:** los cuadernos 41 y 42 (inglés y español),
  `docs/replication.md` y el borrador para JOSS citan los números afectados.

---

## 2026-09-30 — variables locales de modelo de `.mod` congeladas en la calibración, versiones 2.0.0 a 4.3.0

**Corregido después de 4.3.0.** Una variable local de modelo de un `.mod`
definida sólo con parámetros (`#cbeta = 1/(1+constebeta/100);`) se evaluaba
una vez, con la calibración del archivo, y el número se insertaba en las
ecuaciones (desde 2.7.0; el lector por expresiones regulares, el único de
2.0.0 a 2.6.0 y una alternativa de reserva desde entonces, la guardaba como un
parámetro ficticio). Dynare sustituye la expresión. Todo
cálculo que vuelve a resolver el modelo con otros valores de los parámetros
usaba por tanto un modelo híbrido: se movían los parámetros que aparecen
directamente en las ecuaciones, pero no las variables locales construidas con
ellos.

En `sw07_pfeifer.mod`, `constebeta` entra en el modelo sólo a través de
variables locales, así que su verosimilitud era exactamente plana y su
posterior igual a su a priori; `csigma`, `ctrend`, `constepinf`, `calfa`, `cg`,
`ctou` y `clandaw` entraban sólo en parte. Volver a resolver con
`csigma = 2.5` daba sd(y) = 30.1307 en lugar de 29.9343 (una carga nueva). Con
los datos incluidos actuales, la log-verosimilitud en los valores iniciales de
`estimated_params` es -1766.35, no -1776.93, y `constebeta` en 0.5 / 1.0 / 1.5
da -1749.77 / -1794.92 / -1881.05, donde los tres daban -1776.93.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `load_mod(..., params=)`, `osr` y búsquedas de política óptima, widgets de parámetros, SMC, gradientes analíticos y NUTS, `identification()`, `LinearModel.estimate()` / `estimate_dsge` sobre un modelo `.mod` | El modelo tiene una variable local `#` cuyo lado derecho sólo contiene parámetros y números, y el cálculo movió uno de esos parámetros | Resultados con la propia calibración del archivo; variables locales con variables endógenas; modelos escritos como funciones de residuos en Python; `estimate_sw07` programado a mano | Volver a correr con la versión corregida. |
| `load_mod(..., params=)` con un bloque `steady_state_model` o `initval` | El bloque depende de un parámetro modificado | Sin esa dependencia | Lanzaba `SteadyStateError`; ahora reevalúa el bloque con los nuevos valores. |
| Nombres de parámetros o variables que son palabras clave de Python (`lambda`, `yield`) | Siempre | Otros nombres | Lanzaban `SyntaxError` o `ValueError`; ahora se analizan. |

### ¿Le afecta?

Busque en el bloque `model;` una línea que empiece con `#` y cuyo lado derecho
sólo contenga parámetros y números. Si la hay, y corrió algún cálculo de la
primera fila con valores de los parámetros distintos de la calibración del
archivo, le afecta.

### Qué hay que volver a correr

- **Cualquier estimación, análisis de identificación, búsqueda `osr`,
  gradiente o resultado de estática comparativa** obtenido de un `.mod` así.
- **En este repositorio:** los cuadernos 41 y 42 y la lección T02_E del curso
  (`sw07_pfeifer.mod`).

---

## 2026-09-30 — `identification()` evaluada en una mezcla de la calibración y el punto pedido, versiones 2.6.0 a 4.3.0

**Corregido después de 4.3.0.** `dsge.identification` y
`LinearModel.identification` calculaban todas las cantidades reportadas
(rangos, `is_identified`, valores singulares, números de condición,
combinaciones del espacio nulo, colinealidad, fuerza de Ratto) a partir de una
mezcla de la calibración y el punto que pedía el usuario. Cada columna
estructural movía sólo su propio parámetro fuera de la calibración; las
columnas de choques y de errores de medida usaban la solución calibrada, con
`SE_`/`CORR_` dados sólo por nombre tomados en 1 y 0 en lugar de los valores
declarados; y la diferencia unilateral de reserva restaba la solución
calibrada (en un AR(1) devolvía -78,594.7 donde el valor verdadero es 1.78).
`prior_mc` perturbaba los valores base en un 5% en lugar de extraer de las
distribuciones a priori. Además, `build_dynare` detecta numéricamente las
variables predeterminadas en la calibración, así que un rezago calibrado en 0
desaparecía de toda nueva resolución y toda derivada respecto de su
coeficiente valía exactamente cero.

Parámetros realmente no identificados podían reportarse como identificados (un
par `k1*k2` en un `.mod` cuyas medias a priori difieren de la calibración
mostraba rangos 2/2/2/2 en lugar de 1/1/1/1), y parámetros identificados como
no identificados: `crhoms`, `crhopinf`, `crhow`, `cmap` y `cmaw` de SW07,
calibrados en 0, tenían sensibilidad exactamente 0, con rangos 29/31/29/29 de
36 en la llamada por defecto en lugar de 34/36/34/34.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `identification()` con `params={...}`, `p_dict`, `EstimatedParams` o una lista de nombres sobre un `.mod` con `estimated_params` | El punto analizado (valores, INITVAL o medias a priori) difiere de la calibración | El punto es la calibración y no se aplica ninguna de las filas siguientes | Volver a correr. |
| La llamada por defecto sobre un `.mod` con `estimated_params` | Los INITVAL o las medias a priori difieren de la calibración | Coinciden con ella | Volver a correr. |
| `prior_mc > 0` | Siempre | Nunca | Volver a correr; las tasas de identificación no se basaban en las a priori. |
| Un parámetro en una cota declarada, o a menos de un paso de diferencias finitas de ella | Siempre | Lejos de las cotas | Volver a correr. |
| Modelos `build(..., linearize="level")` | Un estado estacionario positivo, incluso en la calibración | Modelos log-linealizados o con estado estacionario cero | Volver a correr. |
| `SE_<shock>`, `CORR_<s1>_<s2>` o `ME_<obs>` dados por nombre | La covarianza declarada de los choques no es la identidad, o hay error de medida declarado, incluso en la calibración | Covarianza identidad, sin error de medida | Volver a correr; los `SE_`/`ME_` por nombre usan ahora los valores declarados. |
| Modelos `build_dynare` / `load_mod` | Un coeficiente de rezago vale 0 en la calibración y un parámetro analizado, o el punto pedido, lo vuelve distinto de cero | Ningún rezago calibrado en 0 | Volver a correr. |
| `LinearModel.estimate(check_identification=True/"raise")` | Cualquiera de las condiciones anteriores en el punto de partida de la estimación | Como arriba | La comprobación previa podía dejar pasar un modelo no identificado o fallar sin motivo. |

### ¿Le afecta?

Sólo eran correctos los resultados calculados en la calibración, sin
`prior_mc`, lejos de las cotas y sobre un modelo no cubierto por las cuatro
últimas filas del cuadro. En otro caso, vuelva a correrlos con la versión
corregida. Tenga en cuenta que un punto pedido sin solución estable única
lanza ahora `ValueError`.

### Qué hay que volver a correr

- **Cualquier análisis de identificación en los casos anteriores**, incluidos
  los rangos y las ordenaciones por fuerza reportados para Smets-Wouters (2007).
- **En este repositorio:** el cuaderno 45 llama a `identification()` en la
  calibración, donde el defecto no actúa; sus números no cambian.

---

## 2026-09-30 — HANK de dos activos en el espacio de secuencias, versiones 3.1.0 a 4.3.0

**Corregido después de 4.3.0.** Los resultados del solver de dos activos
anteriores a esta corrección no son válidos. La iteración de los hogares nunca
convergía: se quedaba en un ciclo de periodo 2 (cambio en norma del supremo
0.39) mientras `converged` valía siempre True. Con la calibración por defecto,
β(1+r_a) = 1.0146 > 1, así que toda la riqueza ilíquida se acumulaba en el
techo de la malla a_max = 30. Los jacobianos Fake-News no tenían términos de
anticipación (su triángulo superior estricto era cero) ni el desplazamiento ex
ante de fecha para r_b, y se perdía riqueza donde se recortaba b' > b_max. La
respuesta de equilibrio general a un choque monetario dependía por tanto del
horizonte: tras un recorte de 25 pb, el consumo en el impacto era -0.0038 con
T = 16, +0.0014 con T = 20, -0.0045 con T = 30 y -0.0027 con T = 40, y las
respuestas no se amortiguaban.

Con la corrección, las mismas llamadas dan +0.0031 en todo horizonte de 16 a
300 y las respuestas se amortiguan; el estado estacionario tiene A = 4.59,
B = 0.61 y una proporción de hogares que viven al día de 0.39, sin masa en
a_max. Cambian los valores por defecto (β de 0.985 a 0.98, `r_b_ss` de 0.01 a
0.005, `r_a_ss` de 0.03 a 0.0125, `chi_0` de 0.25 a 1.0, `a_max` de 30 a 40,
`b_max` de 15 a 10, nuevo `a_bar = 0.25`), `steady_state["Y"]` es C + CHI, y
los jacobianos son los del sector hogares cerrado con la regla de ingreso
z_t N = Y_t - r^b_t B_{t-1} - r^a_t A_{t-1}, con la que la riqueza total A + B
es constante en equilibrio.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `solve_two_asset_hank_sequence_space` | Siempre | Nunca | Volver a correr con la versión corregida; su calibración es otra, así que compare formas, no niveles. |
| `solve_hank_bridge` sobre `hank_two_asset.mod`, `HANKModel` con `assets = 2` | Siempre | Nunca | Volver a correr. |
| Solver de un activo (`solve_hank_sequence_space`, `hank_ssj.mod`) | — | Siempre: sus resultados son idénticos bit a bit | Nada que hacer. |

### ¿Le afecta?

Cualquier número de las tres superficies de dos activos de arriba en
3.1.0-4.3.0. Un estado estacionario de riqueza ilíquida igual a `a_max`, o una
respuesta cuyo signo cambia con el horizonte `T`, es la señal.

### Qué hay que volver a correr

- **Cualquier respuesta, jacobiano o estado estacionario del HANK de dos
  activos.**
- **En este repositorio:** el cuaderno 46 (inglés y español) imprimía un
  consumo en el impacto de -0.0038 mientras su texto dice que sube; la llamada
  da ahora +0.0031. El solver corregido es un modelo docente estilizado,
  contrastado con jacobianos por fuerza bruta, identidades presupuestarias e
  invariancia al horizonte, no con resultados publicados de dos activos.

---

## 2026-09-30 — estimación de VAR con cambio de régimen de Markov, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** El paso M del EM de `var.regime.ms_var_fit`
actualizaba la matriz AR común por MCO sin ponderar, ignorando las covarianzas
de cada régimen. Cuando las varianzas de los regímenes difieren, ese paso no
maximiza el objetivo del EM: la log-verosimilitud podía bajar de una iteración
a otra y el ajuste se detenía por debajo del estimador de máxima verosimilitud
mientras reportaba `converged=True`. Una cresta absoluta de 1e-8 sobre cada
covarianza de régimen hacía además que las estimaciones dependieran de las
unidades de los datos. El docstring afirmaba que la función reproduce Hamilton
(1989); estima otro modelo, con intercepto y varianza cambiantes (MSIH) y una
matriz AR común.

Con los datos de crecimiento del PNB de Hamilton (K = 2, p = 4), la llamada por
defecto devolvía loglik -180.48, sin converger; su régimen de intercepto bajo
tenía un intercepto positivo (0.31), P(permanecer) = 0.87 y cubría 66 de 131
trimestres. El ajuste corregido da loglik -179.16, interceptos 1.21 y -0.06,
P(permanecer en el bajo) = 0.79 y 35 trimestres de media baja. Con una
variable en unidades 1e-4 veces menores, el ajuste antiguo perdía 173 puntos
de log-verosimilitud.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Estimaciones de `ms_var_fit`, probabilidades filtradas y suavizadas, y `girf` construido sobre ellas | Varianzas de régimen distintas, o una variable con varianza absoluta pequeña (por ejemplo tasas en decimales) | Varianzas de régimen casi iguales y variables de escala unitaria (el ejemplo de ciclo económico incluido cambia poco: acierto de 98.0% a 97.2%) | Volver a estimar; revise `loglik_path`, `converged` y `sigma_at_floor`. |
| Afirmaciones de que `ms_var_fit` reproduce Hamilton (1989) | Siempre | — | Para el cuadro I de Hamilton use `MarkovAutoregression(k_regimes=2, order=4, switching_ar=False)` de statsmodels. |

### ¿Le afecta?

Vuelva a ajustar con la versión corregida y compare `loglik`: un valor mayor
significa que la estimación antigua no era el máximo. En la versión antigua,
un resultado con `converged=False`, o con `n_iter` igual al tope (100 por
defecto), indica que se detuvo antes de tiempo.

### Qué hay que volver a correr

- **Cualquier datación de regímenes, matriz de transición o respuesta
  dependiente del régimen de `ms_var_fit`.**
- **En este repositorio:** el cuaderno 16 y el ejemplo `ms_var_business_cycle`.

---

## 2026-09-30 — errores estándar de Windmeijer en dos etapas para paneles dinámicos, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** `dynpanel.ab_gmm` y `dynpanel.bb_gmm` con los
valores por defecto `two_step=True, windmeijer=True` calculaban sus errores
estándar con la derivada de la matriz de pesos evaluada en los residuos de la
segunda etapa. Windmeijer (2005) y Stata usan los residuos de la primera etapa.
Los coeficientes no estaban afectados. Aparte, `collapse=False`, que es la
disposición por defecto de Stata, lanzaba `LinAlgError` ("step1 weight Z'HZ:
matrix is not positive definite") en todo modelo con dos o más rezagos de la
variable dependiente o con regresores exógenos rezagados, porque se conservaba
una columna de instrumentos toda en cero.

Con cualquier valor de `collapse`, una matriz de pesos singular por cualquier
otro motivo (por ejemplo, una columna de instrumentos que es combinación lineal
de otras, como producen `collapse=False` en paneles no balanceados y las
variables dicotómicas de año en el GMM de sistema) se invierte ahora con la inversa generalizada de Moore-Penrose, como hace
xtabond2, y las `notes` del resultado registran su rango (un `RuntimeWarning`
lo repite). En ese caso `n_instruments` informa el rango de la matriz de pesos
de la primera etapa (el `e(j)` de xtabond2) en lugar del número de columnas de
`Z`. Los resultados en dos etapas con una matriz de la segunda etapa singular
dependen de la inversa generalizada y pueden diferir de xtabond2; una matriz de
la segunda etapa singular no reduce `n_instruments` ni los grados de libertad
de la J de Hansen.

En el ejemplo abdata de Stata ([XT] xtabond, ejemplo 4), quitando a mano la
columna muerta, los errores estándar antiguos eran entre 1.4% y 68% demasiado
grandes (`w`: 0.2602 frente a 0.1546), así que ahí la inferencia era demasiado
conservadora. Con la disposición colapsada por defecto el error suele quedar
por debajo del 2% y va en cualquier dirección (antiguo frente a corregido:
0.554759 frente a 0.564362 para `ab_gmm` y 0.084758 frente a 0.082478 para
`bb_gmm` en paneles simulados; hasta cerca de 4% en abdata). El `ab_gmm`
corregido reproduce todos los coeficientes y errores estándar publicados de los
ejemplos 1, 2 y 4 de xtabond.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Errores estándar, estadísticos z, valores-p e intervalos de `ab_gmm`, `bb_gmm` | `two_step=True` y `windmeijer=True` (los valores por defecto) | `two_step=False`, o `windmeijer=False`; los coeficientes estimados en todos los casos | Volver a correr y sustituir los errores estándar reportados. |
| `diagnostics.windmeijer_correction` llamado directamente | Sin el nuevo `residuals_step1=` | Con él | Pase los residuos de la primera etapa; la llamada antigua advierte. |
| `collapse=False` | `lag_dep_var >= 2`, regresores exógenos rezagados o huecos | Otras disposiciones | Lanzaba un error; ahora poda las columnas muertas, como Stata. |
| Una matriz de pesos singular (cualquier `collapse`) | Columnas de instrumentos linealmente dependientes | Matrices de pesos de rango completo | Inversa generalizada de Moore-Penrose; las `notes` registran el rango y `n_instruments` lo informa. Los resultados en dos etapas con una matriz de la segunda etapa singular pueden diferir de xtabond2. |

### ¿Le afecta?

Toda estimación en dos etapas con la corrección de Windmeijer, es decir, toda
llamada con los valores por defecto. Sólo cambian los errores estándar y lo que
se construye sobre ellos.

### Qué hay que volver a correr

- **Estimaciones de panel dinámico en dos etapas:** sustituya sus errores
  estándar. Para coincidir con `xtabond` de Stata, use `collapse=False` (y
  `two_step=False, robust=False` para su VCE homocedástica de una etapa).

---

## 2026-09-30 — a priori de Minnesota mal centrada con λ₂ ≠ 1, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** En `var.bvar._build_minnesota_dummies`, las
observaciones ficticias que usan `minnesota_gibbs`, su verosimilitud marginal
y `minnesota_optimal_lambda` escribían cada celda (rezago, variable) una vez
por ecuación, y ganaba la última ecuación. Con el valor por defecto λ₂ = 0.5,
el primer rezago propio de toda variable salvo la última de la lista se
centraba en 0.5 en lugar de 1 (el paseo aleatorio), con desviación típica a
priori λ₁λ₂ en lugar de λ₁; la última variable ignoraba λ₂ en las ecuaciones
cruzadas; y los resultados dependían del orden de las columnas. En el límite de
a priori muy ajustada (λ₁ = 1e-4), `minnesota_gibbs` devolvía
A1 = diag(0.5, 0.5, 1.0) en lugar de I. La a priori conjugada normal-Wishart
inversa no puede representar λ₂ ≠ 1: Bańbura, Giannone y Reichlin (2010) lo
imponen "bajo la condición θ = 1". El caso de validación estaba fijado en
λ₂ = 1, el único valor en que el error no puede verse.

El bloque es ahora la ec. (5) de BGR; las rutas NIW usan λ₂ = 1 por defecto y
cualquier otro valor advierte y usa 1. En un VAR(1) de 3 variables con T = 200
y los valores por defecto, la media posterior de Gibbs de A1[0,0] pasa de 0.501
a 0.545.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `minnesota_gibbs`, `minnesota_optimal_lambda` y su verosimilitud marginal | λ₂ ≠ 1, lo que incluye el antiguo valor por defecto 0.5 | λ₂ = 1 | Volver a correr. Para una media posterior con λ₂ < 1 use `minnesota_posterior`; no existe posterior NIW con λ₂ < 1. |
| `minnesota_posterior`, `bvar_sv` | — | Siempre | Nada que hacer. |

### ¿Le afecta?

```python
res = minnesota_gibbs(...)   # su llamada en 4.3.0 o antes
res["lambda2"]               # cualquier valor distinto de 1.0 (0.5 por defecto) → le afecta
```

### Qué hay que volver a correr

- **Cualquier análisis construido sobre `minnesota_gibbs` o
  `minnesota_optimal_lambda`.**
- **En este repositorio:** los ejemplos `bvar_fan_chart` (la banda del 80% en
  h = 4 pasa de [-0.876, +0.692] a [-0.947, +0.707]), `posterior_predictive_fan`,
  `mcmc_diagnostics` (la media de la cadena de A1[0,0] pasa de 0.51 a 0.56),
  `gk_robust_from_gibbs` y `glp_lambda_search` (el λ₁ elegido pasa de 0.2 a
  0.3).

---

## 2026-09-30 — intervalos de DiD sintético, y DiD silencioso con resultados en unidades grandes, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** Dos defectos de `did.synthetic_did`, y de
`sdid_multi_cohort` a través de sus estimaciones puntuales.

1. **Intervalos con cobertura insuficiente.** `se`, `lo` y `hi` salían de un
   bootstrap que remuestreaba sólo las unidades donantes y dejaba fijas las
   tratadas, con un intervalo por percentiles, de modo que se omitía el ruido
   propio de las unidades tratadas. Con una unidad tratada, un intervalo nominal
   del 90% cubría el valor verdadero entre el 50% y el 67% de las veces en Monte
   Carlo, y el `se` reportado era cerca de la mitad de la desviación típica
   verdadera (diseño del cuaderno 29: media 0.13-0.14 frente a 0.23-0.24). En
   el ejemplo de la documentación, con 8 unidades tratadas, el `se` era 0.019
   frente a una desviación típica verdadera de cerca de 0.057.
2. **Colapso silencioso a diferencias en diferencias.** Cuando SLSQP reportaba
   que no había tenido éxito, los pesos volvían a ser uniformes (1/N_co para ω,
   1/T_pre para λ) sin advertencia, así que τ̂ era la estimación DiD simple. La
   tolerancia de SLSQP es absoluta, por lo que esto ocurría sobre todo con
   resultados en unidades grandes (los datos del cuaderno 29 multiplicados por
   10 o más, niveles en los cientos). Con los datos de la Proposición 99 de
   California del artículo, puremacro devolvía -27.35, el valor DiD, en lugar
   del SDID -15.6.

El nivel de ruido σ̂ se centraba además periodo a periodo en lugar de como en
la ec. (2.2) del artículo; las estimaciones puntuales se mueven cerca de 1e-2
(cuaderno 29: de -4.0940 a -4.0827).

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `se`, `lo`, `hi` de `synthetic_did` | Siempre | `n_boot=0` (sin inferencia) | Volver a correr. El valor por defecto es ahora el estimador placebo (algoritmo 4) para una o dos unidades tratadas y el bootstrap de unidades (algoritmo 2) en otro caso; reporte el `se` placebo con una o dos unidades tratadas. |
| Estimaciones puntuales de `synthetic_did` y `sdid_multi_cohort` | Falló la resolución de los pesos: pesos uniformes | Los pesos no son uniformes | Volver a correr; el solver corregido no depende de la escala y advierte si no converge. |
| Todas las estimaciones puntuales | Siempre, en cerca de 1e-2, por σ̂ | — | Volver a correr si importa el segundo decimal. |

### ¿Le afecta?

```python
import numpy as np
res = synthetic_did(...)                          # su llamada en 4.3.0 o antes
np.allclose(res.omega.values, 1 / len(res.omega)) # True → el "SDID" reportado era DiD
```

Todo error estándar o intervalo de SDID reportado está afectado.

### Qué hay que volver a correr

- **Todo análisis SDID**: las estimaciones puntuales con resultados en unidades
  grandes y todos los intervalos.
- **En este repositorio:** el cuaderno 29 (inglés y español; su intervalo del
  90% guardado excluye el efecto verdadero), `docs/did.md` y el ejemplo
  `synthetic_did_california_prop99`, que usa datos simulados pese a su nombre.

---

## 2026-09-30 — agregación de Callaway-Sant'Anna, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0; cambia el valor por defecto.**
`did.callaway_santanna` calculaba bien sus efectos por grupo y periodo
ATT(g, t), pero los agregaba con **pesos iguales por cohorte** y presentaba el
resultado como el estimador de Callaway-Sant'Anna. El artículo pondera todo
agregado por el tamaño de la cohorte (arXiv:1803.09015v4: estudio de eventos,
ec. 3.4; resúmenes globales, ecs. 3.10-3.12). `att_overall` era la media simple
de las celdas ATT(g, t) posteriores al tratamiento, que no coincide con ninguno
de los parámetros globales del artículo. La documentación declaraba la regla
sin ponderar pero la atribuía a CS, y el material docente tenía la comparación
al revés: el propio `sun_abraham` de puremacro devolvía exactamente las ecs.
3.4 y 3.10 de CS.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `att_event_study` | Dos o más cohortes identifican un tiempo de evento y difieren en tamaño | Todas las cohortes de ese tiempo de evento tienen el mismo tamaño, o el mismo ATT(g, g+e) | Volver a correr. Ejemplo sin ruido: **2.0 frente a 2.6** en e = 0 con cohortes de 10 y 40 unidades. |
| `att_overall`, y el `overall_att` del diccionario heredado | Cualquier heterogeneidad en ATT(g, t) | Todos los ATT(g, t) son iguales (entonces coinciden todos los resúmenes globales) | Ahora es θ^O_sel (ec. 3.11); `aggregation=` elige los demás. Cuaderno 10: de 1.1292 a 1.1379; curso T05_C: de 7.890 a 6.391 (ahí `aggregation="simple"` conserva 7.890 y es el estimando de media por celda). |

### ¿Le afecta?

Con la versión corregida, `callaway_santanna(..., aggregation="unweighted")`
reproduce exactamente los números antiguos. Córralo junto al valor por
defecto: donde ambos difieran, su resultado antiguo no era el estimando de
Callaway-Sant'Anna.

### Qué hay que volver a correr

- **Cualquier estudio de eventos o ATT global de Callaway-Sant'Anna** sobre un
  panel cuyas cohortes difieren en tamaño y cuyos efectos difieren entre
  cohortes o en el tiempo.
- **En este repositorio:** los cuadernos 10 y 15, las lecciones T05_C y T05_D
  del curso, `docs/did.md`, el ejemplo `did_callaway_santanna_demo` (de 1.0142
  a 1.0278) y el recorrido de 2.0 `00_whats_new_in_puremacro_2_0` (en inglés y
  en español; ATT global de 1.1876 a 1.0904; su estudio de eventos no cambia
  porque sus dos cohortes tienen el mismo tamaño).

---

## 2026-09-30 — errores estándar de Sun-Abraham, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** `did.sun_abraham` agregaba los errores
estándar por cohorte como si las cohortes fueran independientes,
`sqrt(Σ w_g² se_g²)`. La comparación 2×2 de cada cohorte resta las mismas
unidades de control, así que las estimaciones por cohorte están
correlacionadas. Desde 1.10.0 las bandas `lo`/`hi` se construyen con este `se`
(antes de 1.10.0 tenían el error distinto descrito en la entrada del
2026-09-03), así que lo heredaban. El error va en cualquier dirección: con
errores autocorrelacionados o con tendencia, el `se` era 0.74 veces la
desviación típica de Monte Carlo en nuestras corridas (0.62 en la
verificación), y las bandas del 90% cubrían el 77%; con errores iid en
cohortes adyacentes era hasta 1.40 veces demasiado grande. Las estimaciones
puntuales se sostienen.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `se` del estudio de eventos (0.92.0 a 4.3.0), `lo`/`hi` (1.10.0 a 4.3.0) | Dos o más cohortes contribuyen a un tiempo de evento | Una cohorte por tiempo de evento | Volver a correr; el `se` es ahora la desviación típica bootstrap del agregado sobre extracciones conjuntas por unidad (SA 2021, prop. 6). |
| `att_overall` | No se reportaba error estándar | — | Ahora `att_overall_se`/`_lo`/`_hi`. |
| `honest_did` alimentado con un estudio de eventos de Sun-Abraham | Como en la primera fila | Como en la primera fila | Volver a correr; pase `event_study_vcov` a `honest_did(sigma=)`. |

### ¿Le afecta?

Cualquier tiempo de evento con más de una cohorte. En un panel con tendencia
por unidad, el `se` en e = 0 pasa de 0.111 a 0.174 (forma cerrada 0.170).

### Qué hay que volver a correr

- **Cualquier `se` o banda del estudio de eventos de Sun-Abraham** en un tiempo
  de evento con más de una cohorte, y cualquier corrida de `honest_did`
  construida sobre uno.
- **En este repositorio:** los cuadernos 10 y 15 y la lección T05_C del curso.

---

## 2026-09-30 — proyecciones locales con rezagos aumentados, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0; cambia el valor por defecto.** `lp.la_lp` (y
`lp.la_lp_iv`, desde 4.0.0) añadía `extra_lags = max(horizons)` rezagos en
todos los horizontes y daba a los controles sólo `n_lags` rezagos; el método se
atribuía a Plagborg-Møller y Wolf (2021), con una regla "p_aug = p + h" sin
fuente. La proyección local con rezagos aumentados de Montiel Olea y
Plagborg-Møller (2021, *Econometrica* 89(4)) añade un solo rezago. El antiguo
valor por defecto sigue siendo válido asintóticamente, pero su cobertura en
muestras finitas es peor y sus bandas más anchas: con T = 228 cubría entre 0.79
y 0.84 frente a 0.84-0.87 con un rezago extra (nominal 0.90). Además, la
estimación en un h dado dependía del mayor horizonte pedido, y
`horizons=[0]` no tenía aumento.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Estimaciones puntuales y bandas HC0 de `la_lp`, `la_lp_iv` | `extra_lags` no se pasó, o cualquier llamada con `controls=` | Un `extra_lags` explícito, sin controles | Volver a correr. PL de impuestos de Romer-Romer (T = 228, H = 20): la respuesta a 2 años pasa de -3.15 a -2.86, y el pico se mueve de -3.15 en h = 8 a -2.87 en h = 10. |

### ¿Le afecta?

```python
res = la_lp(df, y, x, horizons=H, n_lags=p)   # su llamada en 4.3.0 o antes
res["p_aug"].iloc[0] > p + 1                  # True → el aumento antiguo por defecto
```

Cualquier llamada con `controls=` también está afectada. Para reproducir
exactamente un número antiguo con la versión corregida, pase
`extra_lags=max(horizons), control_lags=n_lags`.

### Qué hay que volver a correr

- **Cualquier resultado de `la_lp` / `la_lp_iv`** obtenido con el `extra_lags`
  por defecto o con `controls`.
- **En este repositorio:** los cuadernos 14 y 50, las lecciones T04_A y T05_B
  de `curso/`, la lección 06 de `notebooks/course`, `docs/lp.md` y el ejemplo
  `la_lp_pmw_demo` (la mediana de la curva de especificación del cuaderno 14
  pasa de -2.30 a -2.64).

---

## 2026-09-30 — valores críticos de b fijo, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** La tabla de b fijo con núcleo de Bartlett
escrita en el código de `inference.llsw_critical_value` y de la clave
`llsw_cv_90` de `inference.hac_fixed_b` no coincidía con Kiefer y Vogelsang
(2005, cuadro I). Su comentario citaba el cuadro 2 de Lazarus, Lewis, Stock y
Watson (2018), que contiene constantes de ancho de banda, no valores críticos,
y sus valores bilaterales al 1% no venían de ninguna tabla publicada. A partir
de b = 0.1, aproximadamente, los valores eran demasiado pequeños, y el déficit
crece con b. El código antiguo interpolaba linealmente entre sus filas
erróneas de b = 0.1 y b = 0.2, así que todo b intermedio está afectado: el
valor bilateral al 5% quedaba un 1% por debajo del correcto con b = 0.10, un 3%
con b = 0.12, un 5% con b = 0.15 (2.265 en lugar de 2.386), un 9% con b = 0.2 y
entre un 14% y un 20% desde b = 0.3 (3.96 en lugar de 4.771 con b = 1). Por eso
las pruebas rechazaban de más y los intervalos eran demasiado estrechos. Los
valores bilaterales al 1% eran demasiado pequeños para todo b desde 0.05. Con
b por debajo de 0.1 al nivel del 10%, y hasta b = 0.08 al nivel del 5%, los
valores eran demasiado grandes, hasta un 8% con b = 0.02, así que esas pruebas
eran conservadoras (una prueba al 10% nominal rechazaba el 8.6% de las veces
con b = 0.05).

| b | Rechazo al 5% nominal | Rechazo al 10% nominal | Rechazo al 1% nominal |
|---|---|---|---|
| 0.05 | 4.5% | 8.6% | 1.1% |
| 0.10 | 5.4% | 9.9% | 1.5% |
| 0.12 | 5.7% | 10.3% | 1.6% |
| 0.15 | 6.2% | 11.0% | 1.8% |
| 0.2 | 7.0% | 12.1% | 2.1% |
| 0.5 | 9.3% | 15.4% | 2.9% |
| 1 | 8.8% | 16.3% | 1.8% |

(tasas de rechazo bajo la nula del estadístico t de `hac_fixed_b` frente al
antiguo `llsw_critical_value(b, alpha)`, datos iid N(0,1), T = 200, promediadas
sobre 200,000 extracciones de la estimación de la varianza. Con los valores
corregidos las mismas pruebas rechazan el 4.8-5.0%, el 9.5-10.1% y el 1.0%.)

Lazarus, Lewis, Stock y Watson recomiendan el ancho de banda de Newey-West
S = 1.3√T, es decir b = 1.3/√T. Ese b está entre 0.1 y 0.2 para T entre
aproximadamente 42 y 169.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `llsw_critical_value`, `hac_fixed_b(...)["llsw_cv_90"]` | b mayor que 0.1 a cualquier nivel (al 5%, desde b = 0.1), con un déficit que crece de aproximadamente un 1% con b = 0.1 a un 9% con b = 0.2 (bilateral al 5%) y más por encima; alpha = 0.01 desde b = 0.05; con b por debajo de 0.1 al 10% y hasta b = 0.08 al 5%, valores demasiado grandes (conservadores) | El b = 0.10 por defecto con alpha = 0.10: el antiguo 1.86 frente a 1.861. `hac_fixed_b` busca ahora su valor en b_eff = (floor(bT) + 1)/T, que da 1.871 con T = 200 y 1.902 con T = 50; ahí la antigua prueba al 10% rechazaba el 9.9% y el 10.4% de las veces. | Volver a correr la prueba o el intervalo. Valores bilaterales antiguos y nuevos con b = 1: 3.05/3.96/6.29 pasan a 3.764/4.771/7.083 al 10/5/1%. |
| Errores estándar, estadísticos t y `vcov` de `hac_fixed_b` | — | Siempre, salvo una corrección de redondeo de un rezago para b·T como 0.29·100 | Nada que hacer. |
| Un alpha fuera de {0.2, 0.1, 0.05, 0.02, 0.01}, o un b fuera de (0, 1] | Se sustituía o recortaba en silencio | — | Ahora lanza `ValueError`. |

### ¿Le afecta?

```python
from puremacro.inference import llsw_critical_value
llsw_critical_value(0.15, 0.05)  # 2.265 en 4.3.0 y antes; 2.386 corregido
llsw_critical_value(1.0, 0.05)   # 3.96 en 4.3.0 y antes; 4.771 corregido
```

Si su b era mayor que 0.1, o su nivel el 1%, vuelva a correr. Con b = 0.10 y
el nivel del 5%, la prueba antigua rechazaba el 5.4% de las veces con T = 200 y
el 5.8% con T = 50; decida si ese margen importa para su resultado.

### Qué hay que volver a correr

- **Cualquier prueba o intervalo construido con `llsw_critical_value` o
  `llsw_cv_90`** con b mayor que 0.1, o con alpha = 0.01. Esto incluye la regla
  de LLSW b = 1.3/√T para muestras de aproximadamente 42 a 169 observaciones.
  Ningún cuaderno ni ejemplo de este repositorio los usa.

---

## 2026-09-30 — error estándar AKM de shift-share, versiones 2.4.0 a 4.3.0

**Corregido después de 4.3.0.** El `se_akm` de `bartik.shift_share_iv`, y con
él el `se` por defecto, el estadístico t, el valor-p y el intervalo, no
implementaba Adão, Kolesár y Morales (2019) cuando la regresión tenía controles
a nivel de unidad además del intercepto, o participaciones de exposición que
no suman uno. El código residualizaba los choques sectoriales brutos sobre una
constante ponderada por las participaciones; AKM usan X̂, la regresión del
instrumento parcializado por los controles sobre las participaciones
(observación 5, ecs. 28 y 39). Tampoco había forma de agrupar sectores (ec.
40). El error va en cualquier dirección: con los datos ADH de la viñeta de
ShiftShareSE el error estándar era 0.1816 en lugar de 0.2101 (13.5% demasiado
pequeño); en un caso sintético con un control regional era 0.4117 en lugar de
0.2120.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Error estándar AKM e inferencia de `shift_share_iv` | Controles además del intercepto, o participaciones que no suman uno | Sólo intercepto y participaciones completas (por ejemplo el ejemplo de `docs/spatial.md`) | Volver a correr. Pase `sector_clusters=` cuando los choques puedan estar correlacionados dentro de grupos de sectores (los grupos SIC de 3 dígitos reproducen el 0.2403730 de la viñeta). `akm_shocks="residualized"` da el número antiguo. |

### ¿Le afecta?

```python
import numpy as np
np.allclose(shares.sum(axis=1), 1.0)   # False → le afecta
# también le afecta si pasó controles además del intercepto
```

### Qué hay que volver a correr

- **Cualquier error estándar, prueba o intervalo AKM** de una regresión con
  controles o participaciones incompletas. Ningún cuaderno de este repositorio
  los usa.

---

## 2026-09-30 — diagnósticos MCMC: estadísticos z de Geweke y tamaño muestral efectivo, versiones 0.92.0 a 4.3.0

**Corregido después de 4.3.0.** `mcmc.geweke_z` estimaba la varianza de largo
plazo de cada segmento con una ventana de Bartlett de sólo 5-7 rezagos en los
segmentos por defecto, demasiado corta para salidas MCMC autocorrelacionadas.
Con cadenas de autocorrelación positiva (Metropolis de paseo aleatorio y Gibbs,
las únicas que le pasa `estimate_dsge_bayesian`) la varianza se subestimaba,
así que cadenas estacionarias se declaraban no convergidas mucho más a menudo
que el 5% nominal: con 5,000 extracciones AR(1) estacionarias, el 9% de las
veces con φ = 0.5, el 29-33% con 0.9, el 46-49% con 0.95 y el 76% con 0.99,
frente a 6%, 7%, 9% y 19% ahora (7% con 0.99 y 50,000 extracciones). Eran
falsas alarmas, no aprobados falsos. Con cadenas antitéticas el estimador
antiguo era algo conservador.

`mcmc.effective_sample_size` sumaba pares de autocorrelaciones desde el rezago
1 sin paso monótono. Nunca podía superar n, y devolvía exactamente n siempre
que la suma de las autocorrelaciones de orden 1 y 2 era negativa, el caso
típico de las cadenas antitéticas (ESS verdadero cercano a 3n con φ = -0.5).

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `geweke_z`, `geweke_z_<param>` y `geweke_z_max` de `estimate_dsge_bayesian` (desde 2.1.0), `trace_summary` | Cadenas persistentes: el valor absoluto de z estaba inflado | Cadenas con autocorrelación despreciable | Volver a correr los diagnósticos. `geweke_z(..., spectrum="bartlett")` reproduce los números antiguos. |
| `effective_sample_size`, ESS bulk y tail de NUTS | Cadenas antitéticas; más ruidoso con autocorrelación positiva | — | Volver a correr; el ESS de NUTS cambia unos pocos puntos porcentuales (cuaderno 43: de 87.2 a 90.6). |
| `gelman_rubin` | — | Siempre: es el estadístico clásico, sin cambios | Use el nuevo `split=True`, o `trace_summary()["R_hat_split"]`, para detectar derivas dentro de una cadena. |

### ¿Le afecta?

Un |z| entre 2 y cerca de 5 en una cadena de Metropolis de paseo aleatorio
larga y bien mezclada, reportado por 4.3.0 o antes, era probablemente una
falsa alarma. En el modelo bayesiano AR(1) sintético de las pruebas,
`geweke_z_max` pasa de 1.19 a 0.78.

### Qué hay que volver a correr

- **Diagnósticos de convergencia** de la estimación bayesiana de DSGE y de
  cualquier cadena pasada a `geweke_z` o `effective_sample_size`.
- **En este repositorio:** el ejemplo `mcmc_diagnostics` y el cuadro de ESS del
  cuaderno 43.

---

## 2026-09-30 — las reproducciones de nowcasts en tiempo real usaban añadas posteriores, versiones 4.1.0 a 4.3.0

**Corregido después de 4.3.0.** Con `as_of` anterior a la última añada del
panel, `realtime_nowcast` calculaba su descomposición de noticias
(`forecast_old`, `revision`, `news_table`, `revision_table`), `vintage_history`
y `news_vs_noise_test` frente a añadas publicadas **después** de `as_of`: la
referencia por defecto era la penúltima añada del panel. Cuando `as_of` era
esa añada, la descomposición era idénticamente cero, y `summary()` podía
imprimir "Analytical Identity Error ... (< 1e-10)" con un error cercano a
1e-2. En un ejemplo con cinco añadas mensuales y `as_of` en la segunda, la
descomposición pasa de forecast_old -0.0828 / revision +0.0270 (error 2.7e-2,
referencia la cuarta añada) a +0.1002 / -0.1560 (error 5.6e-17, referencia la
primera).

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `news_decomposition`, `vintage_history`, `news_vs_noise_test` | `as_of` anterior a la última añada del panel | Sin `as_of` | Volver a correr la reproducción. |
| El nowcast puntual, `forecast_sd`, factores y cargas | — | Siempre: ya eran en tiempo real | Nada que hacer. |
| Código que lee `vintage_history["nowcast"]` | Siempre | — | Lea `vintage_history["last_observed_value"]`: la columna siempre contuvo el último dato observado, nunca un nowcast del modelo. |

### ¿Le afecta?

Cualquier reproducción en pseudo tiempo real que pasó `as_of`. Las llamadas
sin `as_of` sólo cambian en las columnas renombradas de `vintage_history`.

### Qué hay que volver a correr

- **Cualquier descomposición de noticias o prueba de noticias frente a ruido en
  pseudo tiempo real** hecha con `as_of`. El cuaderno 59 usa la última añada,
  así que sus números no cambian; sólo cambia el bloque de resumen impreso.

---

## 2026-09-30 — unidades de Gertler-Karadi (2.3.0 a 4.3.0) y signo de las sorpresas con precios de futuros (0.92.0 a 4.3.0)

**Corregido después de 4.3.0.** Dos convenciones que la documentación no
declaraba llevaban a números erróneos.

1. `GertlerKaradiResult.irf` / `to_frame()` siempre ha contenido desviaciones
   **en niveles** x_t - x_ss, porque el modelo se linealiza en niveles.
   Multiplicarlas por 100 y llamar "%" al resultado es incorrecto para toda
   variable cuyo estado estacionario no sea 1. Con la solución por defecto
   (OccBin, choque de calidad del capital de -5%), los valores en el impacto en
   porcentaje son: capital -5.06 (no -28.66; mínimo -13.49, no -76.38),
   patrimonio neto -49.15 (no -67.88), inversión -7.10 (no -1.01), producto
   -1.60 (no -1.35), consumo -0.65 (no -0.35). Q no está afectado porque
   Q_ss = 1.
2. `hfi.gk2015_surprise` devuelve `post - pre`, escalado, y su docstring
   aceptaba un **precio** de futuros o una tasa implícita. Con precios
   (cotizados como 100 - tasa) la sorpresa salía con el signo invertido: un
   endurecimiento de 25 pb daba -0.5 en lugar de +0.5. Eso invierte las
   respuestas de un SVAR con proxy (`proxy_svar` no normaliza el signo por
   defecto) e intercambia los choques monetarios y de información de
   Jarociński-Karadi.

`aggregate_to_period` además suma las sorpresas dentro del mes calendario,
mientras que Gertler y Karadi (2015, nota 11) usan un promedio del periodo; los
resultados que afirman replicar su instrumento mensual deben usar el nuevo
`method="gk2015"`.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Resultados de `solve_gertler_karadi` reportados en porcentaje | Las desviaciones en niveles se multiplicaron por 100 | Desviaciones en niveles reportadas como tales; Q | Use `to_frame(units="pct")`. |
| `gk2015_surprise` y lo construido sobre ella | Se pasaron precios de futuros | Se pasaron tasas implícitas | Volver a correr con `quote="price"`, o pasar tasas implícitas. |

### ¿Le afecta?

```python
res = solve_gertler_karadi()
res.to_frame()["K"].iloc[0]   # -0.2866: desviación en niveles (K_ss = 5.66), es decir -5.06%, no -28.66%
```

Para la sorpresa: si sus datos de entrada eran precios cercanos a 95 y no tasas
cercanas a 5, sus sorpresas tienen el signo equivocado.

### Qué hay que volver a correr

- **Cualquier respuesta de Gertler-Karadi reportada en porcentaje**, y
  **cualquier SVAR con proxy o descomposición de choques de información**
  construida con sorpresas cotizadas en precios.
- **En este repositorio:** la lección T02_F del curso (inglés y español)
  imprimía los números mal escalados, y el ejemplo `hfi_gertler_karadi` usaba
  un instrumento de puro ruido cotizado en precios.

---

## 2026-09-30 — respuestas de Blanchard-Quah de variables en niveles, todas las versiones (comportamiento documentado, ahora seleccionable)

**Cambiado después de 4.3.0; el valor por defecto no cambia.**
`var.identify.bq_svar` acumula la respuesta de todas las variables, lo cual
sólo es correcto cuando todas las columnas de `Y` están diferenciadas, y el
docstring de su resultado llamaba a la salida "respuesta en niveles de cada
variable". En el sistema canónico de Blanchard-Quah (Δlog PNB, tasa de
desempleo en niveles), la respuesta del desempleo salía como una suma
acumulada que converge a una constante distinta de cero en lugar de volver a
cero, y lo mismo sus bandas; en una comprobación con proceso generador
conocido daba +0.687 en h = 40 frente a un valor verdadero de 0.000. El
comportamiento estaba documentado, así que no es un error en el sentido de las
reglas de abajo, pero confundió al material docente.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| Respuestas y bandas de `bq_svar` | Una columna de `Y` en niveles | Todas las columnas diferenciadas | Pase `cumulate=[índices de las columnas diferenciadas]`, por ejemplo `cumulate=[0]`; la elección se aplica a la estimación puntual y a cada extracción bootstrap. |

### ¿Le afecta?

Si alguna variable de su VAR de Blanchard-Quah entró en niveles y leyó su
respuesta de `bq_svar` como respuesta en niveles, le afecta. Diferenciar la
respuesta después (`np.diff`) recupera la estimación puntual pero no las
bandas.

### Qué hay que volver a correr

- **Respuestas de Blanchard-Quah de variables en niveles**, y sus bandas.
- **En este repositorio:** `teaching.bq_canonical.bq_gdp_urate`, la lección
  T02_B de `curso/` (que acumulaba por segunda vez), las lecciones 02 y 05 de
  `notebooks/course`, el ejemplo `gali_1999_hours` y el cuaderno 35 (horas en
  niveles).

---

## 2026-09-30 — Aiyagari continuo: política de los hogares, vaciado del mercado y `converged`, versiones 3.3.0 a 4.3.0

**Corregido después de 4.3.0.** `solve_aiyagari_continuous` detenía en
silencio el EGM de los hogares tras 500 iteraciones, devolvía
`converged=True` incondicionalmente e ignoraba `solver` y los argumentos
desconocidos; sus envoltorios `AiyagariContinuousModel.solve` y
`AiyagariContinuousEquilibrium.solve` usaban por defecto una tolerancia de
Brent `xtol=1e-6`, demasiado laxa para la tolerancia documentada de vaciado de
1e-4. Donde β(1+r*) está cerca de uno, la política devuelta no era el punto
fijo, y el error de vaciado reportado, calculado con esa política, subestimaba
el exceso de demanda verdadero: 1.6e-2 verdadero frente a -2.5e-6 reportado en
el ejemplo documentado, 1.67e-2 frente a 5.95e-4 para
`AiyagariContinuousModel(n_z=3).solve(N_k=150)`, -2.9e-3 frente a 1.4e-9 con
β = 0.995. El error en r* es pequeño en todos los casos comprobados, como mucho
0.0006 puntos porcentuales (ejemplo documentado: de 0.039421 a 0.039416), con
K* moviéndose cerca de 4.5e-4 y el Gini cerca de 5e-4.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `solve_aiyagari_continuous` y los envoltorios | Calibraciones con n_z = 3 y ρ_z = 0.9 (el ejemplo documentado y el estado estacionario del documento de transiciones), β trimestral ≥ 0.99, `a_max` grande, o el antiguo `xtol` de los envoltorios | La calibración por defecto (n_z = 5): r dentro de 1e-9; cuaderno 52 (r a 1e-9, K a 1e-7); cuaderno 67 (r a 1e-10) | Volver a correr; revise `eq.converged`, `eq.metadata["egm_iterations"]` y `eq.metadata["clearing_ok"]`. |
| `solve_aiyagari_continuous` con `solver="collocation"` o `"fem"` | Siempre: el resultado era el de EGM | — | Ahora lanza `ValueError`. |
| `solve_continuous_transition` con un choque permanente | Su estado estacionario terminal tenía el mismo tope y la misma tolerancia | Choques transitorios | Volver a correr las transiciones con choques permanentes; el estado estacionario terminal usa ahora el mismo bucle y las mismas tolerancias. |

### ¿Le afecta?

Vuelva a resolver con la versión corregida: si `eq.metadata["egm_iterations"]`
supera 500, el resultado antiguo se calculó con una política de los hogares
sin converger.

### Qué hay que volver a correr

- **Estados estacionarios calculados con n_z = 3, con β ≥ 0.99, o con los
  envoltorios y su antiguo valor por defecto**, y las transiciones construidas
  sobre ellos.

---

## 2026-09-30 — `steady()` devolvía en silencio estados estacionarios estructuralmente singulares, versiones 2.6.0 a 4.3.0

**Corregido después de 4.3.0.** `dsge.steady(solve_algo="block")` es la ruta
por defecto de `build()`, `build_dynare()` y `load_mod()`. Cuando el sistema
estático no tenía un emparejamiento completo entre ecuaciones y variables pero
una resolución `hybr` del sistema completo convergía, devolvía ese punto sin
advertencia. Ese punto es un miembro arbitrario de un continuo de estados
estacionarios y depende del valor inicial: en `{x-1, 2x-2, x+y}` con `z` en
ninguna ecuación, `z` volvía como el valor inicial más 0.769133 (1.0 daba
1.769133, 7.5 daba 8.269133); un paseo aleatorio `y' = y + eps` con `c = 2y`
devolvía `(1.5, 3.0)` desde `(4, 3)` y `(0, 0)` desde `(1, 0)`.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `steady()`, `build()`, `build_dynare()`, `load_mod()` | Ecuaciones estructuralmente duplicadas (un subconjunto de ecuaciones con menos variables que ecuaciones), o una variable ausente del sistema de estado estacionario | Todo modelo con emparejamiento completo: sus resultados no cambian | Ahora lanzan `StructuralSingularityError`; los niveles reportados los fijaba el valor inicial. |
| Lo mismo, estructura de raíz unitaria (toda ecuación sobredeterminada se reduce a 0 = 0) | Siempre | — | La misma respuesta, ahora con una `StructuralSingularityWarning` que avisa de que el nivel está libre. |

Las ecuaciones numéricamente colineales con incidencia completa (`x + y = 2` y
`2x + 2y = 4`) siguen sin detectarse: la comprobación es estructural.

### ¿Le afecta?

Vuelva a calcular el estado estacionario con la versión corregida. Una
`StructuralSingularityError` o `StructuralSingularityWarning` significa que el
estado estacionario antiguo era un punto arbitrario de un continuo. Para
recuperar el punto antiguo, con el aviso, pase `allow_singular=True` a
`steady()`, `build()`, `build_dynare()` o `load_mod()`, o envuelva la llamada en
`with allow_structural_singularity():`
(`from puremacro.dsge.steady import allow_structural_singularity`). Un modelo
construido guarda el informe del solver en `model.steady_state_info`.

### Qué hay que volver a correr

- **Cualquier modelo que produjo un estado estacionario y tiene alguna de las
  estructuras anteriores**, y todo lo calculado a partir de él.

---

## 2026-09-30 — solvers de política óptima: sesgo cero silencioso, pérdidas de relleno y un parámetro inerte, versiones 2.6.0 a 4.3.0

**Corregido después de 4.3.0.**

1. **Sesgo cero silencioso** (3.1.0 a 4.3.0).
   `DiscretionaryPolicyResult.stabilization_bias` valía exactamente 0.0, sin
   advertencia, siempre que la resolución interna de `lq_commitment` fallaba o
   la pérdida de compromiso elegida era NaN, y `summary()` omitía la línea. Un
   sesgo reportado de exactamente 0.0 puede ser por tanto una comparación
   fallida. Los valores en calibraciones bien planteadas no cambian
   (1.513166984879534 en la base del cuaderno 66).
2. **Pérdida incondicional sin sentido.** En un modelo cuya transición en lazo
   cerrado tiene una raíz unitaria, la `loss` de compromiso podía ser un número
   finito sin significado (4.9e15 con un choque de costos con raíz unitaria).
   Ahora es NaN.
3. **Valores de relleno en `osr`.** `loss_initial` tomaba el valor del
   argumento `penalty` (1e6) cuando fallaban los momentos de referencia, con
   sólo una UserWarning; `loss_opt` era en silencio el último objetivo del
   optimizador (quizá una penalización de 1e8) cuando el modelo no podía
   volver a resolverse con los coeficientes devueltos; y
   `variance_reduction_pct` valía 0.0 donde faltaba una varianza, de modo que
   `summary()` imprimía "Loss reduction: 0.00%". Los tres son ahora NaN con una
   `RuntimeWarning`.
4. **El parámetro `timeless` no hacía nada.** `lq_commitment` y `ramsey_model`
   devolvían siempre la ley de movimiento común al plan de Ramsey y a la regla
   intemporal, respuestas y `conditional_loss` desde el estado estacionario,
   donde ambos coinciden, y `loss` promediada sobre la distribución
   estacionaria. El código que pasaba `timeless=False` esperando otra
   condición inicial obtenía el mismo resultado.
5. **Precisión de `osr`.** Con las tolerancias de Nelder-Mead por defecto de
   SciPy, `osr` encontraba la asignación de la regla óptima sólo hasta cerca de
   1e-5 cuando el óptimo estaba en una cota (hasta 2.7e-5 en calibraciones
   aleatorias de Clarida-Galí-Gertler). Las pérdidas eran exactas a 2.5e-10, y
   los coeficientes reportados con cuatro decimales no están afectados.
6. **Cita.** La documentación y los docstrings atribuían a Jensen y McCallum
   (2002) la inversión con β bajo de la ordenación incondicional; es de Sauer
   (2010, prop. 2).

### ¿Le afecta?

```python
res.stabilization_bias == 0.0   # en 4.3.0: quizá una comparación fallida; vuelva a correr
osr_res.loss_initial == 1e6     # el valor de relleno de penalty, no una pérdida
```

Cualquier `variance_reduction_pct` de exactamente 0.0, y cualquier código que
dependiera de `timeless=False`, están afectados como se describe.

### Qué hay que volver a correr

- **Sesgos de estabilización de exactamente 0.0, resultados de `osr` con
  pérdidas de relleno, y asignaciones de `osr` citadas con más de cinco cifras
  significativas.**
- **En este repositorio:** los números del cuaderno 66 no cambian; sólo cambia
  su cita de la inversión con β bajo.

---

## 2026-09-30 — el "estado estacionario estocástico" de una solución podada es la media ergódica, versiones 2.0.0 a 4.3.0

**Aclarado después de 4.3.0; no cambia ningún número.**
`stochastic_steady_state()` de `PrunedDSGESolution` (desde 2.0.0) y
`Order3PrunedSolution` (desde 2.8.0) devuelve E[x] y E[y] de la solución
podada. Su nombre y su docstring ("estado estacionario ajustado por riesgo")
sugerían el estado estacionario con riesgo sin choques. La media ergódica es
el término de riesgo precautorio ½ g_σσ σ² más curvatura por dispersión
(½ g_xx vec Ω + ½ g_uu vec σ²Σ_u), un efecto de Jensen presente incluso cuando
g_σσ = 0. Los números siempre fueron correctos como medias ergódicas.

Leerlos como el estado estacionario con riesgo, o como desplazamientos
precautorios, es incorrecto. En el modelo RBC de
`tests/fixtures/dynare_live/rbc.mod`, la media ergódica del capital es +0.0785%
de su estado estacionario, mientras que el estado estacionario con riesgo y el
término de riesgo son -0.0045% (el propio ghs2 de Dynare para el capital es
-9.76e-5). En el recorrido de la 2.0 sólo 1.79e-5 del desplazamiento de
6.77e-4 del log del capital es el término de riesgo.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `stochastic_steady_state()` | Su salida descrita como estado estacionario con riesgo o como efecto precautorio | Descrita como la media ergódica (incondicional) | Use `ergodic_mean()` para la media, `risky_steady_state()` para el punto fijo sin choques y `risk_decomposition()` para ver qué término mueve el desplazamiento. |

### ¿Le afecta?

Sólo si interpretó la salida como el estado estacionario con riesgo o como un
efecto precautorio; `risk_decomposition()` en la versión corregida muestra qué
parte del desplazamiento es riesgo y qué parte curvatura.

### Qué hay que volver a correr

- **Nada numérico.** Reformule cualquier afirmación "precautoria" basada en él.
- **En este repositorio:** el cuaderno 68 §4, la lección T02_B del curso
  ("Precautionary Premium" del capital +0.07711%, cuyo estado estacionario con
  riesgo es -0.02807%), el recorrido de la 2.0 §7 y `docs/dsge_build.md` usan
  esa etiqueta.

---

## 2026-09-30 — diagnósticos del solucionador de comercio y cierre de la política hicksiana, versiones 4.2.0 y 4.3.0

**Corregido después de 4.3.0.** Diagnósticos que describían un objeto distinto
del devuelto, y un cierre que las búsquedas de política no podían alcanzar.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| El paso de continuación del pliegue (`solve_fold_continuation_step` desde 5.0; con otro nombre en 4.3.0) | `max(abs(dw)) > max_disp`, de modo que el paso se recorta: `(residual, converged)` describían el paso sin recortar; un paso recortado se informaba con un residuo del orden del cero de máquina y `converged=True` aunque su residuo era todo el lado derecho. El índice de país rígido por defecto apuntaba a un país distinto del documentado | Pasos sin recortar, con el índice de país pasado explícitamente | La versión corregida informa del residuo del paso devuelto; `return_info=True` da los valores sin recortar. Desde 5.0 el país rígido se nombra por su código. Sin función de evaluación el paso es una solución lineal exacta reescalada uniformemente: un paso acotado, no una solución estabilizada. |
| Docstrings de `solve_keller_pac` y `metadata["fold_points"]` (4.3.0) | Los docstrings afirmaban un pliegue donde Newton diverge; PAC no registra ninguno allí y Newton converge allí. `fold_points` enumeraba cada paso con `tau_lambda <= 0`, una entrada por cada paso restante de un único estancamiento de un precio factorial | — | No cite PAC como recorrido de un pliegue del CGE. Lea los eventos fusionados y su `kind`: `factor_price_boundary` es una esquina donde un precio factorial llega a cero, no un pliegue. |
| `compute_unilateral_optimal_tariff`, `solve_multilateral_nash_tariffs`, `compute_welfare_payoff_matrix` hicksianos (4.3.0) | Saldos externos base no nulos: solo se alcanzaba el cierre del numerario, así que los pagos dependían de qué país se listaba primero (la EV de A por un arancel del 10% en una tabla de prueba de dos países: 2.6308% o 2.4952%) | Saldos externos nulos | Pase `foreign_saving_units="world_income"` y una referencia resuelta con él: 2.5404% en cualquier orden. |
| Etiquetas de frontera (`metadata["boundary"]`, `["best_response_boundaries"]`, 4.3.0) | `tariff_max <= tol`: las respuestas en el techo se etiquetaban `"lower"` | Techos mayores que `2*tol` | Corregido: se usa la cota más cercana. |
| `compute_stone_geary_final_demand` (4.2.0 y 4.3.0) | Gasto de subsistencia por encima del presupuesto: la canasta `c_bar` gastaba de más en silencio (169% con μ = 0.9 y el 5% del ingreso de referencia en una tabla 2x2) | Σ_s μ_s θ_s0 por debajo de tanh(3)/3 ≈ 0.332 | Ahora se emite un `RuntimeWarning`; compruebe el presupuesto. |

### ¿Le afecta?

Para el paso de continuación del pliegue: `max(abs(dw)) == max_disp` en un paso
devuelto significa que se recortó y que su residuo informado no era el suyo.
Para las búsquedas hicksianas: vuelva a calcular con los países listados en el
otro orden; si un pago cambia, el cierre dependía del orden.

### Qué hay que volver a correr

- **Cualquier paso de continuación del pliegue recortado informado como
  convergido**, y cualquier afirmación de pliegue basada en `fold_points`.
- **Búsquedas arancelarias hicksianas** en tablas con saldos externos no nulos.

---

## 2026-09-23 — momentos teóricos de tercer orden, versiones 2.8.0 a 4.3.0

**Corregido después de 4.3.0** (véase la sección Unreleased de `CHANGELOG.md`).
`Order3PrunedSolution.theoretical_moments()`, y el `theoretical_moments` que
devuelve `stoch_simul(order=3)`, reportaban la covarianza, las correlaciones y
las autocorrelaciones **de primer orden** de una solución de tercer orden. Las
columnas Skewness y Kurtosis valían 0 y 3 para todas las variables. El docstring
decía que los momentos coincidían con el `stoch_simul` de Dynare en orden 3, y
`docs/es/dsge_higher_order.md` describía una asimetría y una curtosis exactas en
forma cerrada. La columna Mean era correcta: incluye la corrección por riesgo de
segundo orden, que es la media exacta de la solución podada de tercer orden con
choques gaussianos.

El error es de orden sigma^4 frente a una varianza de orden sigma^2, así que es
pequeño cuando los choques son pequeños y dominan los términos de primer orden.
En el modelo RBC de `tests/fixtures/dynare_live`, las varianzas del producto, el
consumo y el capital son 0.15%, 0.10% y 0.17% mayores que las de primer orden.
Una variable sin respuesta de primer orden se reportaba con varianza cero y
autocorrelaciones indefinidas. En `correlated_cubic.mod`, `y` tiene varianza
0.788 y autocorrelación de orden 1 de 0.475; en `quadratic_feedback.mod`, 0.0283
y 0.742.

| Superficie | Condición afectada | No afectada cuando | Qué hacer |
|---|---|---|---|
| `theoretical_moments()` de una solución de orden 3: covarianza, correlación, autocorrelaciones (2.8.0 a 4.3.0) | Cualquier coeficiente de segundo o tercer orden distinto de cero | La columna Mean; una solución con todos los coeficientes de orden superior nulos | Volver a correr con la versión corregida, que devuelve los momentos exactos del espacio de estados podado. |
| Sus columnas Skewness y Kurtosis | Siempre: eran valores de relleno | Nunca | La versión corregida reporta NaN. Use `ergodic_moments()`, que estima ambas con una simulación podada. |
| `stoch_simul(order=3)` | Su bloque `theoretical_moments`, como arriba | Momentos simulados (`periods > 0`), respuestas al impulso y reglas de decisión | Como arriba. |

`ergodic_moments()` lanzaba `KeyError: 'Std.Dev'` en las mismas versiones, así
que no devolvía números. Los momentos calculados con `simulate()` no se ven
afectados.

### Qué volver a correr

- **Cualquier varianza, desviación típica, correlación o autocorrelación**
  reportada con `theoretical_moments()` de una solución de tercer orden,
  incluidas las tablas de `stoch_simul(order=3)`.
- **Cualquier asimetría o curtosis** tomada de esas tablas: eran valores de
  relleno, no estimaciones.

La versión corregida coincide con precisión de máquina con las medias y
varianzas podadas de Dynare 8 en seis modelos. No coincide con las
autocorrelaciones de orden 3 de Dynare, que omiten un término de correlación;
una forma cerrada y las propias simulaciones largas de Dynare coinciden con
puremacro (véase `docs/es/dsge_higher_order.md` §2.3).

---

## 2026-09-23 — curvatura de la colocación ignorada o mezclada, versiones 3.3.0 a 4.3.0

**Corregido después de 4.3.0** (véase la sección Unreleased de `CHANGELOG.md`).
`CollocationProblem(method="bellman")` resolvía el modelo de crecimiento con
utilidad logarítmica fuera cual fuera `params["sigma"]` o `params["gamma"]`.
`CollocationProblem` con `params={"gamma": g}` (sin la clave `"sigma"`)
resolvía la política de utilidad logarítmica, y 4.3.0 además valoraba esa
política logarítmica con CRRA(g) en `value_coefficients`/`value()`. Las
sensibilidades TFI calculadas sobre ese problema (`compute_ift_gradients`,
`equilibrium_parameter_jacobian`, `gmm_objective_and_gradient`) eran las del
problema logarítmico, con una columna de `gamma` nula.

| Superficie | Condición afectada | No afectado cuando | Qué hacer |
|---|---|---|---|
| `CollocationProblem(method="bellman")` | `sigma` o `gamma` distinto de 1 | Utilidad logarítmica (`sigma` o `gamma` igual a 1 o ausente) | Vuelva a resolver con la versión corregida. |
| Políticas y valores auxiliares de `CollocationProblem` | Curvatura escrita como `params={"gamma": g}` sin la clave `"sigma"`, `g != 1` | `method="euler"` con la curvatura escrita como `"sigma"` | Vuelva a resolver y a calcular los valores derivados. |
| Gradientes TFI sobre esos problemas | Cualquier resolución afectada, y la columna de `gamma` en todos los casos | Utilidad logarítmica respecto de parámetros distintos de `gamma` | Vuelva a calcular los gradientes; la columna de `gamma` era idénticamente nula. |

En la versión corregida una sola curvatura CRRA (`sigma`, si no el alias
`gamma`, si no 1) entra en el residuo de Euler, el arranque de Coleman, el
objetivo de Bellman y los coeficientes de valor auxiliares; la utilidad
logarítmica es idéntica bit a bit a 4.3.0.

---

## 2026-09-23 — equilibrio de comercio flexible, versiones 4.2.0 y 4.3.0

**Corregido después de 4.3.0.** `solve_flexible_trade_equilibrium` devolvía el
equilibrio heredado Cobb-Douglas/Leontief, etiquetado como resultado flexible,
para todo ajuste CES anidado, Stone-Geary (LES), de márgenes variables y de
capacidad. Los ajustes se guardaban en `metadata["config"]` pero nunca entraban
en las ecuaciones del equilibrio: el despacho por defecto (Newton) los
transmitía sin leerlos, y solo `method="sparse_lu"` o la ruta `"condensed"` los
usaban, para dar forma al patrón de dispersión del jacobiano. La solución
convergía, no emitía ningún aviso e informaba de la configuración pedida.

En una calibración sintética de 3 países y 3 sectores con un arancel del 25%,
las versiones v4.2.0 y v4.3.0 devuelven un vector solución idéntico bit a bit al
de la configuración por defecto (diferencia absoluta máxima 0.0, mismas
iteraciones y residuo) para `rho_va=0.7, sigma_y=0.5`, `subsistence_ratio=0.2`,
`variable_markups=True` y `capacity_margins={(0, 0): 0.3}`. El cuaderno tutorial
de comercio flexible ejecutado que se distribuyó con esas versiones informaba
de sus soluciones homotética, Stone-Geary y totalmente flexible con la misma
norma final del residuo; sus tablas de bienestar y de márgenes solo diferían
por el posprocesamiento de un mismo equilibrio.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `solve_flexible_trade_equilibrium` (4.2.0, 4.3.0), `method` por defecto | Cualquier ajuste de tecnología no por defecto (`rho_va`, `sigma_va`, `sigma_y`, `sigma_inter`, `capacity_margins`), subsistencia Stone-Geary (`subsistence_shares`, `subsistence_ratio`, `mu_s`) o `variable_markups=True` | Todos los ajustes flexibles en su valor por defecto: el modelo flexible coincide entonces con el modelo central y el resultado es correcto | Vuelva a calcular con una versión corregida. |
| La misma función con `method="quasi_condensed"` explícito (4.2.0, 4.3.0) | Los mismos ajustes | Como arriba | Esa ruta evaluaba algunos ajustes de tecnología, capacidad y márgenes pero ignoraba la subsistencia Stone-Geary; trate sus resultados como afectados y vuelva a calcular. |
| Cifras de bienestar, EV y márgenes calculadas con estos resultados | Cualquier ejecución afectada | Como arriba | Se derivaron del equilibrio central; vuelva a calcular. |

Desde 5.0 el solucionador flexible se reconstruye sobre la contabilidad
consistente: cada ajuste entra en un sistema condensado `[log r; log w; T]` con
la misma auditoría de aceptación que `solve_trade_equilibrium`, y con la
configuración por defecto coincide con ese solucionador (véase
[el estado de la validación](STRUCTURAL_VALIDATION_STATUS.md)).

### Qué hay que volver a correr

- **Cualquier cifra contrafactual, de bienestar o de márgenes** publicada con
  `solve_flexible_trade_equilibrium` en 4.2.0 o 4.3.0 con un ajuste no por
  defecto.
- **El cuaderno tutorial de comercio flexible tal como se ejecutó en 4.2.0 y
  4.3.0**: el barrido de `rho_va`, la comparación homotética frente a
  Stone-Geary y la comparación competitiva frente a oligopolio muestran todas
  el equilibrio central.

---

## 2026-09-23 — entradas de comercio leídas como otro esquema u otro formato, versión 4.3.0

**Corregido después de 4.3.0.** Cuatro funciones de comercio que aparecieron en
4.3.0 calculaban su resultado para una entrada distinta de la pasada, sin
excepción ni aviso: un objetivo de continuación, un esquema de viabilidad, las
etiquetas de los usos finales de un archivo FIGARO y el piso del valor agregado
de la regularización MRIO.

| Superficie | Condición afectada | No afectada cuando | Indicaciones |
|---|---|---|---|
| `solve_keller_pac` (4.3.0) | `tau_target` pasado como escalar de NumPy distinto de `np.float64` (`np.int64`, por ejemplo de `np.arange`; `np.float32`; `np.bool_`) o como arreglo 0-d: solo se gravaban las importaciones intermedias, mientras que un número de Python grava también las importaciones de demanda final | `tau_target` es un `int`, `float` o `bool` de Python, un `np.float64` o un esquema en arreglo con al menos una dimensión | Vuelva a calcular con la versión corregida, o pase `float(tau_target)`. |
| `check_hawkins_simon_viability` (4.3.0) | `tau` pasado como lista de Python (evaluada como la referencia sin aranceles, fueran cuales fueran sus valores), como arreglo 0-d (un multiplicador de toda la matriz de costos), o como arreglo de forma `(M, M)`, `(M, ns, nc)` o `(ns, nc, ns, nc)` cuyas entradas diagonales (mismo país y sector) no son 1, que una heurística podía leer como tasas donde `solve_trade_equilibrium` lee multiplicadores (`np.ones((M, ns, nc)) * 1.10` se convertía en un multiplicador de 2.10) | `tau` es `None`, un número escalar de Python o NumPy, un vector de tasas `(nc,)` de NumPy, o un arreglo de multiplicadores cuyas entradas diagonales son 1 | Repita la comprobación con la versión corregida; un veredicto "viable" para una entrada así puede ser erróneo. |
| `load_figaro` sobre un archivo armonizado (4.3.0) | El archivo enumera los usos finales de cada país en un orden distinto de `P3_S14, P3_S15, P3_S13, P51G, P5M`, por ejemplo el orden de Eurostat `P3_S13, P3_S14, P3_S15, P51G, P5M`: las columnas de uso final se etiquetaban por posición, así que el consumo del gobierno y el de los hogares intercambiaban etiquetas | El archivo sigue el orden de puremacro, o los datos son sintéticos (`fallback_to_synthetic=True`) | Vuelva a cargar con la versión corregida, que lee los usos finales por etiqueta. |
| `regularize_mrio_table`, y `package_mrio_to_calibration_result` con los cargadores que la llaman (`load_figaro`, `load_exiobase`, `load_wiod`, `load_eora`, `load_oecd_icio_granular`) con `regularize=True` (4.3.0) | Un nodo cuyo valor agregado recibe piso tiene producción menor que 2 en las unidades de la tabla (2 M USD para los cargadores): el piso `max(1e-3 Y, 1)` fijaba su valor agregado en 1, por encima de la producción cuando esta es menor que 1, y restaba la diferencia de sus impuestos netos de subsidios | Todo nodo con piso tiene producción de al menos 2, o `regularize=False` | Vuelva a calibrar con la versión corregida, cuyo piso es `max(1e-3 Y, min(1, 0.5 Y))` y que registra cada nodo con piso. |

Medido en la etiqueta de la versión 4.3.0 y en la versión corregida:

- `solve_keller_pac` en una tabla de prueba de 2 países y 2 sectores:
  `tau_target=np.int64(1)` devolvía `x_sol[:4]` = [0.0965, -0.0050, 0.1579, 0.1302]
  con `converged=True`; `tau_target=1.0` devuelve [0.2008, 0.0809, 0.3446, 0.3215],
  que la versión corregida devuelve también para `np.int64(1)`.
- `check_hawkins_simon_viability` en la misma tabla: `[0.5, 0.5]` devolvía
  rho 0.3379685 (la referencia) en lugar de 0.3762996; `np.array(0.1)` devolvía
  0.0337969 en lugar de 0.3456204; `np.ones((M, ns, nc)) * 1.10` devolvía
  0.7097339, el radio para un multiplicador de 2.10, en lugar de 0.3717654.
- `load_figaro` en un archivo de 2 países y 2 sectores en el orden de Eurostat:
  las participaciones de uso final (`theta`) diferían de las de los mismos datos
  en el orden de puremacro hasta en 0.23, y un equilibrio con arancel del 10%
  hasta en 9.7e-4 (mayor incógnita 12.8). La versión corregida da calibraciones
  idénticas con ambos órdenes.
- `load_oecd_icio_granular` sobre el archivo OCDE ICIO 2019 (`2019_SML.csv`):
  4.3.0 elevaba 41 entradas de valor agregado en 9.84 M USD en total y dejaba 10
  nodos con valor agregado por encima de la producción (impuestos netos de
  subsidios hasta -467% de la producción); la versión corregida eleva 36
  entradas en 2.74 M USD, ninguna por encima de la producción.

### Qué hay que volver a correr

- **Trayectorias de continuación** de `solve_keller_pac` cuyo objetivo salió de
  un arreglo de NumPy o de una variable de bucle (por ejemplo
  `for rate in np.arange(1, 4)`).
- **Cribas de viabilidad** de esquemas en lista, arreglos 0-d o arreglos de
  multiplicadores con entradas diagonales distintas de uno.
- **Calibraciones de archivos FIGARO armonizados** cuyas columnas de uso final
  no seguían el orden de puremacro, incluido cualquier resultado por categoría.
- **Calibraciones de tablas reales con nodos pequeños** construidas por los
  cargadores de 4.3.0, y todo contrafactual resuelto sobre ellas.

---

## 2026-09-22 — procedencia de la tabla ICIO incluida, todas las versiones hasta 4.8.1

**No es un defecto del código; es un hallazgo sobre la procedencia de los
datos. Documentado y protegido después de 4.3.0; la tabla no se distribuye
desde 5.0.**

La tabla multipaís incluida en las versiones hasta 4.8.1 se agregó a partir de
una copia del archivo OCDE ICIO `data_2020_SML.csv` que está dañada: los valores
con tres o cuatro decimales perdieron el punto decimal y los menores que 0.001
pasaron a cero. Su MD5 `d1b887aaafa54ab3f28fde78fcd21cdf` está registrado como
`OECD_KNOWN_CORRUPTED_MD5`. Frente a la edición limpia OCDE 2020 (MD5
`d3e0f4979d85d6c0bb7cf4c43e324287`), cerca de una cuarta parte de las celdas
intermedias nativas positivas pasaron a cero y muchas otras se multiplicaron por
1e3 o 1e4, así que sus magnitudes, participaciones y elasticidades no son
cantidades de la OCDE.

| Superficie | Condición afectada | Indicaciones |
|---|---|---|
| `load_icio_data()` sin `source=`, o con `source="legacy"`, versiones hasta 4.8.1, las soluciones de referencia distribuidas con ella y los cuadernos de comercio que la leían | Cualquier magnitud económica, participación o elasticidad calculada con la tabla incluida | Trátelas como valores de regresión del software, no como estimaciones basadas en la OCDE. Desde 5.0 la tabla incluida se reconstruye a partir de la edición OCDE 2019 comprobada por MD5. |
| `load_raw_45sector_icio()` sin `path` (4.3.0 y anteriores) | La búsqueda por defecto podía resolver la copia dañada y leerla sin suma de comprobación | Las versiones corregidas comprueban el MD5 del archivo resuelto y rechazan la copia dañada con `MRIOIntegrityError` (un `ValueError`); desde 5.0 ese cargador no forma parte del paquete: lea los archivos nativos con `load_oecd_icio_granular` o `read_oecd_native`. |
| Lectores nativos (`load_oecd_icio_granular`, `puremacro.trade.mrio.read_oecd_native`) | Ninguna: leen el CSV regular OCDE 2023 por etiquetas | Úselos para el trabajo empírico nuevo; registran la suma de comprobación de la fuente en los metadatos. Véase [tablas MRIO nativas](trade_mrio.md). |

---

## 2026-09-20 — modelos estructurales, APIs afectadas en 4.2.0 y anteriores

**Corregidas o restringidas explícitamente en 4.3.0.** La revisión reprodujo
resultados numéricos y señales de éxito incorrectos en VFI, DSGE/Dynare y comercio
sobre el código de 4.2.0; la primera versión afectada depende de cada API.

- **DSGE de tercer orden:** recalcular reglas y simulaciones, momentos o
  verosimilitudes que dependen de pendientes de riesgo en modelos estocásticos
  no lineales. Las reglas de primero y segundo orden no contienen esas pendientes.
- **Paridad con Dynare:** repetir comparaciones de segundo orden con todos los
  tensores y etiquetas. La puntuación anterior podía omitir términos o aceptar
  referencias incompletas; no acreditaba paridad completa.
- **Proyecciones VFI:** exigir el residuo final solicitado, no solo la terminación
  del optimizador. Regenerar valores auxiliares con productividad distinta de uno
  o utilidad distinta de logaritmo. La exactitud fuera de la malla sigue pendiente.
- **Deep Macro:** repetir el entrenamiento y comprobar residuos fuera de la
  muestra; se corrigió la caché de activaciones usada en el gradiente.
- **DSGE con cambios de régimen:** no interpretar impactos, estabilidad o momentos
  de soluciones fallidas; ahora se reportan como no disponibles.
- **Flujos comerciales y cuentas fiscales:** volver a calcular los contrafactuales
  afectados (soluciones CES posprocesadas con flujos de Leontief, esquemas
  fiscales incompletos o valoración incoherente entre productor y comprador).
  4.3.0 añadió el modelo derivado de productor y comprador como
  `accounting="consistent"`; desde 5.0 es la única contabilidad.

La política arancelaria selecciona ahora de forma explícita el bienestar del
consumo por función de gasto con `metric="hicksian_ev"`. La nueva métrica usa una
referencia de comparación fija y una recuperación auditada del solucionador; no
certifica un teorema global de Nash.

Véase [el alcance y las referencias](STRUCTURAL_VALIDATION_STATUS.md),
[contabilidad de comercio](trade_accounting.md), [bienestar del consumo](trade_welfare.md)
y [política arancelaria](trade_policy.md). Estas referencias delimitan qué
resultados se han validado y qué extensiones siguen pendientes.

---

## 2026-09-16 — tres estimadores, versiones hasta 4.0.1 inclusive

**Corregido en 4.0.2.** Se encontraron cuando un sitio de curso volvió a derivar
los números de puremacro por su cuenta: un filtro HP aplicado en el dominio del
tiempo, un MC2E en forma matricial y una cadena de Markov resuelta con 80 dígitos.

| Estimador | Qué estaba mal | No afectado cuando | Dirección del error |
|---|---|---|---|
| `theoretical_moments(hp_filter=...)` vía `dsge._moments.spectral_moments` (2.9.0–4.0.1) | Ponderaba la densidad espectral con la función de transferencia `H(w)` del filtro HP en lugar de su cuadrado | Momentos teóricos sin filtrar o con filtro pasa-banda, y momentos simulados de `stoch_simul(hp_filter=...)`, que filtran en el dominio del tiempo | Varianzas y autocovarianzas filtradas **sobreestimadas**: +22% de varianza (+10.5% de desviación estándar) para un AR(1) con rho = 0.9 y lambda = 1600; las volatilidades relativas y las correlaciones se movieron con ellas |
| `lp.lp_iv` (0.92.0–4.0.1), `lp.lp_state_dep_iv` (2.0.0–4.0.1), `lp.la_lp_iv` (4.0.0–4.0.1) | La varianza de la segunda etapa usaba el residuo `y - X_hat beta` (regresor ajustado) en lugar de `y - X beta` | Nunca para `se`, `lo`, `hi`; las estimaciones puntuales, la F de primera etapa, la F de Montiel Olea–Pflueger y los conjuntos de Anderson–Rubin eran correctos | **En cualquier sentido**, en `2 beta cov(u, v) + beta^2 var(v)`: las bandas nominales de 90% cubrieron el valor verdadero 100% de las veces con `beta = 1`, `cov(u, v) = 0.8`, y 69% con `beta = -1` |
| `vfi.markov_stationary` (0.92.0–4.0.1), `dsge.markov_switching.markov_stationary` (3.1.0–4.0.1) | Tomaba el eigenvector de `P'` del eigenvalor más cercano a 1 | Los estados se comunican con probabilidades muy por encima de ~1e-12, como en las mallas usuales de Tauchen y Rouwenhorst | Una mezcla arbitraria cuando varios eigenvalores redondean a 1: **error de 6e-5** en una cadena de dos estados con probabilidad de cambio de 1e-13, una **probabilidad de -0.23** en `tauchen(7, 0.995, 0.1, m=5)`; la copia de `dsge` regresaba una distribución uniforme sin avisar |

### Qué hay que volver a correr

- **Cualquier cuadro de momentos teóricos con filtro HP**, por ejemplo una
  comparación à la Kydland–Prescott de un modelo DSGE con los datos. Los momentos
  simulados eran correctos, así que un cuadro que mezclaba ambos comparaba cosas
  distintas.
- **Cualquier banda o estadístico t de `lp_iv`, `la_lp_iv` o `lp_state_dep_iv`.**
  Que fuera demasiado ancha o demasiado angosta depende del signo de
  `beta cov(u, v)`, así que no se corrige reescalando: hay que volver a estimar.
- **Distribuciones estacionarias de discretizaciones muy persistentes** (Tauchen
  con rho de alrededor de 0.95 o más y malla amplia) o de modelos con cambio de
  régimen markoviano con regímenes casi absorbentes.

---

## 2026-09-03 — doce más, versiones hasta 1.9.0 inclusive

**Corregido en 1.10.0.** Una auditoría posterior
preguntó, de cada fixture de estimador del paquete, *¿qué condición elimina este
fixture?* — la pregunta sobre la que giraban los siete defectos de arriba.
Encontró doce más, cada uno reproducido contra una verdad conocida antes de
tocar nada.

| Estimador | Qué estaba mal | No afectado cuando | Dirección del error |
|---|---|---|---|
| `cointegration_modern.dols` | Omitía el término contemporáneo `dX_t`, que es el que elimina el sesgo. El estimador era MCO con regresores extra. | `dX_t` no está correlacionado con `u_t` | El sesgo seguía al de MCO en todos los tamaños: **+0.036 frente a +0.030** en T=100, donde el DOLS correcto da −0.0005 |
| `cointegration_modern.dols` | Conservaba una fila cuyo rezago de `dX` faltante se **rellenaba con ceros**, fabricando un valor de regresor | `lags = 0` | Una observación de más, construida con un valor nunca medido |
| `cointegration_modern.fm_ols` | Construía la corrección de Phillips–Hansen sólo con `Lambda`, omitiendo el bloque `Sigma` de rezago 0 | `Omega` es proporcional a `Sigma` | Sobre-corregía. **ECM peor que MCO** en T=200, 800 y 3200 |
| `var.irf.gfevd` → `connectedness.spillover_index` | Dividía por un piso absoluto de `1e-12`, rompiendo una invarianza de escala que el estimando tiene por construcción | Ninguna varianza residual cae cerca del piso | La conectividad total pasó de **13.43 a 39.48** en un mismo VAR al reescalar una variable |
| `dsge.gensys` | `Impact` omitía el término `Pi N`: resolvía como si los errores de expectativas no respondieran a los choques | `Pi N = 0` | En `y_t = a E_t y_{t+1} + eps_t` (verdad `y_t = eps_t`) devolvía **`[0, -2]`**: la variable no respondía a su propio choque |
| `dsge.gensys` | Lanzaba excepción con cualquier modelo **sin raíces inestables**; la prueba de unicidad era vacua | El modelo tiene al menos una raíz inestable | `x_t = rho x_{t-1} + eps` no podía resolverse |
| `did.sun_abraham` | `lo`/`hi` promediaban los extremos por cohorte en vez de usar el `se` agregado | Una sola cohorte por tiempo de evento | Bandas **`sqrt(K)` veces más anchas** — 1.73 con K=3, 1.37 con K=2 — e inconsistentes con el `se` de su propia fila |
| `inference.weak_iv.kleibergen_paap_f` | El sándwich HC0 dividía entre `n` dos veces mientras el pan invertía el producto cruzado crudo `Z'Z`, que ya lleva ambos factores | Nunca — toda llamada estaba afectada | Devolvía **exactamente `n^2` veces** el estadístico correcto: 235,470 frente a una verdad de 5.89 con n=200. Los umbrales de Stock-Yogo rondan 10, así que reportaba "instrumentos fortísimos" para todo conjunto de datos y **jamás podía diagnosticar un instrumento débil** |
| `inference.weak_iv.kleibergen_paap_f` | La función de influencia usaba `kron(Z_t, V_t)` donde el `vec` por columnas y el pan exigen `kron(V_t, Z_t)` | `k = 1` (un regresor endógeno) — ahí coinciden | Varianza robusta incorrecta con dos o más regresores endógenos |
| `inference.weak_iv.anderson_rubin_band` | Comparaba un estadístico F contra `chi2.ppf(ci, df)`, pero es `df*F` lo que es `chi2(df)` | `df = 1` — el valor por defecto y el único ejercitado | Corte `df` veces mayor. La banda nominal del 90% tenía **100.0% de cobertura** con df=2 y df=4 |
| `lp.panel_lp_dk` (vía `_focal_dk_se`) | El ancho de banda de Bartlett salía del número de filas `N*T`, pero el núcleo corre sobre la suma transversal de longitud `T` | `N = 1` | Ancho inflado por `N^(2/9)`: **7 -> 10 -> 13** con T=100 fijo al pasar N de 10 a 50 a 200. Agregar países cambiaba la autocorrelación supuesta |
| `lp.mean_group_panel_lp` | No ordenaba su entrada, mientras `lp_hac` construye rezagos con `.shift()` posicional | Quien llama ya pasaba un marco ordenado | En un panel cuya respuesta verdadera en h=1 es 0.8: **0.765 ordenado, 0.055 con las mismas filas barajadas**. Silencioso, y atenuado hacia cero |
| 25 sitios de valor-p en 16 módulos | `1 - cdf` en vez de la función de supervivencia | El valor-p supera ~1e-16 | Devolvían **exactamente 0.0** en la cola. Normal bilateral en \|z\| = 9 es 2.3e-19; chi-cuadrada 200 con 5 gl es 2.8e-41 |

Un hallazgo más, en un modelo que ya no forma parte de puremacro, ya no figura aquí.

### Qué hay que volver a correr

- **Cualquier estimación de `dols` o `fm_ols`.** Ambas estaban sesgadas
  sistemáticamente sobre los datos para los que existen. `fm_ols` quedaba más
  lejos de la verdad que MCO.
- **Cualquier índice de conectividad de Diebold–Yilmaz** calculado con el
  `identification="gfevd"` por defecto sobre datos cuyas varianzas residuales
  sean pequeñas en las unidades empleadas.
- **Cualquier IRF de `gensys`.** La matriz de impacto era incorrecta para todo
  modelo con comportamiento prospectivo, que son todos los que gensys atiende.
- **Cualquier banda de estudio de eventos de Sun–Abraham** en un tiempo de
  evento con más de una cohorte. Las estimaciones puntuales y el `se` se
  sostienen; los intervalos eran demasiado anchos. **Corrección
  (2026-09-30):** el `se` no se sostenía; trataba como independientes
  cohortes que comparten unidades de control (véase la entrada del
  2026-09-30 sobre los errores estándar de Sun-Abraham). Las estimaciones
  puntuales sí.
- **Cualquier valor-p reportado como exactamente 0.0.** Nunca fue cero.

### Una nota sobre las pruebas

Cuatro artefactos distintos afirmaban el defecto de `gensys` en vez de
detectarlo: tres pruebas en `tests/test_dsge_gensys_coverage.py` y el caso de
validación `dsge.gensys_shock_impact_identity`, cuya propia cita enunciaba el
modelo **sin** su término `Pi eta_t` — álgebra correcta a partir de una premisa
truncada. La banda de `sun_abraham` contradecía el error estándar impreso a su
lado en la misma fila, así que ésa no requería referencia externa alguna.

---

## 2026-09-02 — siete estimadores, versiones 0.92.0 a 1.8.0

**Corregido en 1.9.0.** Siete estimadores públicos devolvieron números
equivocados en todas las versiones desde 0.92.0 hasta 1.8.0 inclusive.
Los siete fallos comparten una forma: la respuesta equivocada era
*internamente consistente*, de modo que ninguna invariante que el paquete
verificaba podía detectarla, y en todos los casos el fixture de prueba
cumplía exactamente la condición bajo la cual el error desaparece.

### ¿Le afecta?

```python
import puremacro
puremacro.__version__          # < "1.9.0" → lea el cuadro
```

Si **publicó** un número de alguno de los siete estimadores de abajo con
una versión anterior a 1.9.0, vuelva a correrlo. Si sólo lo corrió sobre
datos que cumplen la columna "no afectado cuando", no hay nada que hacer.

| Estimador | Qué estaba mal | No afectado cuando | Dirección del error |
|---|---|---|---|
| `var.identify.proxy_svar` | El vector de impacto se devolvía en la métrica de `Sigma` y no en la de `Sigma^-1` — proporcional a `Sigma b_1`, no a `b_1`. El choque identificado era una mezcla de todos los choques estructurales. | `Sigma` es proporcional a la identidad (residuos i.i.d.) — ahí el error es exactamente cero | Crece con la estructura fuera de la diagonal de `Sigma`. 31% en un elemento de un DGP de 3 variables, con el patrón de signos relativos equivocado |
| `var.panel` | Importa el mismo `_proxy_impact_factory` | ídem | ídem |
| `inference.swamy_test` | La forma cuadrática se centraba en la media aritmética y no en `beta_bar_W`, la ponderada por precisión | Todas las unidades se estiman con la **misma** precisión | Sobre-rechaza la homogeneidad de pendientes, nunca sub-rechaza. Tamaño al 5% nominal: 0.050 con precisión igual, 0.078 con dispersión 2×, **0.975** con 0.1 frente a 3.0 |
| `garch.dcc_fit` | Los rendimientos crudos se estandarizaban con una volatilidad ajustada sobre los centrados, de modo que `Qbar` estimaba `mu_i · mu_j` | `mean="zero"` — **el valor por defecto**, e idéntico bit a bit al anterior sobre datos ya centrados. Sólo `mean="constant"` está afectado | Correlaciones atraídas hacia `m²/(m²+1)`, con `m = mu/sd`. Un valor verdadero de 0 se reportaba como **+0.94** con media 5 y desviación 1 |
| `state_space.simulation_smoother` | Los interceptos del modelo quedaban en el segundo paso de Durbin–Koopman, sumando `b` una segunda vez | `c` y `d` son ambos cero — todos los fixtures de la suite, e idéntico bit a bit ahí | Cada draw desplazado por el intercepto completo. Con `d = 5` los draws quedaban exactamente −5.0 de la media posterior, contra un error Monte Carlo de 0.012 |
| `var.wild_bootstrap_var` | Los draws fallidos se escribían en la pila de percentiles como la estimación puntual, sin contador ni advertencia | Ningún draw falló | Bandas demasiado **estrechas**, monótonamente en la fracción de fallos `f`; ancho cero una vez que `f ≥ 1−2a`. Peor precisamente cuando el `impact_fn` de `proxy_svar` falla por instrumento débil — la banda se estrechaba cuando debía ensancharse |
| `var.identify.rigobon_svar` | El bootstrap emparejaba bloques de residuos remuestreados con las etiquetas de régimen en orden de calendario, destruyendo la identificación en cada draw | Sólo la estimación puntual; lo que estaba mal es la **banda** | Bandas unas **8 veces más anchas** en un DGP con razón de varianzas verdadera 3.0 (los draws promediaban 1.14 y nunca superaron 1.50 en 500) |
| `var.estimate_var` | Aceptaba datos no finitos y devolvía coeficientes todo-NaN sin lanzar excepción | La entrada es finita | No es un número equivocado sino uno silencioso: `Sigma`, los residuos y toda IRF, FEVD, descomposición histórica y banda construidas sobre el ajuste salían todo-NaN y perfectamente bien formadas. Ahora es un `LinAlgError` con nombre |

Las derivaciones completas, las magnitudes medidas y por qué cada fixture
no podía alcanzar su propio error están en
[`CHANGELOG.md`](https://github.com/jalonso1979/puremacro/blob/main/CHANGELOG.md),
bajo 1.9.0, "Fixed — affects results published in every release from
0.92.0 to 1.8.0".

### Qué hay que volver a correr

- **Cualquier respuesta a impulso proxy-SVAR publicada** de `proxy_svar`
  o `var.panel`. Cambian la estimación puntual y la banda.
- **Cualquier banda de Rigobon.** La estimación puntual se sostiene; la
  banda no.
- **Cualquier rechazo de `swamy_test` en un panel con precisión desigual
  entre unidades** — muestras cortas mezcladas con largas, países
  pequeños con grandes. Ése es el caso normal, no el exótico.
- **Cualquier correlación de `dcc_fit(mean="constant")`.** La ruta por
  defecto `mean="zero"` no requiere nada.
- **Cualquier draw de `simulation_smoother` de un modelo con deriva de
  estado o intercepto de medición distintos de cero.**
- **Cualquier banda de `wild_bootstrap_var` cuya corrida haya reportado
  fallos de bootstrap** — cosa que, antes de 1.9.0, no reportaba. Si el
  estimador era `proxy_svar` con instrumento débil, suponga que la banda
  quedó demasiado estrecha.

### Hasta dónde llegó la corrección en 1.9.0

Se dice aquí en vez de dejar que un usuario lo descubra:

- **`matlab/` — eliminada en 4.0.0.** La caja de herramientas de MATLAB era
  una implementación separada, así que ninguna corrección de Python llegaba a
  ella. Antes de eliminarla se portaron dos estimadores a mano:
  `+puremacro/+var/proxy.m` arrastraba el mismo error de métrica en el SVAR
  con proxy y quedó corregido, y `+puremacro/+var/estimate.m` ahora falla ante
  entradas no finitas. Los otros cinco estimadores del cuadro anterior **nunca
  se auditaron allí**. Como una implementación paralela sin auditar de un
  estimador ya corregido es un riesgo permanente, y como esa caja de
  herramientas exigía software propietario que puremacro no requiere, se
  eliminó en 4.0.0 en lugar de mantenerla. **Si alguna vez ejecutó esa caja de
  herramientas, considere sus resultados no verificados y vuelva a calcularlos
  con el paquete de Python. Toda función de impulso-respuesta de SVAR con
  proxy que haya producido antes del 2026-09-02 es incorrecta.** El código
  permanece en el historial de git en la etiqueta `v3.4.0`.
- **Los cuadernos de este repositorio ya se volvieron a ejecutar.**
  `notebooks/14_tax_multiplier_three_ways`, su gemelo `_es`,
  `notebooks/course/06_lp_narrativa_es` y la compilación de
  `playground/` muestran números posteriores a la corrección desde
  1.9.0. `notebooks/08_garch_volatility` no requirió cambio: llama a
  `dcc_fit(panel)`, y la ruta por defecto `mean="zero"` es idéntica bit
  a bit.
- **Los suyos no.** Un `.ipynb` versionado guarda las salidas de la
  corrida que lo produjo. Toda celda suya que muestre un resultado de un
  estimador de arriba, ejecutada antes de 1.9.0, sigue mostrando el
  número previo a la corrección hasta que la vuelva a ejecutar.

---

## Cómo se decide un aviso

Se emite un aviso cuando se cumplen **todas** estas condiciones:

1. Una versión publicada devolvió un resultado numéricamente equivocado
   de un estimador público, o un resultado sin la cobertura que declaraba.
2. El fallo fue silencioso — sin excepción, sin advertencia, sin una
   salida visiblemente mal formada.
3. Un usuario pudo plausiblemente haber publicado ese número.

Un error que lanza excepción, uno en una ruta no publicada y uno en un
auxiliar privado sin consecuencia pública son entradas del CHANGELOG, no
avisos.

La regla que se sigue es la de
[`CONTRIBUTING.md`](https://github.com/jalonso1979/puremacro/blob/main/CONTRIBUTING.md):
el paquete no sustituye un valor faltante por uno plausible, y no se
queda callado sobre un número que calculó mal.
