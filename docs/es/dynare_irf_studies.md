> 🇬🇧 [English](../dynare_irf_studies.md) · 🇪🇸 Español

# Ajuste de respuestas fiscales en tres estudios

[Descargar el cuaderno](tutorials/dynare_irf_studies.ipynb)

¿Cuánto persiste el gasto público después de un aumento imprevisto? El ejemplo de ciclo económico real de Dynare estima dos raíces autorregresivas tres veces. El primer estudio selecciona algunas respuestas. El segundo incorpora la trayectoria empírica completa y distribuciones beta a priori. El tercero cambia las unidades de medida.

Use los tres archivos de `examples/estimation` del [código fuente de Dynare 7.2](https://www.dynare.org/release/source/dynare-7.2.tar.xz). El modelo `rbc_irf_matching.mod` es obra de Johannes Pfeifer y el equipo de Dynare. El archivo `rbc_irf_matching_data.csv` contiene respuestas trimestrales estimadas del gasto y del producto mediante el método de Blanchard y Perotti, junto con sus varianzas estimadas por remuestreo. Estas respuestas son las observaciones del ajuste. El ejercicio toma como dadas las estimaciones del VAR original.

## Ejecute el modelo sin cambios

Ejecute el siguiente código desde el directorio que contiene la carpeta `dynare-7.2` extraída. El directorio indicado con `data=` autoriza la lectura del CSV. La inspección verifica los intervalos y las ponderaciones antes de estimar.

```python
from pathlib import Path
import numpy as np
import puremacro as pm

root = Path("dynare-7.2/examples/estimation")
source = root / "rbc_irf_matching.mod"
report = pm.dynare.inspect(source, data=root)
assert report.exit_code == 0, report.suggestions()
print(report.source_hashes)

run = pm.dynare(source, data=root)
fits = [i.result for i in run.invocations if i.command == "method_of_moments"]
assert [len(f.targets) for f in fits] == [8, 159, 158]
for f in fits:
    print(f.summary(), f.parameters.to_dict())
    np.testing.assert_allclose(f.targets.weighted_squared_error.sum(), f.objective)
```

`run.method_of_moments` selecciona el último resultado. En el programa, `estimated_params(overwrite)` sustituye las declaraciones de parámetros y `matched_irfs(overwrite)` sustituye las respuestas que se ajustan. Las cotas, los valores iniciales y las distribuciones a priori se conservan hasta la siguiente sustitución. Cada ajuste guarda observaciones, escalas, parámetros y huellas digitales de los archivos. La varianza del choque de productividad queda en cero por omisión. La innovación del gasto público tiene varianza unitaria.

| Estudio | Estimación que se informa | Qué cambia |
| --- | --- | --- |
| 1 | Mínima distancia | Ocho objetivos expresados con números, vectores y el logaritmo natural de 1.05 |
| 2 | Media de las extracciones retenidas | Gasto en los trimestres 2 a 80 y logaritmo del producto en los trimestres 1 a 80, ponderaciones por varianza inversa y distribuciones beta independientes |
| 3 | Moda posterior | Ambas series empiezan en el trimestre 2. Se multiplican por 100 las respuestas empíricas y las del modelo |

El periodo 1 corresponde al impacto. La normalización del choque empírico determina la respuesta inicial del gasto. Incluirla con el inverso de su varianza daría una ponderación enorme a un valor fijado por construcción.

## Interprete las estimaciones

La suma ponderada de errores cuadrados es \(Q=\sum_i w_i(m_i-d_i)^2\). Con distribuciones a priori, el logaritmo de la densidad posterior, salvo la constante de evidencia, es \(-Q/2 + \frac12\sum_i\log(w_i/(2\pi))+\log p(\theta)\). `objective` siempre informa \(Q\). `log_posterior` incluye la normalización gaussiana y la densidad a priori. La verificación de identificación usa únicamente el jacobiano ponderado de las respuestas.

```python
small, sample, mode = fits
print(sample.chain_diagnostics)
print(sample.posterior_summary)
print(mode.targets[["variable", "period", "empirical", "model_scale", "model"]].head())
np.testing.assert_allclose(mode.targets.model_scale, 100.)
assert len(sample.posterior_draws) == 50

roots = sample.posterior_draws
ar1 = roots.root_g_1 + roots.root_g_2
ar2 = -roots.root_g_1 * roots.root_g_2
print(ar1.mean(), ar2.mean())
```

Las raíces entran sólo por su suma y por el negativo de su producto. Si las intercambiamos, las ecuaciones no cambian. Como ambas tienen la misma distribución a priori, cada cadena puede asignar una etiqueta distinta a la raíz más persistente. Conviene calcular los coeficientes autorregresivos en cada extracción. El rango local completo del jacobiano no resuelve esta simetría. El ejemplo conserva apenas 25 extracciones por cadena tras descartar la mitad inicial. La muestra sirve para ilustrar el método y resulta insuficiente para establecer la convergencia posterior.

En el último estudio se multiplican los datos y las respuestas del modelo por el mismo factor y se conservan las ponderaciones. Cada error cuadrado retenido se multiplica por 10,000 y cambia la importancia relativa de la distribución a priori. La tercera suma ponderada, de aproximadamente 1,100,361, se expresa por ello en otra escala. El primer ajuste arroja raíces de 0.98913 y 0.07366. La moda posterior final es de 0.96414 y 0.12518.

## ¿Qué estimaciones se conservan al intercambiar las raíces?

Si una cadena coloca la raíz mayor en la primera columna y otra en la segunda, promediar la primera columna mezcla dos cantidades distintas. Para estimar la persistencia, tome la raíz mayor de **cada extracción**. `invariant_draws` también conserva la raíz menor, la suma y el negativo del producto. Así se obtienen los dos coeficientes autorregresivos sin asignar una identidad a cada raíz.

```python
print(sample.convergence)
print(sample.invariant_convergence)
print(sample.invariant_summary)
print(sample.chain_diagnostics[["first_larger_share", "label_changes"]])
print(sample.objective, sample.identification["ordered_mean_sse"])
np.testing.assert_allclose(sample.invariant_draws["sum"], ar1)
np.testing.assert_allclose(sample.invariant_draws["negative_product"], ar2)
assert sample.identification["global_identification"] == "label_ambiguity"
assert sample.invariant_convergence["status"] == "withheld"
```

El lector busca en las ecuaciones pares de parámetros que solo intervienen en sumas y productos simétricos, comprueba la igualdad de las cotas y compara las respuestas tras intercambiarlos. Informa de la simetría incluso cuando las distribuciones a priori distinguen las etiquetas. Con distribuciones a priori idénticas, ambas asignaciones son equiprobables dadas las raíces ordenadas. Su promedio, `symmetry_averaged_mean_per_label`, estima la media marginal de cualquiera de las dos etiquetas. Esa media no mide la persistencia. Se conservan las extracciones, las etiquetas, `parameters` y `objective` originales. `targets.model_at_ordered_means` evalúa las respuestas en las medias de las raíces ordenadas.

La verificación de mezcla exige al menos dos cadenas, movimiento dentro de cada cadena, R-hat de cadenas divididas con normalización por rangos inferior a 1.01 y un tamaño efectivo de muestra (ESS) de al menos 400 tanto en el centro como en las colas para cada cantidad. `screen_passed` indica si se cumplen estos criterios. `status` también recoge las advertencias de identificación y de las distribuciones a priori. Cumplir los criterios no demuestra convergencia. La verificación del jacobiano ponderado excluye las distribuciones a priori y advierte sobre la colinealidad cuando el cociente del menor al mayor valor singular es inferior a 0.0001 tras normalizar las columnas. Esta verificación local no demuestra identificación global.

| Estudio fiscal 2, semilla 0 | Extracciones retenidas | R-hat máximo | ESS mínimo del centro | ESS mínimo de las colas |
| --- | ---: | ---: | ---: | ---: |
| Original, cantidades invariantes | 50 | 1.108 | 15.7 | 12.9 |
| Ampliado, etiquetas originales | 2,000 | 1.529 | 7.3 | 37.2 |
| Ampliado, cantidades invariantes | 2,000 | 1.002 | 747.0 | 1,176.5 |

En el ejercicio adicional con cuatro cadenas, tres colocaron la raíz menor en la primera columna y una colocó la mayor. La suma ponderada de errores cuadrados en las medias por columna subió a 598.07. En las medias ordenadas de 0.14571 y 0.96338 fue de 113.00. Una cuadratura de la misma distribución posterior en el triángulo ordenado dio 0.14442 y 0.96344. Las cuatro medias invariantes difirieron de la integral numérica en menos de 1.05 errores estándar estimados de Monte Carlo. Sigue sin poder afirmarse que las etiquetas originales hayan convergido.

### Reproduzca las ejecuciones más largas

Ejecute estos comandos desde el repositorio de PureMacro con el archivo original descomprimido. Cada comando ejecuta primero el programa sin modificaciones. `--extended` solicita explícitamente una segunda ejecución en una copia temporal. Solo cambian el número y la longitud de las cadenas fiscales (cuatro cadenas de 1,000) y el número de cadenas de Schorfheide (cuatro cadenas de 20,000). Se conservan los insumos observados, las distribuciones a priori y el descarte del 50% inicial. `--quadrature` añade una verificación determinista en dos mallas para el modelo fiscal. Omita estas opciones para ejecutar solo el programa original.

```bash
python tools/reference_validation/check_dynare_convergence.py dynare-7.2/examples --study rbc_irf_matching --extended --quadrature --out fiscal.json
python tools/reference_validation/check_dynare_convergence.py dynare-7.2/examples --study schorfheide_2000 --extended --out schorfheide.json
```

En Schorfheide las 20,000 extracciones retenidas del programa original dan un R-hat máximo de 1.005. La depreciación cuenta con solo 349 extracciones efectivas en el centro y 269 en las colas. Con 40,000 extracciones retenidas, los mínimos suben a 532 y 438. La densidad beta a priori de `rho` diverge en cero. Los diagnósticos de las cadenas describen la región visitada y dejan sin resolver la exploración cerca de esa frontera. Consulte `fit.metadata["boundary_poles"]` y `fit.convergence` en el resultado de la estimación. PureMacro informa una moda local y omite la evidencia de Laplace incluso cuando se cumplen los criterios de mezcla.

## Insumos y verificaciones

* Use respuestas de primer orden, declaraciones `varobs` y `varexo`, cotas finitas, valores iniciales interiores y ponderaciones diagonales positivas. Cada intervalo de fechas admite un escalar o un vector de la misma longitud. Si se omiten, las ponderaciones valen uno. Mantenga fijos el modelo y la covarianza de los choques entre estudios.
* Después de `estimated_params`, `importdata('file.csv')` permite leer una tabla numérica local con valores finitos y encabezados distintos. Use `table.data(first:last,column)` con índices desde uno, un multiplicador literal o un recíproco elemento por elemento. Puede seleccionar la columna con `@(j)`. Los CSV en conjunto pueden ocupar hasta cuatro millones de bytes. Si faltan archivos, los intervalos son inválidos o las ponderaciones no son positivas, la ejecución se detiene.
* `irf_matching_file` admite una función UTF-8 de hasta 64 KiB en la misma carpeta y con la firma del ejemplo. PureMacro reconoce el indicador de error en cero, los índices de variables y choques por nombre y la multiplicación de cada serie por una constante. Revisa todo el cuerpo de la función y nunca ejecuta código de MATLAB. Quedan fuera las funciones arbitrarias y las matrices de ponderaciones no diagonales.
* `mode_compute=5` selecciona el ajuste nativo de Gauss–Newton con región de confianza. `additional_optimizer_steps=[4]` añade un refinamiento L-BFGS con cotas. `optimizers` registra los métodos empleados. Las distribuciones `beta_pdf` independientes requieren cotas 0 y 1 y ambos parámetros de forma mayores que uno. Para muestrear use `posterior_sampling_method='slice'` con `mh_replic` positivo. El muestreo por coordenadas parte de los valores declarados con secuencias aleatorias independientes. Use `set_dynare_seed(123)` antes del primer estudio para cambiar la semilla predeterminada de cero. `plot_priors=1` prepara las densidades. Obtenga la figura con `sample.plot_priors()`.

Para una verificación independiente con una instalación de confianza, consulte `tools/reference_validation/compare_dynare_irf_studies.py`. Dynare sobrescribe los resultados anteriores. Por ello la verificación ejecuta el programa hasta cada comando y desactiva las gráficas y los diagnósticos gráficos de MCMC en Octave. Python emplea los tres archivos originales sin cambios. Con Dynare 7.2 y Octave 11.3, la diferencia absoluta máxima entre las 325 respuestas del modelo a los mismos valores de los parámetros fue inferior a \(10^{-12}\). Las estimaciones del primer y tercer estudio difirieron en menos de \(1.3\times10^{-5}\). Las muestras breves se obtienen con distintas secuencias aleatorias.

Véase también [el ejercicio fiscal reducido incluido en la biblioteca](dynare_migration.md).
