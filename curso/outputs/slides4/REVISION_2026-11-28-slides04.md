# Mazo 4 · revisión del 28 de noviembre de 2026

El [mazo de 64 láminas](../../Slides4.pdf) incorpora las notas de 36 páginas del [original de 59 páginas](../../Hand%20edited%20slides/Slides4_notas_2026-11-28_1413.pdf). El [fuente LaTeX](../../Slides04mav.tex) contiene las ecuaciones, la narrativa y las tablas que se proyectan en clase.

| Páginas anotadas del original | Páginas del mazo revisado | Cambios para la clase |
| --- | --- | --- |
| 2, 3, 5, 6 | 2–8 | Pregunta de Slutsky sin revelar el panel correcto. Autocorrelaciones, correlaciones con el PIB y momentos con HP, Hamilton y primeras diferencias. Comparación con cuatro modelos. |
| 9, 11–15 | 9–20 | Normalización de crecimiento y variables por persona. Bellman, discretización de Rouwenhorst, matrices de Klein, verosimilitud y estimación bayesiana en Dynare. Comparación internacional del consumo con todas las economías disponibles. |
| 17, 18, 20 | 21–25 | Definiciones emparejadas de empleo y horas, dos ventanas comunes y evidencia sobre jornada reducida y seguro de desempleo. Elección individual de horas en el modelo de loterías. |
| 21, 23, 25, 27–31, 55 | 26–39 | Dos tecnologías con precios y unidades explícitos. Estimación conjunta, diagnóstico de cointegración y descomposición de varianza. Equipo, intangibles y dos hipótesis sobre IA. Gasto público complementario o sustituto y cierre presupuestario. |
| 32, 35–38 | 40–48 | Volatilidad autónoma, GARCH y regímenes. Condiciones de complementariedad, código OccBin y transición en niveles. Caída de productividad del 10 % y experimento separado de riesgo futuro. |
| 43, 45, 53 | 49–58 | Secuencia de pagos con inversión a crédito. Calibración monetaria común y comparación de siete innovaciones bajo dinero en la utilidad y efectivo por adelantado. |
| 52, 54, 56–59 | 37, 59–64 | El cierre fiscal y la tabla de cuñas se integraron en sus secciones. Se retiraron los apéndices tachados. |

## Resultados y decisiones de medición

- El panel de consumo usa PIB y consumo real de hogares **agregados**, con series nacionales trimestrales continuas dentro de 1995–2019. Veintitrés de 48 economías presentan consumo más volátil que el PIB. El cociente es 1.31 para Chile, 1.25 para Argentina, 0.96 para México y 0.79 para EE. UU. El cuadro histórico de FRED usa variables por persona de 16 años o más y su propia muestra de 1948–2019. [Resultados por país](../../notebooks/data_curso/a4_consumo_paises.csv)
- La descomposición laboral usa la identidad entre horas totales, empleo y jornada. En EE. UU., tanto las horas como el empleo corresponden al personal privado de producción y no supervisor. Las cuentas nacionales de los demás países cubren el conjunto de ocupados. En la tabla de cuñas se señalan los países con horas imputadas y la disponibilidad del precio de equipo. [Márgenes laborales](../../notebooks/data_curso/a4_margenes_comparables.csv) · [Cuñas y correlaciones](../../notebooks/data_curso/a4_cunas_precios.csv)
- La acumulación de capital cuenta unidades de capital instalado. Para comparar con el gasto observado en inversión se descuenta la mejora de eficiencia de los bienes nuevos. Una prueba reproduce la inversión de manera independiente a partir de la restricción de recursos y comprueba volatilidad y correlación bajo las tres transformaciones. [Prueba de regresión](../../tests/test_ciclos_rbc_a4.py)
- En el RBC con utilidad logarítmica del consumo y del ocio, elevar la log-PTF en 0.01 da una respuesta del PIB de 1.471 % con Klein y 1.481 % con Bellman. Refinar la malla de 161 × 9 a 321 × 15 cambia los impulsos de producto, consumo y horas en un máximo de 0.00342 puntos porcentuales durante 21 trimestres.
- Las innovaciones tecnológicas del ejercicio de varianza se calibraron con los ciclos trimestrales de PTF de Fernald y del inverso del precio relativo de equipo. En el VAR de crecimientos la correlación residual es −0.047. La prueba de Engle–Granger en niveles, con constante y tendencia, da p = 0.696. En los ejercicios estructurales se impone ortogonalidad. Las desviaciones fiscales se fijan como supuestos de simulación. [Observables trimestrales](../../notebooks/data_curso/a4_tecnologias_obs.csv)
- Se estimaron dos especificaciones en Dynare 7.2 con Octave. Con PIB y precio de equipo, las medias de las persistencias son 0.840 y 0.966. Con PTF observada y precio son 0.689 y 0.874. Cada estimación usa 288 trimestres y dos cadenas de 18,000 propuestas, con 9,000 observaciones conservadas por cadena. El mayor R̂ de cadenas divididas es 1.0065 entre ambas especificaciones. Los límites P5 y P95 son percentiles de las extracciones. [Modas, medias, intervalos y diagnósticos](posteriores.csv)
- La participación de 41 % corresponde al gasto en propiedad intelectual dentro de la inversión fija privada no residencial de EE. UU. El modelo usa esa participación para calibrar el segundo capital. Los choques comparan dos posibles canales de adopción de IA bajo los mismos costos de ajuste. Las compras públicas se comparan a igual participación del gasto y con la misma financiación en todos los casos.
- Con una caída exacta del 10 % de la PTF desde el estacionario, OccBin y la solución lineal libre coinciden los 160 trimestres. La inversión de impacto es 12.22 % del PIB estacionario con OccBin y 12.95 % en la transición no lineal. La comparación de riesgo futuro parte de dos valores de la PTF inicial y conserva los mismos futuros estandarizados dentro de cada par. La lámina 46 reproduce los resultados guardados del [cuaderno T02_D](../../notebooks/T02_D_occbin_zlb_regimes_es.ipynb).
- La inflación y la tasa de fondos federales de EE. UU. en 1984–2019 fijan el crecimiento monetario estacionario y el descuento. La razón de saldos reales a consumo de 0.45 en los dos modelos MIU y la persistencia monetaria de 0.80 son supuestos. Para las siete innovaciones, Dynare y PureMacro coinciden en los 70 impactos de producto, consumo, horas, inversión y tasa nominal con una discrepancia máxima inferior a 0.000001 puntos porcentuales. [Tabla de impactos](../../notebooks/data_curso/a4_miu_cia_choques.csv)

## Reproducción

Desde la raíz del curso, con el entorno numérico de MAV y PureMacro 5.9.0, pueden regenerarse las tablas y gráficas con los datos locales.

```sh
python -m scripts.evidencia_rbc_a4
python -m scripts.ciclos_rbc_a4
python -m scripts.bellman_rbc_a4
python -m scripts.experimentos_rbc_a4
python figuras_curso.py --solo fig_a4_rbc_vs_datos
python figuras_curso.py --solo fig_a4_monetario_miu_cia
python figuras_curso.py --solo fig_rbc_irf_ll_sensibilidad_nu
python scripts/compilar_mazo.py Slides04mav.tex
```

En una sesión de MATLAB u Octave con Dynare, desde la carpeta `modelos/`, las siguientes órdenes reproducen los ejercicios nativos. Para conservar las salidas completas de ambas estimaciones, se pueden usar dos copias de la carpeta del modelo con el mismo archivo de observaciones en su ruta relativa. La tabla anterior y el CSV de posteriores ya incluyen los dos resultados.

```matlab
dynare a4_estimacion_tecnologias.mod
dynare a4_estimacion_tecnologias.mod -DPTF_OBSERVADA=1
dynare a4_inversion_occbin.mod
```

La [función de experimentos](../../scripts/experimentos_rbc_a4.py) establece los parámetros de las comparaciones fiscales y monetarias de las láminas. Las corridas de contraste en Dynare usaron esos mismos parámetros. La [especificación de dos capitales](../../modelos/a4_capital_intangible.mod) contiene los dos procesos de eficiencia y sus costos de ajuste.

## Verificación

Se revisaron las 64 páginas renderizadas. La compilación final terminó sin desbordes horizontales o verticales, caracteres ausentes ni referencias indefinidas. Se cotejaron 270 celdas de los cuadros con sus resultados numéricos. Pasaron 144 comprobaciones de integridad del curso, 328 de figuras y la prueba nueva de inversión. Una copia temporal con la fórmula anterior falla la prueba de inversión. La comprobación global de estilo del generador también reportó seis leyendas existentes en figuras de otros temas.
