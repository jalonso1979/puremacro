# Slides5 · revisión de las anotaciones del 29 de noviembre, 14:01

El PDF de lectura tiene 50 páginas. La última copia manuscrita guardada a las 14:01:27 contiene 21 páginas con tinta. Su SHA-256 es `144cfc6c1f15d30c6af9ac856381ead54fe91619e85fb86de34a133d22d8c621`. [Mazo revisado](../../Slides5.pdf) · [Original manuscrito](../../Hand%20edited%20slides/Slides5_notas_2026-11-29_140127.pdf) · [Fuente LaTeX](../../Slides05mav.tex)

## Correspondencia con las notas manuscritas

| Página anotada | Página nueva | Cambio |
| --- | --- | --- |
| 2 | 2 | Se retoma la formulación sobre series temporales agregadas que resultan de las decisiones de empresas y hogares y de las políticas del gobierno. |
| 3 | 3–5, 24, 40 | Se contrastan impactos observados y simulados. Se explica cómo entra la deuda inicial en el modelo y qué mide la evidencia por endeudamiento. Se resuelve un mismo RBC con inversión reversible e irreversible. |
| 4 | 4–6 | Desde la solución del Mazo 4 se construyen las series observables. Se derivan el VAR exacto del ejemplo, la compañera de un VAR de varios rezagos, la entrada de la innovación y la selección de las respuestas. |
| 8, 9, 10 | 10–14, 19 | Se identifica el ángulo de Galí y la proyección en el plano de Fisher. En ambos sistemas aparece el vector observado en el lado izquierdo. Se distinguen horas por ocupado y proporción ocupada y se explicita el ajuste del precio relativo por depreciación dentro del panel. |
| 19 | 21–22 | El proxy-SVAR identifica una dirección común en el sistema. La LP estima cada horizonte y la LP-IV instrumenta el gasto. Se sigue el papel de la relevancia y de la exclusión en los ejemplos monetario y fiscal. |
| 22, 27, 31 | Retiradas | Se eliminaron el gráfico LP–VAR, la lámina independiente del gasto militar y la comparación regional. La página 34 usa agregados nacionales para 2009 y 2020. |
| 24 y 26 | 25–28 | Se escriben las tres ecuaciones fiscales, la identificación por reglas, el ordenamiento de la adaptación con datos federales y su normalización. Se deriva la conversión entre elasticidades y pesos de producto por peso de compras. |
| 28 | 29–33 | Se estima el STVAR, se reconstruye el multiplicador a partir de sus dos sumas y se cambia la fecha del indicador de régimen. Se distingue ese ejercicio de la LP-IV de Ramey y Zubairy. |
| 34 y 35 | 35–39 | Se explican el contrafactual de una consolidación expansiva, los canales de inversión y los problemas de selección. Se introduce como nueva intervención una sorpresa en la trayectoria de tasas y se sigue desde el anuncio hasta el VAR mensual. |
| 48–53 | Retiradas | Se eliminaron las seis láminas del apéndice tachado en la última copia. |

## Del RBC a las series observables

Se recuperan las matrices sin redondear de la solución de Klein usada en el Mazo 4. Se toma la innovación neutral y se fijan en cero las demás. Se combinan la producción Cobb–Douglas y la regla de horas para obtener la matriz de observación. La respuesta por reglas de decisión y la que se obtiene al iterar el VAR coinciden en los 21 horizontes comprobados. La matriz de covarianza de las dos innovaciones observadas tiene rango uno en este ejemplo. La restricción de Galí sobre una tecnología permanente define un experimento empírico distinto de esta innovación transitoria. [Respuestas en porcentaje](puente_rbc_var.csv) · [Relación entre modelos y VAR](https://doi.org/10.1257/aer.97.3.1021)

Para comparar la irreversibilidad se conserva la calibración de riesgo de T02_D y se cambia únicamente la admisibilidad de inversión bruta negativa. Las mallas usan 61, 121 y 161 nodos de capital. En la más fina, duplicar la desviación estándar con PTF inicial normal aumenta la inversión en 0.0992 puntos del PIB estacionario en los dos modelos. Cuando la PTF inicial está deprimida, los impactos son 0.0804 y 0.0421. La comprobación usa cuadratura independiente de once nodos en seis estados iniciales y verifica la Euler o su desigualdad en el piso. El valor 0.095 de la apertura procede de la iteración de valor original del Mazo 4. [Comparación de mallas y errores numéricos](riesgo_rbc.csv) · [Cálculo por iteración de la Euler](../../scripts/riesgo_reversible_a5.py)

## Reestimación fiscal

Se utilizan los logaritmos de compras públicas, ingresos netos y PIB y el índice centrado de crecimiento de siete trimestres. Las cuatro series coinciden con las distribuidas para el ejercicio de Ramey–Zubairy en el paquete `lpirfs`. Se cotejaron contra `data_actual_series.m`, `data_macro_series.m` y `data_switching_series.m` del directorio `AEJPol-2010-0164-code`. El archivo de entrada del curso contiene 248 trimestres y tiene SHA-256 `68aee1ee8db760e04b375ef61bba923609e5221a8b45a2d99c5ff2df8fde1c1b`. [Datos utilizados](datos_ag.csv) · [Depósito del artículo de 2012](https://doi.org/10.3886/E114783V1) · [Serie distribuida por el autor de lpirfs](https://github.com/AdaemmerP/lpirfs/blob/master/data/ag_data.RData)

La especificación sigue la llamada original con tres rezagos, pendiente logística −3, desplazamiento de 0.8 y cuatro rezagos comunes del indicador. La verosimilitud condicional permite cambiar tanto los coeficientes como la covarianza en cada régimen. Dos inicializaciones separadas convergen al mismo valor. Un cálculo independiente de mínimos cuadrados generalizados tras blanquear las tres ecuaciones reproduce los coeficientes. La primera columna de Cholesky se normaliza a una unidad de compras y se emplea el promedio de PIB/compras, 5.5912, para convertir la respuesta del producto a unidades monetarias. El estado y los controles se mantienen fijos entre la trayectoria intervenida y la de referencia. [Estimación](../../scripts/stvar_fiscal_a5.py) · [Diagnósticos](stvar_diagnostico.csv)

| Indicador del ciclo en los mismos 238 trimestres | Expansión, ocho trimestres | Recesión, ocho trimestres |
| --- | ---: | ---: |
| Siete trimestres centrados en el anterior | 0.10 [−0.32, 0.54] | 1.61 [0.46, 2.78] |
| Siete trimestres terminados en el anterior | 3.07 [2.12, 4.28] | −1.78 [−4.40, 0.28] |

Los intervalos puntuales aproximados del 90% usan 1,999 extracciones de la distribución asintótica de los coeficientes y las covarianzas bajo el modelo gaussiano, con el indicador fijo. El cálculo revisa que el intervalo del denominador acumulado excluya cero. La segunda fila desplaza tres fechas el mismo indicador y conserva las 238 observaciones. Elimina el crecimiento posterior del indicador, aunque la serie histórica incorpora las revisiones de datos disponibles para los autores. [Resultados con media centrada](stvar_centrado.csv) · [Resultados con media retrospectiva](stvar_retrospectivo.csv)

El cálculo docente usa las series del archivo de 2012 y un estimador de máxima verosimilitud. A veinte trimestres los cocientes propios son −0.34 y 2.22. Los valores de referencia de la publicación corregida son −0.33 y 2.24. [Corrección de Auerbach y Gorodnichenko](https://doi.org/10.1257/pol.5.3.320) · [Cuadro 2 de Chang y Li con las cifras corregidas](https://www.federalreserve.gov/econresdata/feds/2015/files/2015102pap.pdf)

## Reproducción

Desde la raíz de MAV, con el entorno de `requirements-course.txt`, SciPy, Matplotlib y Numba, se pueden regenerar los resultados y el PDF.

~~~sh
python -m scripts.stvar_fiscal_a5
python -m scripts.riesgo_reversible_a5
PYTHONPATH=. python reviews/2026-11-29-slides05-tarde/verificar.py
python3 scripts/compilar_mazo.py Slides05mav.tex
~~~

La verificación independiente reconstruye los 80 multiplicadores de las dos especificaciones y los dos regímenes a partir de la matriz compañera. También compara las dos representaciones del RBC y reproduce los cuatro cambios anuales de las cuentas nacionales estadounidenses a partir de promedios de cuatro trimestres. [Verificación](verificar.py) · [Agregados reales de 2009 y 2020](crisis_eeuu.csv)

La figura del STVAR pasó sus ocho pruebas de presentación. En la batería general del Tema 5 pasaron 31 de 32 pruebas. El contraste auxiliar de LP sobre el indicador financiero NFCI compara dos cálculos del mismo coeficiente con tolerancia absoluta de $10^{-10}$. Las diferencias verificadas fueron $2.38\times10^{-10}$ a un trimestre y $1.21\times10^{-10}$ a doce. La estimación por proyección ortogonal reproduce el ajuste directo en ambos horizontes. Las láminas nuevas usan otras series y coeficientes.

El PDF compiló en dos pasadas. Se revisaron las 50 páginas renderizadas y los límites de todas sus palabras. El registro de LaTeX quedó libre de desbordes y referencias indefinidas. Las dos copias de lectura, `Slides5.pdf` y `Slides05mav.pdf`, tienen SHA-256 `6d34265927ee8a4f2282624fe92fb4a6f3d6754ff2ce181fe03f016ee5add784`. Una segunda estimación regeneró la figura del STVAR y sus tablas byte por byte.
