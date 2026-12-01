# Mazo 7 · Guía de las anotaciones del 26 de noviembre

La primera columna usa la numeración del PDF con tinta. La segunda corresponde a las páginas que se proyectan en clase. [Original anotado](../../Hand%20edited%20slides/Slides7_notas_2026-11-26_1650.pdf) · [Mazo revisado](../../Slides7.pdf) · [Fuente LaTeX](../../Slides07mav.tex)

| Página anotada | Página revisada | Cambio en el material de clase |
|---|---|---|
| 2 | 2 | «Vamos a estudiar tres márgenes» abre con tres decisiones concretas. La tercera pregunta quién puede endeudarse cuando cae el ingreso del país. |
| 3 | 2–3 | Se retiró la lámina tachada. La referencia al examen quedó al pie de la apertura y la siguiente página entra directamente al contraste con los datos. |
| 4 | 3 | Al elevar el parámetro del filtro HP de 1600 a 6400, la volatilidad de las horas respecto al PIB pasa de 1.178 a 1.173 en EUA y de .410 a .401 en el RBC. Se conserva Hamilton como tercera medición de los datos. |
| 12 | 9–10 | Se reconstruye el −88.0 % de México con la correlación y las tres desviaciones estándar. La caída conjunta del empleo y la jornada en 2020T2 ayuda a entender el cambio de signo al extender la muestra. |
| 13 | 11 | Tres paneles comparan empleo, jornada y dos veces su covarianza, en la misma escala, para EUA, México y Cho–Cooley. Se puede comprobar la suma de 100 a simple vista. |
| 14 | 12–14, 62–63 | Se desarrollan las decisiones de trabajo y ahorro con preferencias KPR y con producción doméstica. La tabla contrasta dos calibraciones con el dato de uso del tiempo. El apéndice reúne las ecuaciones de ahorro y el sistema doméstico linealizado. |
| 15 | 15–16, 20 | Se usa la tasa bruta de ahorro 1 + r y se distingue de la renta del capital, que en el estacionario también cubre la depreciación. |
| 19 | 19 | Se retiró el pie largo. La lectura junto a la figura explica cuánto cambia la correlación al descontar el uso del capital y el pie conserva la procedencia de la serie. |
| 20 | 20–24, 34 | La empresa elige cuánto usar sus máquinas y cuánto invertir. Se ajustan tres momentos de EUA, se reserva el consumo para evaluar el ajuste y se comparan dos choques conservando los mismos parámetros. |
| 23 | 24, 34 | La condición de irreversibilidad parte de una pregunta sobre una empresa que querría vender máquinas. Su multiplicador mide el valor de poder vender una unidad adicional. |
| 24 | 25–26 | Se deriva el valor de la empresa a partir del flujo distribuible. Duplicar una planta explica cuándo coinciden las dos medidas de Tobin. Una licencia de valor 5 y diez máquinas dan una Q media de 1.5 y una q marginal de 1. |
| 25 | 27–28 | Las tablas del balance expresan los montos en billones de dólares, sin repetir la potencia de diez. |
| 30 | 20–22 | Se retiró la lámina tachada sobre la composición de la inversión. El abaratamiento del equipo aparece en el modelo cuyo precio y respuestas pueden calcular los alumnos. |
| 31 | 32–33 | Se vincula cada tipo de costo con una decisión observable de la planta. La distribución de episodios de inversión y su autocorrelación anual permiten contrastar los modelos con datos de plantas estadounidenses. |
| 33 | 34 | Dos paneles muestran por separado la recesión habitual y el choque extremo. La misma calibración produce inversión positiva en el primer caso y tres trimestres de inversión cero en el segundo. |
| 34 | 35–36 | «Hechos estilizados de las economías pequeñas y abiertas» presenta el panel de 48 economías. Para México, la desviación de la balanza comercial como porcentaje del PIB es 1.170 puntos en niveles y .599 después del filtro HP. |
| 39 | 40–41 | Se sigue el auge de inversión de una economía abierta desde el endeudamiento inicial hasta el superávit comercial. Las respuestas se muestran al impacto, a cuatro y a ocho trimestres. Con un solo choque de PTF, su participación en el error de pronóstico es 100 %. |
| 40 | 42–44 | Un modelo de hogares que eligen ahorro y pueden llegar a su límite de deuda permite estudiar dos riesgos comunes. Se presentan respuestas, contribuciones al error de pronóstico y momentos junto a los de México. |
| 41 | 45–46 | La equivalencia ricardiana y los déficits gemelos se comparan con el mismo recorte tributario. Un segundo ejercicio muestra qué aportan los choques de gasto y de impuestos a la variación del consumo y del saldo comercial. |
| 42 | 47–48 | Una fábrica adelanta la nómina antes de cobrar sus ventas. El ejemplo deriva el costo de una hora y lo relaciona con la encuesta mexicana sobre financiamiento de capital de trabajo. La encuesta mide cuántas firmas usan crédito de proveedores o clientes. |

## Dos decisiones de calibración

En capital, el criterio da igual peso al error logarítmico de tres momentos cíclicos de EUA en 1995–2019. La inversión resulta más volátil que en los datos y el consumo queda demasiado suave. La página 34 compara la perturbación habitual con una caída de 53 desviaciones estándar que apenas alcanza la restricción en la solución libre. La caída mayor dibujada en el segundo panel es una prueba de tensión.

Para aislar el ahorro de los hogares, la nueva economía abierta recibe una dotación y enfrenta una tasa internacional dada. La volatilidad de la dotación se ajusta al PIB mexicano y el proceso salarial usa información de la ENOE. Aumentar 50 % la dispersión logarítmica del ingreso es un escenario de clase. La página 44 permite discutir por qué el modelo predice una correlación de +.939 entre la balanza comercial relativa y el producto cuando en México se observa −.293.

## Reproducción

Desde la raíz de MAV, con el entorno del curso, los cuatro programas siguientes calculan los resultados que aparecen en las tablas. El último admite `--activos 520 --tope 50` para repetir el ejercicio con una malla más fina.

```sh
python scripts/momentos_trabajo_b1.py
python scripts/momentos_capital_b1.py
python scripts/momentos_soe_b1.py
python scripts/soe_hogares_b1.py
```
