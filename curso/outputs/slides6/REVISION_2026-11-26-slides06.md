# Mazo 6 · Guía de las anotaciones del 26 de noviembre

El mazo de clase tiene 60 páginas. En cada tabla, la primera columna usa los números de la copia que se anotó y la segunda los del PDF actual. [Mazo de clase](../../Slides6.pdf) · [Fuente LaTeX](../../Slides06mav.tex)

## Anotaciones de las 18:15

| Página anotada | Página actual | Cambio |
|---|---|---|
| 38 | 37–38 y 41–42 | Los cuatro cuadros fiscales comienzan con el equilibrio calibrado sin programa. Nadie cobra, trabaja el 79.21 % de los adultos y se trabajan 33.77 horas por adulto. |
| 48 | 48 | Se comprobó la correlación negativa entre la jornada de los ocupados y el PIB. La lámina explica por qué puede subir el empleo y caer la jornada media en un auge. |
| 50 y 51 | Retiradas | Se retiraron el detalle sobre la reordenación de familias de la SCF y el contraste de aseguramiento pleno. Se actualizaron la portada del apéndice, los enlaces y la figura que remitía a ese contraste. |
| 53 | 51–52 | El cuadro de ingreso y gasto mexicano incorpora ambos extremos de 1 %. Una nueva página compara empleo y horas por ocupado, con rangos de ingreso comparables para México y Estados Unidos. |
| 56 | 55 | El equilibrio de dos fechas se resuelve con cinco estados agregados. El capital está predeterminado en los cinco y los salarios y las horas responden al estado realizado. |
| 57 | Retirada | Se retiró el cuadro de errores numéricos de la presentación. Las comprobaciones de mercados y presupuestos siguen disponibles en la réplica fiscal. |

[Copia anotada a las 18:15](../../Hand%20edited%20slides/Slides6_notas_2026-11-26_1815.pdf)

**Por qué cae la jornada por ocupado.** Se recalcularon las políticas y se reconstruyeron las horas por adulto, el empleo y su cociente con dos mallas y dos historias de validación de 5,000 años. La correlación jornada–PIB es −0.736 y −0.726 en la malla principal, y −0.741 y −0.731 en la refinada. En la primera simulación, por cada punto porcentual adicional de PIB cíclico, el empleo aumenta 0.295 % y las horas por adulto 0.253 %. La diferencia da la pendiente de la jornada por ocupado. [Diagnóstico del ciclo](../../notebooks/data_curso/a6_jornada_ciclica.json)

Para identificar el mecanismo se impuso una sorpresa de PTF desde el estado central al siguiente, con el mismo capital, la misma distribución inicial y el mismo costo individual de incorporarse al trabajo. En la malla principal, el empleo pasa de 79.21 % a 79.69 %. Los nuevos ocupados trabajan 36.35 horas semanales y la población inicialmente ocupada promediaba 42.63. De las 0.040 horas que baja la jornada media, 0.038 se deben a las entradas y 0.002 al cambio de jornada de quienes trabajarían en ambos estados. En la malla refinada, las contribuciones son 0.038 y 0.012 horas. El ejercicio de impacto explica el mecanismo para esta sorpresa. Las correlaciones se calculan sobre historias completas.

**Cómo se comparó el trabajo.** Los quintiles y las colas son de hogares. La tasa de empleo cuenta personas de referencia y parejas de 25 a 64 años, y la jornada se promedia entre quienes tienen empleo. La ENIGH permite ordenar tanto por ingreso corriente como por gasto corriente monetario. Para comparar países, se volvió a ordenar la SCF por ingreso familiar. En México se observa el trabajo del mes previo y en Estados Unidos el empleo a la entrevista. El ingreso de la SCF corresponde a 2021. La comparación por patrimonio de la página 4 conserva su propia clasificación. [Tablas completas](../../notebooks/data_curso/a6_colas_enigh_trabajo.json) · [INEGI, ENIGH 2022](https://www.inegi.org.mx/programas/enigh/nc/2022/) · [Federal Reserve, SCF 2022](https://www.federalreserve.gov/econres/scf_2022.htm)

La ENIGH aporta 90,102 hogares, 115,287 adultos elegibles y 85,470 ocupados en la muestra. Los pesos se reparten proporcionalmente cuando un empate atraviesa un percentil. Se suman las horas de los trabajos principal y secundario. En 18 personas la suma declarada excede 168 horas semanales. Se usó el máximo de 168 y se conservaron los cálculos con los valores declarados. La mayor diferencia en una media de grupo es de 0.018 horas. En la SCF se ponderó cada una de las cinco imputaciones antes de promediar sus estimaciones. Los recuentos de adultos y ocupados por grupo acompañan las cifras.

**Qué cambia con más estados agregados.** Las cinco productividades son 0.96, 0.98, 1.00, 1.02 y 1.04, con probabilidades de 6.25 %, 25 %, 37.5 %, 25 % y 6.25 %. Conservan la media de 1 y la desviación de 0.02 de la versión original. Los hogares integran las cinco contingencias al decidir el ahorro. Se comprobaron también las soluciones con dos y nueve estados, el presupuesto de bienes en cada estado y la igualdad del capital heredado entre realizaciones. [Equilibrio con cinco estados](../../notebooks/data_curso/a6_dos_fechas_cinco_estados.json)

## Anotaciones de las 17:32

[Copia anotada a las 17:32](../../Hand%20edited%20slides/Slides6_notas_2026-11-26_1732.pdf)

| Página anotada | Página revisada | Qué cambió |
|---|---|---|
| 38 | 36–38 | Después de explicar el presupuesto público, se dedica una página a cada impuesto. Las ocho reglas muestran cobertura, empleo, horas por adulto, capital y bienestar. |
| 39 | 37–38 | Se eliminó la página marcada como redundante. El lector puede ver en la misma fila si suben las horas, si entran más personas al empleo y si mejora el bienestar. |
| 40 | 39–40 | La restricción presupuestaria distingue cobrar intereses de retirar el principal. La página siguiente confronta el portafolio y la distribución de liquidez con la encuesta estadounidense. |
| 42 | 41–42 | El modelo de dos cuentas resuelve empleo y jornada bajo cada regla. Los cuadros reúnen los efectos sobre el producto y el bienestar bajo ambos impuestos. |
| 48 | 48 | Los dos modelos se comparan con Estados Unidos en seis series. Cada variable tiene una desviación estándar y una correlación con el PIB. Se acortó el pie. |
| 59 | 57 | Se conserva el ejemplo sobre instrumentos débiles. El pie remite a las fuentes y a la estimación por edad de la página siguiente. |
| 60 | 58 | Se volvió a estimar el proceso de ingreso por hora con las 60 rondas de la ENOE de 2005–2019, para personas de 20–62 años. La página presenta el modelo, las dos muestras y sus intervalos de persistencia. |
| 61 | 59 | Con una cuenta se comparan el 1 % inferior, Q1, Q5 y el 1 % superior en compras, renta disponible, horas, empleo y bienestar. |
| 62 | 60 | Se repite el mismo experimento con una cuenta líquida y otra ilíquida. El hogar decide cada año si trabaja y cuántas horas ofrece. |

## Cómo leer los resultados por patrimonio

Las páginas 59 y 60 siguen una transferencia al quinto de menor productividad por hora, sin mínimo de jornada. Mantener la misma regla en ambas páginas permite identificar qué cambia al introducir la cuenta ilíquida. El archivo adjunto amplía la comparación a las ocho reglas, los dos impuestos y ambos modelos de ahorro. Sus 128 filas incluyen los niveles sin programa, los niveles con programa, las variaciones y el bienestar. [Resultados completos por patrimonio](resultados_por_patrimonio.csv)

El 1 % inferior está incluido en Q1 y el 1 % superior en Q5. Los rangos se fijan en el equilibrio inicial. Cuando varios hogares empatan en riqueza, cada estado aporta al grupo la misma fracción de su masa. Esto importa en el extremo inferior, porque el 7.05 % de los hogares parte con riqueza cero en el modelo de una cuenta.

Las compras son bienes adquiridos en el mercado. La renta disponible suma salario e intereses después del impuesto directo y añade la transferencia. Las horas incluyen a quienes trabajan cero horas. El empleo cambia en puntos porcentuales. Estas cuatro respuestas se evalúan desde los estados iniciales a los precios permanentes de cada régimen. El bienestar valora el consumo, el tiempo y el costo de participar a lo largo de la vida. La transición de precios entre equilibrios queda fuera de este ejercicio. Los cuadros agregados de las páginas 37–42 evalúan a la población estacionaria de cada régimen.

Una pregunta para clase es cómo puede mejorar el bienestar mientras caen las compras. En Q1, con una cuenta y un impuesto al consumo, las compras iniciales bajan 1.6 %, las horas caen 6.3 por semana y el bienestar sube 10.83 % en consumo equivalente. El primer dato mide las compras de un periodo. El último también recoge el tiempo liberado y el seguro que proporciona el pago en estados futuros.

## Calibración de dos cuentas

El empleo, las horas por ocupado y la fracción líquida del patrimonio fijan los dos costos laborales y el diferencial de rendimiento. En la malla principal, el empleo es 79.21 %, la jornada por ocupado es 42.63 horas y la cuota líquida es 21.49 %. El diferencial de rendimiento es 0.436 puntos porcentuales anuales. La probabilidad anual de mover el principal ilíquido se supone igual a 0.25. Para las reglas de empleo, de ausencia de empleo y de jornada mínima de 20 horas se usó una malla de 59 × 31 × 15. Las otras cinco reglas usan 67 × 37 × 15. Los parámetros son comunes y cada comparación fiscal usa los mismos nodos y su propio referente bajo ambos impuestos. [Calibración y equilibrios](../../notebooks/data_curso/a6_programas_cinco_pib.json)

La proporción de familias con poca liquidez y patrimonio ilíquido significativo permite comprobar la calibración con un dato adicional. Es 2.37 % en la malla principal y 32.80 % en la muestra de la SCF. En una malla común de contraste, al recalibrar los tres objetivos para probabilidades de acceso de 0.10, 0.25 y 0.50, la proporción pasa a 7.04 %, 2.78 % y 0.81 %. La muestra comprende familias con persona de referencia de 25 a 64 años e ingreso salarial positivo. Poca liquidez equivale como máximo a medio mes de salario medio y el umbral de patrimonio ilíquido es un mes. [Definiciones y estimaciones ponderadas](../../notebooks/data_curso/a6_usa_liquidez_scf.json) · [SCF 2022](https://www.federalreserve.gov/econres/scf_2022.htm)

¿Dónde está la brecha de liquidez de la página 40? De los 32.99 puntos porcentuales que faltan para igualar la proporción de familias con poca liquidez, 30.43 corresponden a familias que sí tienen patrimonio ilíquido significativo. Es el 92 % de la brecha. El objetivo de 21.49 % mide qué fracción de cada dólar de patrimonio agregado es líquida. Dos economías pueden tener esa misma fracción aunque en una los depósitos estén repartidos entre muchas familias y en otra se concentren en pocas. Mi interpretación es que, con un premio anual de sólo 0.436 puntos por inmovilizar el ahorro, a demasiados hogares del modelo les conviene conservar un colchón para gastos. El ejercicio de acceso menos frecuente respalda parte de esa interpretación. Para distinguirla de otra explicación, se podría desglosar el 32.80 % de la encuesta según cuánto patrimonio corresponde a vivienda y jubilación, dos vías de acumulación que el modelo reúne en una sola cuenta. [Calibración, grupos y sensibilidad al acceso](../../notebooks/data_curso/a6_programas_cinco_pib.json)

## Las dos comparaciones empíricas

**Estados Unidos.** Para 1950–2019 se promedian las series trimestrales de PIB, consumo e inversión reales y la serie mensual de población civil no institucionalizada de 16 años o más. El empleo y las horas anuales por ocupado provienen de Penn World Table 11.0. Las horas por adulto son el empleo por adulto multiplicado por la jornada del ocupado. Se aplica el filtro HP anual con parámetro 6.25 al logaritmo de cada serie. La correlación de las horas por ocupado con el PIB es +0.865 en la muestra completa y +0.856 al retirar dos años en cada extremo del ciclo filtrado. El modelo heterogéneo predice −0.736. [Momentos calculados](../../notebooks/data_curso/a6_ciclos_observados_eeuu.json) · [BEA, PIB real](https://fred.stlouisfed.org/series/GDPC1) · [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/)

**México.** Se utilizan ingresos y horas positivos en las entrevistas de 2005T1 a 2019T4. El ingreso horario declarado se depura con edad, edad al cuadrado, sexo y efectos de trimestre, ponderando con el factor de expansión. Se estiman 45 varianzas y autocovarianzas en nueve grupos de edad, con rezagos de cero a cuatro trimestres. Los 485,716 pares anuales de subordinados remunerados dan una persistencia anual de 0.972, con intervalo de 0.969 a 0.974. Para todos los ocupados son 677,792 pares y una persistencia de 0.991. Los intervalos usan 199 remuestras multiplicadoras por UPM, condicionadas al ajuste demográfico y a las edades representativas. La interpretación de las diferencias por edad supone un proceso salarial común entre cohortes. [Estimaciones y número de pares por celda](../../notebooks/data_curso/a6_enoe_momentos_edad_2005_2019.json) · [Microdatos ENOE](https://www.inegi.org.mx/programas/enoe/15ymas/?ps=microdatos)

## Cómo reproducir las cifras

Desde la carpeta del curso, el primer comando recalcula las decisiones de los hogares, los precios, las distribuciones y las cuentas públicas a partir de la calibración guardada. El último usa las carpetas trimestrales de los microdatos de INEGI.

```sh
python -m scripts.programas_cinco_pib_a6 --cuadros --salida /tmp/a6_programas.json --csv-patrimonio /tmp/a6_patrimonio.csv
python -m scripts.ciclos_ks_participacion_a6 --datos-eeuu --salida /tmp/a6_ciclos_eeuu.json
python -m scripts.riesgo_enoe_2005_2019_a6 /ruta/a/ENOE --salida /tmp/a6_enoe.json
```

Para las anotaciones de las 18:15, el segundo comando requiere los archivos oficiales `scfp2022excel.zip` y `scf2022s.zip` en el directorio indicado.

```sh
python -m scripts.diagnostico_jornada_ks_a6 --salida /tmp/a6_jornada_ciclica.json
python -m scripts.colas_enigh_a6 /ruta/a/ENIGH2022 --scf /ruta/a/SCF2022 --salida /tmp/a6_colas_enigh_trabajo.json
python -m scripts.aiyagari_riesgo_agregado --estados 5 --salida /tmp/a6_dos_fechas_cinco_estados.json
```
