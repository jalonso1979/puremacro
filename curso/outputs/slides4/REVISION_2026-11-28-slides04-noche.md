# Slides4 · anotaciones del 28 de noviembre de 2026, 22:47

El [PDF anotado](../../Hand%20edited%20slides/Slides4_notas_2026-11-28_2247.pdf) contiene marcas en 31 de sus 64 páginas. La [versión de clase](../../Slides4.pdf) tiene 71. Las siete láminas adicionales dan espacio a la estimación de Frisch, el VAR de tecnologías, el RBC con tendencias, las consolidaciones fiscales, la discretización de GARCH, los segundos momentos monetarios y el financiamiento inflacionario. La [fuente editable](../../Slides04mav.tex) recompila la presentación. Se conservó también la [fuente anterior](Slides04mav_anterior.tex.gz).

## Dónde quedaron las anotaciones

| Páginas con tinta | Páginas revisadas | Cambio |
|---|---|---|
| 5, 6 | 5–6 | Se amplió el gráfico, se rotularon sus curvas y se indicó qué signo de $k$ precede al PIB. Se retiraron el pie y los tamaños muestrales tachados. La abreviatura $y/l$ remite a la medida sectorial OPHNFB. |
| 9–11 | 9–11 | Preferencias CRRA en consumo y ocio, descuento transformado, crecimiento calibrable y estacionario analítico. La oferta de horas explica la elasticidad de Frisch y el ejemplo con crecimiento compara participaciones de inversión. |
| 12–14 | 10, 12–14, 17 | La senda estacionaria pasa junto al equilibrio. Bellman y la solución local comparten especificación y parámetros. Se explica cómo igualar coeficientes, seleccionar el equilibrio estable y leer las políticas al lado de sus matrices. |
| 15, 16 | 15–16 | Un mismo ejemplo conecta estados latentes, observables, errores de pronóstico, actualizaciones del filtro y visitas de Metropolis. |
| 19, 22, 23 | 19, 21–24 | Se contrastan noticias de crecimiento y costo del crédito. La evidencia del ERTE español y del seguro estadounidense durante COVID complementa la comparación de políticas. La estimación de Frisch precede al trabajo indivisible. |
| 28 | 29–33 | Pruebas de integración, covarianza de innovaciones, inferencia bayesiana sin filtro y resolución de un RBC con dos tendencias. Se identifica qué calibración genera cada gráfico y FEVD. |
| 32, 33 | 35–36 | Un servidor más eficiente y las horas dedicadas a reorganizar una empresa ilustran dos mediciones de productividad. Se reserva el costo de ajuste para el Mazo 7. |
| 37, 38 | 40–42 | El bono heredado paga la tasa pactada el trimestre anterior. Se simulan una subida de impuestos y un recorte del gasto para dos niveles iniciales de deuda. El panel fiscal usa la etiqueta «Gasto». |
| 40, 43, 46 | 44–45, 48–52 | La curvatura explica por qué importa el riesgo. Se construye una transición GARCH con su distribución condicional. La Euler con irreversibilidad incorpora el precio del equipo. Se explican las trayectorias emparejadas y la desviación estándar del choque. |
| 49, 50, 52, 53, 57, 58 | 54–65 | Cartera nominal de apertura, derivadas CES y dos coberturas del efectivo por adelantado. Se recalcularon los impulsos y se compararon momentos simulados. El presupuesto consolidado distingue señoreaje y revaluación del principal. |
| 60–62, 64 | 67–71 | Se explica la cuña laboral mediante el valor de una hora y se distingue la cuña intertemporal del precio observado del equipo. Se amplió el gráfico de las dos crisis. La sorpresa de tasa y el VIX abren las preguntas del Mazo 5. |

## Decisiones económicas

- **Crecimiento y horas.** La ponderación del ocio por $D_t^{1-\sigma}$ en el problema en niveles permite una jornada estacionaria junto con crecimiento por persona y curvatura general. Con utilidad logarítmica en consumo, esa ponderación vale uno. Para la comparación numérica con Bellman se usan $n=d=1$ y $\sigma=\nu=1$ en ambos métodos.
- **Tecnologías.** El modelo permanente usa el VAR(1) de los crecimientos y estima libremente su covarianza. El prior es $B\mid\Sigma\sim MN(B_0,V_0,\Sigma)$ con constantes centradas en cero, pendientes propias en .30, cruzadas en cero y $V_0=\operatorname{diag}(1,4000,4000)$. Se usa $\Sigma\sim IW(5,2(.008)^2 I)$. Se condiciona en la primera tasa de crecimiento. La correlación posterior entre innovaciones tiene media −.046 e intervalo central de 90 % [−.143, .051]. ADF y KPSS aún dan lecturas distintas en primeras diferencias. Los impulsos permanentes fijan la otra innovación en cero. Las figuras transitorias conservan la calibración de ciclos HP y la ortogonalidad supuesta. [Pruebas](integracion.csv) · [Estimaciones del VAR](var_tecnologias.csv) · [Respuestas con tendencias](rbc_tecnologias_permanentes.csv)
- **Deuda.** Cada simulación parte de su propio estacionario. La transferencia inicial satisface $\bar T/\bar y=\bar\tau-\bar G/\bar y-4(1/\beta-1)\bar d$, con $\bar d=\bar b/(4\bar y)$. Después permanece fija y el impuesto responde a la deuda heredada. La escala común es una mejora primaria inicial de 1 % del PIB trimestral antes de las respuestas privadas. El trimestre 8 de la lámina corresponde a $h=7$ en el archivo. El ejemplo de inflación posterior utiliza deuda nominal de valor facial fijo. [Trayectorias fiscales](consolidacion.csv)
- **Dinero e inversión.** Al elegir la cartera al abrir el mercado, el costo marginal de liquidez es la tasa nominal neta $R_t$. El caso CIA principal exige efectivo para consumo. La segunda variante lo exige también para inversión. Las tres economías de la tabla de momentos reciben los mismos sorteos y los dos casos CIA mantienen una tasa nominal positiva a lo largo de la muestra simulada. [Momentos monetarios](momentos_monetarios.csv) · [Impactos de siete innovaciones](../../notebooks/data_curso/a4_miu_cia_choques.csv)
- **Irreversibilidad.** En las dos trayectorias de OccBin se contrastaron el margen y el multiplicador durante 160 trimestres. Una caída de PTF del 10 % deja positiva la inversión. Para que se vea el cambio de régimen, se escogió como segundo experimento una caída del 30 % en eficiencia del equipo. El piso se activa los tres primeros trimestres. [Trayectorias y multiplicadores](occbin.csv)

## Reproducción

Estos comandos regeneran las tablas y figuras al ejecutarse desde la raíz del curso con el entorno de PureMacro del mazo.

~~~sh
python -m scripts.revision_rbc_a4
python -m scripts.ciclos_rbc_a4
python -m scripts.experimentos_rbc_a4
python -m scripts.evidencia_rbc_a4
python figuras_curso.py --solo fig_a4_monetario_miu_cia
python figuras_curso.py --solo fig_bca_cunas_gr_covid
~~~

Los dos experimentos de irreversibilidad se ejecutan con Dynare 7.2. Desde una carpeta de trabajo con una copia de `modelos/a4_inversion_occbin.mod`, usar `dynare a4_inversion_occbin.mod` o `dynare a4_inversion_occbin.mod -DCHOQUE_EQUIPO=1`. Dynare conserva las trayectorias en `oo_.occbin.simul.piecewise`. La opción `cash_i=1` de `modelos/a4_rbc_cia.mod` aplica la restricción de liquidez también a la inversión.

Se comprobaron las ecuaciones en niveles del RBC con tendencias mediante derivadas numéricas, el equilibrio estable y el presupuesto trimestral del ejercicio fiscal, la complementariedad de ambas trayectorias OccBin y los momentos simulados frente a la covarianza implícita en las respuestas a impulsos. Para MIU separable, MIU con complementos y ambas variantes CIA, Dynare 7.2 y PureMacro 5.9.0 coincidieron en los estados estacionarios y en las respuestas de todas las variables endógenas a siete innovaciones durante tres horizontes. Se repitió la comparación en las tres especificaciones de la tabla de momentos con gasto público e impuestos. La mayor diferencia absoluta entre todas esas respuestas fue inferior a $2.1\times10^{-15}$.

Se renderizaron las 71 páginas y se revisaron sus tablas, gráficos y ecuaciones. Las 57 celdas de las dos tablas monetarias se cotejaron con sus CSV. La compilación de dos pasadas terminó sin desbordes ni referencias indefinidas. Pasaron las cuatro pruebas de inversión y liquidez, las 40 comprobaciones de los cinco gráficos modificados y las 15 pruebas generales de integridad de las presentaciones.
