# Slides 4 · anotaciones del 29 de noviembre de 2026

El PDF del iPad tiene 64 páginas, con escritura en 36. Al comparar las 64 páginas con la copia de las 22:47 del día anterior se identificó tinta nueva en nueve. Se aplicaron esos comentarios a la fuente de 71 láminas que ya incorporaba la revisión anterior. La presentación resultante tiene 79 láminas. [PDF revisado](../../Slides4.pdf) · [Fuente editable](../../Slides04mav.tex) · [Original con tinta](../../Hand%20edited%20slides/Slides4_notas_2026-11-29_1157.pdf) · [Revisión anterior](../2026-11-28-slides04-noche/REVISION.md)

| Página del iPad | Página revisada | Cambio |
|---|---|---|
| 35 | 38–39 | Se muestran las entradas de las matrices del RBC fiscal y el orden de las variables. La columna del impuesto distingue el salario neto de hoy y el rendimiento esperado del ahorro. |
| 44 | 50–52 | Dos trayectorias de OccBin y una propuesta incompatible ilustran el residuo de Fischer–Burmeister. Se explica por qué también se comprueba la Euler en cada trimestre. |
| 46 | 53–55 | El impacto puro de la volatilidad conserva el capital, la PTF actual y la media de la PTF de mañana en niveles. Se muestran cuatro decisiones antes de realizar el primer choque de nivel y después las trayectorias desde dos estados iniciales. |
| 48 | 56–57 y Mazo 5, 30 | Se conserva el ejercicio estadounidense con el ciclo de Hamilton. Se añaden seis respuestas nacionales comparables de la producción industrial. La sección de proyecciones locales del Mazo 5 reconstruye el choque, la regresión y los intervalos a doce meses. |
| 49 | 58–59 | Se recuperan las tres preguntas que el RBC real no puede responder y se enlazan con la elección de dinero y bonos al abrir el trimestre. |
| 51 | 60–61 | El encabezado se centra en la utilidad marginal del consumo. Se lee el signo cruzado directamente en el coeficiente de los saldos reales. |
| 53 | 62–64 | Se escriben ambas parejas de matrices CIA. Se especifica cómo cambian la condición de liquidez y la Euler cuando la compra de capital también requiere efectivo. |
| 54 | 65 | Se retiró el pie tachado de la calibración monetaria. Sus dos series de referencia son el IPC y la tasa de fondos federales. [IPC](https://fred.stlouisfed.org/series/CPIAUCSL) · [Tasa de fondos federales](https://fred.stlouisfed.org/series/FEDFUNDS) |
| 61 | 73–76 | Las columnas de las dos tablas nombran la variable, la unidad y la correlación. Un ejemplo español estima la persistencia de las cuñas de eficiencia y trabajo. Se explica cómo se inferiría la cuña de inversión latente a partir de las decisiones observadas. |

La lámina 30 del Mazo 5 está en la fuente y en el PDF de clase compilado. El archivo de trabajo `Slides5.pdf` recibió nuevas anotaciones del iPad durante esta revisión. [Mazo 5 compilado](../../Slides05mav.pdf) · [Fuente del Mazo 5](../../Slides05mav.tex)

En la revisión posterior del Mazo 5, este ejercicio pasó de la lámina 30 a la 39. [Correspondencia de la nueva edición](../2026-11-29-slides05/REVISION.md)

## Datos y estimaciones

**Incertidumbre internacional.** Se tomaron el índice mensual nacional de Estados Unidos, México, Canadá, Alemania, Francia y Japón y la producción industrial de la OCDE. La serie industrial es el índice de volumen del sector industrial excluida la construcción, ajustado por calendario y estacionalidad. El panel guarda 288 meses consecutivos por país, de enero de 1996 a diciembre de 2019. [EPU de los países](https://www.policyuncertainty.com/all_country_data.html) · [OCDE, producción industrial](https://data-explorer.oecd.org/vis?df%5Bag%5D=OECD.SDD.STES&df%5Bid%5D=DSD_STES%40DF_INDSERV) · [Panel utilizado](../../notebooks/data_curso/a4_epu_industria_mensual.csv)

Las regresiones usan los mismos 257 meses de origen en los 25 horizontes y seis rezagos de EPU y crecimiento industrial. La unidad es una desviación estándar del residuo nacional de EPU. La respuesta es 100 veces el cambio logarítmico de la producción respecto del mes previo. Los intervalos son puntuales al 90 %, con pesos de Bartlett, $h+1$ rezagos y corrección por grados de libertad. Las noticias que mueven simultáneamente la producción y la cobertura periodística limitan la interpretación causal. [150 respuestas e intervalos](epu_respuestas.csv) · [Estimación y figura](../../scripts/epu_internacional.py)

**Cuñas españolas.** Se estimaron dos AR(1) por separado con los ciclos HP (1600) de la PTF y del factor laboral durante 1995T1–2019T4. La mediana de la persistencia es .725 para la PTF y .236 para el factor laboral. El ejemplo condiciona en la primera observación e integra la varianza de la innovación. La extensión a la cuña de inversión describe el procedimiento de inferencia. [Cuantiles posteriores](cunas_espana.csv) · [Datos trimestrales](../../notebooks/data_curso/wedges_bca_1995_2025.csv) · [Cálculo](../../scripts/evidencia_rbc_a4.py)

## Reproducción y comprobaciones

Desde la raíz de MAV, con el entorno de curso de PureMacro 5.9.0, los siguientes comandos regeneran las proyecciones, contrastan las matrices y compilan los dos mazos.

~~~sh
python -m scripts.epu_internacional
python reviews/2026-11-29-slides04/verificar_matrices.py
python scripts/compilar_mazo.py Slides04mav.tex
python scripts/compilar_mazo.py Slides05mav.tex
~~~

Para regenerar la tabla bayesiana de esta carpeta se puede llamar solamente a la función que estima las dos cuñas.

~~~python
from scripts.evidencia_rbc_a4 import persistencia_cunas_espana

persistencia_cunas_espana().to_csv("reviews/2026-11-29-slides04/cunas_espana.csv", index=False)
~~~

Se contrastaron las matrices fiscales contra las reglas de decisión sobre una base de todos los estados, para tres valores de $\psi$. Las dos matrices CIA se contrastaron con 40 transiciones de la solución del modelo en niveles. Todos los residuos absolutos quedaron por debajo de $6.3\times 10^{-15}$. Una segunda estimación mediante proyección ortogonal de los controles y cálculo directo de Bartlett reprodujo los 150 coeficientes y todos los extremos de las bandas con diferencias inferiores a $4\times10^{-15}$. Una integración numérica independiente reprodujo los cuantiles de las cuñas. Se cotejaron las 90 celdas de las tablas internacionales, incluidas las dos sin dato, y los cuatro impactos de riesgo con la salida guardada de la malla refinada del cuaderno T02_D. Las cuatro pruebas del RBC pasaron. Los dos PDFs compilaron en dos pasadas sin desbordes ni referencias indefinidas.

| Archivo de origen | SHA-256 |
|---|---|
| PDF anotado del 29 de noviembre, 11:57 | `d429ed59c5abbe2b9b6e21e85748bc3f1b7d23427233bebd12ef5fbdd74204fa` |
| Libro nacional EPU, hoja EPU | `bcf82319cec18c1f81c2d30984eee2c5fa80c009c886cd49adc8c37365114d8e` |
| Descarga OCDE, DF_INDSERV 4.3, serie M.PRVM.IX.BTE.Y | `d025cc5db2957e2d2403ff8b7869758ef1b63eed792ccad299730555762eaec1` |
| Panel mensual utilizado en las láminas | `0c13f66b8526fe0d7c05f3ded6bba94808873647960f08b7cf5744db748e18a2` |
