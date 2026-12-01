# Revisión de los mazos 4, 6 y 7

29 de noviembre de 2026. Las referencias a páginas corresponden a los PDF locales de clase.

## Lectura de las anotaciones

| Mazo | Página anotada | Dónde quedó en el mazo revisado |
| --- | --- | --- |
| 6 | 45 | Las pp. 47–50 calibran Cho y Cooley a frecuencia anual, lo comparan con Krusell y Smith y el RBC, y explican por qué baja la jornada media en el modelo heterogéneo. |
| 6 | 57 | El cuadro de una cuenta está en la p. 35, después de comparar los programas bajo ambos impuestos. Cada impuesto tiene su propia fila de población total. |
| 6 | 58 | El cuadro de dos cuentas con totales está en la p. 40. La p. 41 distingue el bienestar de los hogares iniciales del bienestar en las distribuciones estacionarias. |
| 7 | 6 | En la p. 6, una fábrica amplía el turno de 40 a 44 horas. El ejemplo distingue las horas de máquina, de trabajador y por persona ocupada antes de presentar Cho y Cooley. |
| 7 | 12 | La p. 15 escribe la carga laboral como una función de la plantilla heredada, la jornada y el esfuerzo. La normalización por la jornada estacionaria coincide con el archivo del modelo. |
| 7 | 17 | En las pp. 19–22 se pasa de la condición de uso óptimo a las matrices de Klein, las ecuaciones de los coeficientes y la respuesta tras un choque. |
| 7 | 23 | La p. 28 identifica los tres momentos usados para calibrar y los otros siete medidos en los mismos trimestres. El filtro se indica una vez al pie. |
| 7 | 30 | La p. 35 marca 2000T1 y 2009T1 en la serie accionaria y da los valores observados de 1.47 y 0.69. |
| 7 | 31 | Las pp. 36–39 incorporan la inversión rezagada al vector de estados, muestran la fila que distingue el costo CEE y siguen su impulso hasta el máximo en el trimestre 6. |

Las copias manuscritas se conservan en [Slides6](../../Hand%20edited%20slides/Slides6_notas_2026-11-29_152213.pdf) y [Slides7](../../Hand%20edited%20slides/Slides7_notas_2026-11-29_153659.pdf).

## Sistemas estocásticos

En el Mazo 4, las pp. 13–16 fijan el orden de stocks, estados exógenos y controles. Derivan las ecuaciones generales en P, Q, R y S y verifican una fila del RBC. Las pp. 41–42 aplican ambas representaciones a los cuatro choques del RBC fiscal y las pp. 68–69 comparan las dos restricciones de efectivo. El Mazo 7 retoma la misma notación en la p. 9. Además del uso de capital y la inversión CEE, trabaja el empleo y la jornada (p. 10), el precio del capital instalado (p. 27) y el ajuste de la deuda externa (p. 46). [Klein, 2000](https://doi.org/10.1016/S0165-1889(99)00045-7) y [Uhlig, sección 3](https://www.sfu.ca/~kkasa/uhlig1.pdf).

Los PDF 4 y 7 incluyen dos archivos adjuntos. El [índice](indice_sistemas.csv) da el archivo de modelo, las dimensiones, el orden de filas y columnas y los parámetros que difieren de los valores originales. El [cuadro de coeficientes](coeficientes_completos.csv) contiene las entradas no nulas de los cuatro jacobianos y las dos matrices de la regla de decisión para 22 especificaciones. En los jacobianos, la fila corresponde a la ecuación numerada desde 1 en el archivo de modelo. En las reglas, la fila lleva el nombre de la variable. Los coeficientes se expresan en las unidades del modelo. Las láminas reducidas usan desviaciones logarítmicas u otras unidades indicadas junto a cada ecuación. Las matrices adjuntas describen aproximaciones de primer orden.

La [verificación de los sistemas reducidos](verificar.py) resuelve los coeficientes por sustitución con una inicialización independiente de QZ. Contrasta la raíz estable con Klein y compara 17 horizontes con las funciones impulso-respuesta de los archivos del curso para RBC, Cho–Cooley, utilización variable, CEE y las dos variantes de efectivo. En el sistema fiscal se contrasta también la conversión entre puntos de tasa y la cuña tributaria normalizada. La [verificación de los sistemas completos](catalogo.py) registra el residuo de cada identidad matricial. El mayor del conjunto es inferior a 1.1 × 10⁻¹³ en valor absoluto. Los [resultados numéricos](sistemas.json) incluyen ambas calibraciones, trimestral y anual, de Cho–Cooley.

## Magnitudes que dependen de la calibración

En el ejercicio anual del Mazo 6, la curvatura de la jornada vale 2 y la curvatura de empleo se fija en 1.717 con la contribución observada del empleo al movimiento cíclico de las horas, 63.6 %. La correlación jornada–PIB es +.865 en los datos, +.985 en Cho–Cooley y −.736 en Krusell–Smith. La descomposición de entradas se hace con la distribución inicial fija. En ese ejercicio la jornada media baja de 42.631 a 42.591 horas. Los entrantes, que trabajan 36.35 horas en promedio, aportan −.0377 horas al cambio. [Momentos anuales](ciclos_anuales.csv) y [respuestas de Cho–Cooley](../../notebooks/data_curso/a6_cho_cooley_anual_irfs.csv).

El total de las tablas por patrimonio usa los pesos de toda la distribución sin programa y los precios permanentes del régimen evaluado. Con dos cuentas y un impuesto a la renta, el equivalente de consumo de los hogares iniciales sube 3.55 %. El cambio entre las dos distribuciones estacionarias es −0.20 %. [Resultados por grupo y para toda la población](patrimonio.csv).

En el ejercicio trimestral de retención laboral del Mazo 7, la curvatura del esfuerzo es 1.5. Con el parámetro usado por el archivo del curso, un impulso de PTF de 0.7 % produce 1.813 % más producto, una jornada 0.724 % mayor y 1.278 % más contratación para el trimestre siguiente. El empleo con que se produce ya estaba fijado. [Modelo de retención](../../modelos/b1_labor_hoarding.mod).

## Reproducción

Las versiones de lectura tienen 91, 60 y 74 páginas. Se renderizaron las 225 páginas, se inspeccionaron las revisadas y se comprobaron los destinos internos de las tablas y los adjuntos de ambos PDF. Los dos gráficos pasan las 16 pruebas de tamaño, formato vectorial, tipografía, color y márgenes que les corresponden. Los totales fiscales impresos se contrastaron con los valores sin redondear. Las huellas digitales y los resultados por PDF están en la [comprobación de archivos](comprobacion.json).

Desde la raíz del curso, con su entorno Python y PureMacro 5.9.0, las siguientes órdenes regeneran los coeficientes, comprueban las soluciones y producen las dos figuras.

~~~sh
PYTHONPATH=. python reviews/2026-11-29-sistemas-04-06-07/verificar.py
PYTHONPATH=. python reviews/2026-11-29-sistemas-04-06-07/catalogo.py
python -c 'import figuras_curso as f; f.setup_style(); f.fig_a6_ks_irfs(); f.fig_q_tobin_lp()'
python scripts/compilar_mazo.py Slides04mav.tex
python scripts/compilar_mazo.py Slides06mav.tex
python scripts/compilar_mazo.py Slides07mav.tex
~~~

