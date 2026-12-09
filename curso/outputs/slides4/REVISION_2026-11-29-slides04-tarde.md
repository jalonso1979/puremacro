# Mazo 4 · anotaciones del 29 de noviembre de 2026, 13:16

El original del iPad tiene 79 páginas y contiene escritura en seis. El mazo revisado tiene 86 láminas. [PDF para clase](../../Slides4.pdf) · [Fuente editable](../../Slides04mav.tex) · [Original con las anotaciones](../../Hand%20edited%20slides/Slides4_notas_2026-11-29_1316.pdf)

| Original | Revisado | Cambio |
|---|---|---|
| 6 | 4–8 | Se recalcularon las gráficas y los momentos con PIB real agregado. Las comparaciones posteriores con el hogar del RBC identifican sus cantidades por persona. |
| 59 | 59 | El ingreso real disponible del periodo anterior se multiplica por su nivel de precios en el presupuesto de apertura. |
| 69 | 69–71 | Trece momentos observados y teóricos, más una descomposición de la varianza cíclica entre siete innovaciones independientes. |
| 71 | 73–74 | Seis trayectorias. El primer conjunto sigue una expansión de dinero en dos modelos. El segundo sigue una sorpresa de tasa identificada en EE. UU. y enlaza con el Mazo 5. |
| 76 | 79–81 | Estimación conjunta de cuatro cuñas latentes dentro del RBC, con cantidades españolas, intervalos creíbles y una reconstrucción de la Gran Recesión. |
| 77 | 82–84 | Se retiró la gráfica tachada. La tabla incluye los 33 países del panel de cuñas de los dos episodios. |

## Qué se mide en los ciclos de EE. UU.

PIB, consumo e inversión reales proceden de GDPC1, PCECC96 y GPDIC1. Para el ciclo agregado se usan sus niveles publicados. Las horas (HOANBS) y el empleo (PRS85006013) cubren el mismo sector empresarial no agrícola. Su cociente es la jornada por ocupado y coincide con PRS85006023 salvo redondeo. La productividad es el índice OPHNFB. La ventana 1948T1–2019T4 da 288 observaciones HP, 277 residuos de Hamilton (8,4) y 287 primeras diferencias. La desviación del PIB agregado es 1.578 %, 3.244 % y 0.929 %, respectivamente. Para contrastar el hogar representativo se dividen las cantidades por la población civil no institucionalizada de 16 años o más (CNP16OV). [Cifras de las tres transformaciones](momentos_pib_agregado.csv) · [PIB real de la BEA vía FRED](https://fred.stlouisfed.org/series/GDPC1)

## Dinero, precios y cantidades

La ventana monetaria es 1984T1–2019T4. Se aplica HP (1600) a 144 observaciones en cada columna. Las cantidades se expresan como 100 veces sus logaritmos por persona. La inflación es la tasa de cambio porcentual entre los promedios trimestrales del IPC. Para la tasa trimestral se divide entre cuatro el promedio de la tasa anual de fondos federales. Los dos observables nominales se miden en puntos porcentuales trimestrales. [Momentos de los datos y las tres economías](momentos_datos_y_modelos.csv) · [IPC](https://fred.stlouisfed.org/series/CPIAUCSL) · [Fondos federales](https://fred.stlouisfed.org/series/FEDFUNDS)

Se conservaron las calibraciones MIU separable, CIA sobre consumo y CIA sobre consumo e inversión. El gasto estacionario es 15 % del PIB, el impuesto a la renta es 25 % y la curvatura del consumo es 2. Las desviaciones de las siete innovaciones son 0.20 veces (0.007332, 0.007933, 0.006, 0.025, 0.01, 0.01, 0.005), en el orden PTF, eficiencia de inversión, impuesto, gasto, peso de la utilidad del periodo, ocio y dinero. Las contribuciones dependen de estas escalas. [Modelo MIU](../../modelos/a4_rbc_miu.mod) · [Modelo CIA](../../modelos/a4_rbc_cia.mod)

Para cada choque se propagan sus respuestas a una innovación de una desviación estándar, con impacto y 900 rezagos. Se forma la covarianza estacionaria de una ventana de 144 trimestres y se aplica el mismo operador HP finito que en los datos, incluidos los extremos. Las covarianzas filtradas se suman sobre los siete choques. Los cocientes de volatilidades y las correlaciones teóricas se calculan a partir de esas covarianzas. En CIA sobre consumo, el dinero explica 0.037 % de la varianza HP del PIB, 12.75 % de la del consumo, 65.19 % de la inflación y 92.08 % de la tasa. Al exigir efectivo también para invertir, la cuota del PIB pasa a 2.96 %. [Descomposición para las seis variables y los tres modelos](descomposicion_hp.csv)

Las láminas 73–74 distinguen los instrumentos y las frecuencias. El impulso de dinero de 0.01 en logaritmos vuelve al RBC de referencia sin impuestos ni gasto, con persistencia 0.80. El ejercicio empírico usa el VAR mensual de julio de 1979 a junio de 2012 y la ventana del instrumento FF4 de enero de 1991 a junio de 2012. La respuesta de la prima es 14.45 pb al impacto. Las respuestas puntuales de la producción industrial son −0.38 % a doce meses y −0.53 % a dos años. [IRF del RBC](irf_crecimiento_monetario.csv) · [IRF del VAR del Mazo 5](../2026-11-28-slides05/gk_respuestas.csv) · [Gertler y Karadi](https://doi.org/10.1257/mac.20130329)

## Cómo se estimaron las cuñas españolas

Se construyeron 100 observaciones trimestrales entre 1995T1 y 2019T4. Cada serie de gasto se deflactó con su propio índice. Se dividieron el PIB real, el consumo real de los hogares, la formación bruta de capital fijo real y las horas totales entre la población residente. De los 99 crecimientos logarítmicos se descontó la media muestral de cada observable. Entran en la verosimilitud esas cuatro series de crecimiento. La construcción de la muestra utiliza cuentas nacionales, horas y población, y prescinde de series de cuñas precomputadas. [Crecimientos observados](crecimientos_espana.csv) · [Cuentas trimestrales del curso](../../notebooks/data_curso/qna_gasto.csv) · [Horas](../../notebooks/data_curso/qna_mercado_laboral.csv) · [Población](../../notebooks/data_curso/t01_blocks/q_oecd_pop.csv.gz)

El modelo conserva la producción Cobb–Douglas, las preferencias en consumo y ocio, la acumulación del capital y la Euler del RBC del curso. Las cuñas son eficiencia \(a=\log A\), factor laboral \(w=\log(1-\tau_\ell)\), inverso del precio sombra de invertir \(v=-\log(1+\tau_x)\) y gasto residual en desviación logarítmica. Se fijaron \(\alpha=.33,\ \beta=.99,\ \delta=.025,\ \sigma=\nu=1,\ \bar l=1/3,\ \bar g/\bar y=.15\). El residual de recursos puede recoger compras públicas, saldo exterior, inventarios y diferencias de medición. [Prototipo de Chari, Kehoe y McGrattan](https://doi.org/10.1111/j.1468-0262.2007.00768.x)

Cada proceso tiene una innovación gaussiana independiente. Para las tres primeras persistencias se usan priors uniformes independientes en (0, 0.99). La persistencia del gasto es 0.80. Las desviaciones de las innovaciones son \(s(1,2,4,4)\), las de los errores de medición de los crecimientos son \(s(.20,.25,.50,.30)\) y \(s^2\) tiene prior inversa gamma de forma 3 y escala \(2(.006)^2\). Se estiman las tres persistencias y la escala común. Las proporciones relativas de error se mantienen fijas. [Posterior de la escala](escala_espana.csv)

Las políticas lineales producen las cantidades \(Hx_t\). La ecuación para el crecimiento centrado es \(d_t=H(x_t-x_{t-1})+\eta_t\). El filtro arranca en la distribución estacionaria, toma en cuenta la innovación compartida por el crecimiento y el estado, e integra analíticamente \(s^2\). Se integra sobre 31 nodos por persistencia, con celdas más estrechas cerca de 0.99 y pesos proporcionales al volumen de cada celda. Al pasar de 19 a 31 nodos el mayor cambio de cuantil es 0.0017. En la especificación de referencia, la mediana de la persistencia de inversión es 0.989. Al extender el soporte hasta 0.999 pasa a 0.998. [Persistencias, sensibilidad al error de medición y al límite del prior](persistencias_espana.csv)

Se extrajeron 12 000 trayectorias conjuntas con muestreo hacia atrás. Las bandas de la figura corresponden al cambio desde 2007T4, restando dentro de cada trayectoria antes de calcular los cuantiles. Entre 2007T4 y 2009T2, el factor laboral cae 12.4 puntos logarítmicos y su intervalo central del 90 % va de −13.8 a −11.0. La inversión fija observada cae 26.8 puntos logarítmicos. El inverso del precio implícito de invertir sube 4.1, con intervalo de 2.9 a 5.5. Estos resultados están condicionados a la calibración, los crecimientos medios y los priors. [Cantidades observadas durante el episodio](cantidades_episodio_espana.csv) · [Cambios posteriores del episodio](episodio_espana.csv) · [Trayectorias relativas de la figura](cambios_desde_2007t4_espana.csv) · [Estados en desviación del estacionario](estados_suavizados_espana.csv)

## Cobertura de la comparación internacional

La tabla agota los 33 países del panel que sustentaba la gráfica tachada. Se compara 2009 con 2006 y 2020 con 2019 promediando diferencias entre trimestres homólogos. Las columnas son \(100\log A\), \(100\log(1-\tau_\ell)\) y \(-100\log(1+\tau_x)\). El panel utiliza desutilidad del trabajo proporcional a \(h^3\) y aproxima el precio sombra con la Euler realizada bajo cuña localmente constante. Se marcan con asterisco los siete países con horas aproximadas por empleo. [Tabla completa, incluidos los recuentos](cunas_dos_crisis_33_paises.csv) · [Panel comparable](../../notebooks/data_curso/wedges_bca_slim.csv) · [Panel con los insumos y factores antes de tomar logaritmos](../../notebooks/data_curso/wedges_panel_BGP_clean_nu2.csv)

En 2020T2, la aproximación de inversión arroja un factor no positivo en 25 países. Para esta columna hay cuatro trimestres comparables en siete países, tres en 22 y dos en cuatro. Cada fila muestra su cobertura. Las otras comparaciones tienen cuatro trimestres por país. Como contraste a fechas idénticas, la medida contable española de inversión cambia −13.06 puntos entre 2007T4 y 2009T2, mientras que la mediana de la cuña latente cambia +4.15. Además de las expectativas, los dos ejercicios emplean distintos insumos laborales y calibraciones.

## Reproducción

Desde la raíz del curso, con el entorno de [requirements-course.txt](../../requirements-course.txt) y LaTeX instalado, las siguientes órdenes recalculan las cifras y figuras, ejecutan los contrastes numéricos y compilan el mazo. El primer programa comprueba las filas editables contra los cálculos. La opción explícita de línea de comandos para actualizarlas es **--actualizar-tablas**.

~~~sh
python -m scripts.ciclo_monetario_a4
python -m scripts.cunas_latentes_a4
python -m pytest -q tests/test_ciclos_rbc_a4.py
python scripts/compilar_mazo.py Slides04mav.tex
~~~

La comprobación de la descomposición HP construye por separado las respuestas a innovaciones fechadas antes y dentro de la ventana. Para la estimación latente, se contrastan la verosimilitud y los primeros estados suavizados con el condicionamiento directo de una normal multivariada. El PDF anotado conserva su SHA-256 original, 2d3678c48719b1016af1ebff96722191333819c5022520e5154b1ad392c923b2. [Cálculo monetario y comparación internacional](../../scripts/ciclo_monetario_a4.py) · [Estimación de las cuñas](../../scripts/cunas_latentes_a4.py)

Se aprobaron las seis pruebas numéricas del Mazo 4 y las 32 comprobaciones gráficas aplicables a sus cuatro figuras nuevas o redibujadas. Se renderizaron las 86 páginas. La compilación en dos pasadas terminó sin desbordamientos ni referencias pendientes y las cajas de texto quedaron dentro de página. El PDF para clase y el compilado de la fuente coinciden byte por byte, con SHA-256 a3b854bf5d29900181304e1cc628b75cca0d62fadc0678384d38a9edf19e8499.
