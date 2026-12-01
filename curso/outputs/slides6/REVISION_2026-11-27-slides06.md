# Revisión Mazo 6 (`Slides06mav.tex` / `Slides6.pdf`) — 2026-11-27

Ejecución completa de las anotaciones manuscritas sobre `Slides6.pdf` (respaldo original conservado en `Hand edited slides/Slides6_notas_2026-11-27_1355.pdf`).

## Resumen de cambios implementados

### 1. Formato, definiciones, enlaces y limpieza tipográfica
- **Notas al pie de cuadros (`p-05`, `p-07`, `p-14`, `p-23`, `p-33`, `p-34`, `p-36`, `p-45`, `p-50`, `p-54`, `p-55`, `p-56`, `p-57`, `p-58`)**: se envolvió la estructura de notas cuando correspondía con `threeparttable`/`tablenotes` o pie limpio debajo del cuadro y se eliminó `"Quitar"` en notas de pie; en `p-05` se añadió referencia a muestra 25--60 años de Krueger, Mitman y Perri (`23.7%` vs `24.2%`).
- **DOIs y enlaces**: se corrigió Aiyagari (1994) en `p-26` (`10.2307/2118417`), y se añadieron DOIs verificados para Mendoza, Quadrini y Ríos-Rull (2009), Banerjee et al. (2017), Skoufias y Di Maro (2008), Baird et al. (2018), Jones y Marinescu (2022), y Eissa y Liebman (1996). Se comprobó que los 13 `\hyperlink` (10 destinos únicos) resuelven sin objetivos rotos.
- **Definición de equilibrio (`p-15`)**: se uniformó la notación de horas efectivas ($L = \sum_{a,z} z g_n(a,z)\mu(a,z)$ vs horas medias $H = \sum_{a,z} g_n \mu$) y se añadió el contraste explícito con Huggett ($\sum_{a,z} a\mu(a,z)=0$).
- **Reordenamiento de transición / lotería (`p-16`–`p-19`)**: se movió *Cómo pasan los hogares de la distribución de hoy a la de mañana* inmediatamente después de *Cómo encontrar precios que vacíen ambos mercados*, seguido por *Una fila de la matriz de transición corresponde a un hogar de origen* (`loteriaA6`) y la gráfica de transición (`fig_a6_transicion_loteria.pdf`), antes de *Laboratorio de equilibrio con jornada endógena*.
- **Eliminación de lámina redundante**: se retiró la lámina antigua sobre ahorro precautorio en horas (`fig_a6_precautorio_horas.pdf`), manteniendo `p-51` (*Cómo resolver el ahorro y la jornada en los mismos nodos*) y `p-52` (`jacobianos_horas_a6`) en apéndice sin cambios.

### 2. Unificación ENOE `2005T1–2019T4`
- Scripts actualizados con límites por defecto `2005T1–2019T4` sobre los microdatos trimestrales de la ENOE (60 rondas trimestrales, soporte `fac`/`fac_tri`, cohorte `nac_anio` relativa al año):
  - `scripts/persistencia_enoe_a6.py` → `notebooks/data_curso/a6_persistencia_enoe.csv` y `notebooks/data_curso/a6_enoe_panel_dinamico.json` (`230,836` personas, `41,152` UPM; sin recorte: `var_cambio_4 = 0.250`, $\hat\rho_q^4 = 0.728$, $\hat\sigma_{\varepsilon,\text{anual}} = 0.119$, $\hat\sigma_e = 0.342$; IV dinámico: $\hat\rho = 0.112$ [ee `0.253`, $F=9.61$, AR `95% = [0.759, 1.000]`] y P1--P99 $\hat\rho = 0.161$ [ee `0.233`, $F=11.89$, AR `95% = [0.703, 0.946]`]).
  - `scripts/empleo_horas_enoe_a6.py` → `notebooks/data_curso/a6_enoe_empleo_horas.csv` (`302,886` personas asalariadas seguidas cinco visitas, `91.0%` de seguimiento ponderado tras tres salarios válidos, `45,236` UPM, `3,584` celdas; efecto por `+10%` salario en $t=3$: empleo $+0.064$ pp → $+0.112$ pp y horas/ocupado $-0.241$ → $-0.049$ al controlar por jornadas previas).

### 3. Equilibrio `r* < 1/beta - 1`, evidencia de transferencias y corte fiscal `a <= Q_1^base`
- **Economías cerradas y abiertas (`p-26`, `p-27`)**: caché `notebooks/data_curso/a6_equilibrio_r.json` (`1/\beta - 1 = 9.21%`; `r* = 8.92%` con $\sigma_\varepsilon=0.07$, `8.24%` en EE.UU. $\sigma_\varepsilon=0.138$, `7.13%` con $\sigma_\varepsilon=0.22$; integración mundial de dos países: $r_{\text{mundial}}^* = 8.07\%$, $\mathrm{NFA}_{\text{alto}} = +3.42$) y figura `fig_a6_equilibrio_r.pdf` generada desde `figuras_curso.py`.
- **Evidencia empírica de transferencias (`p-29`, `p-31`)**: se reestructuró la lámina introductoria comparando ECA en desarrollo (Banerjee et al., 2017; PROGRESA; Baird et al., 2018), Alaska Permanent Fund (Jones y Marinescu, 2022) y EITC (Eissa y Liebman, 1996) frente a la predicción de ingreso/liquidez/condicionalidad del modelo; y se actualizó *Qué enseñan los pagos observados* eliminando duplicidades.
- **Presupuesto fiscal, recalibración de *Patrimonio bajo* y contraste consumo vs. renta (`p-32`–`p-34`, `p-37`–`p-39`)**:
  - `scripts/reglas_empleo_cartera_a6.py` y `scripts/programas_cinco_pib_a6.py` calibran ahora *Patrimonio bajo* al quintil inferior de riqueza sin programa ($a \le Q_1^{\text{base}} = 0.4276$ en un activo y $b+k \le Q_1^{\text{base}} = 0.3696$ en dos activos), manteniendo *Ingreso laboral bajo* en $0.3731$ (50% de la media salarial por ocupado).
  - Nueva tabla de resultados exportada a `notebooks/data_curso/a6_programas_cinco_pib.json` y `reviews/2026-11-26-slides06/resultados_por_patrimonio.csv` (residuos $< 9 \times 10^{-8}$).
  - Nueva lámina resumen `p-39` (*¿Por qué el impuesto al consumo eleva el bienestar y el de renta lo reduce?*) explicando la ausencia de cuña intertemporal bajo $\tau_c$, el mayor salario neto real ($1.305$ vs $1.262$) y el gravamen implícito sobre riqueza inicial ($b_0+k_0$, con tabla comparativa Universal vs. Quinto salarial incluyendo `CEV Q1` y `CEV 1% superior`).

### 4. Krusell y Smith explícito, momentos relativos al PIB e IRFs frente al RBC
- **Bloque formal de 4 láminas (`p-40`–`p-43`)**: modelo KS con márgenes extensivo e intensivo, racionalidad acotada en $(K,Z)$, definición explícita del equilibrio recursivo aproximado y algoritmo iterativo de cuatro pasos (`ciclos_ks_participacion_a6.py`, RECM de Den Haan `0.038%`, máximo `0.171%`), seguido inmediatamente por `fig_a6_distribucion_choques.pdf` (`p-44`).
- **Tabla de ciclos (`p-45`)**: reporte directo de desviaciones estándar relativas al PIB ($\sigma_X/\sigma_Y$, salvo $\sigma_Y$ en `%`) y correlaciones con el PIB.
- **Funciones impulso-respuesta KS vs. RBC (`p-46`)**: nuevo script `scripts/irf_ks_participacion_a6.py` (GIRFs pareadas ante `+1%` PTF con números aleatorios comunes, 4,000 réplicas, horizonte 13 años → `notebooks/data_curso/a6_ks_irfs.json`) y figura vectorizada `graphs/fig_a6_ks_irfs.pdf`.

## Verificación reproducida tras la última edición
- Compilación LaTeX (`pdflatex -interaction=nonstopmode Slides06mav.tex` x2): 58 páginas, `0` errores, `0` referencias/citas sin definir, `0` cajas desbordadas (`Overfull`).
- Copia final idéntica (`cmp -s Slides06mav.pdf Slides6.pdf`).
- Inspección visual de páginas renderizadas (`pdftoppm -png -r 140`) incluyendo las correcciones finales en `fig_a6_equilibrio_r.pdf` (lámina 27) y `fig_a6_ks_irfs.pdf` (lámina 46).
- Pruebas automatizadas:
  - `pytest tests/test_slides_integrity.py tests/test_course_tree_integrity.py tests/test_challenger_topic6_inequality.py -q` → **43 passed**.
  - `pytest tests/test_figuras_lenguaje.py -k "fig_a6_" -q` → **96 passed, 934 deselected**.
