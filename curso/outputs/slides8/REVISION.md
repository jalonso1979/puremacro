# Revisión Iteración 1 del Mazo 8 (`Slides08mav.tex` $\rightarrow$ `Slides8.pdf`)

- **Fecha:** 27 de noviembre de 2026
- **Respaldo íntegro del PDF anotado:** [`Hand edited slides/Slides08mav_notas_2026-11-27_1438.pdf`](../../Hand%20edited%20slides/Slides08mav_notas_2026-11-27_1438.pdf)
- **Archivo fuente actualizado:** [`Slides08mav.tex`](../../Slides08mav.tex) $\rightarrow$ [`Slides08mav.pdf`](../../Slides08mav.pdf) / [`Slides8.pdf`](../../Slides8.pdf) (**50 páginas**, **0** errores, **0** `Overfull \vbox` / `\hbox`)

---

## 1. Implementación punto por punto de las anotaciones manuscritas (`p-02`–`p-23`)

| Lámina original | Anotación manuscrita | Cambio implementado en `Slides08mav.tex` |
|---|---|---|
| `p-02` (Introducción) | *"Bastante mal motivado... el orden argumentativo: 1) momentos RBC + desempleo, 2) inflación post-COVID, 3) política monetaria"*; tache en *"Hoja de ruta"* | Reescrita (`p-02`, *¿Por qué ir más allá del modelo RBC?*) con los tres argumentos numerados y una caja de síntesis sobre Acto I y Acto II sin texto introductorio redundante. |
| `p-03` | Título $\rightarrow$ *"El modelo de Dixit-Stiglitz"*; petición de descripción más sobria, intuición de $\varepsilon$ y cómo se estima | Reescrita (`p-03`, *El modelo de Dixit-Stiglitz*) en dos columnas: agregador/demanda/índice a la izquierda e intuición ($\varepsilon\to\infty$, $\varepsilon\to 1$) + identificación empírica de $\varepsilon$ a la derecha. |
| `p-04` + `p-05` | *"Integra láminas 4 y 5 con menos descripción verbal"*; tache en *"Retengan la lectura..."*; flecha desde $\log\mathcal{M}_{t+1}$ (*"por eso es necesario hacerlo endógeno"*) | Fusionadas en `p-04` (*Competencia monopolista: poder de mercado y cuña en los factores*), con salto al Apéndice A1 y caja señalando por qué $\mathcal{M}_t$ debe endogeneizarse. |
| `p-06` (+ nota KLEMS 14-nov) | *"Qué nos impide hacer nuestra propia estimación de los márgenes en vez de citar únicamente a la literatura"* | Creada pareja didáctica nueva (`p-06`–`p-07`) + [`scripts/margenes_nk_b2.py`](../../scripts/margenes_nk_b2.py) y `fig_b2_estimacion_margenes.pdf`: ajuste Gollin (`USA, DEU, GBR, MEX`) y regresiones Solow--Hall MCO/IV con utilización de Fernald y noticias de defensa Ramey--Zubairy. |
| `p-08` (`fig_monopolistic_irf`) | Error visual detectado en lámina: panel 4 decía `"Margen φ"` | Corregido en [`figuras_curso.py`](../../figuras_curso.py) a `"Margen ℳ"` (`p-05`), regenerado y verificado. |
| `p-11` | *"Creo que necesitamos una mejor explicación de por qué hay que introducir fricciones en la fijación de precios"* | Reescrita (`p-10`) con cuatro razones ordenadas: neutralidad monetaria con precios flexibles, microevidencia de duración (Bils--Klenow / Nakamura--Steinsson), complementariedad estratégica (Ball--Romer) y compresión endógena del margen efectivo. |
| `p-15` | Tache en el bloque inferior de agregación real / dispersión $\Delta_t$ | Eliminada la dispersión $\Delta_t$ del cuerpo principal (`p-12`) y trasladada limpia al Apéndice A2 (`p-44`). |
| `p-16` | Título tachado para acortar a *"Calvo frente a Rotemberg"* | Limpiado el título en `p-14` con `fig_b2_calvo_vs_rotemberg.pdf`. |
| `p-19` | *"Creo que hay que explicar mejor los modelos y por qué necesitamos una Regla de Taylor para cerrarlos"* | Desdoblada con claridad en `p-15` (conteo de 2 ecuaciones privadas vs. 3 endógenas), `p-16` (indeterminación/manchas solares sin regla y principio de Taylor $\kappa(\phi_\pi-1)+(1-\beta)\phi_x>0$) y nueva lámina visual `p-17` (`fig_b2_nk_3eq_irfs.pdf`). |
| `p-20` + `p-21` + `p-22` | *"QUITAR? No entiendo qué propósito sirve"* (`p-20`–`p-21`); gran X roja *"QUITAR"* en el código crudo JOLTS (`p-22`) | `p-20` se reubicó en `p-18` inmediatamente después de las IRFs de oferta vs. demanda de `p-17` para diagnosticar la inflación de 2021--2023; eliminadas `p-21` (gráfica redundante) y `p-22` (volcado `Verbatim` JOLTS). |
| `p-23` | *"Esto necesita explicarse muchísimo mejor"* | Reescrita en `p-19` (*El límite cero inferior y la asimetría macroeconómica*) explicando arbitraje con efectivo, subida real ante expectativas deflacionarias, asimetría de `OccBin` (`nk_zlb_ref.mod` vs. `nk_zlb_cons.mod`) y multiplicadores fiscales en ZLB. |

---

## 2. Homogeneización estilística con `Slides06mav` y `Slides07mav`

1. **Rediseño estructural (83 $\to$ 50 láminas):** Eliminación total de bloques `Verbatim` en exposición principal y de las tres páginas de recetario (`p-81`–`p-83`), sustituidas por un índice reproducible en Apéndice A8 (`p-50`) respaldado por scripts modulares en Python (`scripts/margenes_nk_b2.py`, `scripts/hank_puente_b2.py`, `scripts/ciclos_dmp_b2.py`).
2. **Cinco nuevas figuras vectoriales en [`figuras_curso.py`](../../figuras_curso.py):**
   - `fig_b2_estimacion_margenes.pdf`: corrección Gollin (`USA 1.22->1.14`, `DEU 1.15->1.04`, `GBR 1.23->1.05`, `MEX 2.51->1.70`) y Solow--Hall (`MCO 1.19/0.77`, `IV 1.93/1.81`, $F=1.62$--$1.75$).
   - `fig_b2_nk_3eq_irfs.pdf`: IRFs de `new_keynesian_3eq.mod` ante choques monetario, de demanda y de oferta.
   - `fig_b2_rank_vs_hank.pdf`: puente discreto sincronizado con Mazo 6 y `scripts/jacobianos_horas_a6.py` (corte $-25$ pb: RANK $+0.448\%$, HANK-1A $+0.433\%$ con $85.8\%$ indirecto, HANK-2A $+0.369\%$ con $34.2\%$ W-HtM y $83.9\%$ indirecto).
   - `fig_b2_merz_andolfatto_irfs.pdf`: comparación Merz--Andolfatto frente a RBC canónico (joroba de producto $+0.87\%\to +0.95\%$, vacantes $+1.31\%$, $\text{corr}(u_{\text{búsq.}},Y)=-0.78$).
   - `fig_b2_enoe_flujos.pdf`: matriz Markov $4\times 4$ (231 meses de ENOE: $p_{UI}=34.8\%$, $p_{UN}=29.3\%$, $p_{UF}=16.9\%$) y volatilidad cíclica comparada ($\sigma(u_{\text{MEX}})=0.32$ pp vs. $\sigma(\text{inf})=0.53$ pp, $\sigma(\text{inac})=0.70$ pp).
3. **Notación y enlaces:** Mini-tabla unificada de notación (`p-40`) sincronizada con `solucionario_profesor_master_2026.tex`, enlaces clicables `\href{https://doi.org/...}` verificados en `macroAvanzada_updated.bib` y saltos internos `\hypertarget`/`\hyperlink` al Apéndice (`ap-ds`, `ap-margenes`, `ap-nkpc`, `ap-taylor`, `ap-dmp`, `ap-ma`).

---

## 3. Verificación posterior a la última edición

- `pdflatex -interaction=nonstopmode Slides08mav.tex` ($\times 2$) + `cmp -s Slides08mav.pdf Slides8.pdf`: **50 páginas**, **0** errores, **0** `Overfull \vbox`/`\hbox`, copia exacta de `Slides8.pdf` (`1,019,738` bytes).
- `MPLCONFIGDIR=/tmp/mpl python3 -m pytest tests/test_slides_integrity.py tests/test_course_tree_integrity.py tests/test_challenger_m1_graphics.py -q`: **62 passed**.
- `MPLCONFIGDIR=/tmp/mpl python3 -m pytest tests/test_figuras_lenguaje.py -k "fig_b2_ or fig_monopolistic_irf" -q`: **72 passed, 998 deselected**.

---

# Revisión Iteración 2 del Mazo 8 (`Slides08mav.tex` $\to$ `Slides8.pdf`)

- **Objetivo:** Consolidar **DMP, enigma de Shimer, ofertas alternantes de Hall y Milgrom (2008) en lámina propia, curva de Beveridge, condición de Hosios, Merz--Andolfatto y flujos ENOE 4$\times$4** como centro del mazo (`p-24`–`p-53` en Acto II + Apéndice técnico `A5a`–`A8`), conservando íntegro el Acto I (`p-02`–`p-23`).
- **Notación 100\% sincronizada** con `solucionario_profesor_master_2026.tex` y `ExamenFinalMAV_2026.tex`: $m_t = A_m u_t^\phi v_t^{1-\phi}$, $\theta_t = v_t/u_t$, $p(\theta)=A_m\theta^{1-\phi}$, $q(\theta)=A_m\theta^{-\phi}$ (reservando $f_t, s_t$ para transiciones observadas CPS/ENOE), $(1+\gamma p_t)W_t = \gamma(A-b)+\beta(1-s)\E_t W_{t+1}$, y cota $\varepsilon_{\theta,A}\le \frac{1}{\phi}\frac{A}{A-b}$.

## 1. Extensiones de cómputo y figuras vectoriales

1. [`scripts/ciclos_dmp_b2.py`](../../scripts/ciclos_dmp_b2.py) $\to$ [`data_curso/b2_labor_dmp_enoe.json`](../../data_curso/b2_labor_dmp_enoe.json):
   - Cinco calibraciones para Shimer ($\varepsilon_{\theta,A}$): **Shimer base** (`1.70`, $b=0.40, \gamma=0.72$), **Nash ($b=0.71$)** (`3.49`, $\gamma=0.50$), **Hall--Milgrom ($b=0.71$)** (`15.20`, $\gamma_{\text{HM}}=0.20, \delta_{\text{bk}}=0.12, \alpha_r=0.303, w_{\text{ss}}=0.974, \kappa=0.6962$), **Hagedorn--Manovskii** (`23.07`, $b=0.955, \gamma=0.052$) y **Hall salario rígido** (`33.98`, $\bar{w}=0.95, \kappa=1.343$), más malla `curva_excedente` sobre $b\in[0.40, 0.955]$.
   - Descomposición CPS (`cps_transiciones_mensuales.csv`, $n=435$ meses, `1990-02` a `2026-06`): pre-COVID (`120` trim.) `58.6%` hallazgo / `42.3%` separación ($\lambda=1600$) y `60.9%` / `39.9%` ($\lambda=10^5$); muestra completa (`146` trim., pico `2020-04` $p_{EU}=0.112$) `25.5%` / `75.2%` ($\lambda=1600$) y `43.1%` / `57.6%` ($\lambda=10^5$).
   - Equilibrio $(u,v)$ de Beveridge ($\text{base}: u=v=3.29\%$, $\text{recesión }A=0.92: u=3.87\%, v=2.76\%$, $\text{eficiencia }A_m=0.80: u=4.11\%, v=4.04\%$) y trayectorias comparadas (`USA`, `DEU`, `FRA`, `ESP`) sobre `beveridge_uv.csv`.
2. Dos nuevas figuras en [`figuras_curso.py`](../../figuras_curso.py) registradas en `obligatorias`:
   - `fig_b2_beveridge_equilibrio` $\to$ [`graphs/fig_b2_beveridge_equilibrio.pdf`](../../graphs/fig_b2_beveridge_equilibrio.pdf).
   - `fig_b2_shimer_mecanismos` $\to$ [`graphs/fig_b2_shimer_mecanismos.pdf`](../../graphs/fig_b2_shimer_mecanismos.pdf).

## 2. Expansión de Acto II y Apéndice técnico (`63` páginas finales)

- **Acto II (30 láminas principales, `p-24`–`p-53`):** flujos CPS y abril 2020; teoría DMP completa; equilibrio en $(u,\theta)$ y `fig_b2_beveridge_equilibrio.pdf`; Shimer (`25.22` HP $1600$ / `23.68` HP $10^5$ en JOLTS/OPHNFB `2000Q4–2026Q1`, $n=102$) y Ljungqvist--Sargent; `fig_b2_shimer_mecanismos.pdf` + crítica de Chodorow-Reich y Karabarbounis (2016); banda salarial de Hall (2005); **lámina dedicada de ofertas alternantes de Hall y Milgrom (2008)**; Beveridge EUA (Blanchard--Domash--Summers vs. Figura--Waller); residuo de eficiencia ($-6.86$ puntos log) y condición de Hosios; debate Hosios/IA ($\hat{\phi}=0.408$ en `2000–2026` vs. `0.306` hasta `2019` en niveles JOLTS) + estudio de eventos estatal de IA (`\hat{\beta}_h\in[-0.064, +0.050]`, `\hat{\beta}_{24}=-0.053`); Merz--Andolfatto, comparativa cuantitativa con Andolfatto (1996) + `.mod`, IRFs y trampa `urate` vs. `u_head`; matriz Markov $4\times 4$ completa de la ENOE ($231$ meses), subsidio a vacantes formales en mercado dual, mapa de notación, **prueba de dos líneas** y cierre **Lucas--Prescott vs. Sims--Smets--Wouters**.
- **Apéndice técnico (`p-54`–`p-63`):** `A1`–`A4` (Acto I) + `A5a` Lagrangiano del hogar y Nash, `A5b` Lagrangiano completo de Hosios, `A6a` planificador destendencializado de Merz--Andolfatto ($\tilde{\beta}$), `A6b` Tabla 2 de Andolfatto y momentos del `.mod`, `A7` fuentes reproducibles y `A8` índice reproducible (sin volcados `Verbatim`, corregido `--solo` sin ligadura).

## 3. Verificación final Iteración 2 (después de la última edición)

- `pdflatex -interaction=nonstopmode Slides08mav.tex` ($\times 2$) + `cp -p Slides08mav.pdf Slides8.pdf && cmp -s Slides08mav.pdf Slides8.pdf`: **63 páginas** (`453.543 x 255.118 pts`, `1,213,076` bytes), `CLEAN_LOG` (**0** errores, **0** referencias indefinidas, **0** `Overfull \vbox`/`\hbox`).
- Inspección visual completada de todas las láminas nuevas/modificadas (`p-21`–`p-63`) renderizadas en PNG (`140` DPI) sin colisiones ni recortes.
- `MPLCONFIGDIR=/tmp/mpl python3 -m pytest tests/test_slides_integrity.py tests/test_course_tree_integrity.py tests/test_challenger_m1_graphics.py -q`: **62 passed** (`18.95s`).
- `MPLCONFIGDIR=/tmp/mpl python3 -m pytest tests/test_figuras_lenguaje.py -k "fig_b2_ or fig_monopolistic_irf or fig_shimer_puzzle or fig_beveridge_eua or fig_flujos_cps" -q`: **112 passed, 974 deselected** (`3.04s`).
