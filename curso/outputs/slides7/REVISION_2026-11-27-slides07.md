# Revisión integral del Mazo 7 (`Slides07mav.tex` / `Slides7.pdf`) — 27 de noviembre de 2026

## Respaldo del manuscrito anotado
- El PDF original con anotaciones manuscritas quedó resguardado en `Hand edited slides/Slides7_notas_2026-11-27_1231.pdf`.
- `Slides07mav.tex` compila limpiamente a `Slides07mav.pdf` (62 páginas, cero desbordamientos `Overfull`) y se sincronizó a `Slides7.pdf`.

## Modelos DSGE modificados o creados (`modelos/` y `notebooks/modelos/`)
- `b1_cho_cooley.mod`: normalización `(n/n_ss)^(1+sigma_e)` y `(h/h_ss)^(1+sigma_h)` para alcanzar los límites paramétricos exactos de Hansen–Rogerson (`sigma_e=0, sigma_h->inf, psi=0`) y RBC divisible (`sigma_e->inf, sigma_h=0.75, psi=0`).
- `b1_labor_hoarding.mod`: modelo de *labor hoarding* y semana del capital (Burnside, Eichenbaum y Rebelo, 1993) con empleo predeterminado $e_{t-1}$, esfuerzo $s_t$, jornada $h_t$ y productividad medida `prod_obs = y/l`.
- `b1_home_prod_ces.mod`: notación renovada (`l_m`, `l_d`, `delta_m`, `delta_d`, `s`, `v`), manteniendo `a4_home_prod_ces.mod` intacto para el Mazo 4.
- `b1_inv_adj_unc.mod`: extensión CEE (2005) resuelta a 3er orden (`order=3, pruning`) con volatilidad estocástica en la PTF (`v`, innovación `e_v`).
- `b1_soe_sgu.mod`: calibración trimestral a México ($\phi_k=5.3$, $\sigma_a=0.846\%$).
- `b1_soe_completo.mod`: SOE unificado con gobierno realista (`tau_c`, `tau_l`, `g`, `b_g`, regla fiscal `phi_b`, $\omega_{\mathrm{HtM}}=0.40$), capital de trabajo ($\zeta=1.0$) y spread país calibrado a datos de México (`rho_p=0.715`, `sigma_p=0.434%`, `eta_a=0.25`).

## Scripts y figuras regeneradas
- `scripts/momentos_trabajo_b1.py`, `scripts/momentos_capital_b1.py`, `scripts/momentos_soe_b1.py`, `scripts/empresas_heterogeneas_b1.py`, `scripts/tabla_resumen_b1.py`.
- `figuras_curso.py`: actualizadas `fig_b1_labor_institutions`, `fig_b1_soe_cross_country_nx`, `fig_b1_soe_impulse_fevd`; añadidas `fig_b1_trabajo_comparado`, `fig_b1_incertidumbre_garch_irf`, `fig_b1_empresas_ss`, `fig_b1_soe_sgu_irf`, `fig_b1_soe_completo_irf`, `fig_b1_mex_crisis_82_95`; retirada `fig_b1_cap_inv_occbin`.

## Verificación
- `pytest tests/test_slides_integrity.py tests/test_course_tree_integrity.py tests/test_challenger_m7_math_citations.py -q`: 40 aprobadas.
- `pytest tests/test_figuras_lenguaje.py -k "b1_" -q`: 120 aprobadas.


## Migración desde Mazo A4 (producción doméstica CES en notación B1, 2026-11-27)
- Añadida en el cuerpo (tras cuadro AHK) la lámina visual con [`graphs/fig_b1_home_prod_ces.pdf`](../../graphs/fig_b1_home_prod_ces.pdf) armonizada en $(l_m, l_d, s, v)$ (`modelos/b1_home_prod_ces.mod`: $\sigma_{cm}/\sigma_y: 0.439\to 0.663$, $\sigma_{lm}/\sigma_y: 0.585\to 0.651$, FEVD $e_h \to c_m$: $40.1\%\to 49.3\%$, $e_h \to l_m$: $7.5\%\to 14.3\%$ en $h=1$).
- Añadidas en el Apéndice dos láminas migradas desde `Slides04mav.tex`: (i) evidencia micro y agregada sobre $s$ y $v$ (Rupert--Rogerson--Wright 1995 PSID y McGrattan--Rogerson--Wright 1997 Kalman MLE) y (ii) discusión de IA generativa como choque doméstico $a_{ht}$ en $c_{ht}=e^{a_{ht}}[\eta k_{d,t-1}^v+(1-\eta)l_{dt}^v]^{1/v}$ frente al límite de AHK (2013).
- Recompilado `Slides07mav.tex` (2 corridas) → `65` páginas, **0 errores, 0 Overfull**; `cmp -s Slides07mav.pdf Slides7.pdf` exitoso e inspección visual de páginas 13--15 y 60--63 completada.
