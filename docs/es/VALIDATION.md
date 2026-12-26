> 🇬🇧 [English](../VALIDATION.md) · 🇪🇸 Español

# Validación

> Disponible a partir de puremacro **0.92.0**.

`puremacro` reimplementa muchos estimadores en numpy/scipy puro para que corran
en el navegador. Para demostrar que esas reimplementaciones son correctas, el
paquete incluye una **galería de validación**: un registro declarativo de casos,
cada uno comparando un estimador de puremacro con una referencia *independiente*.
Ejecútala tú mismo:

```python
from puremacro.validation import run_all, scorecard

scorecard()                 # una fila por caso: puremacro vs referencia, pasa/falla, margen
assert all(r.passed for r in run_all())
```

`scorecard()` y `run_all()` son compatibles con pyodide — solo necesitan las
cuatro dependencias centrales — así que la galería corre sin cambios en el
playground del navegador (cuaderno `12_validation_gallery`, también en español
como `12_validation_gallery_es`).

## Cómo se valida un caso

Cada caso declara un **mecanismo** (cómo se obtiene su referencia) y un **nivel de
tolerancia**. El mecanismo es el núcleo del argumento de confianza: la referencia
debe ser genuinamente independiente del código de puremacro bajo prueba.

| Mecanismo | Referencia | ¿Corre en vivo en el navegador? |
|---|---|---|
| `package` | statsmodels / linearmodels / arch, capturado una vez como valor *golden* congelado | sí — compara con el golden (sin dependencia pesada en tiempo de ejecución) |
| `scipy` | `scipy` / `numpy` (dependencia de ejecución), recalculado en vivo | sí |
| `analytical` | una solución en forma cerrada | sí |
| `published` | un número de un artículo, con cita | sí (constante congelada) |
| `internal` | una identidad entre métodos o una prueba de simular-y-recuperar | sí |

El mecanismo `package` mantiene puro el código distribuido: statsmodels/
linearmodels/arch **nunca se importan en puremacro**. Sus salidas se congelan como
JSON golden, y un guardián de deriva en integración continua (`pytest -m reference`)
recalcula el paquete en vivo y verifica que el golden siga siendo fiel. Así,
`run_all()` lee los goldens para los casos `package` y recalcula todo lo demás en
vivo, sin necesitar nunca los paquetes pesados.

Niveles de tolerancia: `EXACT` (rtol 1e-10) · `TIGHT` (1e-6) · `NUMERIC` (1e-2) ·
`COARSE` (10%) · `QUALITATIVE` (signo / ordenamiento / un umbral de cota inferior).

## Cobertura

**141 casos en 21 subsistemas — todos pasan.** Por mecanismo: internal 73,
analytical 46, package 15, scipy 5, published 2.

| Subsistema | Casos | Referencia(s) |
|---|---|---|
| `var` | 15 | FIR de Cholesky vs `orth_irfs` de statsmodels; FEVD-suma-1 y estabilidad ⇔ radio espectral del companion < 1 (identidades); restricciones narrativas de signo; medias posteriores del BVAR Minnesota frente a formas cerradas construidas a mano de Theil (λ₂ = 0.5) y de la normal-Wishart inversa de la ec. (5) de Bańbura–Giannone–Reichlin; identidades del GVAR — con pesos comerciales nulos los bloques por país se desacoplan, el sistema global resuelto los reproduce, el perfil de persistencia vale 1 en el impacto, las filas normalizadas del GFEVD suman 1, y las FIRG de un GVAR de un solo país igualan las FIR generalizadas de `var` |
| `lp` | 9 | Coeficientes/EE-HAC de la PL de Jordà vs OLS-HAC de statsmodels; PL-IV β, EE-HAC de Bartlett y F efectivo de MOP vs `IV2SLS` de linearmodels / HAC de statsmodels; EF a dos vías `panel_lp` vs `PanelOLS` y `panel_lp_iv` β/EE agrupados vs `IV2SLS`; identidades IV-se-reduce-a-OLS en serie temporal y panel |
| `garch` | 7 | Parámetros/volatilidades GARCH(1,1) vs `arch`; simular-y-recuperar; descomposición de varianza de GARCH-MIDAS |
| `inference` | 9 | EE de Newey–West / OLS-HAC vs HAC de statsmodels; valores críticos de sesgo y tamaño de MC2E de los cuadros 1–2 de Stock–Yogo (2002, NBER TWP 284) (publicados); valores críticos de b fijo con núcleo de Bartlett del cuadro I de Kiefer–Vogelsang (2005) (publicados); valor crítico plug-in sup-t vs su forma cerrada i.i.d.; monotonía de sup-t sobre valores críticos puntuales |
| `state_space` | 6 | Estados del filtro/suavizador de Kalman + log-verosimilitud vs el espacio de estados de statsmodels; identidades de varianza del suavizador |
| `dynpanel` | 7 | El GMM de Arellano–Bond / Blundell–Bond recupera un ρ conocido; identificación exacta J = 0; los EE WC-robustos de Windmeijer coinciden con una evaluación independiente por diferencias finitas (instrumentos sin colapsar, `lags(2)`) |
| `did` | 11 | Callaway–Sant'Anna recupera DiD 2x2 analíticamente; Sun–Abraham iguala Callaway–Sant'Anna en 2x2; en un diseño escalonado con cohortes de distinto tamaño, el estudio de eventos y los ATT globales de Callaway–Sant'Anna igualan las ecs. 3.4/3.7/3.10–3.12 de CS (2021) y el estudio de eventos IW de Sun–Abraham iguala la ec. 27 de SA; imputación de Borusyak–Jaravel–Spiess recupera 2x2; Diferencia en Diferencias Sintética recupera efecto de tratamiento; el DiD espacial con todas las unidades más allá del anillo exterior se reduce exactamente a EF a dos vías, y el ajuste por anillos supera a la estimación ingenua contaminada en un DGP con desbordamiento plantado |
| `unit_root` | 3 | Desentendencia GLS de ERS recupera tendencia y constante analíticamente; identidad de prueba M de Ng–Perron MZt = MZa · MSB |
| `spectral` | 6 | DEP de Welch / espectro cruzado / coherencia vs `scipy.signal`; partición de la unidad de la potencia por banda; coherencia ∈ [0,1] |
| `forecast` | 6 | Forma cerrada del CRPS gaussiano (Gneiting–Raftery); convergencia del estimador insesgado de conjunto; calibración PIT; signo/empate de Diebold–Mariano; retención MCS |
| `vfi` | 5 | Tauchen/Rouwenhorst reproducen los momentos del AR(1); política en forma cerrada de Brock–Mirman; estacionaria de Markov vs autovector izquierdo de scipy; MGE = VFI |
| `dsge` | 6 | Klein = gensys en un modelo conocido; solución en forma cerrada con expectativas a futuro; log-verosimilitud de Kalman vs la verosimilitud analítica del AR(1) |
| `narrative` | 7 | Puntuación léxica de valor conocido sobre texto construido; identidades de monotonía / estandarización del índice |
| `cointegration` | 4 | FM-OLS y DOLS recuperan una β de cointegración plantada; ambos coinciden; DOLS mitiga el sesgo de endogeneidad |
| `spatial` | 12 | I de Moran / C de Geary con sus momentos de Cliff-Ord vs `esda` (PySAL); HAC de Conley con radio 0 = HC0 y = un doble bucle de Bartlett explícito; HAC espacio-temporal de núcleo plano = Driscoll-Kraay; la log-verosimilitud concentrada SAR/SEM en ρ=0 = la log-verosimilitud gaussiana MCO; SDM = SAR sobre el diseño aumentado y SLX = MCO sobre él; los impactos de LeSage-Pace = un `(I−ρW)⁻¹(Iβ+Wθ)` denso por fuerza bruta; el panel espacial en ρ=0 = EF a dos vías; la corrección de Lee-Yu reescala σ² exactamente por T/(T−1); `spatial_lp` sin desbordamiento = `panel_lp` |
| `Trade` | 3 | Tabla OCDE ICIO incluida (OCDE ICIO edición 2023, 2019; países del G20 + resto del mundo, secciones CIIU Rev.4; `load_icio_data()`, construida con `tools/build_icio_isic.py`): la agregación conserva el valor agregado y la producción bruta mundiales del archivo nativo; cada columna industrial productiva cuadra con valor agregado positivo; el equilibrio sin aranceles del modelo calibrado es el año base (precios, salarios y rentas unitarios) |
| `hank` | 5 | Jacobianos Fake-News en espacio de secuencias de 1 y 2 activos con múltiples estados frente a derivadas centradas de transición MIT no lineal y recursión de la Proposición 1 de ABRS; cierre fiscal HANK financiado (`balanced_budget` y `debt_rule`) con vaciado walrasiano de bienes, presupuesto público y bonos; `audit_hank_subspace_determinacy` para reglas de Taylor activas frente a pasivas y detección de deficiencia de rango en la proyección inicial de Schur |
| `dynare` | 5 | Perturbación en Python puro de orden 3 (`pm.load` y `pm.dynare`, `Dynare3rdDR`) frente a derivadas exactas de Taylor de Brock–Mirman y desplazamiento precautorio nulo; tensores analíticos con adelantos múltiples (`+2`) de $\mathbb{E}_t[x_{t+2}^2 + \gamma x_{t+2}^3]$; log-verosimilitud difusa exacta de Schur–Sylvester frente al oráculo desacoplado de Koopman–Durbin; OccBin `.mod` con múltiples restricciones ($2^K$ regímenes) frente a `solve_multiconstraint_occbin`; pesos analíticos de descuento de Wiener–Kolmogorov en `dsge.pac` |
| `hjb` | 5 | HJB implícito upwind de Achdou et al. (2022) frente a la forma cerrada CRRA en tiempo continuo de Merton; conservación de masa unitaria de la KFE adjunta, espacio nulo del generador y marginal de ingreso CTMC en malla no uniforme; condición de frontera de restricción de endeudamiento $s(a_{\min}, e_{\text{bajo}}) = 0$; ordenamiento precautorio de tasas en Aiyagari continuo $r^*(\gamma=3) < r^*(\gamma=1.5) < \rho$ y vaciado agregado $C^* = Y^* - \delta K^*$ |
| `spatial_ge` | 5 | Precios, cuotas comerciales bilaterales y bienestar en forma cerrada de Allen & Arkolakis (2014) en geografía simétrica equidistante; población heterogénea en forma cerrada en el límite de autarquía $L_i^* \propto (\bar{a}_i \bar{A}_i)^{-1/(\alpha+\beta)}$; balance comercial regional walrasiano en coordenadas 2D asimétricas; invariancia base del álgebra de sombreros espacial dinámica de Caliendo–Dvorkin–Parro (2019), bienestar en forma cerrada $\widehat{W} = a^{1/(1-\beta)}$ y vaciado gravitacional por periodo |
| `climate` | 5 | Identidades de partición lineal por tramos, complementariedad y desplazamiento de umbral en CDD/HDD mensuales y anuales; recuperación de respuestas dinámicas en `climate_annual_lp` con EF a dos vías controlando co-choques correlacionados; proporción de amplificación plantada del quintil superior en `climate_mediation_lp`; recuperación de rezagos distribuidos en `monthly_dl` con EF región-mes y año; conservación de masa de carbono en los 3 reservorios de DICE-2016R en pasos de 5 y 10 años |

Cada caso lleva su cita completa en el código (`ValidationCase.citation`),
mostrada en la columna `citation` de `scorecard()`. Las referencias clave incluyen
Lütkepohl (2005), Newey & West (1987), Stock & Yogo (2005), Gneiting & Raftery
(2007), Diebold & Mariano (1995), Brock & Mirman (1972), Rouwenhorst (1995),
Tauchen (1986), Engle (2002), Arellano & Bond (1991), Blundell & Bond (1998),
Windmeijer (2005), Kiefer & Vogelsang (2005), Callaway & Sant'Anna (2021), Sun &
Abraham (2021) y Bańbura, Giannone & Reichlin (2010).

## X-11/ARIMA nativo frente al binario real de X-13ARIMA-SEATS

`puremacro.sa.x11` (nativo, Python puro, seguro para Pyodide) se valida
contra el binario genuino X-13ARIMA-SEATS del Censo (v1.1.57) mediante
goldens congelados: `tools/gen_validation_goldens_sa.py` ejecuta el
binario con la especificación fijada a la configuración nativa v1
(log/nivel por AICC, modelo airline, sin regresores de outliers,
extensión ARIMA de 60 periodos, X-11 con filtro estacional elegido por
MSR) sobre nueve series reales — seis niveles de desempleo LAUS de
condados desde grandes hasta diminutos (Keweenaw MI, ~2k habitantes),
producción industrial sin desestacionalizar y dos agregados
trimestrales — y `tests/test_sa_x11_native.py` exige acuerdo dentro de
tolerancias **medidas y luego congeladas con margen** (re-medidas el
2026-07-22 tras aterrizar la cascada genuina de pesos B17/B20 — pesos
de extremos del irregular de cada etapa formando originales
modificados que alimentan las tendencias de la etapa siguiente, la
estructura que la cadena v1 había condensado): medianas interiores de
0.08–0.83%, máximos interiores por debajo de 0.7% en series macro
suaves y hasta ~7% en los meses de reemplazo de extremos de series de
condados pequeños y salvajes (aproximadamente la MITAD de las brechas
v1), con la selección del filtro estacional coincidiendo con el
binario en todas las series mensuales. Las fuentes de divergencia
restantes quedan documentadas en lugar de ocultas: el binario aplica
filtros asimétricos al inicio de la serie (no usa backcasts dentro de
X-11) donde el motor nativo usa filtros simétricos sobre backcasts, y
detalles residuales del valor de reemplazo en los puntos marcados. El CI nunca ejecuta
el binario — solo los goldens congelados. Eso es lo que promete el
nombre "estilo X-11/ARIMA, validado contra X-13": exactamente lo que
midieron las tolerancias congeladas, ni más ni menos.

## Alcance honesto

Donde no existe una referencia *independiente* sólida, el caso se **omite con una
razón explícita** en lugar de avalarse con una comprobación circular. Ejemplos
documentados: `inference.kleibergen_paap_f` (la implementación devuelve un
estadístico no estándar sin forma cerrada equivalente), las rutinas pesadas de
estimación de `dsge`, el contraste externo de Arellano–Bond frente a los
ejemplos 1, 2 y 4 de `xtabond` de Stata (está en `tests/test_dynpanel/` y sólo
corre cuando hay una copia de `abdata`, a través de `PUREMACRO_ABDATA` o como
`tests/fixtures/abdata.dta` o `.csv`; el archivo son datos de terceros y no se
distribuye con el paquete) y las rutas de LLM y descarga en
vivo de narrative. La galería valida lo que se puede validar de forma
independiente, y lo dice cuando no puede.

## Reverificar

```bash
# rápido y puro: puremacro vs las referencias contratadas
python -m pytest tests/validation/ -q

# guardián de deriva en CI: recalcula las referencias EN VIVO de
# statsmodels/linearmodels/arch y verifica que los goldens sigan siendo fieles
# (requiere el extra dev)
python -m pytest -m reference -q
```

Para ampliar la galería, deja un módulo `cases_<subsistema>.py` que exponga
`CASES: list[ValidationCase]` en `puremacro/validation/`; `run_all()` lo descubre
automáticamente.
