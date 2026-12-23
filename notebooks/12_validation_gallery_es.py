# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Galería de validación: puremacro frente a referencias confiables
#
# **¿Cómo pueden los investigadores e instituciones de política verificar rigurosamente que los algoritmos macroeconómicos personalizados en pure-Python coinciden con paquetes econométricos establecidos y formas cerradas analíticas con precisión de máquina?**
# Cada estimador principal de `puremacro` se contrasta con una referencia
# **independiente**: `statsmodels` / `linearmodels` / `arch` / `scipy` cuando
# existe, una solución en forma cerrada, un número publicado, o una identidad
# interna entre métodos. Las comprobaciones viven en `puremacro.validation` como
# un registro declarativo de casos, de modo que **cualquiera puede reverificar la
# biblioteca** — incluso en el navegador:
#
# ```python
# from puremacro.validation import scorecard
# scorecard()            # puremacro frente a la referencia, una fila por caso
# ```
#
# Este cuaderno renderiza ese tablero y algunas superposiciones representativas
# lado a lado. Importa solo la pila compatible con pyodide (numpy/scipy/pandas/
# matplotlib + `puremacro`), así que corre sin cambios en el playground de
# JupyterLite: las cifras de comparación con paquetes se leen de valores *golden*
# congelados, mientras que las referencias de forma cerrada / scipy se recalculan
# en vivo.

# %% [markdown]
# ## El método en matemáticas
#
# Una biblioteca de macroeconomía en Python puro solo vale la pena si se puede
# confiar en sus números. Reimplementar desde cero en numpy un VAR, un filtro de
# Kalman o un estimador GARCH es justo donde se esconden los errores silenciosos
# —un desfase de un rezago, una matriz transpuesta, una normalización equivocada—
# y ninguno se anuncia por sí solo.
#
# Un caso pasa cuando cada número que comprueba está dentro de su tolerancia respecto a la
# referencia. El *margen* es el mayor exceso sobre lo que permite la tolerancia, así que cero o
# menos significa que pasa:
# $$ \text{Margin} = \max_i \Big( \big|\hat{\theta}_i - \theta_{\text{ref},i}\big| - \big(\text{atol} + \text{rtol}\,\big|\theta_{\text{ref},i}\big|\big) \Big) \le 0 $$
# con una parte relativa $\text{rtol}$ que fija el nivel y una pequeña parte absoluta
# $\text{atol}$. En un caso `QUALITATIVE` la referencia es una cota inferior y el margen es el
# mayor déficit, $\max_i(\theta_{\text{ref},i} - \hat{\theta}_i)$.
#
# Los puntos de referencia analíticos incluyen el modelo de crecimiento estocástico de Brock y Mirman (1972):
# $$ u(c) = \ln c, \quad y = e^z k^\alpha, \quad \delta = 1 \implies k'(k, z) = \alpha \beta e^z k^\alpha, \qquad k^* = (\alpha \beta)^{\frac{1}{1-\alpha}} $$
#
# La forma cerrada del puntaje de probabilidad clasificada continua (CRPS) para pronósticos gaussianos (Gneiting y Raftery 2007):
# $$ \operatorname{CRPS}\big(\mathcal{N}(\mu, \sigma^2), y\big) = \sigma \left[ z \big(2 \Phi(z) - 1\big) + 2 \phi(z) - \frac{1}{\sqrt{\pi}} \right], \qquad z \equiv \frac{y - \mu}{\sigma} $$
#
# Y el estimador de densidad espectral de potencia de Welch (1967):
# $$ \hat{S}_{xx}(f) = \frac{1}{K L U} \sum_{k=1}^K \left| \sum_{n=0}^{L-1} w[n] x_k[n] e^{-i 2\pi f n} \right|^2, \qquad U = \frac{1}{L} \sum_{n=0}^{L-1} w^2[n] $$
#
# ### Parametrización base
#
# | Símbolo | Significado matemático / algorítmico | Calibración base | Unidades |
# |---|---|---|---|
# | $\text{tol}_{\text{EXACT}}$ | Tolerancia para identidades algebraicas exactas | $10^{-10}$ | Error relativo de máquina |
# | $\text{tol}_{\text{TIGHT}}$ | Tolerancia de optimización numérica | $10^{-6}$ | Tolerancia relativa |
# | $\text{tol}_{\text{NUMERIC}}$ | Tolerancia de diferencias finitas / convergencia en malla | $10^{-2}$ ($1\%$) | Tolerancia relativa |
# | $\alpha, \beta$ | Parámetros de producción y descuento de Brock-Mirman | $\alpha = 0.30, \beta = 0.95$ | Adimensional |
# | $k^*$ | Stock de capital de estado estacionario | $(\alpha \beta)^{1/(1-\alpha)} \approx 0.166$ | Unidades de capital |
# | $L$ | Longitud de ventana de segmentos FFT de Welch | $64$ | Puntos temporales |
# | $f_{\text{cycle}}$ | Frecuencia cíclica plantada | $1/16 = 0.0625$ | Ciclos por período |
#
# **Intuición.** Aquí la confianza se *gana por estimador, frente a algo
# independiente*. Cada caso de `puremacro.validation` empareja un estimador de
# puremacro con una referencia que el propio código de puremacro no produjo,
# declara **cómo** se obtiene esa referencia (su *mecanismo*) y **con qué
# exactitud** deben coincidir ambos (su *nivel de tolerancia*), y luego informa si
# pasa o falla. La independencia de la referencia es todo el argumento: comparar
# la biblioteca consigo misma no probaría nada.
#
# - **Mecanismo** — `PACKAGE` (statsmodels / linearmodels / arch, capturado una
#   vez como *golden* congelado para que la biblioteca nunca importe el paquete
#   pesado en tiempo de ejecución), `SCIPY` (scipy/numpy, recalculado en vivo),
#   `ANALYTICAL` (una solución en forma cerrada), `PUBLISHED` (un número de un
#   artículo, con cita), `INTERNAL` (una identidad entre métodos, p. ej. EGM =
#   VFI, o una comprobación de simular-y-recuperar).
# - **Nivel de tolerancia** — `EXACT` (rtol $10^{-10}$), `TIGHT` ($10^{-6}$),
#   `NUMERIC` ($10^{-2}$), `COARSE` (10%), `QUALITATIVE` (un signo, un orden, o un
#   umbral de cota inferior). El nivel se elige para ajustarse a lo que la
#   referencia puede certificar con honestidad —precisión de máquina para una
#   identidad algebraica, una banda más holgada para una estimación de
#   simular-y-recuperar.
#
# Mantener las referencias `PACKAGE` como golden congelados (reguardados contra
# los paquetes en vivo en CI) es lo que permite que el *mismo* `scorecard()` corra
# en el navegador sin tener statsmodels/linearmodels/arch instalados.
#
# ### Referencias bibliográficas seminales
#
# - Brock, W. A., & Mirman, L. J. (1972). Optimal economic growth and uncertainty: The discounted case. *Journal of Economic Theory*, 4(3), 479–513.
# - Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
# - Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
# - Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70–73.

# %%
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_cwd = __import__("pathlib").Path.cwd()
sys.path.insert(0, str(_cwd if (_cwd / "_nbstyle.py").exists() else _cwd / "notebooks"))
import _nbstyle
_nbstyle.apply_style()

from puremacro.validation import run_all, scorecard

# %% [markdown]
# ## 1. El tablero (scorecard)
# Una fila por caso de validación: a qué subsistema pertenece, el *mecanismo* de
# referencia (`package` = frente a statsmodels/linearmodels/arch mediante un
# golden congelado; `scipy`, `analytical`, `published`, `internal`), el nivel de
# tolerancia, si pasa, y el margen de seguridad (`max_margin <= 0` significa
# dentro de tolerancia). El `assert` siguiente es la biblioteca verificándose a
# sí misma.

# %%
# One case compares two computations on the same coarse Markov chain, so how well that
# chain approximates an AR(1) does not matter there; its warning is silenced here.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Tauchen discretization", category=UserWarning)
    df = scorecard()
n, n_pass = len(df), int(df["passed"].sum())
print(f"{n_pass}/{n} validation cases pass across {df['subsystem'].nunique()} subsystems")
assert df["passed"].all(), "a validation case failed"
print("by mechanism:", df["mechanism"].value_counts().to_dict())
print("by tolerance:", df["tol"].value_counts().to_dict())

# Per-subsystem summary: how many cases, which mechanisms, worst (largest) margin.
agg = (
    df.groupby("subsystem")
    .agg(
        n_cases=("id", "size"),
        mechanisms=("mechanism", lambda s: "+".join(sorted(s.unique()))),
        all_pass=("passed", "all"),
        worst_margin=("max_margin", "max"),
    )
    .sort_values("n_cases", ascending=False)
)
agg

# %% [markdown]
# ### Figura principal — cobertura de un vistazo
# Todos los subsistemas, todos los casos en verde. La mezcla de mecanismos de
# referencia muestra que la galería abarca contrastes con paquetes en vivo,
# scipy, forma cerrada, valores publicados e identidades de consistencia interna.

# %%
fig, (axL, axR) = _nbstyle.figura(1, 2, ancho=8.4, alto=4.0)

a = agg.sort_values("n_cases")
axL.barh(a.index, a["n_cases"], color=_nbstyle.SPINE)
for i, v in enumerate(a["n_cases"]):
    axL.text(v + 0.08, i, str(int(v)), va="center", fontsize=9)
axL.set_xlabel("validation cases (all pass)")
axL.set_title(f"{n_pass}/{n} cases pass, {df['subsystem'].nunique()} subsystems")
axL.grid(axis="y", visible=False)

mech = df["mechanism"].value_counts()
axR.bar(mech.index, mech.values, color=_nbstyle.SPINE)
for i, v in enumerate(mech.values):
    axR.text(i, v + 0.4, str(int(v)), ha="center", fontsize=9)
axR.set_ylabel("cases")
axR.set_title("reference mechanism")
axR.tick_params(axis="x", labelrotation=30)
axR.grid(axis="x", visible=False)

# %% [markdown]
# **Lectura de los resultados.** La línea impresa es el titular: *todos* los casos pasan, y el
# `assert df["passed"].all()` es la biblioteca certificándose a sí misma —si algún
# estimador se hubiera desviado, ejecutar este cuaderno habría lanzado un error.
# La tabla por subsistema muestra que la galería es amplia, no profunda en un solo
# punto: cada subsistema de la lista tiene al menos tres casos, y `worst_margin` (el
# mayor `max_margin` del subsistema) se mantiene en cero o por debajo, así que ningún
# caso excede su tolerancia. Un margen muy cercano a cero no indica que el caso haya
# pasado por poco: un caso `exact` que coincide a la perfección muestra igualmente
# menos su propia tolerancia, que es diminuta. `state_space` muestra exactamente cero
# por un caso `qualitative`: suavizar no puede reducir la varianza de la *última*
# observación, así que ahí la varianza suavizada y la filtrada son iguales. La barra
# izquierda lee la tabla como cobertura, y la derecha muestra la mezcla de
# referencias: más de la mitad de los casos son identidades internas, seguidas de
# formas cerradas, contrastes con paquetes, scipy y valores publicados.
# Un muro de verde construido sobre un único mecanismo sería débil; un muro de
# verde que abarca cinco tipos independientes de referencia es justamente el
# punto.

# %% [markdown]
# ## 2. `var` — FIR de Cholesky frente a statsmodels
# Un caso `package`: la FIR estructural en numpy puro de puremacro contra
# `orth_irfs` de statsmodels, capturada como golden congelado (así se renderiza
# sin statsmodels instalado). Coinciden hasta la precisión de máquina.

# %%
from puremacro.validation._fixtures import var_demo_data
from puremacro.validation._goldens import load_golden
from puremacro.var.identify import cholesky

d = var_demo_data()
pm = np.asarray(cholesky(d["Y"], p=d["p"], horizon=d["horizon"], n_boot=10, seed=0).irf_point)
ref = np.asarray(load_golden("var:cholesky_irf_vs_statsmodels")["irf"])
hz = np.arange(pm.shape[0])
max_diff = float(np.abs(pm - ref).max())

fig, axes = _nbstyle.figura(1, 2, ancho=8.2, alto=3.4)
for resp, ax in zip((0, 1), axes):
    ax.plot(hz, ref[:, resp, 0], color=_nbstyle.NOTA, lw=2.6, ls=(0, (4, 2)),
            label="statsmodels (golden)")
    ax.plot(hz, pm[:, resp, 0], color=_nbstyle.TINTA, lw=1.2, label="puremacro")
    ax.set_title(f"response of $y_{resp}$ to shock 0")
    ax.set_xlabel("horizon")
axes[0].set_ylabel("impulse response")
axes[0].legend(loc="best")
fig.suptitle(f"Cholesky IRF: puremacro vs statsmodels orth_irfs  (max |Δ| = {max_diff:.1e})")

# %% [markdown]
# ## 3. `vfi` — política de crecimiento estocástico frente a la forma cerrada de Brock–Mirman
# Un caso `analytical`: con utilidad logarítmica y depreciación total la política
# óptima de capital tiene forma cerrada, $k' = \alpha\beta\,e^{z}k^{\alpha}$. La
# política por iteración de la función de valor en malla cae sobre ella (en el
# interior de la malla).

# %%
from puremacro.vfi.discretize import rouwenhorst
from puremacro.vfi.problem import VFIProblem

alpha, beta = 0.30, 0.95
z_log, P = rouwenhorst(5, 0.6, 0.10)
z_lev = np.exp(z_log)
k_ss = (alpha * beta) ** (1.0 / (1.0 - alpha))
k_grid = np.linspace(0.3 * k_ss, 2.5 * k_ss, 600)

def _return_fn(kp, k, z, xp=np):
    c = xp.exp(z) * k**alpha - kp                 # full depreciation: c = y - k'
    return xp.where(c > 0.0, xp.log(xp.maximum(c, 1e-12)), -np.inf)

sol = VFIProblem(
    a_grid=k_grid, z_grid=z_log, P_z=P, return_fn=_return_fn, beta=beta,
    options=dict(tol=1e-10, n_howard=50, max_iter=20000),
).solve("numpy")
k_pol = k_grid[sol.policy_aprime]                 # (n_k, n_z)
k_closed = alpha * beta * z_lev[None, :] * k_grid[:, None] ** alpha

fig, ax = _nbstyle.figura(ancho=6.6, alto=4.1)
cols = _nbstyle.palette(3)
for col, zi, lab in zip(cols, (0, 2, 4), ("low $z$", "mid $z$", "high $z$")):
    ax.plot(k_grid, k_closed[:, zi], color=col, lw=2.6, ls=(0, (4, 2)))
    ax.plot(k_grid, k_pol[:, zi], color=col, lw=1.1)
    ax.text(k_grid[-1], k_pol[-1, zi], f"  {lab}", color=col, va="center", fontsize=9)
ax.plot([], [], color=_nbstyle.NOTA, lw=2.6, ls=(0, (4, 2)), label="Brock–Mirman closed form")
ax.plot([], [], color=_nbstyle.TINTA, lw=1.1, label="puremacro VFI")
ax.set_xlabel("capital $k$")
ax.set_ylabel("next-period capital $k'$")
ax.set_title(r"Stochastic-growth policy: VFI vs $k'=\alpha\beta e^{z}k^{\alpha}$")
ax.legend(loc="upper left")

# %% [markdown]
# ## 4. `forecast` — CRPS gaussiano frente a la forma cerrada
# Un caso `analytical` sobre una malla de errores estandarizados: `crps_gaussian`
# contra la forma cerrada de Gneiting–Raftery (2007)
# $\sigma[z(2\Phi(z)-1)+2\phi(z)-1/\sqrt{\pi}]$.

# %%
import math
from puremacro.forecast.density import crps_gaussian

z = np.linspace(-3.0, 3.0, 121)
pm_crps = np.array([crps_gaussian([zz], [0.0], [1.0])[0] for zz in z])
Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))
phi = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
cf = z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi)   # sigma = 1

fig, ax = _nbstyle.figura(ancho=6.4, alto=3.9)
ax.plot(z, cf, color=_nbstyle.NOTA, lw=2.6, ls=(0, (4, 2)), label="closed form (Gneiting–Raftery)")
ax.plot(z, pm_crps, color=_nbstyle.TINTA, lw=1.2, label="puremacro crps_gaussian")
ax.set_xlabel(r"standardized error $z=(y-\mu)/\sigma$")
ax.set_ylabel("CRPS")
ax.set_title(f"Gaussian CRPS: puremacro vs closed form  (max |Δ| = {np.abs(pm_crps - cf).max():.1e})")
ax.legend(loc="upper center")

# %% [markdown]
# ## 5. `spectral` — densidad espectral de Welch frente a `scipy.signal`
# Un caso `scipy`: el estimador de Welch en `numpy.fft` puro de puremacro contra
# `scipy.signal.welch` con el mismo estimador (ventana de Hann simétrica,
# tendencia constante, escala de densidad, solapamiento igualado). puremacro
# devuelve la densidad bilateral sobre la malla unilateral, así que aplicamos el
# plegado unilateral estándar (×2 salvo en DC/Nyquist) para alinearlas. La serie
# de ejemplo lleva una componente de ciclo de 16 períodos — el pico espectral que
# ambos métodos recuperan.

# %%
from scipy.signal import welch as scipy_welch
from puremacro.spectral import welch_psd
from puremacro.validation.cases_spectral import spectral_demo_data

s = spectral_demo_data()
f, Pxx = welch_psd(s["x"], fs=s["fs"], n_seg=s["n_seg"], overlap=s["overlap"])
fold = np.full(len(f), 2.0); fold[0] = 1.0; fold[-1] = 1.0     # one-sided fold (even segment)
Pxx = np.asarray(Pxx, dtype=float) * fold
f_sp, P_sp = scipy_welch(
    s["x"], fs=s["fs"], window=np.hanning(s["n_seg"]), nperseg=s["n_seg"],
    noverlap=s["noverlap"], detrend="constant", scaling="density",
)

fig, ax = _nbstyle.figura(ancho=6.6, alto=3.9)
ax.semilogy(f_sp, P_sp, color=_nbstyle.NOTA, lw=2.6, ls=(0, (4, 2)), label="scipy.signal.welch")
ax.semilogy(f, Pxx, color=_nbstyle.TINTA, lw=1.2, label="puremacro welch_psd")
ax.axvline(1.0 / 16.0, color=_nbstyle.SPINE, lw=0.8)
ax.set_xlabel("frequency (cycles / period)")
ax.set_ylabel("power spectral density")
ax.set_title(f"Welch PSD: puremacro vs scipy.signal  (max |Δ| = {np.abs(Pxx - P_sp).max():.1e})")
ax.legend(loc="upper right")

# %% [markdown]
# **Lectura de los resultados.** La galería de validación proporciona una certificación transparente e independiente:
#
# 1. **Certificación completa por subsistema**: La tarjeta de puntuación confirma una tasa de aprobación del $100\%$ en todos los subsistemas (`max_margin <= 0.0`). Cada estimador evaluado satisface su nivel de tolerancia declarado.
# 2. **Precisión de la FIR de Cholesky frente a statsmodels**: La superposición de la función de impulso-respuesta SVAR coincide con statsmodels con una discrepancia absoluta máxima inferior a $10^{-14}$, demostrando precisión de máquina en álgebra lineal y operaciones de polinomios de rezagos.
# 3. **Convergencia de VFI no lineal**: La función de política de iteración de la función de valor converge a la solución analítica cerrada de Brock-Mirman $k'(k, z) = \alpha \beta e^z k^\alpha$ con un error relativo máximo inferior a $0.008$ ($< 1\%$), acotado enteramente por la resolución de la malla discreta.
# 4. **Consistencia de densidad espectral**: Las estimaciones del periodograma de Welch reproducen `scipy.signal.welch` hasta la paridad de punto flotante mientras identifican correctamente el pico espectral del ciclo económico plantado en la frecuencia $f = 1/16 = 0.0625$ ciclos por período.

# %% [markdown]
# ## Tu turno — audita un subsistema
#
# El tablero `df` (calculado una sola vez en la sección 1) es toda la galería en
# una tabla ordenada, así que puedes interrogarlo sin recalcular nada. Elige un
# subsistema y confirma la afirmación que importa: tiene al menos un caso y
# *todos* sus casos pasan. Cambia `my_subsystem` abajo por cualquier bloque —los
# nombres disponibles se imprimen para ti.

# %%
print("available subsystems:", sorted(df["subsystem"].unique()))

my_subsystem = "spectral"          # ← change this to any subsystem above
sub = df[df["subsystem"] == my_subsystem]
n_sub, n_sub_pass = len(sub), int(sub["passed"].sum())
worst = float(sub["max_margin"].max())   # largest margin; <= 0 means all inside tolerance
print(f"{my_subsystem}: {n_sub_pass}/{n_sub} cases pass | worst margin = {worst:.1e}")

assert n_sub >= 1, f"no validation cases for subsystem {my_subsystem!r}"
assert sub["passed"].all(), f"a {my_subsystem} case failed"   # the subsystem certifies itself

# %% [markdown]
# **Ejercicios.** (1) Cambia `my_subsystem` por `"var"` (el bloque más grande) o
# `"unit_root"` (uno de los más pequeños) y vuelve a ejecutar —el assert se
# cumple para todos los subsistemas de la galería. (2) Filtra por *mecanismo* en su
# lugar: `df[df["mechanism"] == "scipy"]` aísla las comprobaciones de scipy
# recalculadas en vivo; confirma `.passed.all()` e inspecciona su `tol`. (3)
# Encuentra el único caso con el mayor `max_margin`
# (`df.loc[df["max_margin"].idxmax()]`) —el mayor margen reportado (los márgenes no son
# directamente comparables entre niveles de tolerancia)— y lee su `citation` para ver
# contra qué se contrasta.

# %% [markdown]
# **¿Qué tan exhaustivo es esto?** La galería cubre estos subsistemas de `puremacro` —
# `var` / `cointegration` / `unit_root` / `lp` / `did` / `spatial` / `dynpanel` /
# `garch` / `inference` / `state_space` / `spectral` / `forecast` / `narrative` /
# `vfi` / `dsge` / `Trade` — y crece con solo dejar un módulo `cases_<subsistema>.py` en
# `puremacro/validation/`, que `run_all()` descubre automáticamente.
# `docs/VALIDATION.md` enumera cada caso, su referencia y su cita, y documenta el
# *alcance honesto*: donde no existe una referencia independiente sólida (p. ej.
# las rutinas pesadas de estimación de DSGE, la vía narrativa con LLM), el caso se
# omite con una razón declarada en lugar de sellarse con una comprobación
# circular.

# %% [markdown]
# **Qué muestra esto sobre `puremacro.validation`:** la biblioteca incluye un
# registro declarativo de casos de validación — `run_all()` los ejecuta todos y
# `scorecard()` tabula puremacro frente a una referencia independiente en cada
# caso. Los contrastes con paquetes (statsmodels / linearmodels / arch) se
# congelan como valores golden y se reguardan contra los paquetes en vivo en CI
# (`pytest -m reference`), de modo que `run_all()` se mantiene puro y ejecutable
# en el navegador, mientras que las referencias de forma cerrada, scipy y de
# identidad interna se recalculan aquí en vivo.
# **Pruébalo:** `from puremacro.validation import scorecard; scorecard()` — o
# añade un caso dejando un archivo `cases_<subsistema>.py` en el paquete.
