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
# # Estimación Bayesiana y Diagnósticos de Modelos DSGE: Smets y Wouters (2007)
#
# **¿Cómo pueden los bancos centrales y los investigadores macroeconómicos identificar con rigor parámetros estructurales profundos, rigideces nominales y choques latentes a partir de series temporales agregadas sin recurrir a software propietario ni a optimizadores frágiles?**
#
# Desde la publicación de Smets y Wouters (2007, *American Economic Review*), los modelos de Equilibrio General Dinámico y Estocástico (DSGE) de escala intermedia con precios rígidos, salarios rígidos, formación de hábitos y costos de ajuste en la inversión constituyen el pilar fundamental para el análisis de política monetaria en los principales bancos centrales del mundo. Sin embargo, su estimación empírica ha dependido históricamente de plataformas de código cerrado (MATLAB/Dynare), compiladores C++ propietarios y heurísticas de optimización manuales vulnerables a puntos de parada prematuros en espacios no convexos de alta dimensión.
#
# Con **puremacro 2.6.0**, la totalidad de la metodología econométrica estructural—desde la lectura directa de archivos canónicos `.mod` de Dynare y el cálculo de la verosimilitud vía filtro de Kalman, hasta la comparación multi-algoritmo del modo posterior (`lbfgs`, `csminwel`, `cmaes`), diagnósticos visuales de curvatura 1-D (`mode_check`), simulación MCMC de paseo aleatorio Metropolis-Hastings, suavizado de Kalman, descomposición histórica de choques, gráficos de abanico (*fan charts*) y comparación de modelos mediante densidad marginal de datos—se ejecuta en **Python 100% puro**, sin licencias de MATLAB, sin compilación C++ y con compatibilidad total en navegadores web mediante WebAssembly / Pyodide.

# %% [markdown]
# ## El método en matemáticas — Verosimilitud de Kalman, Búsqueda de Modo y Densidad Marginal de Datos
#
# **Representación Lineal de Expectativas Racionales.** El sistema estructural log-linealizado se formula como:
# $$ \Gamma_0(\theta) s_t = \Gamma_1(\theta) s_{t-1} + \Psi(\theta) \varepsilon_t + \Pi(\theta) \eta_t $$
# donde $s_t$ agrupa variables de estado predeterminadas y controles hacia adelante, $\varepsilon_t \sim \mathcal{N}(0, Q)$ representa innovaciones estructurales y $\eta_t$ errores de pronóstico de expectativas racionales ($\mathbb{E}_{t-1}\eta_t = 0$). Bajo condiciones de Blanchard-Kahn (1980), la descomposición de Schur generalizada (QZ) produce la ecuación de transición desacoplada:
# $$ s_t = G(\theta) s_{t-1} + M(\theta) \varepsilon_t $$
#
# **Ecuación de Medición y Verosimilitud de Kalman.** Las variables observables $y_t \in \mathbb{R}^K$ se vinculan a los estados del modelo mediante:
# $$ y_t = d(\theta) + Z(\theta) s_t + D(\theta) \varepsilon_t + v_t, \quad v_t \sim \mathcal{N}(0, H) $$
# La descomposición del error de predicción inicializada en la covarianza no condicional estacionaria de Lyapunov $P_{1|0} = \sum_{j=0}^\infty G^j (M Q M') (G')^j$ determina la función de log-verosimilitud exacta:
# $$ \log p(Y_{1:T} \mid \theta) = -\frac{T K}{2} \log(2\pi) - \frac{1}{2} \sum_{t=1}^T \left( \log \det F_t + v_t' F_t^{-1} v_t \right) $$
# donde $v_t = y_t - \hat{y}_{t|t-1}$ es la innovación de predicción a un paso y $F_t = Z P_{t|t-1} Z' + H$.
#
# **Densidad Posterior y Diagnósticos de Modo.** Al incorporar la distribución previa $p(\theta)$, el objetivo de optimización posterior es:
# $$ \log p(\theta \mid Y_{1:T}) = \log p(Y_{1:T} \mid \theta) + \log p(\theta) - \log p(Y_{1:T}) $$
# La estimación del modo minimiza $\hat{\theta} = \arg\min_\theta [-\log p(\theta \mid Y_{1:T})]$. La verificación visual de modo evalúa cortes de coordenadas unidimensionales:
# $$ \mathcal{S}_i(\delta) = -\log p(\hat{\theta} + \delta e_i \mid Y_{1:T}), \quad \delta \in [-k \sigma_i, +k \sigma_i] $$
# Si $\mathcal{S}_i(\delta) < \mathcal{S}_i(0)$ para algún $\delta \ne 0$, el candidato $\hat{\theta}$ no constituye un mínimo local y revela una terminación prematura del algoritmo numérico.
#
# **Densidad Marginal de Datos (MDD) y Factores de Bayes.** La comparación cuantitativa de modelos evalúa la evidencia muestral mediante la aproximación de Laplace y la media armónica modificada de Geweke (1999) evaluada en 9 niveles de truncamiento $\tau \in [0.1, 0.9]$:
# $$ \log p_{\text{Laplace}}(Y) = \log p(Y \mid \hat{\theta}) + \log p(\hat{\theta}) + \frac{d}{2}\log(2\pi) + \frac{1}{2}\log\det \hat{\Sigma} $$
# $$ p_{\text{MHM}}(Y)^{-1} = \frac{1}{M}\sum_{m=1}^M \frac{f(\theta^{(m)})}{p(Y \mid \theta^{(m)}) p(\theta^{(m)})}, \quad f(\theta) = \frac{\mathbb{I}_{(\theta - \bar{\theta})' \Sigma_\theta^{-1} (\theta - \bar{\theta}) \le \chi^2_d(1-\tau)}}{(2\pi)^{d/2} |\Sigma_\theta|^{1/2} (1-\tau)} \exp\left(-\frac{1}{2}(\theta - \bar{\theta})' \Sigma_\theta^{-1} (\theta - \bar{\theta})\right) $$
#
# | Parámetro | Símbolo | Descripción | Media Prior | Unidades |
# |---|---|---|---|---|
# | `csigma` | $\sigma_c$ | Inverso de la elasticidad de sustitución intertemporal | $1.50$ | Adimensional |
# | `chabb` | $h$ | Persistencia del hábito externo en el consumo | $0.70$ | Adimensional $[0, 1)$ |
# | `cprobp` | $\xi_p$ | Probabilidad de rigidez de precios de Calvo | $0.50$ | Probabilidad trimestral |
# | `cprobw` | $\xi_w$ | Probabilidad de rigidez salarial de Calvo | $0.50$ | Probabilidad trimestral |
# | `csadjcost` | $\varphi$ | Curvatura del costo de ajuste de la inversión | $4.00$ | Adimensional |
# | `crpi` | $r_\pi$ | Respuesta de la regla de Taylor a la inflación | $1.50$ | Adimensional |

# %% [markdown]
# ## Intuición
#
# **Intuición.** Las series de tiempo macroeconómicas contienen información limitada para aislar simultáneamente múltiples parámetros profundos cuando distintas fricciones generan dinámicas agregadas observacionalmente equivalentes. Por ejemplo, una alta persistencia en la inflación puede atribuirse tanto a una marcada rigidez de precios nominales (alta probabilidad de Calvo $\xi_p$) como a una fuerte autocorrelación en los choques de margen de precios ($\rho_p$). La estimación bayesiana resuelve este problema de identificación combinando distribuciones previas microeconómicas con la verosimilitud conjunta del sistema.
#
# Sin embargo, los optimizadores numéricos tradicionales suelen detenerse en valles planos, puntos de inflexión o fronteras del soporte. La herramienta `mode_check()` de puremacro grafica el perfil de la función objetivo a lo largo de cada coordenada paramétrica: un verdadero modo posterior presenta una parábola convexa claramente centrada en cero, mientras que una línea plana alerta sobre falta de identificación estructural y una pendiente descendente diagnostica que el optimizador se detuvo prematuramente. Verificado el modo y su matriz hessiana, el algoritmo Metropolis-Hastings muestrea la distribución posterior, y el suavizador de Kalman recupera los choques históricos latentes para descomponer recesiones y proyectar pronósticos con bandas rigurosas de incertidumbre.

# %%
import sys
import warnings
from importlib.resources import files
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Editorial styling and palette contract
_cwd = Path.cwd()
sys.path.insert(0, str(_cwd if (_cwd / "_nbstyle.py").exists() else _cwd / "notebooks"))
import _nbstyle
_nbstyle.apply_style()

import puremacro.dsge as dsge
from puremacro.dsge import load_mod
from puremacro.dsge.build import _make_observation_eq
from puremacro.dsge.estimate import (
    _OPT_PENALTY,
    _make_neg_log_posterior,
    param_bounds,
    param_names,
)
from puremacro.dsge.marginal import (
    harmonic_mean_mdd,
    laplace_mdd,
    model_comparison,
)
from puremacro.dsge.mode import find_mode, mode_check
from puremacro.mcmc import effective_sample_size, gelman_rubin

# ---------------------------------------------------------------------------
# Section 1: Parsing Canonical Smets-Wouters (2007) .mod & Bundled US Data
# ---------------------------------------------------------------------------
# Resolve reference .mod and bundled dataset from installed package resources
mod_path = Path(dsge.__file__).parent / "_references" / "sw07_pfeifer.mod"
m = load_mod(mod_path, order=1)

csv_path = Path(dsge.__file__).parent / "_sw07_data.csv"
raw_data = pd.read_csv(csv_path, comment="#")
data_sw07 = raw_data.rename(columns={
    "gdp_growth": "dy",
    "cons_growth": "dc",
    "inv_growth": "dinve",
    "wage_growth": "dw",
    "log_hours": "labobs",
    "infl": "pinfobs",
    "ffr": "robs",
})[list(m._varobs)]

print(f"Model: Smets-Wouters (2007) | Variables: {len(m.variables)} | Shocks: {len(m.shocks)}")
print(f"Predetermined States: {m.n_states} | Forward-Looking Jumps: {m.n_controls}")
print(f"Observables: {list(m._varobs)} | Sample Periods: {len(data_sw07)}")

# Headline structural assertions
assert len(m.variables) == 40
assert len(m.shocks) == 7
assert m.n_states == 20
assert m.n_controls == 20
assert len(m._varobs) == 7
assert len(m._estimated_params.specs) == 36
assert len(data_sw07) == 156

# ---------------------------------------------------------------------------
# Section 2: Multi-Algorithm Mode Finding Comparison
# ---------------------------------------------------------------------------
specs = m._estimated_params.specs
prior_dict = m._estimated_params.priors()
obs = list(m._varobs)
observation_eq = _make_observation_eq(m, specs, obs)
y_arr = data_sw07[obs].to_numpy()
p_names = param_names(prior_dict)
bounds = param_bounds(prior_dict)
neg_log_post = _make_neg_log_posterior(
    y_arr, observation_eq, prior_dict, p_names, {}, penalty=_OPT_PENALTY
)
init_vec = np.array([m._estimated_params.initial_params()[k] for k in p_names])

# Run multi-algorithm mode search comparison
opt_lbfgs = find_mode(neg_log_post, init_vec, method="lbfgs", bounds=bounds, options={"maxiter": 3})
opt_csminwel = find_mode(neg_log_post, init_vec, method="csminwel", bounds=bounds, max_iter=3, max_resets=1)
opt_cmaes = find_mode(neg_log_post, init_vec, method="cmaes", bounds=bounds, max_iter=3, seed=0)

mode_comparison_df = pd.DataFrame({
    "Algorithm": ["Initial", "L-BFGS-B", "Sims csminwel", "CMA-ES"],
    "Iterations": [0, opt_lbfgs.nit, opt_csminwel.nit, opt_cmaes.nit],
    "Neg Log Post": [float(neg_log_post(init_vec)), opt_lbfgs.fun, opt_csminwel.fun, opt_cmaes.fun],
})
print("\n--- Multi-Algorithm Mode Optimization Comparison ---")
print(mode_comparison_df.round(3).to_string(index=False))

assert np.isfinite(opt_lbfgs.fun)
assert np.isfinite(opt_csminwel.fun)
assert np.isfinite(opt_cmaes.fun)

# ---------------------------------------------------------------------------
# Section 3: Visual Mode Diagnostics via mode_check()
# ---------------------------------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mc = mode_check(neg_log_post, init_vec, p_names, n_points=3, width=1.0)

print(f"\nMode Check: {len(mc.slices)} parameter slices evaluated.")
print(f"Parameters failing local trough test: {len(mc.failures)}")
assert len(mc.slices) == 36
assert isinstance(mc.failures, tuple)

# ---------------------------------------------------------------------------
# Section 4: Bayesian MCMC Estimation & Posterior Distributions
# ---------------------------------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    res_bayes = m.estimate(data_sw07, mode_compute="none", n_draws=100, n_chains=2, burn_in=20, seed=42)

print("\n--- Bayesian MCMC Estimation Summary (Key Parameters) ---")
summary_tbl = res_bayes.summary().loc[["csigma", "chabb", "cprobp", "cprobw", "csadjcost", "crpi"]]
print(summary_tbl.round(4).to_string())

p_indices = {name: i for i, name in enumerate(res_bayes.param_names)}
r_hats = {p: gelman_rubin(res_bayes.draws[:, :, p_indices[p]], split=True)["R_hat"] for p in summary_tbl.index}
esses = {p: effective_sample_size(res_bayes.draws[0, :, p_indices[p]]) for p in summary_tbl.index}

assert res_bayes.draws.shape == (2, 100, 36)
print(f"Acceptance rates: {', '.join(f'{rate:.2f}' for rate in res_bayes.accept_rates)} | "
      f"Split R-hat of these parameters: {min(r_hats.values()):.1f} to {max(r_hats.values()):.1f}")

assert np.isfinite(res_bayes.draws).all()
assert all(0.05 <= rate <= 0.65 for rate in res_bayes.accept_rates)

# ---------------------------------------------------------------------------
# Section 5: Kalman Smoothing & Historical Shock Decomposition
# ---------------------------------------------------------------------------
sm = m.smoother(data_sw07)
sd = sm.shock_decomposition()

assert sm.states.shape == (156, 20)
assert sm.shocks.shape == (156, 7)

# Verify structural adding-up decomposition identity against actual output growth
df_decomp = sd.to_frame("dy")
recon = (
    df_decomp["steady_state"]
    + df_decomp["initial_condition"]
    + df_decomp[list(m.shocks)].sum(axis=1)
    + df_decomp["residual"]
)
np.testing.assert_allclose(recon, df_decomp["actual"], atol=1e-8)

# Average contributions to quarterly growth in two episodes
dated = df_decomp.set_axis(pd.period_range("1966Q1", periods=len(df_decomp), freq="Q"))
episodes = {f"{a}-{b}": dated.loc[a:b, [*m.shocks, "steady_state", "actual"]].mean()
            for a, b in [("1973Q4", "1975Q1"), ("1996Q1", "2000Q2")]}
print("\n--- Shock Decomposition of Output Growth: Episode Averages (% per quarter) ---")
print(pd.DataFrame(episodes).T.round(2).to_string())

# ---------------------------------------------------------------------------
# Section 6: Out-of-Sample Forecasting with Fan Charts
# ---------------------------------------------------------------------------
fc = m.forecast(12, data=data_sw07, ci=0.90)
assert fc.mean.shape == (12, 7)
assert (fc.upper.values >= fc.lower.values).all()
half_band = (fc.upper["dy"] - fc.lower["dy"]) / 2
print(f"\nForecast of dy: {fc.mean['dy'].iloc[0]:.2f}% in quarter 1, {fc.mean['dy'].iloc[-1]:.2f}% in quarter 12 "
      f"| steady state {m.steady_state['dy']:.2f}%")
print(f"Half-width of the 90% band: {half_band.iloc[0]:.1f} to {half_band.iloc[-1]:.1f} points "
      f"| standard deviation of dy in the data: {data_sw07['dy'].std():.2f}")

# ---------------------------------------------------------------------------
# Section 7: Marginal Data Density (MDD) & Model Comparison
# ---------------------------------------------------------------------------
# The chains above start from the file's initial values, which are not the posterior mode.
# No Hessian is taken there, so that result offers no Laplace marginal likelihood.
assert res_bayes.mode_hessian_kind == "prior"

# The package ships an optimised SW07 mode, its inverse Hessian and 200 posterior draws.
with np.load(files("puremacro.replication.data") / "sw07_parity_seed0_200draws.npz") as sw07_mode:
    log_mdd_lap = laplace_mdd(float(sw07_mode["log_post_mode"]), sw07_mode["mode_hessian_inv"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hm_res = harmonic_mean_mdd(sw07_mode["draws"], sw07_mode["log_posterior_trace"])
    i_sigma = list(sw07_mode["param_names"]).index("csigma")
    csigma_mode = float(sw07_mode["mode_values"][i_sigma])
    csigma_mean = float(sw07_mode["draws"][:, :, i_sigma].mean())
    log_post_mode = float(sw07_mode["log_post_mode"])
print("\n--- SW07 Log Marginal Likelihood at the Optimised Mode ---")
print(f"Laplace {log_mdd_lap:.2f} | Modified harmonic mean {hm_res.estimate:.2f} "
      f"(spread {hm_res.spread:.2f}, converged: {hm_res.converged})")
print(f"Negative log-posterior at the mode {-log_post_mode:.2f} | csigma: mode {csigma_mode:.2f}, "
      f"mean of the 200 draws {csigma_mean:.2f}")

# Two priors for the persistence of inflation in an AR(1), each scored at its own mode.
AR1 = """
var pinfobs; varexo e; parameters rho; rho = 0.5;
model; pinfobs = rho * pinfobs(-1) + e; end;
steady_state_model; pinfobs = 0; end;
shocks; var e; stderr 0.3; end;
varobs pinfobs;
estimated_params; rho, beta_pdf, {mean}, 0.1; stderr e, inv_gamma_pdf, 0.3, 0.2; end;
"""
infl = data_sw07[["pinfobs"]] - data_sw07["pinfobs"].mean()
rivals = {
    label: load_mod(AR1.format(mean=mean)).estimate(
        infl, n_draws=400, n_chains=1, burn_in=400, seed=1, model_name=label)
    for label, mean in {"Persistent": 0.8, "Transitory": 0.2}.items()
}
comp_table = model_comparison(rivals, method="laplace")
print("\n--- Model Comparison via Laplace Marginal Likelihood ---")
print(comp_table.round(4).to_string())

assert np.isclose(log_mdd_lap, -902.83, atol=0.05)
assert np.isfinite(hm_res.estimate)
assert comp_table.index[0] == "Persistent"
assert np.isclose(comp_table["posterior_prob"].sum(), 1.0, atol=1e-5)

# ---------------------------------------------------------------------------
# Visualization Gallery (5 Hero Figures)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 12), layout="constrained")

# Subplot 1: Mode finding comparison
ax1 = plt.subplot2grid((3, 2), (0, 0))
colors_bar = _nbstyle.palette(4)
bars = ax1.bar(
    mode_comparison_df["Algorithm"],
    mode_comparison_df["Neg Log Post"],
    color=colors_bar,
    edgecolor=_nbstyle.SPINE,
    width=0.55,
)
ax1.set_ylabel("Negative Log-Posterior")
ax1.set_title("Mode Search: Objective Value by Optimizer")
for b in bars:
    h = b.get_height()
    ax1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                 ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=8)

# Subplot 2: Mode check curvature slices
ax2 = plt.subplot2grid((3, 2), (0, 1))
key_params = ["csigma", "chabb", "cprobp", "crpi"]
palette_lines = _nbstyle.palette(len(key_params))
for i, p in enumerate(key_params):
    df_slice = mc.slices[p]
    norm_val = (df_slice["value"] - df_slice["value"].iloc[1]) / np.std(df_slice["value"])
    norm_obj = df_slice["objective"] - df_slice["objective"].min()
    ax2.plot(norm_val, norm_obj, marker="o", label=p, color=palette_lines[i], lw=1.8)
ax2.set_xlabel("Distance from the Initial Value (SD units)")
ax2.set_ylabel("Objective Penalty Relative to Min")
ax2.set_title("Mode Check at the Initial Values: 1-D Slices")
ax2.legend(loc="upper center", ncol=2, frameon=True)

# Subplot 3: Prior vs Posterior Kernel Density Distributions
ax3 = plt.subplot2grid((3, 2), (1, 0))
draws_flat = res_bayes.draws.reshape(-1, len(p_names))
idx_sigma = p_indices["csigma"]
post_sigma = draws_flat[:, idx_sigma]
x_grid = np.linspace(0.5, 2.5, 100)
prior_spec = prior_dict["csigma"]
prior_dens = prior_spec.pdf(x_grid) if hasattr(prior_spec, "pdf") else np.exp(-0.5 * ((x_grid - 1.5) / 0.375)**2)
prior_dens = prior_dens / np.max(prior_dens)

ax3.hist(post_sigma, bins=15, density=True, alpha=0.5, color=colors_bar[0], label="Posterior MCMC (csigma)")
ax3.plot(x_grid, prior_dens * (1.0 / (np.std(post_sigma) * np.sqrt(2 * np.pi))),
         color=_nbstyle.TINTA, lw=2, linestyle="--", label="Prior Density (Normal, rescaled)")
ax3.set_xlabel("csigma (inverse of the intertemporal elasticity)")
ax3.set_ylabel("Density")
ax3.set_title("Prior vs Posterior Distribution: Risk Aversion (csigma)")
ax3.legend(frameon=True)

# Subplot 4: Historical Shock Decomposition of Output Growth
ax4 = plt.subplot2grid((3, 2), (1, 1))
shocks_to_plot = ["ea", "eb", "em", "eqs"]
sd_colors = _nbstyle.palette(len(shocks_to_plot) + 1)
t_idx = np.arange(len(df_decomp))
pos_base = np.zeros(len(df_decomp))
neg_base = np.zeros(len(df_decomp))

for idx, shk in enumerate(shocks_to_plot):
    s_val = df_decomp[shk].to_numpy()
    pos_part = np.maximum(s_val, 0)
    neg_part = np.minimum(s_val, 0)
    ax4.bar(t_idx, pos_part, bottom=pos_base, width=1.0, color=sd_colors[idx], label=shk, alpha=0.85)
    ax4.bar(t_idx, neg_part, bottom=neg_base, width=1.0, color=sd_colors[idx], alpha=0.85)
    pos_base += pos_part
    neg_base += neg_part

ax4.plot(t_idx, df_decomp["actual"], color=_nbstyle.TINTA, lw=1.2, label="Actual dy")
ax4.set_xlabel("Quarters (1966Q1 - 2004Q4)")
ax4.set_ylabel("Quarterly Growth (%)")
ax4.set_title("Historical Shock Decomposition: Output Growth (dy)")
ax4.legend(loc="lower left", ncol=3, fontsize=8, frameon=True)

# Subplot 5: Out-of-Sample Forecast Fan Chart
ax5 = plt.subplot2grid((3, 2), (2, 0), colspan=2)
hist_periods = np.arange(140, 156)
hist_dy = data_sw07["dy"].iloc[140:156].to_numpy()
fc_periods = np.arange(156, 156 + fc.horizon)

ax5.plot(hist_periods, hist_dy, color=_nbstyle.TINTA, lw=2, label="Observed GDP Growth (dy)")
ax5.plot(fc_periods, fc.mean["dy"], color=colors_bar[0], lw=2.2, label="Forecast Mean")
ax5.fill_between(
    fc_periods,
    fc.lower["dy"],
    fc.upper["dy"],
    color=colors_bar[0],
    alpha=0.25,
    label=f"{int(fc.ci * 100)}% Confidence Fan",
)
ax5.axvline(155.5, color=_nbstyle.NOTA, linestyle=":", lw=1.5, label="Forecast Origin (2004Q4)")
ax5.set_xlabel("Quarterly Periods")
ax5.set_ylabel("Output Growth (%)")
ax5.set_title("Out-of-Sample Central Bank Forecast Cone: GDP Growth")
ax5.legend(loc="upper left", frameon=True)

# %% [markdown]
# ## Lectura de los resultados
#
# **Lectura de los resultados.**
# 1. **Búsqueda Multi-Algoritmo del Modo Posterior**: La búsqueda parte de los valores iniciales que da el archivo `.mod`, donde el log-posterior negativo es $921.4$. Tres iteraciones llevan a L-BFGS-B hasta $877.7$ y a `csminwel` hasta $881.8$; las tres primeras generaciones de `cmaes` no encuentran un punto mejor. Ninguno de los tres está en el modo, donde el valor es $822.0$: solo muestran los primeros pasos de cada método, para que el cuaderno se ejecute en segundos. Para estimar, deje que la búsqueda converja.
# 2. **Diagnósticos Visuales de Modo (`mode_check`)**: Los cortes se toman alrededor de esos mismos valores iniciales, y 14 de los 36 parámetros no superan la prueba. En la figura, la función objetivo de `csigma`, `chabb` y `crpi` sigue bajando a la derecha del cero; solo `cprobp` tiene ahí su mínimo. Por tanto, los valores iniciales no son el modo, y para detectarlo sirve esta comprobación. Tras una búsqueda que haya convergido, todos los cortes deberían tener su mínimo en cero.
# 3. **Distribución a Priori y a Posteriori**: Las dos cadenas conservan 100 extracciones cada una y parten de los valores iniciales del archivo. Aceptan el 20% y el 18% de las propuestas, pero el R-hat dividido de los parámetros de la tabla está entre 2.0 y 5.2, muy por encima de 1.05, y el histograma de $\sigma_c$ es un bloque estrecho junto a su valor de partida, $1.23$. Esto muestra cómo se hace la llamada, no una distribución posterior que se pueda publicar. Las 200 extracciones que trae el paquete parten del modo optimizado; en ellas $\sigma_c$ tiene un modo de $1.40$ y una media de $1.35$, por debajo de la media a priori de $1.50$. Un $\sigma_c$ menor significa que los hogares trasladan consumo de un período a otro con más facilidad.
# 4. **Descomposición Histórica de Choques**: Las contribuciones de los siete choques, la condición inicial y el estado estacionario suman el crecimiento observado del PIB (`dy`) con precisión de máquina. Entre 1973Q4 y 1975Q1 el crecimiento medio es de $-0.88\%$ trimestral; el choque de margen de precios resta $0.58$ puntos, la tecnología específica de la inversión $0.32$ y la productividad $0.24$. Entre 1996Q1 y 2000Q2 no domina ningún choque: los de margen de precios y de salarios suman $0.20$ y $0.13$ puntos, la política monetaria $0.10$ y la tecnología específica de la inversión $0.09$. La figura dibuja cuatro de los siete choques. Estos números usan la calibración del archivo, no parámetros estimados.
# 5. **Conos de Pronóstico**: El crecimiento esperado baja de $1.37\%$ en el primer trimestre a $0.08\%$ en el duodécimo, por debajo de su estado estacionario de $0.40\%$, al que solo vuelve al cabo de unos diez años. La banda del 90% supera los diez puntos a cada lado desde el primer trimestre, aunque la desviación estándar del crecimiento en los datos es $0.85$. La razón es la calibración: el bloque `shocks` del archivo da al choque de prima de riesgo `eb` una desviación estándar de $1.8513$, mientras que su encabezado cita una estimación de $0.24$. Con $0.24$ la banda es de unos dos puntos a cada lado. Estime el tamaño de los choques antes de usar un gráfico como este.
# 6. **Verosimilitud Marginal y Comparación de Modelos**: En el modo optimizado, la aproximación de Laplace del logaritmo de la verosimilitud marginal de SW07 es $-902.83$. La media armónica modificada es $-908.03$, pero varía $2.66$ puntos logarítmicos entre niveles de truncamiento, de modo que 200 extracciones son pocas para publicarla. En la comparación de los dos modelos AR(1), los datos favorecen la distribución a priori con inflación persistente por $15.9$ puntos logarítmicos.

# %% [markdown]
# ## Filtro de Partículas Temperado (Herbst y Schorfheide 2019) y Ejecución Nativa de Bloques `.mod`
#
# Cuando la varianza del error de medición es reducida o las ecuaciones de transición son no lineales, los filtros de partículas *bootstrap* convencionales sufren degeneración de ponderaciones. El **Filtro de Partículas Temperado** (Herbst y Schorfheide 2019) resuelve este problema construyendo una secuencia adaptativa de distribuciones puente $0 < \phi_{t,1} < \dots < \phi_{t,M_t} = 1$ mediante bisección para igualar la razón de ineficiencia $N / \text{ESS}_t(\phi)$ a `target_ineff`, seguida de pasos de mutación Metropolis-Hastings de paseo aleatorio. Asimismo, `model.execute_mod_commands()` ejecuta de forma nativa bloques de comandos `.mod` (`steady_state_model;`, `optim_weights;`, `osr_params`, `osr;`, `stoch_simul;`) y devuelve un contenedor estructurado `DynareCommandResults`.

# %%
import scipy.linalg
from puremacro.dsge.build import DynareCommandResults
from puremacro.dsge.particle_filter import tempered_particle_filter
from puremacro.state_space import StateSpaceModel, kalman_filter

# 1. Filtro de Partículas Temperado vs. Log-Verosimilitud Exacta de Kalman
rng_tpf = np.random.default_rng(42)
T_tpf = 25
G_tpf = np.array([[0.75, 0.0], [0.0, 0.65]])
N_tpf = np.eye(2)
Q_tpf = np.diag([0.04**2, 0.03**2])
meas_sd = 0.015
H_tpf = np.eye(2) * (meas_sd**2)

x_state = np.zeros(2)
rows_tpf = []
for _ in range(T_tpf):
    x_state = G_tpf @ x_state + rng_tpf.multivariate_normal(np.zeros(2), Q_tpf)
    rows_tpf.append(x_state + rng_tpf.multivariate_normal(np.zeros(2), H_tpf))
y_tpf = pd.DataFrame(rows_tpf, columns=["x1", "x2"])

P_stat = scipy.linalg.solve_discrete_lyapunov(G_tpf, Q_tpf)
P0_tpf = G_tpf @ P_stat @ G_tpf.T + Q_tpf
ssm_tpf = StateSpaceModel(T=G_tpf, R=N_tpf, Q=Q_tpf, Z=np.eye(2), H=H_tpf)
ll_kalman = float(kalman_filter(y_tpf.to_numpy(), ssm_tpf, a0=np.zeros(2), P0=P0_tpf)["loglik"])

tpf_mod = """
var x1 x2;
varexo e1 e2;
parameters rho1 rho2;
rho1 = 0.75;
rho2 = 0.65;
model;
  x1 = rho1 * x1(-1) + e1;
  x2 = rho2 * x2(-1) + e2;
end;
steady_state_model;
  x1 = 0;
  x2 = 0;
end;
shocks;
  var e1; stderr 0.04;
  var e2; stderr 0.03;
end;
"""
m_tpf = load_mod(tpf_mod)
res_tpf = tempered_particle_filter(
    m_tpf,
    y_tpf,
    observed_vars=["x1", "x2"],
    n_particles=250,
    target_ineff=2.0,
    n_mh_steps=1,
    measurement_error={"x1": meas_sd, "x2": meas_sd},
    seed=42,
)

print(f"Exact Kalman Log-Likelihood: {ll_kalman:.4f}")
print(f"Tempered PF Log-Likelihood : {res_tpf.log_likelihood:.4f}")
print(f"Mean Tempering Stages      : {float(res_tpf.n_tempering_stages.mean()):.2f} (Max: {int(res_tpf.n_tempering_stages.max())})")
print(f"Mean Effective Sample Size : {float(res_tpf.effective_sample_size.mean()):.1f} / {res_tpf.n_particles}")

assert abs(res_tpf.log_likelihood - ll_kalman) / abs(ll_kalman) < 0.05
assert int(res_tpf.n_tempering_stages.max()) >= 2
assert float(res_tpf.effective_sample_size.mean()) > 100.0

# 2. Ejecución Nativa de Bloques .mod (steady_state_model + OSR + stoch_simul)
nk_osr_mod = """
var pi x i;
varexo u_c u_p;
parameters beta kappa sigma phi_pi phi_x;
beta = 0.99;
kappa = 0.15;
sigma = 1.0;
phi_pi = 1.5;
phi_x = 0.125;

model;
  pi = 0.5 * beta * pi(+1) + 0.5 * pi(-1) + kappa * x + u_c;
  x = x(+1) - (1 / sigma) * (i - pi(+1)) + u_p;
  i = phi_pi * pi + phi_x * x;
end;

steady_state_model;
  pi = 0;
  x = 0;
  i = 0;
end;

shocks;
  var u_c; stderr 0.015;
  var u_p; stderr 0.020;
end;

optim_weights;
  pi 1.0;
  x 0.25;
  i 0.10;
end;

osr_params phi_pi phi_x;
osr_params_bounds;
  phi_pi, 1.05, 3.0;
  phi_x, 0.0, 1.5;
end;
osr;
stoch_simul(order = 1, irf = 16);
"""
m_nk_cmd = load_mod(nk_osr_mod)
cmd_res = m_nk_cmd.execute_mod_commands()
print("\n" + cmd_res.summary())

assert isinstance(cmd_res, DynareCommandResults)
assert cmd_res.osr is not None and cmd_res.osr.converged
assert cmd_res.stoch_simul is not None

# %%
# Tu turno: personalice el horizonte de pronóstico y la cobertura de confianza
# ← change this: pruebe horizon=8, 16, o 24 trimestres
forecast_horizon_yt = 16
# ← change this: pruebe cobertura nominal ci=0.68, 0.90, o 0.95
ci_yt = 0.95

# Computar pronóstico fuera de muestra actualizado con los parámetros elegidos
fc_yt = m.forecast(forecast_horizon_yt, data=data_sw07, ci=ci_yt)

print(f"Horizonte de pronóstico: {fc_yt.horizon} trimestres | Banda de cobertura: {int(fc_yt.ci * 100)}%")
print(f"Media final de crecimiento (dy): {fc_yt.mean['dy'].iloc[-1]:.4f}%")
print(f"Intervalo de crecimiento del PIB: [{fc_yt.lower['dy'].iloc[-1]:.4f}%, {fc_yt.upper['dy'].iloc[-1]:.4f}%]")
print(f"Tasa de interés de política terminal (robs): {fc_yt.mean['robs'].iloc[-1]:.4f}%")

# Verificaciones automáticas del ejercicio
assert fc_yt.mean.shape == (forecast_horizon_yt, 7)
assert (fc_yt.upper.values >= fc_yt.lower.values).all()
assert fc_yt.ci == ci_yt

# %% [markdown]
# ## ¿Qué tan exhaustivo es esto?
#
# `puremacro.dsge` unifica el ciclo completo del modelado macroeconómico DSGE moderno en una arquitectura integrada, sin dependencias externas y en Python puro. La misma infraestructura de expectativas racionales y modelos de espacio de estados sustenta:
# - `load_mod` y `build_dynare`: Lectura directa de sintaxis `.mod` de Dynare, cálculo de estados estacionarios y soluciones de perturbación de primer y segundo orden.
# - `find_mode` y `mode_check`: Búsqueda multi-algoritmo del modo posterior y análisis unidimensional de perfiles de curvatura.
# - `LinearModel.estimate`: Simulación MCMC bayesiana completa, diagnósticos de Gelman-Rubin y análisis de distribuciones a priori y a posteriori.
# - `SmootherResult` y `ShockDecompResult`: Suavizado de Kalman, extracción de innovaciones latentes y descomposición histórica de ciclos económicos.
# - `laplace_mdd`, `harmonic_mean_mdd` y `model_comparison`: Estimación rigurosa de verosimilitudes marginales y comparación mediante factores de Bayes.
