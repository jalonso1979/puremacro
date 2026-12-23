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
# # Computational Foundations of puremacro: Exact Analytic Gradients, High-Dimensional MCMC, and Heterogeneous-Agent Aggregation
#
# **How do modern computational algorithms solve high-dimensional general equilibrium macro models without the curse of dimensionality, and how does exact analytic differentiation bridge microeconomic heterogeneity to aggregate business cycle dynamics?**
#
# `puremacro 3.0.0` represents a transformative generational leap for macroeconomic computing
# in Python. While the 2.x release cycle brought `puremacro` to **complete operational parity with Dynare**
# (encompassing full `.mod` parsing, 2nd- and 3rd-order pruned perturbation, extended path simulation,
# OccBin multi-regime filtering, and automated identification analysis), version 3.0.0 pivots from
# *emulating legacy toolchains* to *surpassing them*.
#
# Macroeconomic models have increasingly diverged into two disparate domains: representative-agent DSGE
# models solved via perturbation and estimated on aggregate time series, versus heterogeneous-agent (HANK)
# models solved via continuous value function iteration and matching cross-sectional wealth distributions.
# Historically, estimating DSGE models via Bayesian methods suffered from severe computational bottlenecks
# because evaluating the log-likelihood gradient $\nabla_\theta \ln L$ required two-sided numerical finite
# differences, scaling as $\mathcal{O}(2K)$ Kalman sweeps per optimization step and suffering catastrophic
# cancellation near unit-root boundaries. At the same time, heterogeneous-agent models could not be embedded
# inside DSGE estimation due to the curse of dimensionality in aggregate state distributions.
# `puremacro 3.0` resolves both frontiers: it introduces exact, single-pass analytic score vectors via
# generalized Sylvester equations and couples micro distributions to aggregate DSGE models via sequence-space
# Fake-News Jacobians.
#
# All three pillars run in **100% pure Python** under the strict **Pyodide four-package contract**
# (`numpy`, `scipy`, `pandas`, `matplotlib`), requiring zero C/Fortran compilers and enabling seamless
# execution in browsers, JupyterLite, iPads, and cloud notebooks.
#
# ## The method in math: structural perturbation, exact scores, and sequence-space Jacobians
#
# The notebook develops the three foundational pillars of the `puremacro` computational engine:
#
# 1. **First-Order Perturbation & Matrix Riccati Equation:**
# Around the deterministic steady state, a dynamic stochastic general equilibrium model is represented by the quadratic matrix Riccati equation for state transition $G(\theta)$:
# $$ \mathcal{F}(G; \theta) \equiv A_+(\theta) G(\theta)^2 + A_0(\theta) G(\theta) + A_-(\theta) = 0 $$
# where $A_+, A_0, A_- \in \mathbb{R}^{N \times N}$ are Jacobians with respect to forward, contemporaneous, and lagged variables.
#
# 2. **Exact Analytic Score via Generalized Sylvester Equations:**
# Differentiating with respect to structural parameter $\theta_j$ yields the generalized Sylvester matrix equation:
# $$ \hat{A} \frac{\partial G}{\partial \theta_j} + B \frac{\partial G}{\partial \theta_j} C = D_j $$
# where $\hat{A} = A_0 + A_+ G$, $B = A_+$, $C = G$, and $D_j = -\left[ \frac{\partial A_+}{\partial \theta_j} G^2 + \frac{\partial A_0}{\partial \theta_j} G + \frac{\partial A_-}{\partial \theta_j} \right]$. Solved via complex Schur triangular back-substitution in $\mathcal{O}(N^3)$, eliminating numerical truncation error.
#
# 3. **Prediction Error Decomposition Likelihood & Sequence-Space Jacobians:**
# Evaluating the sample log-likelihood over sample length $T$ with observation vector $y_t$:
# $$ \ln p(\mathcal{Y}_T \mid \theta) = -\frac{T n_y}{2}\ln(2\pi) - \frac{1}{2}\sum_{t=1}^T \ln |F_t| - \frac{1}{2}\sum_{t=1}^T v_t' F_t^{-1} v_t $$
# Coupled with microeconomic wealth distributions $\mu^*(a)$ via the sequence-space Jacobian $\mathcal{J}_{C, r} = \frac{\partial \mathbf{C}}{\partial \mathbf{r}}$.
#
# ### Baseline Parameterization
#
# | Symbol | Parameter Name | Economic Meaning | Value | Used in |
# |---|---|---|---|---|
# | $\beta$ | Subjective discount factor | Household rate of time preference, quarterly | $0.990$; $0.985$ | Sections 1 and 2; Section 3 |
# | $\sigma$ | Risk aversion curvature | Inverse elasticity of intertemporal substitution | $1.0$; prior mean $1.0$, s.d. $0.25$ | Section 1; estimated in Section 2 |
# | $\gamma$ | Risk aversion of HANK households | Inverse elasticity of intertemporal substitution | $1.0$ | Section 3 |
# | $\rho_a$ | TFP persistence | Autoregressive coefficient of technology shock | $0.8$ | Sections 1 and 2 |
# | $\sigma_a$ | Technology innovation volatility | Standard deviation of structural TFP innovation | $0.2$ | Section 1 |
# | $r_{ss}$ | Steady-state real rate | Real interest rate at rest, per quarter | $0.010$ | Section 3 |
# | $\phi_\pi$ | Taylor rule inflation response | Monetary authority reaction to inflation deviations | $1.5$ | Section 3 |
# | $\kappa$ | Phillips curve slope | Response of inflation to output | $0.1$ | Section 3 |
# | $T$ | Sample history length | Number of quarterly observation periods | $40$; $25$ | Section 1; Section 2 |
#
# **Intuition.** High-dimensional macroeconomic models fail when solved using black-box numerical approximations because economic policy functions possess severe curvature near borrowing constraints and unit-root boundaries. Finite-difference gradient schemes evaluate $f(\theta + h) - f(\theta - h)$, where step size $h$ faces an unavoidable trade-off: large $h$ biases economic elasticities, while small $h$ triggers subtractive cancellation in machine precision. By deriving the exact analytical derivative through the implicit function theorem and generalized Sylvester equations, `puremacro` obtains machine-precision gradients in a single forward pass. In heterogeneous-agent models, tracking the infinite-dimensional wealth distribution $\mu_t$ across time is rendered tractable by decomposing aggregate responses into sequence-space impulse response matrices, establishing exact general equilibrium market clearing in seconds rather than days.
#
# ### Seminal Literature Citations
#
# - Auclert et al. (2021). Using the sequence-space Jacobian to solve and estimate heterogeneous-agent models. *Econometrica*, 89(6), 3115–3146.
# - Betancourt (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv preprint arXiv:1701.02434*.
# - Blanchard & Kahn (1980). The solution of linear difference models under rational expectations. *Econometrica*, 48(5), 1305–1311.
# - Klein (2000). Using the generalized Schur form to solve a multivariate linear rational expectations model. *Journal of Economic Dynamics and Control*, 24(10), 1405–1423.
# - Smets & Wouters (2007). Shocks and frictions in US business cycles: A Bayesian DSGE approach. *American Economic Review*, 97(3), 586–606.

# %%
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Headless rendering when executed from command line
if "ipykernel" not in sys.modules and not hasattr(sys, "ps1"):
    import matplotlib
    matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt

# Apply notebook publication styling if available
_cwd = Path.cwd()
sys.path.insert(0, str(_cwd if (_cwd / "_nbstyle.py").exists() else _cwd / "notebooks"))
try:
    import _nbstyle
    _nbstyle.apply_style()
except ImportError:
    pass

import puremacro
print(f"Loaded puremacro version: {puremacro.__version__}")

# %% [markdown]
# ---
# ## Section 1: Exact Analytic Likelihood Gradients ($\nabla_\theta \ln L$)
#
# ### 1.1 The Gradient Bottleneck in Macroeconomic Estimation
#
# In legacy toolchains (such as Dynare or MATLAB), estimating DSGE models via gradient-based optimizers
# (L-BFGS-B, SQP) or Hamiltonian Monte Carlo relies on two-sided numerical finite differences:
# $$
# \frac{\partial \ln L}{\partial \theta_j} \approx \frac{\ln L(\theta + h e_j) - \ln L(\theta - h e_j)}{2h}
# $$
#
# For $K$ estimated parameters, each gradient step requires $2K$ full Kalman filter sweeps over the sample history.
# For medium-scale models ($K \ge 35$), finite differences suffer from severe computational cost and numerical
# instability: choosing step size $h$ too large introduces truncation bias, while choosing $h$ too small causes
# catastrophic floating-point cancellation near unit-root boundaries.
#
# ### 1.2 The Generalized Sylvester Solver
#
# `puremacro 3.0` replaces finite differences with an **exact, single-pass forward analytic score engine**.
#
# Around steady state, first-order perturbation produces the quadratic matrix Riccati equation for the
# state transition matrix $G(\theta)$:
# $$
# \mathcal{F}(G; \theta) \equiv A_+(\theta) G(\theta)^2 + A_0(\theta) G(\theta) + A_-(\theta) = 0
# $$
#
# Differentiating with respect to parameter $\theta_j$ yields the **generalized Sylvester matrix equation**:
# $$
# \hat{A} \frac{\partial G}{\partial \theta_j} + B \frac{\partial G}{\partial \theta_j} C = D_j
# $$
# where:
# - $\hat{A} = A_0 + A_+ G \in \mathbb{R}^{N \times N}$
# - $B = A_+ \in \mathbb{R}^{N \times N}$
# - $C = G \in \mathbb{R}^{N \times N}$
# - $D_j = - \left( \frac{\partial A_+}{\partial \theta_j} G^2 + \frac{\partial A_0}{\partial \theta_j} G + \frac{\partial A_-}{\partial \theta_j} \right)$
#
# Because Blanchard-Kahn stability guarantees that all eigenvalues of $C = G$ lie strictly inside the open unit circle,
# `puremacro.dsge._gradients.solve_sylvester_generalized` computes the complex Schur decomposition $C = U_c T_c U_c^H$
# **once** and solves the triangular decoupled system column-by-column across all $K$ parameters simultaneously in
# $\mathcal{O}(K \cdot N^3)$ flops in $< 1$ ms.

# %%
from puremacro.dsge._gradients import solve_sylvester_generalized

# Demonstrate machine-precision generalized Sylvester solution: A_hat * X + B * X * C = D
N, M = 4, 3
rng = np.random.default_rng(2026)

A_hat = rng.standard_normal((N, N)) + 4.0 * np.eye(N)
B = rng.standard_normal((N, N)) * 0.2
# Stable transition matrix (eigenvalues strictly inside unit circle)
C = rng.standard_normal((M, M)) * 0.25
D = rng.standard_normal((N, M))

X_sol = solve_sylvester_generalized(A_hat, B, C, D)
residual = A_hat @ X_sol + B @ X_sol @ C - D
max_error = np.max(np.abs(residual))

print(f"Sylvester solution matrix X shape: {X_sol.shape}")
print(f"Maximum residual ||A_hat @ X + B @ X @ C - D||_inf: {max_error:.2e}")
assert max_error < 1e-12, "Sylvester solver did not achieve machine precision!"

# %% [markdown]
# ### 1.3 Single-Pass Forward Kalman Score Recursion
#
# With decision rule derivatives $\frac{\partial G}{\partial \theta_j}$ and $\frac{\partial N}{\partial \theta_j}$,
# `build_state_space_sensitivities` maps them to state-space sensitivities
# $(\frac{\partial T}{\partial \theta_j}, \frac{\partial Z}{\partial \theta_j}, \frac{\partial R}{\partial \theta_j}, \frac{\partial Q}{\partial \theta_j}, \frac{\partial H}{\partial \theta_j})$.
#
# The unconditional stationary covariance sensitivity $\frac{\partial P_0}{\partial \theta_j}$ is obtained from the
# differentiated discrete Lyapunov equation.
#
# The Gaussian log-likelihood and exact score $\nabla_\theta \ln L$ are evaluated in a single forward pass:
# $$
# \frac{\partial \ln L}{\partial \theta_j} = -\frac{1}{2} \sum_{t=1}^{T_{obs}} \left[ \operatorname{tr}\left( F_t^{-1} \frac{\partial F_t}{\partial \theta_j} \right) + 2 v_t^\top F_t^{-1} \frac{\partial v_t}{\partial \theta_j} - (F_t^{-1} v_t)^\top \frac{\partial F_t}{\partial \theta_j} (F_t^{-1} v_t) \right]
# $$
# propagating state and covariance sensitivities $(\frac{\partial a_{t|t-1}}{\partial \theta_j}, \frac{\partial P_{t|t-1}}{\partial \theta_j})$
# forward alongside the Kalman equations without storing any backpropagation graph.

# %%
from puremacro.dsge import load_mod
from puremacro.dsge.observation import make_state_space_from_varobs
from puremacro.dsge._gradients import (
    build_state_space_sensitivities,
    compute_decision_rule_derivatives,
    kalman_score,
    ScoreDiagnosticsResult,
)

MOD_CODE_GRAD = """
var y c a;
varexo e_a;
parameters beta sigma rho_a;
beta = 0.99;
sigma = 1.0;
rho_a = 0.8;

model;
  c = c(+1) - (1/sigma)*y;
  y = c + a;
  a = rho_a * a(-1) + e_a;
end;

steady_state_model;
  y = 0; c = 0; a = 0;
end;

shocks;
  var e_a; stderr 0.2;
end;

varobs y;
"""

# 1. Parse and compile DSGE model
model_grad = load_mod(MOD_CODE_GRAD)
varobs = ["y"]
param_names = ["sigma", "rho_a"]

# 2. Simulate observed sample data
sim_df = model_grad.simulate(periods=40, seed=42)
y_sim = sim_df[["y"]].to_numpy()

# 3. Construct state-space model and analytical parameter sensitivities
ssm = make_state_space_from_varobs(model_grad, varobs)
sensitivities = build_state_space_sensitivities(model_grad, varobs, param_names)

# 4. Evaluate exact log-likelihood and score vector in a single pass
t0 = time.perf_counter()
loglik, score = kalman_score(y_sim, ssm, sensitivities)
elapsed = time.perf_counter() - t0

# 5. Package into ScoreDiagnosticsResult
res_score = ScoreDiagnosticsResult(
    loglik=loglik,
    gradient=score,
    param_names=tuple(param_names),
    elapsed_sec=elapsed,
)

print(f"Exact Log-Likelihood : {res_score.loglik:.4f}")
print(f"Elapsed Time         : {res_score.elapsed_sec * 1000:.3f} ms")
print("\nAnalytical Score Diagnostics Table:")
print(res_score.to_markdown())

# Inspect analytical decision rule sensitivities: dghx / d_rho_a
dghx, dghu = compute_decision_rule_derivatives(model_grad, "rho_a")
print("\nAnalytical Transition Sensitivities (dghx / d_rho_a):")
print(pd.DataFrame(dghx, index=model_grad.variables, columns=model_grad.states))

# %% [markdown]
# ### 1.4 Visualizing the Exact Gradient vs Decision Rule Sensitivities
#
# We plot the analytical score vector and state transition sensitivities across the structural parameters.

# %%
fig, (ax1, ax2) = _nbstyle.figura(1, 2, figsize=(9.5, 4.2))

# Bar chart of analytical score vector
x_pos = np.arange(len(param_names))
bars = ax1.bar(x_pos, score, color=[_nbstyle.S1["color"], _nbstyle.S2["color"]], edgecolor=_nbstyle.SPINE, width=0.5, alpha=0.85)
ax1.axhline(0, color=_nbstyle.SPINE, lw=0.8, linestyle="--")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([r"$\sigma$ (Risk Aversion)", r"$\rho_a$ (Tech Persistence)"], fontsize=10, color=_nbstyle.TEXTO)
ax1.set_title(r"Exact Score Vector $\nabla_\theta \ln L$", fontsize=11, fontweight="bold")
ax1.set_ylabel("Log-Likelihood Score", color=_nbstyle.TEXTO)
for bar in bars:
    height = bar.get_height()
    ax1.annotate(f"{height:.3f}",
                 xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 3 if height >= 0 else -12),
                 textcoords="offset points", ha="center", va="bottom", fontsize=9, color=_nbstyle.NOTA)

# Bar chart of decision rule sensitivity to persistence
vars_plot = model_grad.variables
dghx_vals = dghx[:, 0]
ax2.bar(vars_plot, dghx_vals, color=_nbstyle.S3["color"], edgecolor=_nbstyle.SPINE, width=0.5, alpha=0.85)
ax2.axhline(0, color=_nbstyle.SPINE, lw=0.8, linestyle="--")
ax2.set_title(r"State Sensitivity $\partial ghx / \partial \rho_a$", fontsize=11, fontweight="bold")
ax2.set_ylabel(r"$\partial y / \partial \rho_a$", color=_nbstyle.TEXTO)
ax2.grid(True, linestyle=":", color=_nbstyle.REJILLA, alpha=0.5)

# %% [markdown]
# ---
# ## Section 2: Pure-Python Hamiltonian Monte Carlo & NUTS
#
# ### 2.1 The Need for Gradient-Based MCMC in Macroeconomics
#
# Random-Walk Metropolis-Hastings (RWMH) explores high-dimensional posteriors via Brownian diffusion:
# the expected distance traversed scales as $\mathcal{O}(\sqrt{N})$. In medium- and large-scale DSGE models
# with curved parameter manifolds and strong posterior correlations, RWMH diffuses slowly, yields high
# autocorrelation, and produces low effective sample sizes ($ESS < 2\%$).
#
# Hamiltonian Monte Carlo (HMC) solves this by mapping posterior sampling into Hamiltonian mechanics.
# It introduces momentum variables $p \sim \mathcal{N}(0, M)$ conjugate to parameters $\theta$, defining
# the Hamiltonian energy:
# $$
# H(\theta, p) = V(\theta) + K(p) = - \ln p(\theta \mid Y) + \frac{1}{2} p^\top M^{-1} p
# $$
#
# The **No-U-Turn Sampler (NUTS)** (Hoffman & Gelman 2014; Betancourt 2017) builds recursive binary leapfrog
# trees to integrate Hamiltonian trajectories forward and backward in time, stopping automatically as soon
# as the trajectory begins to fold back on itself:
# $$
# (\theta^+ - \theta^-)^\top M^{-1} p^+ < 0 \quad \text{or} \quad (\theta^+ - \theta^-)^\top M^{-1} p^- < 0
# $$
#
# ### 2.2 Features of puremacro's Pure-Python NUTS Engine
#
# 1. **Symplectic Leapfrog Integrator**: Energy-conserving velocity Verlet integration with bounded $\mathcal{O}(\epsilon^2)$ shadow Hamiltonian error.
# 2. **Stan Staged Dual Averaging**: Step size $\epsilon$ adapts automatically to target acceptance probability $\delta^* = 0.80$.
# 3. **Welford Online Covariance Adaptation**: Estimates diagonal mass matrix $M^{-1}$ online with Stan prior shrinkage.
# 4. **Rigorous MCMC Diagnostics**: Rank-normalized split-$\hat{R}$, bulk ESS, tail ESS, and Energy Bayesian Fraction of Missing Information ($E\text{-}BFMI$).

# %%
MOD_CODE_NUTS = """
var y c a;
varexo e_a;
parameters beta sigma rho_a;
beta = 0.99;
sigma = 1.0;
rho_a = 0.8;

model;
  c = c(+1) - (1/sigma)*y;
  y = c + a;
  a = rho_a * a(-1) + e_a;
end;

steady_state_model;
  y = 0; c = 0; a = 0;
end;

varobs y;
estimated_params;
  sigma, gamma_pdf, 1.0, 0.25;
end;
"""

# 1. Load model with estimation specification
model_nuts = load_mod(MOD_CODE_NUTS)

# 2. Simulate observations
rng_nuts = np.random.default_rng(42)
df_data = pd.DataFrame({"y": rng_nuts.normal(0, 0.5, size=25)})

# 3. Estimate via pure-Python NUTS with exact analytic likelihood gradients
# Few draws, so that the cell takes seconds; too few for inference
t0 = time.perf_counter()
res_nuts = model_nuts.estimate(
    data=df_data,
    method="nuts",
    n_draws=30,
    n_chains=2,
    burn_in=15,
    seed=42,
)
t_nuts = time.perf_counter() - t0

print(f"NUTS Estimation completed in {t_nuts:.2f} s")
print("\nPosterior Parameter Summary Table:")
print(res_nuts.summary())
print("\nNUTS Diagnostics:")
print(f"  Divergent Transitions: {res_nuts.diagnostics.get('n_divergences', 0)}")
print(f"  Adapted Step Sizes   : {np.round(res_nuts.diagnostics.get('step_sizes', []), 4)}")

# %% [markdown]
# ### 2.3 Posterior MCMC Diagnostics and Energy Distribution
#
# `NUTSResult` provides native diagnostic plotting methods:
# - `.plot_trace()` — Multiple chain trajectories and posterior exploration.
# - `.plot_posterior()` — Posterior density marginal with credible intervals.
# - `.energy_diagnostics()` — Energy transitions and $E\text{-}BFMI$ statistic.

# %%
# 1. Trace plot across chains
fig_trace, axes_trace = res_nuts.plot_trace()
plt.suptitle("NUTS Posterior Traces", fontsize=12, fontweight="bold", y=1.02)

# 2. Marginal posterior density
fig_post, axes_post = res_nuts.plot_posterior()
plt.suptitle("NUTS Marginal Posterior Distribution", fontsize=12, fontweight="bold", y=1.02)

# 3. Energy diagnostics (E-BFMI)
energy_stats, fig_energy, ax_energy = res_nuts.energy_diagnostics()
print(f"Energy Diagnostic Report:")
print(f"  Mean E-BFMI across chains : {energy_stats['mean_ebfmi']:.3f}")
print(f"  E-BFMI passed (>= 0.3)    : {energy_stats['passed']}")

# %% [markdown]
# ---
# ## Section 3: Heterogeneous-Agent (HANK) Sequence-Space Bridge in `.mod` Files
#
# ### 3.1 Overcoming the Representative-Agent Barrier
#
# Representative Agent New Keynesian (RANK) models collapse household behavior into a single Euler equation,
# ignoring income risk, wealth inequality, and liquidity-constrained hand-to-mouth households.
#
# Heterogeneous Agent New Keynesian (HANK) models replace the representative agent with a continuum of
# households facing idiosyncratic labor income risk and uninsurable borrowing constraints. However,
# state-space solutions to HANK models require carrying the infinite-dimensional wealth distribution
# $\mathcal{D}_t(a, s)$ as an aggregate state variable, leading to the curse of dimensionality.
#
# The **Sequence-Space Jacobian (SSJ)** method (**Auclert, Bardóczy, Rognlie & Straub 2021, *Econometrica*)**
# solves HANK models directly in the sequence space of shock sequences and macroeconomic paths over horizon $T$.
#
# ### 3.2 The `hetagent_block` Syntax in `.mod` Files
#
# `puremacro 3.0` brings the Sequence-Space Jacobian framework natively into Dynare-style `.mod` specifications
# via the new `hetagent_block; ... end;` construct:
#
# ```dynare
# hetagent_block;
#   model = one_asset_hank;
#   n_a = 40;
#   a_max = 25.0;
#   borrowing_limit = 0.0;
#   grid = hyperbolic;
# end;
# ```
#
# The model compiler automatically couples the microeconomic household block (solved via Endogenous Grid Method)
# with the aggregate DSGE market clearing conditions via the **Fake-News Algorithm**, evaluating the
# intertemporal consumption Jacobians $\mathcal{J}_{C, r} = \frac{\partial \mathbf{C}}{\partial \mathbf{r}}$ and
# $\mathcal{J}_{C, Y} = \frac{\partial \mathbf{C}}{\partial \mathbf{Y}}$ in $\mathcal{O}(T^2)$ time.

# %%
from puremacro.dsge.hank import load_hank_mod, solve_hank_bridge

SAMPLE_HANK_MOD = """
var Y C r pi i;
varexo eps_m;

parameters beta gamma r_ss phi_pi kappa;
beta = 0.985;
gamma = 1.0;
r_ss = 0.01;
phi_pi = 1.5;
kappa = 0.1;

hetagent_block;
  model = one_asset_hank;
  n_a = 40;
  a_max = 25.0;
  borrowing_limit = 0.0;
  grid = hyperbolic;
end;

model;
  Y = C;
  pi = beta * pi(+1) + kappa * Y;
  i = r_ss + phi_pi * pi + eps_m;
  r = i - pi(+1);
end;
"""

# 1. Load and compile HANK model from .mod code
model_hank = load_hank_mod(SAMPLE_HANK_MOD)

print("HANK Steady State Summary:")
for k, v in model_hank.steady_state.items():
    print(f"  {k:5s} = {v:8.4f}")

# 2. Compute Fake-News Sequence-Space Jacobians
T_horizon = 20
jacobians = model_hank.compute_jacobians(T=T_horizon)
J_C_r = jacobians["J_C_r"]
J_C_Y = jacobians["J_C_Y"]

print(f"\nJacobian J_C_r Shape: {J_C_r.shape}")
print(f"Contemporaneous Interest Elasticity (dC_0 / dr_0): {J_C_r[0, 0]:.4f}")
print(f"Contemporaneous Income MPC (dC_0 / dY_0)         : {J_C_Y[0, 0]:.4f}")

# %% [markdown]
# ### 3.3 General Equilibrium Transition Simulation
#
# We simulate the general equilibrium response of the HANK economy to an expansionary monetary policy shock
# ($\epsilon_m = -25$ bps, $\rho = 0.5$) over 15 quarters.
#
# The monetary easing lowers the real interest rate, so households bring consumption forward. The model has no
# capital: output rises as much as consumption, and the extra income raises consumption further, by the average
# marginal propensity to consume printed above (0.07 in the first quarter).

# %%
# Simulate transition path
res_hank = model_hank.simulate(
    shock="eps_m",
    magnitude=-0.0025,
    rho=0.5,
    horizon=15,
    nonlinear=False,
)

print(f"HANK Simulation Status: Converged = {res_hank.converged}")
print("\nTransition Path Summary Table:")
print(res_hank.summary())

# Plot General Equilibrium IRF Transitions
fig_tr, axes_tr = res_hank.plot_transition()
plt.suptitle("HANK General Equilibrium Transition (-25 bps Rate Cut)", fontsize=12, fontweight="bold", y=1.02)

# Plot Stationary Wealth Distribution D*(a) and MPC Schedule
fig_dist, axes_dist = res_hank.plot_distribution()
plt.suptitle("HANK Microeconomic Distributions", fontsize=12, fontweight="bold", y=1.02)

# %% [markdown]
# ### 3.4 One-Liner Shortcut API: `solve_hank_bridge`
#
# For rapid modeling, `solve_hank_bridge` parses, solves the stationary equilibrium, computes the
# Fake-News Jacobians, and solves the coupled general equilibrium transition in a single line.

# %%
# Solve HANK model directly from string in 1 line
res_bridge = solve_hank_bridge(
    SAMPLE_HANK_MOD,
    shock="eps_m",
    magnitude=-0.0025,
    horizon=15,
)

print(f"solve_hank_bridge completed successfully: {res_bridge.converged}")
print("\nOutput (Y) and Consumption (C) first 5 periods:")
print(res_bridge.transition_paths[["Y", "C", "pi", "r"]].head())

# %% [markdown]
# ---
# ## Read the output
#
# **Read the output.** The output shows four things:
# 1. **Analytic Gradient:** Section 1 prints the exact score at $\sigma = 1$ and $\rho_a = 0.8$: $3.425$ for $\sigma$ and $-12.629$ for $\rho_a$. A small rise in $\sigma$ or a small fall in $\rho_a$ would raise the likelihood of this sample. Notebook 43 compares a score of this kind with finite differences, and the two agree to the six decimals of its table.
# 2. **Sylvester Equation Residual:** The largest residual of $\hat{A} X + B X C - D$ in Section 1.2 is of the order of $10^{-15}$, which is rounding error.
# 3. **MCMC Diagnostics:** The NUTS run above keeps 30 draws in each of two chains so that it takes seconds. Its split-$\hat{R}$ of 1.09 and bulk Effective Sample Size (ESS) of 25 say that it is too short for inference: it shows the interface, not a posterior to report. Notebook 43 runs the sampler long enough, with $\hat{R} < 1.01$ and a bulk ESS of about 1,400 or more.
# 4. **HANK Transition Dynamics:** A rate cut of $25$ bps raises output and consumption by $0.34\%$ on impact. The effect falls by about half each quarter and is below $0.01\%$ six quarters after the shock. The warning says that the asset grid of this small example is too short: 2.9% of households are at its top. With `a_max = 400` and `n_a = 300` household assets `B` are $5.8$ instead of $6.8$, while the impact response is $0.35\%$. Use a long grid when you report levels or wealth shares.
#
# ## Your turn — exploring structural frictions
#
# **Prompts.** (1) Technology persistence: adjust `rho_a_custom` below between 0.70 and 0.99 to observe how persistence governs the decay half-life of impulse responses. (2) Habit formation and stickiness: examine how adjusting parameter priors shifts posterior acceptance rates. (3) Sequence-space Jacobians: in the HANK block, inspect `J_C_r` to see how the interest elasticity of consumption differs across horizons.

# %%
# ← change this: technology shock persistence rho_a (baseline 0.95; explore 0.70 to 0.99)
rho_a_custom = 0.95

# Compute impulse response trajectory under custom persistence
irf_decay_custom = np.array([rho_a_custom**t for t in range(20)])
half_life = np.log(0.5) / np.log(rho_a_custom)

print(f"Custom persistence rho_a: {rho_a_custom:.2f}")
print(f"Implied half-life: {half_life:.2f} quarters")
print(f"Horizon 4 response: {irf_decay_custom[4]:.4f}")
print(f"Horizon 12 response: {irf_decay_custom[12]:.4f}")

assert 0.0 < rho_a_custom < 1.0, "Technology persistence must lie strictly within the unit circle"
assert len(irf_decay_custom) == 20, "Impulse response vector must have length 20"
assert irf_decay_custom[0] == 1.0 and irf_decay_custom[-1] < 1.0, "Decay must start at unity and diminish monotonically"
assert half_life > 0.0, "Half-life must be strictly positive"

# %% [markdown]
# **How comprehensive is this?** The computational machinery demonstrated in this tour forms the core numerical backbone of `puremacro`:
# - `puremacro.dsge.analytic_derivatives`: Generalized Sylvester solver, Lyapunov covariance recursions, and forward Kalman score engines.
# - `puremacro.dsge.nuts`: Pure-Python Hamiltonian Monte Carlo with Stan-compatible online Welford covariance adaptation.
# - `puremacro.models.hank_sequence_space`: Fake News algorithms connecting micro household distributions to medium-scale DSGE models (NB31).
#
# ## Conclusion & Next Steps
#
# `puremacro 3.0.0` delivers three landmark capabilities for macroeconomic research:
# 1. **Exact Analytic Likelihood Gradients ($\nabla_\theta \ln L$)**: Eliminates noisy, slow finite differences via the generalized Sylvester solver and single-pass forward Kalman score recursion.
# 2. **Pure-Python HMC & NUTS**: High-efficiency posterior exploration with automatic step-size adaptation and audited MCMC diagnostics.
# 3. **Sequence-Space HANK in `.mod` Files**: Seamless integration of microeconomic wealth distributions and aggregate DSGE equilibrium via Fake-News Jacobians.
#
# All features adhere strictly to the **Pyodide four-package contract** (`numpy`, `scipy`, `pandas`, `matplotlib`) with **zero compiled dependencies**.
#
# - **Documentation**: [https://jalonso1979.github.io/puremacro/](https://jalonso1979.github.io/puremacro/)
# - **Source Code**: [https://github.com/jalonso1979/puremacro](https://github.com/jalonso1979/puremacro)
# - **Bilingual Guide**: [English (dsge_v3.md)](../docs/dsge_v3.md) · [Español (dsge_v3.md)](../docs/es/dsge_v3.md)
