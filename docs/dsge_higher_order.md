> 🇬🇧 English · 🇪🇸 [Español](es/dsge_higher_order.md)

# Higher-Order Perturbation, Constraints & Nonlinear DSGE Methods

Puremacro 2.8.0 introduces **Tier 2: Higher Order & Constraints**, expanding the DSGE engine beyond first- and second-order local approximations into global non-linear transitions, state pruning, occasionally binding inequality constraints, sequential Monte Carlo sampling, and Ramsey optimal commitment policy.

Every algorithm in this release is implemented in 100% pure Python under the strict **Pyodide four-package contract** (`numpy`, `scipy`, `pandas`, `matplotlib`), requiring zero C-extensions, zero external parser generators, and zero heavy symbolic algebra dependencies (no SymPy, no JAX).

---

## 1. Overview & Architecture

Linearized DSGE models (e.g. solved via Klein QZ decomposition) provide first-order approximations around a deterministic steady state. While computationally fast, linear solutions:
1. Disregard precautionary behavior and stochastic risk premia ($g_{\sigma\sigma} = 0$).
2. Suffer from certainty equivalence: macroeconomic volatility does not shift policy decision rules or endogenous steady states.
3. Cannot represent asymmetric macroeconomic bounds such as the Zero Lower Bound (ZLB) on nominal interest rates or collateral borrowing constraints.
4. Fail across permanent regime shifts where the economy transitions between fundamentally distinct initial and terminal steady states.

Tier 2 provides a unified suite of methods to overcome these limitations:

| Module | Core Capability | Key Method / Algorithm | Benchmark Reference |
| :--- | :--- | :--- | :--- |
| `puremacro.dsge.pruning` | Order-3 Perturbation & Ergodic Pruning | 3-fold Schur Sylvester solver & 3-state expansion | Andreasen, Fernández-Villaverde & Rubio-Ramírez (2018) |
| `puremacro.dsge.perfect_foresight` | Deterministic Transitions & MCP | Semismooth Newton with Fischer-Burmeister complementarity | Boucekkine (1995); Juillard (1996) |
| `puremacro.dsge.occbin` | Multi-Constraint Piecewise Linear | Dual-regime relaxation & Piecewise Kalman Filter | Guerrieri & Iacoviello (2015); Giovannini et al. (2021) |
| `puremacro.dsge.smc` | Sequential Monte Carlo & Particle Filtering | Adaptive tempering SMC & Nonlinear bootstrap particle filter | Herbst & Schorfheide (2014, 2015) |
| `puremacro.dsge.ramsey` | Ramsey Optimal Policy & BGP | Planner's first-order conditions linearized at their own steady state, Klein QZ | Dennis (2007); Clarida, Galí & Gertler (1999) |

---

### Choosing the perturbation order at a switching steady state

Consider the model equation `x = .4*x(-1) + .1*abs(x(-1))^3 + e;` at the steady state `x=0`. The first-order persistence is 0.4 and the second derivative with respect to lagged `x` is zero. The third derivative of the right-hand side approaches −0.6 from below and +0.6 from above. In the proposed 7.0.0 release, a parsed model accepts orders one and two and raises `ModelError` for order three. An equation tag such as `[name='capital law']` appears in the diagnostic.

The check covers dynamic `abs`, `sign`, binary `min` and `max`, and comparisons in parsed equations. With several switches in one equation, PureMacro can decline the approximation when it cannot establish a common Taylor expansion. The diagnostic supports up to six simultaneous switching surfaces per equation.

For a term proportional to `abs(x(-1))` at zero, even the first-order slopes disagree. Check which regime the steady state occupies. If the purpose is to study paths that cross the boundary, specify the regimes or constraints explicitly. [Occasionally binding constraints](#4-multi-constraint-occbin-piecewise-kalman-filter)

## 2. 3rd-Order Perturbation & Andreasen Pruning

### 2.1 Theoretical Foundations & The Curse of Dimensionality

A dynamic stochastic general equilibrium model is characterized by the system of expectational equations:

$$\mathbb{E}_t \left[ f(y_{t+1}, y_t, y_{t-1}, u_t) \right] = 0$$

where $y_t$ is an $n_y$-dimensional vector of endogenous variables and $u_t \sim \mathcal{N}(0, \Sigma)$ is an $n_u$-dimensional vector of exogenous innovations scaled by perturbation parameter $\sigma$. 

Partitioning $y_t$ into predetermined states $x_t$ and non-predetermined controls $w_t$, the exact policy function takes the form:

$$y_t = g(x_{t-1}, u_t, \sigma)$$

Expanding $g$ up to third order via Taylor perturbation yields:

$$g(x, u, \sigma) \approx g_{ss} + g_x \hat{x} + g_u u + \frac{1}{2} g_{xx} (\hat{x} \otimes \hat{x}) + g_{xu} (\hat{x} \otimes u) + \frac{1}{2} g_{uu} (u \otimes u) + \frac{1}{2} g_{\sigma\sigma} \sigma^2 + \frac{1}{6} g_{xxx} (\hat{x} \otimes \hat{x} \otimes \hat{x}) + \dots + \frac{1}{6} g_{\sigma\sigma\sigma} \sigma^3$$

Evaluating the dynamic third tensor derivative:

$$\mathcal{T}_f = \frac{\partial^3 f}{\partial z_j \, \partial z_k \, \partial z_l}$$

over $z = (y_{t+1}, y_t, y_{t-1}, u_t)$ requires evaluating $O((3n_y + n_u)^3)$ elements. Puremacro's symbolic differentiation engine (`puremacro.dsge._symbolic`) avoids dense cubic tensor allocation by:
- Enforcing exact 6-fold permutation symmetry ($j \le k \le l$).
- Common Subexpression Elimination (CSE) across partial derivatives.
- Direct vectorization into compiled Python callables.

### 2.2 Recursive Real Schur (Bartels–Stewart) Generalized Sylvester Solvers

At order $k \in \{2, 3\}$, the state curvature tensor $g_{x^k}$ ($g_{xx}$ at $k=2$, $g_{xxx}$ at $k=3$) satisfies the generalized matrix Sylvester equation:

$$\hat{A} g_{x^k} + A_+ g_{x^k} h_x^{\otimes k} = - K_{x^k}$$

where $\hat{A} = A_0 + A_+ g_x P_s$ and $h_x = P_s g_x$ is the stable state transition companion matrix.

Assembling the dense Kronecker matrix $h_x^{\otimes 3} = (h_x \otimes h_x \otimes h_x)$ of dimension $n_x^3 \times n_x^3$ would require hundreds of gigabytes of RAM for standard medium-scale DSGE models (such as Smets-Wouters 2007 with $n_x = 14$, where $14^3 = 2,744$, creating an $11 \times 10^7$ element system).

Puremacro implements recursive **Real Schur (Bartels–Stewart) Generalized Sylvester Solvers** (`solve_generalized_sylvester_schur` for $k=2$ and `solve_order3_sylvester_schur` for $k=3$, plus `solve_order1_sylvester` for $k=1$, in `puremacro.dsge._sylvester`):
1. Computes the **Real Schur decomposition** $h_x = U_h T_h U_h^\top$ (`scipy.linalg.schur(h_x, output="real")`), where $U_h$ is orthogonal and $T_h$ is quasi-upper-triangular with $1 \times 1$ blocks (real eigenvalues) and $2 \times 2$ blocks (complex-conjugate eigenvalue pairs), avoiding complex-arithmetic overhead.
2. Transforms the right-hand side into Schur coordinates along all $k$ tensor modes: $\tilde{K} = K_{x^k} U_h^{\otimes k}$.
3. Recursively decouples the outermost tensor mode via block back-substitution over the diagonal blocks $B_p$ of $T_h$:
   - For a $1 \times 1$ block $B_p = [\lambda]$, solves the order-$(k-1)$ Sylvester subproblem with scaled matrix $\lambda A_+$.
   - For a $2 \times 2$ block $B_p = \begin{pmatrix} t_{00} & t_{01} \\ t_{10} & t_{11} \end{pmatrix}$, solves the coupled $2 n_y$-dimensional order-$(k-1)$ system directly in real arithmetic, using bounded LU caching (`solve_order1_sylvester`) at the base level. At $k = 3$, mixed $(1, 1, 2)$ real/complex diagonal block triples scale the $2 n_y$ inner block system by the exact scalar product $t_p t_q A_+$.
   - Pushes strictly upper-triangular couplings $T_h[i, b]$ forward into earlier columns before solving block $i$.
4. Rotates the solution back to state coordinates in real arithmetic: $g_{x^k} = \tilde{g}_{x^k} (U_h^\top)^{\otimes k}$.

The four steps run on a balanced copy of the system. Equations, variables and states are first scaled by powers of two, and the result is converted back at the end. The decision rules therefore do not depend on the units of a variable: capital in thousands or in millions gives the same solution. A least-squares solution is accepted only when the balanced system is singular and its equations are satisfied; an inconsistent singular system raises `LinAlgError`.

`diagnose_perturbation(solution, max_curvature_order=3, residual_warning=1e-8)` checks the normalized Sylvester equation residuals (`ghxx`, `ghs2`, `ghxxx`, `ghxss`, `ghuss`) and appends an explicit entry to `diagnostics.warnings` if any residual exceeds `residual_warning`.

On the benchmark Smets-Wouters (2007) model, this solver executes in **0.034 seconds** with **< 1 MB memory overhead**, completely bypassing dense Kronecker assembly.

### 2.3 The Andreasen et al. (2018) Pruning Algorithm

Unpruned polynomial approximations of order $k \ge 2$ generate spurious explosive paths in simulations: large shocks propel states into nonlinear domains where quadratic and cubic terms overpower stable linear feedback roots.

Following **Andreasen, Fernández-Villaverde, and Rubio-Ramírez (2018, *Review of Economic Studies*)**, puremacro decomposes the state deviation $\hat{x}_t = x_t - x_{ss}$ into first-, second-, and third-order components:

$$\hat{x}_t = x_t^{(1)} + x_t^{(2)} + x_t^{(3)}$$

whose recursive state space evolves without higher-order feedback loops:

$$x_t^{(1)} = h_x x_{t-1}^{(1)} + h_u u_t$$

$$x_t^{(2)} = h_x x_{t-1}^{(2)} + \frac{1}{2} h_{xx} (x_{t-1}^{(1)} \otimes x_{t-1}^{(1)}) + h_{xu} (x_{t-1}^{(1)} \otimes u_t) + \frac{1}{2} h_{uu} (u_t \otimes u_t) + \frac{1}{2} h_{\sigma\sigma} \sigma^2$$

$$\begin{aligned}x_t^{(3)} = {} & h_x x_{t-1}^{(3)} + h_{xx} (x_{t-1}^{(1)} \otimes x_{t-1}^{(2)}) + h_{xu} (x_{t-1}^{(2)} \otimes u_t) + \frac{1}{6} h_{xxx} (x_{t-1}^{(1)} \otimes x_{t-1}^{(1)} \otimes x_{t-1}^{(1)}) \\ & + \frac{1}{2} h_{xxu} (x_{t-1}^{(1)} \otimes x_{t-1}^{(1)} \otimes u_t) + \frac{1}{2} h_{xuu} (x_{t-1}^{(1)} \otimes u_t \otimes u_t) + \frac{1}{6} h_{uuu} (u_t \otimes u_t \otimes u_t) \\ & + \frac{1}{2} h_{x\sigma\sigma} x_{t-1}^{(1)} \sigma^2 + \frac{1}{2} h_{u\sigma\sigma} u_t \sigma^2\end{aligned}$$

Control variables $y_t$ are evaluated analogously:

$$\hat{y}_t = y_t^{(1)} + y_t^{(2)} + y_t^{(3)}, \qquad y_t^{(1)} = g_x x_{t-1}^{(1)} + g_u u_t,$$

where $y_t^{(2)}$ and $y_t^{(3)}$ are the right-hand sides of the $x_t^{(2)}$ and $x_t^{(3)}$ recursions with every $h$ replaced by the matching $g$. Both depend on the lagged state components and the current shock.

Two properties follow:
- **Stability**: the pruned system is stable whenever the first-order transition $h_x$ is, so simulations do not explode.
- **Exact moments**: the augmented state $z_t = [x_t^{(1)};\, x_t^{(2)};\, x_t^{(1)} \otimes x_t^{(1)};\, x_t^{(3)};\, x_t^{(1)} \otimes x_t^{(2)};\, x_t^{(1)} \otimes x_t^{(1)} \otimes x_t^{(1)}]$ follows a linear law of motion driven by innovations that are uncorrelated over time. `theoretical_moments()` therefore returns the exact mean, covariance and autocorrelations of every variable under Gaussian shocks. On the five models in `tests/fixtures/dynare_live`, its mean and covariance equal Dynare 8's "theoretical moments based on pruned state space" to machine precision.

  The autocorrelations differ from Dynare's. Dynare's order-3 recursion drops the correlation between the innovation $x_{t-1}^{(1)} \otimes u_t \otimes u_t$ and past shocks. Long simulations, Dynare's own included, agree with puremacro. For `y` in `correlated_cubic.mod` the lag-1 autocorrelation is 0.475, against 0.330 in Dynare's table. The augmented state has $3n + 2n^2 + n^3$ entries for $n$ predetermined states. The default `max_state_dim=3000` admits up to 13 states, and `stoch_simul(order=3)` skips the table with a warning above that.
- **Shape moments**: skewness and kurtosis have no closed form here. `theoretical_moments()` reports them as NaN. `ergodic_moments()` keeps the exact mean and variance and estimates both from a pruned simulation (`periods=100_000` by default). Its Monte Carlo error is large for very persistent variables.
- **Second order**: `PrunedDSGESolution.theoretical_moments(pruning=True)` (and `stoch_simul(order=2, pruning=True)`) gives the exact moments of the pruned second-order solution, which reproduce Dynare 8's `stoch_simul(order=2, pruning)` to 7e-14, autocorrelations included. The default follows Dynare's `stoch_simul(order=2)` without `pruning`: the risk-corrected mean with first-order second moments.

### 2.4 Ergodic Mean, Risky Steady State and the Risk Term

A higher-order solution gives two different answers to "where does the economy sit under risk?", and they need not have the same sign. Both solution classes (`PrunedDSGESolution` at order 2, `Order3PrunedSolution` at order 3) return them as deviations from the deterministic steady state, in the units of the model's variables.

- **Ergodic mean**, `sol.ergodic_mean()`: the unconditional mean of the pruned process, i.e. the long-run average of a simulation. `sol.stochastic_steady_state()` is an alias kept for backward compatibility; despite its name it returns this mean. With $\Omega = h_x \Omega h_x' + h_u \sigma^2 \Sigma_u h_u'$ the first-order state covariance, and $\mathbb{E}[x_{t-1} \otimes u_t] = 0$ in Dynare's timing,

$$\mathbb{E}[\hat{x}] = (I - h_x)^{-1} \Big[ \tfrac{1}{2} h_{\sigma\sigma} \sigma^2 + \tfrac{1}{2} h_{xx} \operatorname{vec}(\Omega) + \tfrac{1}{2} h_{uu} \operatorname{vec}(\sigma^2 \Sigma_u) \Big], \qquad \mathbb{E}[\hat{y}] = g_x \mathbb{E}[\hat{x}] + \tfrac{1}{2} g_{\sigma\sigma} \sigma^2 + \tfrac{1}{2} g_{xx} \operatorname{vec}(\Omega) + \tfrac{1}{2} g_{uu} \operatorname{vec}(\sigma^2 \Sigma_u).$$

  With Gaussian shocks every third-order forcing term has mean zero, so this is also the exact order-3 mean. It equals the `Mean` column of `theoretical_moments()` and Dynare 8's `oo_.mean` with `pruning`.

- **Risky steady state**, `sol.risky_steady_state()`: the point where the economy settles when agents expect shocks but none is realized (Coeurdacier, Rey and Winant 2011). In the pruned system the first-order state stays at zero without shocks, so

$$\hat{x}_{rss} = (I - h_x)^{-1} \tfrac{1}{2} h_{\sigma\sigma} \sigma^2, \qquad \hat{y}_{rss} = g_x \hat{x}_{rss} + \tfrac{1}{2} g_{\sigma\sigma} \sigma^2,$$

  the limit of `sol.simulate(shocks=np.zeros(...), burn=0)`. `risky_steady_state(pruned=False)` solves instead for the fixed point of the unpruned approximated policy by Newton's method; the two differ by terms of order $\sigma^4$.

Only $g_{\sigma\sigma}$ (Dynare's `ghs2`) moves the risky steady state. It is the precautionary effect of anticipated risk. The other two terms of the mean are the curvature of the policy times the realized dispersion of states and shocks, a Jensen effect that is there even when $g_{\sigma\sigma} = 0$. `sol.risk_decomposition()` returns the three terms (`risk`, `state_curvature`, `shock_curvature`) and their sum (`ergodic_mean`).

**Unit roots.** If $h_x$ has a root within $10^{-7}$ of the unit circle, the variables that load on it have no unconditional mean or variance. `ergodic_mean()`, `risk_decomposition()` and `theoretical_moments()` report NaN for them and issue a `RuntimeWarning` that names them. Growth rates, spreads, constant ratios and other stationary variables keep their exact values. For example, with $\tau_t = \tau_{t-1} + \kappa x_{t-1}^2 + e_t$ the mean of $\tau$ is NaN and the mean of $\Delta\tau$ is $\kappa \operatorname{Var}(x)$. A variable counts as non-stationary when any term of its rule, up to the order of the solution, loads on the unit root, whether or not a shock moves that root at first order. Write trending variables in logs. In a model approximated in levels, a log difference such as `log(y) - log(y(-1))` loads on the level of `y` from second order on and is reported as NaN; the same model written in logs gives its moments. The asymptotic variance decomposition does not exist in these models, so call `theoretical_moments(fevd_horizons=(1, 4, 8))`; `stoch_simul(order=2)` and `stoch_simul(order=3)` leave it out of their report. `simulate()` accepts a unit root with a warning and refuses an explosive root.

In the RBC model `rbc.mod` that comes with the package (in levels, shock s.d. 0.01), the terms for capital are, in percent of its deterministic steady state:

| Term | Capital $k$ (% of $k_{ss}$) |
| :--- | ---: |
| Risk term $\tfrac{1}{2} h_{\sigma\sigma}$ (= risky steady state) | −0.0045 |
| State curvature $\tfrac{1}{2} h_{xx} \operatorname{vec}(\Omega)$ | +0.0705 |
| Shock curvature $\tfrac{1}{2} h_{uu} \operatorname{vec}(\Sigma_u)$ | +0.0125 |
| Ergodic mean | +0.0785 |

Dynare's own `ghs2` for $k$ in this model is negative (−9.76e-5 in the stored Dynare output `rbc_order3.npz`), so anticipated risk lowers capital. The positive mean comes from curvature and should not be read as precautionary capital. Two closed forms make the distinction exact, and `tests/test_fix_pruning_risky_steady_state.py` checks both:

- **A claim to $x^2$.** With $x_t = \rho x_{t-1} + e_t$ and $\operatorname{Var}(e) = s^2$, the price $y_t = \beta \mathbb{E}_t y_{t+1} + x_t^2$ is exactly $y = A x^2 + B$ with $A = 1/(1 - \beta\rho^2)$ and $B = \beta A s^2 / (1 - \beta)$. The ergodic mean is $A \operatorname{Var}(x) + B$ and the risky steady state is $B$.
- **Brock and Mirman (1972), in levels.** The policy $k_t = \alpha\beta e^{a_t} k_{t-1}^\alpha$ does not depend on risk, so $g_{\sigma\sigma} = 0$ and the risky steady state is the deterministic one. Still, $\mathbb{E}[k] - k_{ss} = k_{ss} \operatorname{Var}(\log k)/2 > 0$ at second order.

```python
from importlib.resources import files
from puremacro.dsge import load_mod

source = files("puremacro.dsge").joinpath("_references/dynare_live/rbc.mod")
sol3 = load_mod(source.read_text(encoding="utf-8"), order=3)
dec = sol3.risk_decomposition()                   # deviations from the deterministic steady state
print((100 * dec.div(sol3.steady_state[dec.index], axis=0)).loc[["k", "c", "y"]].round(4))
print(sol3.risky_steady_state()["states"]["k"])   # -0.00129: below k_ss
print(sol3.ergodic_mean()["states"]["k"])         # +0.02224: above k_ss
```

### 2.5 Generalized Impulse Response Functions (GIRF) & API

Because higher-order models violate linear superposition, impulse responses depend on the initial state $x_0$ and the shock sign/magnitude. Puremacro evaluates **Generalized Impulse Responses (GIRF)** (Koop, Pesaran & Potter 1996):

$$\text{GIRF}_t(v, x_0) = \mathbb{E} \left[ y_t \mid u_0 = v, x_0 \right] - \mathbb{E} \left[ y_t \mid u_0 = 0, x_0 \right]$$

The expectation runs over the innovations that arrive after impact, $u_1, \dots, u_t \sim \mathcal{N}(0, \sigma^2 \Sigma_u)$. At second order they cancel in the difference. At third order they do not: for $y = x^3$ with $x_t = \rho x_{t-1} + u_t$, the response is $m_t^3 + 3 m_t \operatorname{Var}_0(x_t)$ with $m_t = \rho^t v$, and the second term dominates after a few periods. `sol3.girf()`, `sol3.irf()` and `stoch_simul(order=3)` evaluate the expectation in closed form from the pruned state space, so there is nothing to simulate.

- **Without later shocks.** `sol3.girf(..., future_shocks="zero")` gives the difference between two paths on which no further shock occurs. Releases up to 7.1.1 returned this path. It understates the response of variables that move mainly at third order, such as risk premia.
- **Dynare.** `stoch_simul(order=3)` in Dynare adds the impulse to a random innovation and averages over simulated histories. That integrates over $x_0$ and $u_0$ as well, so its third-order responses differ from the ones here even with many replications. For the cubic above with $\rho = 0.7$, $\operatorname{sd}(u) = 0.05$ and a one-standard-deviation impulse, the response of $x^3$ on impact is $v^3 = 1.25 \times 10^{-4}$ here and $v^3 + 3 v \operatorname{Var}(x) = 8.6 \times 10^{-4}$ in Dynare's definition. The two definitions agree at order 1, and at order 2 when $x_0$ is the steady state.

```python
import numpy as np
from puremacro.dsge import load_mod

# Load nonlinear DSGE model
mod_text = """
var c k y a;
varexo e_a;
parameters beta alpha delta rho sigma_a;
beta = 0.99; alpha = 0.36; delta = 0.025; rho = 0.95; sigma_a = 0.01;

model;
  1/c = beta * (1/c(+1)) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
  c + k = exp(a) * k(-1)^alpha + (1 - delta) * k(-1);
  y = exp(a) * k(-1)^alpha;
  a = rho * a(-1) + e_a;
end;

initval;
  k = 38.0; c = 2.7; y = 3.6; a = 0;
end;
shocks;
  var e_a; stderr 0.01;
end;
"""

model = load_mod(mod_text)

# Solve order-3 perturbation with Andreasen pruning
sol3 = model.solve(order=3, pruning=True)

# 1. Exact moments of the pruned state space (mean, std. dev., autocorrelations)
moments = sol3.theoretical_moments()
print(moments.moments[["Mean", "Std.Dev."]].round(4))
print("Risk adjustment of mean capital:", moments.moments.loc["k", "Mean"] - sol3.steady_state["k"])

# 2. Skewness and kurtosis have no closed form: estimated from a long pruned simulation
shape = sol3.ergodic_moments(periods=50_000, seed=0)
print(shape[["Skewness", "Kurtosis"]].round(3))

# 3. Generalized Impulse Response Functions (GIRF)
girf = sol3.girf(shock="e_a", size=0.02, horizon=40)   # in the units of e_a: two s.d. of 0.01
girf.plot(title="Order-3 GIRF to a 2-std Dev Productivity Innovation")

# 4. Pruned stochastic simulation: one finite sample of deviations from the steady state
sim = sol3.simulate(periods=20_000, seed=42)
print("Simulated s.d. of output:", sim["y"].std(), "exact:", moments.moments.loc["y", "Std.Dev."])
```

---

## 3. Deterministic Transitions & Mixed Complementarity Problems (MCP)

### 3.1 Extended Path & Terminal Steady State Shifts

Policy analysis frequently investigates permanent structural shifts, such as:
- A permanent rise in the inflation target $\pi^*$.
- Permanent carbon taxation reforms.
- Permanent productivity level shifts.

Under permanent shocks, the terminal steady state $y_{end}$ differs from the initial steady state $y_{init}$. Puremacro parses `histval; ... end;` and `endval; ... end;` blocks to solve exact non-linear transitions over horizon $T$:

$$f(y_{t+1}, y_t, y_{t-1}, u_t) = 0, \quad t = 1, \dots, T$$

with boundary conditions $y_0 = y_{init}$ and $y_{T+1} = y_{end}$.

### 3.2 Anticipated and Surprise Exogenous Paths

Puremacro differentiates between:
1. **Anticipated deterministic shocks (`varexo_det`)**: Exogenous variables announced at $t=0$ whose future path is known with certainty.
2. **Surprise shocks (`simulate_surprise_shocks`)**: Unanticipated innovations arriving sequentially at date $t$, triggering rolling replanning across the remaining horizon.

### 3.3 Semismooth Newton MCP with Fischer-Burmeister Complementarity

Macroeconomic regimes frequently involve inequality constraints, such as the Zero Lower Bound (ZLB) on nominal interest rates:

$$i_t = \max(0, i_t^*)$$

Expressed as a Mixed Complementarity Problem (MCP):

$$0 \le i_t \perp \lambda_t \ge 0 \quad \text{where } \lambda_t = i_t - i_t^*$$

To avoid combinatorial regime branching, puremacro implements a **Semismooth Newton solver** using the **Fischer-Burmeister complementarity function**:

$$\Phi(a, b) = a + b - \sqrt{a^2 + b^2} = 0 \iff a \ge 0, \, b \ge 0, \, ab = 0$$

Let $\mathbf{F}(\mathbf{Y}) = \mathbf{0}$ denote the stacked equations over horizon $t=1,\dots,T$. For each bounded variable at period $t$, the equality condition is replaced by $\Phi(y_{i,t} - \underline{y}_i, \lambda_{i,t}) = 0$.

The generalized Jacobian $\partial_B \Phi$ is semismooth:

$$\frac{\partial \Phi}{\partial a} = 1 - \frac{a}{\sqrt{a^2 + b^2}}, \quad \frac{\partial \Phi}{\partial b} = 1 - \frac{b}{\sqrt{a^2 + b^2}}$$

Puremacro assembles the stacked block-tridiagonal Jacobian directly in sparse format, solving the entire non-linear trajectory in $O(T)$ operations with superlinear local convergence.

```python
from puremacro.dsge import read_mod, solve_perfect_foresight

MOD_ZLB = """
var y pi i g;
varexo eps_g;
parameters beta sigma kappa phi_pi phi_y rho_g ibar;
beta = 0.99; sigma = 1.0; kappa = 0.1; phi_pi = 1.5; phi_y = 0.125;
rho_g = 0.8; ibar = 0.01;

model;
  y = y(+1) - (1/sigma) * (i - ibar - pi(+1)) + g;
  pi = beta * pi(+1) + kappa * y;
  [name='policy rule', mcp='i > 0'] i = ibar + phi_pi * pi + phi_y * y;
  g = rho_g * g(-1) + eps_g;
end;

initval; y = 0; pi = 0; i = ibar; g = 0; end;
"""

model = read_mod(MOD_ZLB)

# Demand falls by 4% at date 1; the bound holds on the tagged policy rule
res_mcp = solve_perfect_foresight(
    model,
    periods=60,
    shocks={"eps_g": [-0.04]},
    mcp=True,
)
assert res_mcp.converged and res_mcp.path["i"].min() >= 0.0

# The same shock without the bound: the policy rate goes negative
free = solve_perfect_foresight(model, periods=60, shocks={"eps_g": [-0.04]})

print(f"Converged in {res_mcp.iterations} iterations.")
print("Dates at the bound:", res_mcp.binding_periods["i"])
print(res_mcp.path["y"].iloc[0], free.path["y"].iloc[0])
res_mcp.plot(variables=["y", "pi", "i"], title="Demand shock with the lower bound")
```

The bound holds for eight periods and the output gap falls by 25 percent at date
1, against 6 percent when the policy rate can follow the rule. The equation is written without `max(0, ...)`:
the tag replaces it by the complementarity condition. Load the file with
`read_mod`, which does not need a linear solution; `load_mod` differentiates the
model at the steady state and rejects a rule whose kink lies there.

Without tags, give the bounds in Python and name the equation each one relaxes:
`mcp_bounds={"i": (0.0, None)}, mcp_equations={"i": (2, 1)}` for the third
equation, whose residual (left minus right side) is nonnegative at the bound.
Use `None` or an infinite value for an absent bound. Without a tag or
`mcp_equations` the call raises and lists the candidate equations, because
relaxing the IS curve instead of the policy rule is a different model. See [variables, equation rows and signs](dsge_transitions.md#complementarity-variables-equation-rows-and-signs).
`mcp=True` raises when the model has no tags and no bounds are given.

---

## 4. Multi-Constraint OccBin & Piecewise Kalman Filter

`solve_pruned_occbin` currently supports two checked limits: linear OccBin
(including anticipated shocks and binding regimes), and a nonlinear
second-order pruned path with a single initial innovation whose constraint
stays slack. `order=1` or `sigma=0` explicitly selects linear OccBin.
Nonlinear binding episodes and nonlinear anticipated future innovations raise
`NotImplementedError`: they need regime-specific second-order decision rules.
Unconstrained curvature cannot simply be added to a constrained path because
it may violate the other equilibrium equations. Second-order solver failures
are propagated rather than silently returning a first-order result.

### 4.1 Multi-Constraint Piecewise Linear Architecture

**OccBin (Guerrieri & Iacoviello 2015)** approximates models with occasionally binding constraints by defining piecewise linear regimes:
- Reference unconstrained regime: $A_0 y_t + A_+ \mathbb{E}_t y_{t+1} + A_- y_{t-1} + C_0 = 0$
- Constrained regimes ($k=1,\dots,K$): $A_0^{(k)} y_t + A_+^{(k)} \mathbb{E}_t y_{t+1} + A_-^{(k)} y_{t-1} + C_0^{(k)} = 0$

Puremacro 2.8.0 extends OccBin to **$K \ge 2$ simultaneous constraints**, supporting up to $2^K$ discrete regimes (such as joint monetary ZLB and collateral borrowing limits).

The algorithm:
1. Initializes a regime sequence guess $(r_1, \dots, r_H)$ across horizon $H$.
2. Performs backward time-varying Riccati recursions:

$$P_t = - (A_0^{(r_t)} + A_+^{(r_t)} P_{t+1})^{-1} A_-^{(r_t)}$$

3. Simulates forward state trajectories and updates shadow multiplier values.
4. Checks convergence of the binding sequence.

#### The `solve_multiconstraint_occbin` API

The multi-constraint solver **predates 3.4.0** — it shipped in 2.8.0 —
and 3.4.0 extends and hardens it rather than introducing it: the regime
splice now carries *every* row in which a constrained model differs from
the reference, non-convergence is reported instead of implied, and the
pairing rules below are enforced with `ValueError`.

```text
solve_multiconstraint_occbin(
    m_unconstrained: LinearModel,
    m_constrained_dict: Mapping[str, LinearModel] | Sequence[LinearModel],
    shock_seq: np.ndarray,                       # (n_shocks,) or (horizon, n_shocks)
    constraints: Mapping[str, OccBinConstraint]
                 | Sequence[OccBinConstraint]
                 | None = None,
    horizon: int = 40,
    max_iter: int = 50,
) -> OccBinResult
```

**One model per constraint, paired one-to-one.** `m_constrained_dict`
holds the model in which *that* constraint, and only that one, binds;
`constraints` must be a mapping with exactly the model keys, a sequence
in the model order, or a single constraint when there is a single model.
Mismatched keys, a wrong-length sequence, or one constraint offered for
several models each raise `ValueError` — the solver never guesses a
pairing. Passing `constraints=None` deduces each constraint from its
model (the pegged variable, $-c/a$ as the threshold, the operator read
off the key or the sign of the threshold).

**The regime sequence is a bitmask.** `result.regimes[t]` is an integer
whose bit $k$ is set when constraint $k$ — the $k$-th entry of
`m_constrained_dict` — binds in period $t$. With two constraints:
`0` neither, `1` the first only, `2` the second only, `3` both. That is
why regime counts are written as mask tests rather than equality tests:

```python
import numpy as np
from puremacro.dsge import build_dynare, OccBinConstraint, solve_multiconstraint_occbin

params = {
    "beta": 0.99, "sigma": 1.0, "kappa": 0.15, "phi_pi": 1.5, "phi_y": 0.25,
    "rho_r": 0.6, "rho_b": 0.5, "rho_g": 0.7, "gamma_y": 0.2, "chi": 0.1,
    "r_ss": 0.015, "b_bar": 0.02,
}
variables = ["y", "pi", "r", "b", "g"]
shocks = ["eps_g", "eps_r", "eps_b"]


def ref_eqs(lead, curr, lag, s, p):          # reference: no constraint binds
    return [
        curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g + p.chi * curr.b,
        curr.pi - p.beta * lead.pi - p.kappa * curr.y,
        curr.r - (p.rho_r * lag.r + (1.0 - p.rho_r)
                  * (p.phi_pi * curr.pi + p.phi_y * curr.y) + s.eps_r),
        curr.b - (p.rho_b * lag.b + p.gamma_y * curr.y + s.eps_b),
        curr.g - p.rho_g * lag.g - s.eps_g,
    ]


def zlb_eqs(lead, curr, lag, s, p):          # only the ZLB binds
    eqs = ref_eqs(lead, curr, lag, s, p)
    eqs[2] = curr.r - (-p.r_ss)
    return eqs


def borr_eqs(lead, curr, lag, s, p):         # only the borrowing cap binds
    eqs = ref_eqs(lead, curr, lag, s, p)
    eqs[3] = curr.b - p.b_bar
    return eqs


ss = {v: 0.0 for v in variables}
kw = dict(variables=variables, shocks=shocks, params=params, steady_state=ss)
m_ref = build_dynare(ref_eqs, **kw)
m_zlb = build_dynare(zlb_eqs, check_steady_state=False, strict=False, **kw)
m_borr = build_dynare(borr_eqs, check_steady_state=False, strict=False, **kw)

c_zlb = OccBinConstraint(variable="r", threshold=-params["r_ss"], operator="<")
c_borr = OccBinConstraint(variable="b", threshold=params["b_bar"], operator=">")

shock_seq = np.zeros((40, 3))
shock_seq[0, 0] = -0.06      # eps_g: demand contraction
shock_seq[0, 2] = 0.05       # eps_b: credit surge

res = solve_multiconstraint_occbin(
    m_unconstrained=m_ref,
    m_constrained_dict={"zlb": m_zlb, "borrowing": m_borr},
    shock_seq=shock_seq,
    constraints={"zlb": c_zlb, "borrowing": c_borr},
    horizon=40,
)

regimes = np.asarray(res.regimes)
print(res.converged, res.iterations)          # True 3
print(regimes[:12])                           # [3 1 1 0 0 0 0 0 0 0 0 0]
print(np.sum((regimes & 1) == 1))             # 3 — ZLB binds, alone or jointly
print(np.sum(regimes == 3))                   # 1 — BOTH bind
print([c for c in res.shadow_path.columns if c.endswith("_shadow")])
#                                             # ['r_shadow', 'b_shadow']
```

`result.constraints` maps each model key to the constraint actually
used, and `result.shadow_path` adds one `<variable>_shadow` column per
constraint (`r_shadow`, `b_shadow` above), which is what the
complementary-slackness check reads.

**Non-convergence is now reported, not implied.** `result.converged` is
`True` only when the regime iteration reached a fixed point, the returned
path respects every constraint where that is meaningful for its style,
and every constraint is slack in the final period so the terminal
condition is verified. Otherwise the function returns `converged=False`
**and emits a single `UserWarning` naming every reason** — `max_iter`
exhausted, a regime cycle damping could not break, a violated bound, a
constraint still binding at $T$. The path that comes back is then the one
solved under `result.regimes`: a diagnostic, not a solution.

Other `ValueError` conditions: a non-positive `horizon` or `max_iter`, no
constrained model at all, a constraint naming an unknown variable or
`relax_variable`, a constrained model identical to the reference, two
constrained models rewriting the same equation row, and an alternative
regime that pegs a variable in a row that does not determine it in the
reference model without a `relax_variable` (the relax test would be
vacuous).

### 4.2 The Piecewise Kalman Filter (Giovannini et al. 2021)

Estimating models with occasionally binding constraints historically required particle filtering or nonlinear likelihood inversions. 

The **Piecewise Kalman Filter (PKF)** of **Giovannini, Pfeiffer, and Ratto (2021, *Journal of Economic Dynamics and Control*)** solves this problem by embedding the piecewise linear state space directly within forward filtering.

Without constraints this is the ordinary Kalman filter. With them, at each date:

1. **Forecast step**: given the filtered state $\hat{x}_{t-1|t-1}$, its covariance $P_{t-1|t-1}$ and a conjectured sequence of regimes $r$, the OccBin backward recursion, with no expected future shocks, gives the transition matrix $T_t(r)$, the constant $c_t(r)$ and the shock loadings of the date.
2. **Measurement update**: the forecast error is $v_t = y_t - Z \hat{x}_{t|t-1} - d_t$, its covariance is $F_t = Z P_{t|t-1} Z^\top + H$, and the Kalman gain updates the state.
3. **Regime check**: the path that starts from the estimated state and shocks has to call for the same regimes. If it does not, the conjecture is updated and the date is filtered again.

The log-likelihood adds up the Gaussian density of the dates:

$$\ln L(Y \mid \theta) = - \frac{1}{2} \sum_{t=1}^T \left( n_y \ln(2\pi) + \ln |F_t| + v_t^\top F_t^{-1} v_t \right)$$

**Data.** Pass one column per observable in the units of the model, with the steady state in it, as for `method="kalman"`: $d_t$ is the steady state (its log for a variable the model has in logs) and moves with the parameters. If your data are deviations from the steady state, pass `prefilter=True`. The sample mean is not the steady state when the bound binds in part of the sample, so do not demean the data.

**Measurement error.** $H$ holds the variances the model declares for its observables (`var y; stderr 0.1;` in the `shocks` block). In an estimation, `measurement_error={"y": 0.1}` replaces them and `stderr y` in `estimated_params` estimates one; `piecewise_kalman_filter` takes the whole matrix in `H=`.

**Accuracy.** The likelihood is exact when the observables reveal the shocks: as many observables as shocks and no measurement error. Otherwise each date takes the regime of the estimated shocks, which is the approximation of the paper. With measurement error the likelihood of simulated samples usually equals that of Dynare 7.2 to four decimals. At a date that several sequences of regimes explain, the two programs may find different ones, and the values can then differ by some tenths of a log point without a warning. One case matters in practice: when the policy rate is observed and the model has a policy shock, the data do not show how far below zero that shock would have taken the rate, and the likelihood of the coefficients of the policy rule is only approximate. Check such an estimation on data simulated from the model.

**What is reported.** `converged` is `False`, and a warning gives the dates, when no sequence of regimes agrees with its own path or a constraint is still expected to bind at the end of `horizon` (30 periods by default). A few dates of the first kind are usual with measurement error. An observation the model cannot produce, such as a rate below its floor without measurement error, gives a likelihood of zero and a warning that names the series.

### 4.3 Bayesian Estimation with PKF

The example simulates 120 quarters of a small New Keynesian model with a floor of zero on the policy rate and recovers the parameters behind them. It takes about half a minute because the chains are short: for a result you report, use 5,000 draws per chain or more.

```python
import numpy as np
import pandas as pd
from puremacro.dsge import load_mod, OccBinConstraint, solve_occbin
from puremacro.dsge.priors import BetaPrior, GammaPrior, NormalPrior

MODEL = """
var y pi i i_notional g;                      // percent, quarterly
varexo e_g e_pi;
parameters rho phi kappa r_ss pi_ss;
rho = 0.8;  phi = 1.5;  kappa = 0.1;  r_ss = 1;  pi_ss = 1;
model(linear);
  y = y(+1) - (i - pi(+1) - r_ss) + g;
  pi - pi_ss = 0.99*(pi(+1) - pi_ss) + kappa*y + e_pi;
  i_notional = r_ss + pi_ss + phi*(pi - pi_ss) + 0.25*y;
  i = i_notional;
  g = rho*g(-1) + e_g;
end;
initval;  y = 0;  pi = 1;  i = 2;  i_notional = 2;  g = 0;  end;
shocks;  var e_g;  stderr 0.8;  var e_pi;  stderr 0.3;  end;
varobs y pi;
"""

# The same model with the policy rate at zero. On its own it has no unique
# solution, which is what strict=False allows.
m_ref = load_mod(MODEL)
m_zlb = load_mod(MODEL.replace("i = i_notional;", "i = 0;"), strict=False)

# The threshold is a deviation from the steady state: i < 0 is i - 2 < -2.
zlb = OccBinConstraint(variable="i", threshold=-m_ref.steady_state["i"], operator="<")

# 120 quarters from known parameters: rho = 0.8, phi = 1.5 and a demand shock
# with standard deviation 0.8. Demand g is the only state, so each quarter is
# the first period of the path that starts from its g.
rng = np.random.default_rng(0)
g, quarters = 0.0, []
for t in range(120):
    g = 0.8*g + 0.8*rng.standard_normal()
    path = solve_occbin(m_ref, m_zlb, zlb, horizon=40,
                        shock_sequence={"e_g": [g], "e_pi": [0.3*rng.standard_normal()]})
    quarters.append(path.simulated_path.iloc[0] + m_ref.steady_state)
data = pd.DataFrame(quarters, index=pd.period_range("1996Q1", periods=120, freq="Q"))
print((data["i"] < 1e-9).sum())               # 21 quarters at zero

res_est = m_ref.estimate(
    data[["y", "pi"]],
    method="piecewise_kalman",
    m_constrained_dict={"zlb": m_zlb},
    constraints={"zlb": zlb},
    priors={
        "rho": BetaPrior(0.7, 0.1),
        "phi": NormalPrior(1.7, 0.2, lb=1.01),
        "SE_e_g": GammaPrior(0.6, 0.3),       # standard deviation of e_g
    },
    mode_compute="csminwel",
    n_draws=500, n_chains=2, burn_in=200, seed=0,
)
print(res_est.summary().round(2)[["mean", "q5", "q95"]])
#         mean    q5   q95
# rho     0.80  0.79  0.82
# phi     1.47  1.24  1.69
# SE_e_g  0.78  0.67  0.87
```

- **The threshold is a deviation from the steady state of the reference model.** A floor of zero is `-i_ss`, not 0. When it is the value at which the constrained model holds the rate, it moves with the parameters at each draw; a warning gives both numbers when they differ.
- The constraint can be on `i` or on the notional rate `i_notional`: the results are the same.
- The bound can be estimated. Declare it as a parameter of the constrained model (`i = elb;`), give `elb` a prior, and use as threshold the value `elb` has in that model minus the steady state of `i`.
- With several constraints, give each its model and its `OccBinConstraint` under the same key of the two dictionaries.
- The likelihood jumps where a quarter enters or leaves the bound, in this method as in the exact one, so the mode search may stop at a local maximum. Read the posterior from the draws, and compare the chains.
- `method="nuts"` with `constraint=` is a different likelihood. It takes the shocks as given and assumes that all of them are known from the first date, so it suits one episode set off by the shocks of its first date. For a sample in which each quarter brings its own surprise, use `method="piecewise_kalman"`.

---

## 5. Sequential Monte Carlo (SMC) & Particle Filtering

### 5.1 The Herbst & Schorfheide (2014, 2015) SMC Algorithm

Standard Random Walk Metropolis-Hastings (RWMH) algorithms struggle on complex macroeconomic likelihood surfaces characterized by multiple local modes, ridge collinearities, and flat parameter directions.

Puremacro implements the **Sequential Monte Carlo (SMC)** algorithm of **Herbst & Schorfheide (2014, *Journal of Applied Econometrics*; 2015, *Princeton University Press*)**. SMC bridges the prior $\pi(\theta)$ to the posterior $p(\theta|Y)$ through a sequence of $N$ intermediate tempered distributions:

$$\pi_n(\theta) \propto \pi(\theta) \left[ p(Y \mid \theta) \right]^{\phi_n}, \quad 0 = \phi_0 < \phi_1 < \dots < \phi_N = 1$$

Key features:
1. **Adaptive Tempering**: Instead of a fixed grid, puremacro dynamically chooses $\phi_{n+1}$ by solving:

$$\text{ESS}(\phi_{n+1}) = \alpha^* \cdot N_{\text{particles}}$$

using a 1D bisection solver, ensuring optimal particle diversity across stages.
2. **Systematic Resampling**: Particles with low weights are resampled when effective sample size falls below the threshold $ESS < 0.5 N_{part}$.
3. **Particle Mutation**: Resampled particles mutate through multiple steps of Metropolis-Hastings with empirical covariance matrix $\Sigma_n = \text{Cov}_\pi(\theta)$ and adaptive scaling factor $c_n$.

### 5.2 Exact Marginal Data Density (MDD)

A decisive advantage of SMC over MCMC is the exact computation of the **Marginal Data Density (MDD)** $\ln p(Y)$ as a cumulative product of stage normalizing constants:

$$\ln \hat{p}(Y) = \sum_{n=1}^N \ln \left( \frac{1}{M} \sum_{m=1}^M w_n^{(m)} \right)$$

where $w_n^{(m)} = [p(Y \mid \theta_{n-1}^{(m)})]^{\phi_n - \phi_{n-1}}$ are the incremental importance weights. Puremacro also reports the asymptotic numerical standard error $\text{SE}(\ln \hat{p}(Y))$.

### 5.3 Nonlinear Bootstrap Particle Filter

For nonlinear DSGE models (orders 2 and 3) or non-Gaussian measurement densities, puremacro provides a native pure-NumPy **Bootstrap Particle Filter**:
- Propagates particles through the pruned nonlinear state equations.
- Reweights particles against empirical observation densities.
- Evaluates the exact nonlinear log-likelihood with systematic resampling.

```python
# requires: your own model file and the observed series in macro_data
from puremacro.dsge import load_mod
from puremacro.dsge.smc import SMCSampler

model = load_mod("smets_wouters_07.mod")

# Configure SMC Sampler
smc = SMCSampler(
    model,
    data=macro_data,
    varobs=["dy", "dc", "dinve", "dw", "pinf", "robs", "labobs"],
    n_particles=2000,
    n_stages=50,
    adaptive_tempering=True,
    target_ess=0.5,
    seed=123,
)

# Sample posterior
res_smc = smc.sample()

print(f"Log Marginal Data Density (MDD): {res_smc.mdd:.3f} +/- {res_smc.mdd_se:.3f}")
print(res_smc.posterior_summary)

# Visual stage diagnostics
res_smc.plot_stages()
res_smc.plot_posterior()
```

---

## 6. Nonlinear Ramsey Optimal Policy & BGP Detrending

### 6.1 Automated Ramsey Optimal Policy

Under commitment, a benevolent policymaker maximizes intertemporal household welfare subject to the decentralized structural equilibrium conditions of the economy:

$$\max_{\{y_t\}_{t=0}^\infty} \mathbb{E}_0 \sum_{t=0}^\infty \beta^t U(y_t) \quad \text{s.t.} \quad \mathbb{E}_t f(y_{t+1}, y_t, y_{t-1}, u_t) = 0$$

Puremacro's `ramsey_model` (`puremacro.dsge.ramsey`) sets this problem up from an objective string and solves it to first order, as Dynare's `ramsey_model` followed by `stoch_simul(order=1)` does:
1. Forms the planner's Lagrangian:

$$\mathcal{L} = \mathbb{E}_0 \sum_{t=0}^\infty \beta^t \left[ U(y_t) + \lambda_t^\top f(y_{t+1}, y_t, y_{t-1}, u_t) \right]$$

2. Derives the First-Order Conditions (FOCs) symbolically over the expression DAG, with respect to every endogenous variable $y_{i,t}$ and Lagrange multiplier $\lambda_{j,t}$. `focs` holds them as readable equations in Dynare syntax and `foc_nodes` as expression trees. If the objective has a lead or a lag, as in the smoothing term $(i_t - i_{t-1})^2$, its neighbouring periods enter in the same way as those of $f$.

$$\frac{\partial U(y_t)}{\partial y_{i,t}} + \left[ \frac{\partial f(y_{t+1}, y_t, y_{t-1}, u_t)}{\partial y_{i,t}} \right]^\top \lambda_t + \beta^{-1} \left[ \frac{\partial f(y_t, y_{t-1}, y_{t-2}, u_{t-1})}{\partial y_{i,t}} \right]^\top \lambda_{t-1} + \beta \mathbb{E}_t \left[ \frac{\partial f(y_{t+2}, y_{t+1}, y_t, u_{t+1})}{\partial y_{i,t}} \right]^\top \lambda_{t+1} = 0$$

3. Solves these conditions for the steady state $(\bar y, \bar\lambda)$ of the optimal policy and linearizes them there. The multipliers are generally not zero, so the curvature of the constraints enters the linearized conditions. The state vector is augmented with the multipliers $\lambda_t$ and, for some nonlinear models, with auxiliary variables for second leads and lags.
4. Solves the saddle-path equilibrium with Klein QZ. The law of motion is the same for the Ramsey plan chosen at $t_0$ and for the timeless-perspective rule (Woodford 2003); impulse responses start from the steady state with $\lambda_{-1} = 0$, where the two coincide (see [DSGE Frontier, §1.3](dsge_phase_c.md)).

Nonlinear problems need the equations themselves: pass `.mod` text, or a model loaded from it. A model built from Python functions carries only its linearization, which is enough when the model is linear or when the objective is stationary at the model's steady state (a quadratic loss centred on it, as in the example below); otherwise `ramsey_model` raises an error. The search for the steady state starts from `steady_state_model`, `initval` or `guess={...}`, and fails with a `SteadyStateError` rather than linearizing at an arbitrary point. On a linear model with a quadratic loss the solution is that of `lq_commitment`.

The model below has two equations for three variables: the interest rate `i` is the instrument and has no rule. `load_mod` needs as many equations as variables, so the `.mod` text goes to `ramsey_model` directly, with the instrument named.

```python
from puremacro.dsge import ramsey_model

# Canonical 3-equation New Keynesian model without a policy rule: the planner's
# constraints are the IS curve and the Phillips curve, and i is the instrument.
NK_MOD = """
var x pi i;
varexo eps_u;
parameters beta sigma kappa;
beta = 0.99; sigma = 1.0; kappa = 0.15;

model;
  x = x(+1) - (1/sigma) * (i - pi(+1));
  pi = beta * pi(+1) + kappa * x + eps_u;
end;
"""

# Optimal commitment policy minimizing the quadratic loss L = pi^2 + 0.1 * x^2
ramsey_res = ramsey_model(
    NK_MOD,
    objective="pi^2 + 0.1 * x^2",
    planner_discount=0.99,
    instruments=["i"],
)

print("Ramsey FOCs:")
for eq in ramsey_res.focs:
    print(" ", eq)

# Responses to a cost-push shock satisfy the commitment target criterion
# pi_t = -(0.1 / kappa) * (x_t - x_{t-1}): pi_0 = 0.6274, x_0 = -0.9411
print(ramsey_res.irf("eps_u", horizon=4).round(4))

# Impulse responses of the endogenous variables and the multipliers
fig = ramsey_res.plot(shock="eps_u", horizon=20)
```

### 6.2 Balanced Growth Path (BGP) Detrending

Empirical macro models often feature non-stationary deterministic trends (e.g. labor-augmenting technological growth $A_t = \gamma^t A_0$ or investment-specific technical progress).

Puremacro provides automated Balanced Growth Path (BGP) stationarization:
- Declare trend variables: `trend_var A;` or `log_trend_var a;`
- Assign deflators to trending variables: `var(deflator=A) Y C I;`
- Puremacro automatically generates the stationary transformed system $y_t^* = Y_t / A_t$ and derives the steady state along the balanced growth path.

---

## 7. Summary Comparison Matrix

| Capability | Module | Input Class | Output Class | Key Analytical Method |
| :--- | :--- | :--- | :--- | :--- |
| **Order-3 Perturbation** | `puremacro.dsge.pruning` | `LinearModel` / `.mod` | `Order3PrunedSolution` | 3-Fold Schur Sylvester & Andreasen Pruning |
| **Deterministic Transitions** | `puremacro.dsge.perfect_foresight` | `LinearModel` / `.mod` | `PerfectForesightResult` | Newton-Raphson sparse block-tridiagonal solve |
| **Complementarity MCP** | `puremacro.dsge.perfect_foresight` | `LinearModel` / `.mod` | `MCPResult` | Semismooth Newton & Fischer-Burmeister |
| **Multi-Constraint OccBin** | `puremacro.dsge.occbin` | Dict of `LinearModel` | `OccBinResult` | Guerrieri-Iacoviello Riccati iterations |
| **Piecewise Kalman Filter** | `puremacro.dsge.estimate` | `LinearModel` + Dict | `PiecewiseKalmanResult` | Giovannini-Pfeiffer-Ratto likelihood |
| **Sequential Monte Carlo** | `puremacro.dsge.smc` | `LinearModel` + Data | `SMCResult` | Herbst-Schorfheide adaptive tempering |
| **Particle Filter** | `puremacro.dsge.smc` | `Order3PrunedSolution` | `tuple[float, np.ndarray]` | Bootstrap sequential importance resampling |
| **Ramsey Optimal Policy** | `puremacro.dsge.ramsey` | `LinearModel` / `.mod` + Obj | `RamseyResult` | First-order conditions linearized at the optimal policy's steady state + Klein QZ |
| **BGP Detrending** | `puremacro.dsge._parser` | `.mod` with `deflator` | `ParsedModelDAG` | Automated algebraic stationarization |

---

## 8. References

- **Andreasen, M. M., Fernández-Villaverde, J., & Rubio-Ramírez, J. F. (2018)**. *The Pruned State-Space System for Non-Linear DSGE Models: Theory and Empirical Applications*. Review of Economic Studies, 85(1), 1–49.
- **Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021)**. *Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models*. Econometrica, 89(6), 2787–2815.
- **Boucekkine, R. (1995)**. *An Alternative Methodology for Solving Nonlinear Forward-Looking Models*. Journal of Economic Dynamics and Control, 19(4), 711–734.
- **Brock, W. A., & Mirman, L. J. (1972)**. *Optimal Economic Growth and Uncertainty: The Discounted Case*. Journal of Economic Theory, 4(3), 479–513.
- **Clarida, R., Galí, J., & Gertler, M. (1999)**. *The Science of Monetary Policy: A New Keynesian Perspective*. Journal of Economic Literature, 37(4), 1661–1707.
- **Coeurdacier, N., Rey, H., & Winant, P. (2011)**. *The Risky Steady State*. American Economic Review, 101(3), 398–401.
- **Dennis, R. (2007)**. *Optimal Policy in Rational Expectations Models: New and Alternative Solutions*. Journal of Economic Dynamics and Control, 31(12), 3959–3983.
- **Giovannini, M., Pfeiffer, P., & Ratto, M. (2021)**. *The Piecewise Kalman Filter for Occasionally Binding Constraints*. Journal of Economic Dynamics and Control, 128, 104128.
- **Guerrieri, L., & Iacoviello, M. (2015)**. *OccBin: A Toolkit for Solving Dynamic Models with Occasionally Binding Constraints Easily*. Journal of Monetary Economics, 75, 38–54.
- **Herbst, E., & Schorfheide, F. (2014)**. *Sequential Monte Carlo Sampling for DSGE Models*. Journal of Applied Econometrics, 29(7), 1073–1098.
- **Herbst, E., & Schorfheide, F. (2015)**. *Bayesian Estimation of DSGE Models*. Princeton University Press.
- **Juillard, M. (1996)**. *Dynare: A Program for the Resolution and Simulation of Dynamic Models with Forward-Looking Variables Through the Use of a Relaxation Algorithm*. CEPREMAP Working Paper 9602.
- **Klein, P. (2000)**. *Using the Generalized Schur Form to Solve a System of Linear Expectational Difference Equations*. Journal of Economic Dynamics and Control, 24(10), 1405–1423.
- **Woodford, M. (2003)**. *Interest and Prices: Foundations of a Theory of Monetary Policy*. Princeton University Press.
