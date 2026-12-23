> 🇬🇧 English · 🇪🇸 [Español](es/dsge_parity_surface.md)

# DSGE Parity Surface, Advanced Simulation & Parity Dashboard

This page describes selected DSGE simulation and comparison interfaces. It does not establish the full Dynare surface or general numerical parity. See [structural validation status](STRUCTURAL_VALIDATION_STATUS.md) for independently checked cases and current limitations.

This milestone delivers four core macroscopic capabilities:
1. **`stoch_simul` Filtering & Simulation Surface**: Spectral density integration via Gauss-Legendre quadrature for theoretical HP and bandpass filtering, one-sided recursive Kalman HP filter, full cross-variable autocorrelation matrices, contemporaneous correlations, and empirical simulation moments (`simul_replic`).
2. **Extended Path Non-Linear Stochastic Simulation (Fair & Taylor 1983)**: Global dynamic simulation without perturbation Taylor truncations, driven by a sparse SuperLU stacked Newton boundary-value solver with exact linear model invariance.
3. **Advanced Forecasting & Shock Decompositions**: Waggoner & Zha (1999) conditional forecasting via structural shock inversion, `.mod` `shock_groups;` grammar blocks with exact machine-precision adding-up decompositions, Bayesian impulse response function (IRF) fan charts, prior predictive analysis, and tunable `qz_criterium` for unit-root and cointegrated systems.
4. **Dynare comparisons** use caller-supplied `oo_.dr` mappings and moments in Python, or a labeled first-order IRF reference in the CLI. The caller reads any MAT file.

---

## 1. Overview & Architecture

The puremacro DSGE engine bridges exact analytical solutions, higher-order perturbation with state pruning, and non-linear sequence-space transitions. Supported syntax and numerical methods form a subset; migration requires model-specific checks.

| Module | Core Capability | Key Method / Algorithm | Benchmark Reference |
| :--- | :--- | :--- | :--- |
| `puremacro.dsge._moments` | Spectral filtering & simulation moments | Gauss-Legendre quadrature & forward Kalman filter | Hodrick & Prescott (1997); Stock & Watson (1999) |
| `puremacro.dsge.extended_path` | Extended Path non-linear simulation | Stacked SuperLU Newton engine with zero future shock expectations | Fair & Taylor (1983); Adjemian & Juillard (2014) |
| `puremacro.dsge.conditional` | Conditional forecasting | Structural shock inversion ($U = R^{-1} d$) | Waggoner & Zha (1999) |
| `puremacro.dsge.shock_groups` | Grouped shock decompositions | Exact historical attribution with adding-up balance | Dynare 4.6+ / 5.x / 6.x specification |
| `puremacro.dsge.bayesian` | Bayesian IRFs & Prior Predictive | Posterior fan charts & prior simulation | Geweke (1999); Herbst & Schorfheide (2015) |
| `puremacro.dsge.parity` | Parity Dashboard & Verification | Automated golden comparisons & scorecard generation | Pfeifer (2014); Dynare Benchmark Suite |
| `puremacro.dsge.cli` | First-order steady states and IRFs | Compare one labeled JSON export | Dynare 7.2 stock timing examples |

---

## 2. `stoch_simul` Filtering & Simulation Surface

### 2.1 Theoretical Spectral Density Filtering

In linear or linearized DSGE models, the state-space representation dates state deviations $x_t$ and observed/target variables $v_t$:

$$x_{t+1} = G x_t + N u_t, \quad v_t = M_x x_t + M_u u_t, \quad u_t \sim \mathcal{N}(0, \Sigma_u)$$

The continuous spectral density matrix of $v_t$ at frequency $\omega \in [-\pi, \pi]$ is:

$$S_v(\omega) = \frac{1}{2\pi} H(e^{-i\omega}) \Sigma_u H(e^{i\omega})^\top$$

where the transfer function is $H(e^{i\omega}) = M_x (e^{i\omega} I_{n_x} - G)^{-1} N + M_u$.

When a linear filter with squared frequency-response gain $|\Phi(\omega)|^2$ is applied, the theoretical filtered autocovariance at lag $k$ is evaluated by integrating over frequencies:

$$\Gamma_k^{filtered} = \int_{-\pi}^\pi |\Phi(\omega)|^2 S_v(\omega) e^{i\omega k} \, d\omega = 2 \int_0^\pi |\Phi(\omega)|^2 \operatorname{Re}\left[ S_v(\omega) e^{i\omega k} \right] \, d\omega$$

Puremacro splits the integration interval into panels and applies a 128-node Gauss-Legendre rule to each one. A root $r e^{\pm i\theta}$ of the transition matrix with $r$ close to one gives the spectrum a peak of width about $1 - r$ at the frequency $\theta$, so the panels narrow towards every such frequency. For an AR(2) with a 20-quarter cycle and $r = 0.995$, a single rule over $[0, \pi]$ would report an HP(1600) variance of 275 where the exact value is 455.5. If the filter lets a unit root through, the variance is infinite and the call raises `ValueError`. The HP filter removes unit roots at frequency zero, so an I(1) variable has finite HP-filtered moments.

#### Supported Spectral Filters

1. **Hodrick-Prescott Filter (`hp_filter = lambda`)**:
   $$|\Phi_{HP}(\omega)|^2 = \left(\frac{4\lambda (1 - \cos\omega)^2}{1 + 4\lambda (1 - \cos\omega)^2}\right)^2$$
   where $\lambda = 1600$ for quarterly data, $\lambda = 6.25$ for annual data, and $\lambda = 129600$ for monthly data.
2. **Frequency Bandpass Filter (`bandpass_filter = [low, high]`)**:
   Ideal bandpass filter retaining periodicities between periods $p_{high} = 2\pi/\omega_{low}$ and $p_{low} = 2\pi/\omega_{high}$ (e.g. $[6, 32]$ quarters for business cycles):
   $$|\Phi_{BP}(\omega)|^2 = \begin{cases} 1 & \text{if } \omega_{low} \le \omega \le \omega_{high} \\ 0 & \text{otherwise} \end{cases}$$

Under a filter the `Infinity` row of the variance decomposition splits the filtered variance, as Dynare does, and the reported means are zero. The finite horizons remain the forecast-error decomposition of the unfiltered variable (Dynare's `conditional_variance_decomposition`).

These integrals exist at first order only. At `order=2` or `order=3`, `stoch_simul` applies the filter to simulated series: pass `periods > 0`, and `theoretical_moments` is `None`. Without `periods` it raises `NotImplementedError`, where Dynare stops with "Theoretical filtered moments not implemented above 1st order". A linear model has the same moments at every order and is not refused.

### 2.2 One-Sided Recursive Kalman HP Filter

While the standard two-sided HP filter relies on future data and cannot be applied in real-time causal contexts, the **one-sided HP filter** (`one_sided_hp_filter`) solves the recursive state-space model:

$$\Delta^2 \tau_t = \eta_t, \quad y_t = \tau_t + \varepsilon_t, \quad \frac{\sigma_\varepsilon^2}{\sigma_\eta^2} = \lambda$$

Writing in state space with state vector $s_t = [\tau_t, \tau_{t-1}]^\top$:

$$s_t = \begin{bmatrix} 2 & -1 \\ 1 & 0 \end{bmatrix} s_{t-1} + \begin{bmatrix} 1 \\ 0 \end{bmatrix} \eta_t, \quad y_t = \begin{bmatrix} 1 & 0 \end{bmatrix} s_t + \varepsilon_t$$

Puremacro estimates the causal trend $\tau_{t|t}$ forward using the discrete Kalman filter with backwards linear extrapolation initialization matching Dynare.

### 2.3 Cross-Variable Autocorrelations & Contemporaneous Correlations

Given theoretical or filtered autocovariances $\Gamma_k$, the contemporaneous correlation matrix $R(0)$ and cross-variable autocorrelation matrices $R(k)$ for lags $k = 1, \dots, n$ are defined as:

$$D = \operatorname{diag}(\Gamma_0), \quad R(0) = D^{-1/2} \Gamma_0 D^{-1/2}, \quad R(k) = D^{-1/2} \Gamma_k D^{-1/2}$$

All diagonal entries of $R(0)$ are strictly 1.0, and values are constrained to the mathematical domain $[-1, 1]$.

### 2.4 Empirical Simulation Moments (`simul_replic = M`)

When `simul_replic = M` is specified in `stoch_simul`:
1. The engine simulates $M$ independent Monte Carlo sample paths of length `periods`.
2. Any requested trajectory filter (e.g., two-sided HP or one-sided HP) is evaluated on each replication path.
3. Sample means, standard deviations, variances, and cross-variable autocorrelations are computed across paths.
4. Monte Carlo standard errors $\sigma / \sqrt{M}$ are reported alongside point estimates.

```python
# requires: standalone snippet
from puremacro.dsge import load_mod

# Solve model and compute theoretical HP moments with autocorrelation matrix
m = load_mod("rbc.mod")
m.solve()

# Theoretical moments filtered with HP(1600) and order 4 autocorrelations
res = m.stoch_simul(hp_filter=1600.0, ar=4, contemporaneous_correlation=True)
print(res.summary())

# Empirical Monte Carlo simulation with M=500 replications
res_mc = m.stoch_simul(periods=200, simul_replic=500, hp_filter=1600.0)
print(res_mc.simulated_moments)
```

---

## 3. Extended Path Non-Linear Stochastic Simulation

### 3.1 The Fair & Taylor (1983) Algorithm

The **Extended Path** algorithm (`extended_path`) simulates non-linear dynamic macroeconomic models under rational expectations without Taylor series truncations or dynamic programming grid discretization.

At each simulation date $t = 0, \dots, T-1$:
1. A structural innovation vector $u_t$ is drawn or supplied.
2. Agents are assumed to expect all future innovations beyond period $t$ to be zero:
   $$\mathbb{E}_t[u_{t+s}] = 0 \quad \text{for } s \ge 1$$
3. The forward deterministic boundary problem is stacked over horizon $T_H$:
   $$f(y_{t+1|t}, y_{t|t}, y_{t-1}, u_t) = 0$$
   $$f(y_{t+s+1|t}, y_{t+s|t}, y_{t+s-1|t}, 0) = 0 \quad \text{for } s = 1, \dots, T_H - 1$$
   with terminal condition $y_{t+T_H|t} = y_{ss}$.
4. The system is solved simultaneously using the sparse SuperLU stacked Newton-Raphson engine from `puremacro.dsge.perfect_foresight`.
5. The contemporaneous realization $y_t = y_{t|t}$ is saved, the historical state is updated ($y_{t-1} \leftarrow y_t$), and the solver moves to date $t+1$ warm-starting from the previous path.

### 3.2 Linear Model Invariance

A fundamental correctness property of the Fair-Taylor algorithm is **linear model invariance**: when the model equations $f$ are linear in $(y_{t+1}, y_t, y_{t-1}, u_t)$, the extended path trajectory is mathematically identical to the first-order linear state space simulation:

$$\| y_t^{EP} - y_t^{Linear} \|_\infty \le 10^{-10}$$

Puremacro rigorously verifies this invariance property in its continuous test suite.

```python
# requires: standalone snippet
from puremacro.dsge.extended_path import extended_path

# Run non-linear stochastic simulation over 150 periods with horizon 80
ep_res = extended_path(
    model_or_equations=m,
    periods=150,
    horizon=80,
    seed=42,
    tol=1e-8,
)

# Access simulated paths and generate publication figures
df_sim = ep_res.to_frame()
fig = ep_res.plot(variables=["c", "k", "y", "r"])
```

---

## 4. Advanced Forecasting & Shock Decompositions

### 4.1 Conditional Forecasting (Waggoner & Zha 1999)

In economic policy analysis, central banks frequently construct forecasts conditioned on hypothetical trajectories of specific target variables (e.g., conditioning on a policy interest rate path remaining fixed for 4 quarters).

Following **Waggoner & Zha (1999, *Journal of Economic Dynamics and Control*)**, the conditional forecast solves for the structural innovation sequence $U = [u_1^\top, \dots, u_H^\top]^\top$ satisfying:

$$R \, U = d$$

where $R$ is the stacked impulse response mapping from structural shocks to target variables, and $d$ is the gap between unconditional baseline forecasts and the specified target trajectory.

#### Solution Methods:
- **Covariance-Weighted (`method="covariance_weighted"`)**: Minimizes the Mahalanobis distance $U^\top \Sigma_U^{-1} U$, weighting shocks by their structural probability:
  $$U = \Sigma_U R^\top \left( R \Sigma_U R^\top \right)^{-1} d$$
- **Minimum Energy (`method="minimum_energy"`)**: Minimizes the Euclidean 2-norm $\|U\|_2$:
  $$U = R^\top \left( R R^\top \right)^{-1} d$$

```python
# requires: standalone snippet
from puremacro.dsge.conditional import conditional_forecast

# Enforce interest rate 'r' to 0.015 for the first 4 quarters
cf_res = conditional_forecast(
    model=m,
    conditions={"r": [0.015, 0.015, 0.015, 0.015]},
    horizon=12,
    controlled_shocks=["eps_r"],
    method="covariance_weighted",
)

# Inspect implied structural shocks and fan chart
print(cf_res.shocks)
fig = cf_res.plot(variables=["y", "pi", "r"])
```

Targets, forecasts and bands are values of the variables, also for a log-linear `build` model: 10% above the steady state is `1.10 * m.steady_state["c"]`. Horizon `h` is row `h - 1` of `m.irf(...)`, and `m.simulate(periods=H, shocks=cf_res.shocks, burn=0)`, with `H` the forecast horizon, returns the same path in deviations from the steady state (log deviations for a log-linear model). A nonzero `x0` goes to `simulate` as `initial_state`, an array in the order of `m.states`. To start from the end of a sample, pass `x0=m.smoother(data).terminal_state`.

`ci=` and `n_sims=` describe the experiment of the mean path: the shocks that are not in `controlled_shocks` keep their own distribution, and the controlled ones adjust in every draw so that the targets hold. When every shock is controlled this is the Waggoner–Zha distribution. Up to 7.1.1 the bands were always the Waggoner–Zha ones, which are too narrow when only some shocks are controlled; omit `controlled_shocks` to condition every shock on the targets. Dynare's `conditional_forecast` gives the same bands within the condition window and then sets the controlled shocks to zero.

### 4.2 Grouped Historical Shock Decompositions (`shock_groups;`)

In `.mod` files, users can declare shock group categories:

```dynare
shock_groups;
  'Supply' = ea, eb;
  'Demand' = eq, ec;
  'Monetary Policy' = em;
end;
```

`puremacro.dsge.shock_groups` decomposes historical observed series into these economic categories plus initial condition contributions:

$$y_t^{obs} = \sum_{g \in \text{groups}} y_t^{(g)} + y_t^{(init)}$$

This decomposition preserves **exact adding-up balance** to machine precision ($\le 10^{-12}$).

```python
# requires: standalone snippet
from puremacro.dsge.shock_groups import shock_groups_decomposition

decomp = shock_groups_decomposition(
    model=m,
    data=observed_df,
    groups={
        "Supply": ["ea", "eb"],
        "Demand": ["eq", "ec"],
        "Monetary Policy": ["em"],
    }
)
fig = decomp.plot(variable="y")
```

### 4.3 Bayesian IRF Fan Charts & Prior Predictive Simulation

- **`bayesian_irf`**: Evaluates impulse responses across parameter draws from MCMC or SMC posterior chains, computing point-wise credible intervals (median, 68%, 90%, 95%) and generating fan charts (`BayesianIRFResult`).
- **`prior_predictive`**: Samples parameters from prior distributions and computes unconditional moments and IRF distributions before observing empirical data, diagnosing prior model plausibility (`PriorPredictiveResult`).
- **Tunable `qz_criterium`**: In models with unit roots or cointegrating vectors (such as growth models or monetary models without nominal anchors), the generalized Schur eigenvalue classification boundary can be tuned ($\alpha = 1.0 + \varepsilon$) to prevent spurious instability classifications.

---

## 5. Dynare Parity Dashboard & CLI

### 5.1 Verification Engine & Metrics

The parity harness compares a model with caller-supplied Dynare decision rules or an `oo_` mapping. It does not execute Dynare or read `.mat` files itself. Missing or malformed comparisons are UNAVAILABLE, never a pass. DR-only comparisons do not establish moment or shock-covariance parity. See [current validation limits](STRUCTURAL_VALIDATION_STATUS.md).

The automated test engine checks maximum absolute deviations:

$$\Delta_{max}(A, B) = \max_{i,j} |A_{ij} - B_{ij}|$$

| Metric | Target Array | Tolerance Threshold |
| :--- | :--- | :--- |
| Steady state ($ys$) | `oo_.dr.ys` | $\le 10^{-6}$ |
| Cross state-shock ($ghxu$) | `oo_.dr.ghxu` | $\le 10^{-4}$ |
| Shock curvature ($ghuu$) | `oo_.dr.ghuu` | $\le 10^{-4}$ |
| First-order states ($ghx$) | `oo_.dr.ghx` | $\le 10^{-6}$ (typically $\le 10^{-12}$) |
| First-order shocks ($ghu$) | `oo_.dr.ghu` | $\le 10^{-6}$ (typically $\le 10^{-12}$) |
| Second-order states ($ghxx$) | `oo_.dr.ghxx` | $\le 10^{-4}$ (typically $\le 10^{-10}$) |
| Second-order risk ($ghs2$) | `oo_.dr.ghs2` | $\le 10^{-4}$ (typically $\le 10^{-10}$) |
| Ergodic Means | `oo_.mean` | $\le 10^{-5}$ |
| Ergodic Variances | `oo_.var` | $\le 10^{-5}$ |
| Autocorrelations | `oo_.autocorr` | $\le 10^{-5}$ |

### 5.2 Python API

```python
# requires: standalone snippet
import scipy.io

from puremacro.dsge.parity import verify_dynare_parity, run_parity_suite

# puremacro 4.0.0 reads no MATLAB files: load Dynare's oo_ yourself and pass
# the mapping. Everything downstream is unchanged.
oo = scipy.io.loadmat("sw07_results.mat", squeeze_me=True, struct_as_record=False)

# Single model verification
report = verify_dynare_parity(
    puremacro_model="sw07.mod",
    dynare_output=oo,
    order=2,
)
print(report.to_markdown())

# Suite verification across an entire directory
suite_report = run_parity_suite("models/", dynare_results={"sw07": oo}, order=2)
assert suite_report.passed
```

`M_.Sigma_e` is compared when the puremacro object declares a covariance
(tolerance `shock_cov`, 1e-10, reported in `details["covariance_status"]`).
By default, order-2 second moments follow `stoch_simul(order=2)` without
`pruning`: the risk-corrected mean and first-order second moments. For a
reference from `stoch_simul(order=2, pruning)`, pass `pruning=True`: the
comparison then uses the exact moments of the pruned solution, which reproduce
Dynare 8's to 7e-14 on the five live models, autocorrelations included. Autocorrelation rows of
zero-variance variables that are NaN on both sides are listed in
`details["moments_excluded"]`.

### 5.3 First-order IRFs from the command line

From the repository root, compare the [two stock conventions](dsge_mod_inspection.md#beginning-of-period-stocks)
against independent Dynare 7.2 exports. The CLI runs PureMacro locally. It
never launches Dynare or MATLAB, runs external scripts or reads MAT files.

```bash
cd tests/fixtures/dynare_irf
puremacro-dynare parity stock_begin.mod --reference stock_begin.json --format json
puremacro-dynare parity stock_end.mod --reference stock_end.json
```

Use a trusted `puremacro.dynare.irf.v1` JSON export like `stock_begin.json`.
It records `dynare_version`, the exact UTF-8 file's `source_sha256`, `order=1`,
`impact=0`, `periods`, `shock` and `shock_size`. Each endogenous variable must
appear in both `steady_state` (level) and `irfs` (deviations in model units).
Dynare's `irf=4` gives four entries, from impact through horizon 3. The
innovation must equal one declared standard deviation. The CLI accepts a
standalone file without macros, a diagonal shock covariance and a single
`stoch_simul` command covering all variables.

With `--reference`, the exit code is 0 for agreement within `--tol` (absolute,
default `1e-10`), 1 for disagreement or 2 for unavailable comparisons.
The report gives the maximum error and first difference, checking steady
states before responses in chronological order. Agreement covers only these
levels and this shock path. Use the Python API for decision rules and moments.

To regenerate the two fixtures, set `DYNARE_MATLAB` to the trusted directory
containing `dynare.m`. From the repository root run
`octave --no-gui --quiet --norc --no-history tools/reference_validation/export_dynare_stock_irfs.m`.
This separate step executes the two trusted models and checks their analytic responses.


---

## 6. Runtime dependencies and portability

All Tier 3 components adhere strictly to the **Pyodide four-package contract**:
- **NumPy**: Linear algebra, vectorization, array manipulation, eigenvalues, and pseudo-random numbers.
- **SciPy**: Sparse linear systems (`scipy.sparse.linalg.splu`), special functions (`erf`, `normcdf`), and matrix factorizations (`scipy.linalg.ordqz`).
- **Pandas**: Labeled Series and DataFrames for variables, dates, and scorecards.
- **Matplotlib**: Presentation fan charts, shock decomposition bar graphs, and IRF visualizer.

No external solvers (SymPy, CasADi, JAX), parser generators (PLY, Lark, ANTLR), or compiled C/Fortran modules are required. Browser and accelerator execution require validation of the particular workload. Import checks do not establish runtime performance or cross-backend numerical identity.

### Independent higher-order reference benchmark (20 September 2026)

Five source models were executed in Dynare 7.0 at orders two and three. The
[reproduction tools](https://github.com/jalonso1979/puremacro/blob/v4.3.0/tools/reference_validation/README.md) compare every
unfolded tensor, risk correction, innovation covariance, simulated path and
sample moments against frozen external outputs. This separate benchmark does
not extend `verify_dynare_parity` beyond orders one and two. All ten exports
completed before MATLAB crashed during process shutdown: the numerical
comparisons pass, but the MATLAB process did not exit cleanly. The benchmark
is not evidence for other models or runtimes.
