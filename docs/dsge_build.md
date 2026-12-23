> 🇬🇧 English · 🇪🇸 [Español](es/dsge_build.md)

# DSGE sketchpad: models from equations, not matrices

For the 5.7 nonlinear interface and a choice among local, deterministic and global solution methods, start with [DSGE workflows](dsge_workflows.md). This page also documents the earlier sketchpad and local-solution APIs.

`puremacro.dsge.klein_solve` has always solved linear rational-expectations
models with no Dynare and no compiler — but it takes `A`, `B`, `C`, and getting
those means differentiating the equilibrium conditions by hand. That derivation
is the step people get wrong, and it is exactly the step a tablet is worst at:
no algebra system, no MATLAB, no patience.

`dsge.build` removes it. Write the conditions as they appear in the paper.

```python
import numpy as np
from puremacro import dsge

def eqs(xp, x, e, p):
    # xp = t+1, x = t, e = shocks, p = params
    return [
        1 / x.c - p.beta * (p.alpha * xp.z * xp.k ** (p.alpha - 1)) / xp.c,
        x.c + xp.k - x.z * x.k ** p.alpha,
        xp.z - x.z ** p.rho * np.exp(e.eps),
    ]

m = dsge.build(
    eqs,
    variables=["c", "k", "z"],
    states=["k", "z"],
    shocks=["eps"],
    params=dict(alpha=0.33, beta=0.98, rho=0.9),
    guess=dict(c=0.5, k=0.1, z=1.0),
)
print(m.summary())
m.irf("eps", horizon=20)     # DataFrame: horizons × variables
```

`xp`, `x`, `e` and `p` each support attribute access (`x.k`), string indexing
(`x["k"]`), positional indexing and tuple-unpacking, so a model reads the way
it is written. A misspelled name raises an error listing what was declared.

## What you get back

`LinearModel` is a frozen dataclass carrying the steady state, the units, the
Klein-form matrices and the underlying `KleinSolution`:

| member | meaning |
|---|---|
| `.steady_state` | `pandas.Series`, verified rather than trusted |
| `.units` | per-variable `"log"` or `"level"` |
| `.irf(shock, horizon, size)` | impulse responses, horizons × variables |
| `.simulate(periods, sigma, seed)` | stochastic simulation |
| `.policy()` | decision rules as a labelled table |
| `.decision_rules()` / `.dynare_dr` | `DynareDR` object matching Dynare's `oo_.dr` (`ghx`, `ghu`, `ys`) |
| `.theoretical_moments()` | analytical moments, correlations, autocorrelations & FEVD (Dynare `stoch_simul`) |
| `.fevd(horizons)` | analytical forecast error variance decomposition across finite & asymptotic horizons |
| `.solution` | the `KleinSolution` — `G`, `F`, `N`, `L` |
| `.A`, `.B`, `.C` | the matrices the Jacobians produced |

Steady states are solved from `guess=`, or supplied via `steady_state=` and then
**checked** against the equations (`max|f(ss, ss, 0)| <= tol`) rather than taken
at face value. Log-linearisation is per variable, falling back to level
deviations where a steady state is not strictly positive; `.units` records which
is which.

## Complex-step differentiation, and its one restriction

Jacobians come from `Im f(x + ih) / h` with `h = 1e-20` — machine-precision
derivatives from one evaluation per argument, with no step-size trade-off and no
cancellation error.

The catch is that this is exact only if the residual function is **analytic**,
and it fails *silently* when it is not: `Im` through an `abs()` is identically
zero, so the derivative comes back as zero with nothing raised anywhere. Four
things break it — `abs`, `min`/`max`, a comparison that branches on a perturbed
value, and any `float()` / `np.real()` cast that discards the imaginary part.

`build` therefore cross-checks every complex-step Jacobian against a finite
difference in a random direction and raises `ModelError` naming the offending
block if they disagree. Models with occasionally-binding constraints violate
analyticity by construction: pass `method="central"` and accept ~1e-8 accuracy
instead of ~1e-15. `verify_derivatives=False` opts out of the check.

## Timing

Equations are `E_t f(z_{t+1}, z_t, u_t) = 0`, matching `klein_solve`. An
exogenous process written the usual way, `z' = rho*z + eps`, moves the *state*
into the next period, so every state is zero in the `h=0` row of an IRF and
jumps at `h=1`.

Forward-looking **controls** are a different matter, and this trips people up:
they generally *do* move at `h=0`, because the innovation is in the agents'
information set and they depend on expectations of `t+1`. In the three-equation
New Keynesian model a demand shock leaves the natural rate at zero on impact
while the output gap and inflation jump immediately — agents reacting to the
higher natural rate they already know is coming. That jump is Klein's `L`
loading. Whether a control moves at `h=0` is a property of the model, not of the
convention; only the states are guaranteed to be zero there.

## Blanchard-Kahn as an outcome

Determinacy is not an assumption you assert but a property of the solve. In the
worked New Keynesian example, violating the Taylor principle is a raised
exception rather than a footnote:

```text
solve(phi_pi=0.9)
# BlanchardKahnError: Blanchard-Kahn indeterminacy: 2 unstable generalised
# eigenvalues vs 3 forward-looking variables
```

Pass `strict=False` to get the Sims/gensys-style soft failure (zero matrices
with `eu` flagged) instead.

## Validation

The neoclassical growth model with full depreciation and log utility is the one
textbook case with a closed form — `k' = αβzk^α`, `c = (1−αβ)zk^α`, so
`G = [[α, 1], [0, ρ]]` and `F = [α, 1]` exactly. `build` reproduces every entry
of `G`, `F`, `N` and `L` to 1e-9, and the steady state to 1e-12.

For a model with genuinely forward-looking controls, the New Keynesian block is
checked the strongest way available: the whole IRF path is substituted back into
the structural equations — expectations included, since the economy is
deterministic after impact — and every equation holds to 1e-10.

Both live in `tests/test_dsge/test_build.py`; the worked example is
`python -m puremacro.examples.dsge_nk_sketchpad`.

!!! note "A note on `klein_solve` at 1.2.0"
    Building models from natural-order equations surfaced a long-standing bug in
    `klein_solve`'s policy function. `F` used a formula inconsistent with the
    `G` returned beside it, the guard meant to catch that partitioned `A` and
    `B` by *row* when the split is over *variables*, and `L` was zero whenever a
    shock entered a control equation contemporaneously. All four are fixed and
    pinned against closed-form solutions in
    `tests/test_dsge/test_klein_analytic.py`. Measured impact on existing
    models: SW07 moves by 1.2e-12, and the course notebooks that call
    `klein_solve` reproduce byte-identical output — the old residual guard did
    fire on those, and its fallback recovered a correct `F`.

## Dynare Compatibility: Decision Rules & Theoretical Moments

To match the output of Dynare's `stoch_simul(order=1)`, `LinearModel` provides:

### 1. Decision Rules (`m.decision_rules()` / `m.dynare_dr`)
Maps Klein's state transition and policy functions into Dynare's standard representation:
$$y_t = y^* + g_{x} (x_{t-1} - x^*) + g_{u} u_t$$

```python
dr = m.decision_rules()
print(dr.summary())
```
Outputs the exact Dynare `POLICY AND TRANSITION FUNCTIONS` table with `Constant`, lagged states (`k(-1)`, `z(-1)`), and structural shocks.

### 2. Theoretical Moments (`m.theoretical_moments()`)
Solves the discrete Lyapunov equation $\Sigma_x = G \Sigma_x G' + N \Sigma_u N'$ for analytical unconditional moments without relying on stochastic simulation:

```python
mom = m.theoretical_moments(lags=5)
print(mom.summary())
```
Renders the 4 standard Dynare output blocks:
- **THEORETICAL MOMENTS**: Mean, Standard Deviation, and Variance for each variable.
- **MATRIX OF CORRELATIONS**: Full cross-correlation matrix.
- **COEFFICIENTS OF AUTOCORRELATION**: Exact theoretical autocorrelations for lags 1 through 5.
- **VARIANCE DECOMPOSITION**: Forecast error variance decomposition shares (in percent) across finite horizons (1, 4, 8, 16, 32) and asymptotic infinity.

### 3. Canonical Lead-Lag Interface (`dsge.build_dynare`)

Write models directly in Dynare's canonical dynamic representation:
$$E_t [ f(y_{t+1}, y_t, y_{t-1}, u_t; \theta) ] = 0$$

Unlike `dsge.build`, `build_dynare`:
- Uses the standard five-argument signature `eqs(lead, curr, lag, shocks, params)`.
- **Automatically detects predetermined states**: every variable the equations use with a lag is a predetermined state (for a `.mod` file, whatever the value of its coefficient, as in Dynare), completely eliminating the manual `states=[...]` requirement.

```python
from puremacro import dsge

def rbc(lead, curr, lag, shocks, p):
    return [
        curr.c**(-p.gamma) - p.beta * lead.c**(-p.gamma) * (p.alpha * np.exp(lead.a) * curr.k**(p.alpha - 1) + 1 - p.delta),
        curr.k - (np.exp(curr.a) * lag.k**p.alpha - curr.c + (1 - p.delta) * lag.k),
        curr.a - (p.rho * lag.a + shocks.eps),
    ]

m = dsge.build_dynare(
    rbc,
    variables=["k", "a", "c"],
    shocks=["eps"],
    params=dict(alpha=0.3, beta=0.99, delta=0.025, gamma=1.0, rho=0.8),
    guess=dict(k=38.0, a=0.0, c=2.0),
    shock_cov=np.array([[0.01**2]]),
)
# States ('k', 'a') and control ('c',) are automatically classified!
```

### 4. Pure-Python Dynare `.mod` File Parser (`dsge.load_mod`)

Run standard Dynare `.mod` files directly in pure Python with zero MATLAB or Octave dependencies:

```python
from puremacro import dsge

mod_text = """
var c k a;
varexo eps;
parameters alpha beta delta gamma rho;

alpha = 0.30;
beta  = 0.99;
delta = 0.025;
gamma = 1.0;
rho   = 0.80;

model;
  c^(-gamma) = beta * c(+1)^(-gamma) * (alpha * exp(a(+1)) * k^(alpha - 1.0) + 1.0 - delta);
  k = exp(a) * k(-1)^alpha - c + (1.0 - delta) * k(-1);
  a = rho * a(-1) + eps;
end;

initval;
  k = 38.0;
  a = 0.0;
  c = 2.0;
end;

shocks;
  var eps; stderr 0.01;
end;
"""

# Load from string or file path
m = dsge.load_mod(mod_text)
print(m.decision_rules().summary())
print(m.theoretical_moments().summary())
```

The size of the shocks matters beyond first order. A model without a `shocks;`
block (or without `shock_cov=` in `build_dynare`) reports first-order responses to
a unit innovation, that is, a 100 percent technology shock here. Its moments,
simulations and second-order terms would rest on that size, so they raise a
`UserWarning`. The `stoch_simul` command of a file run with `execute_mod_commands()`
follows Dynare instead: with no declared variance every innovation variance is zero,
and it warns. `calib_smoother` and `shock_decomposition` stop, because there is
nothing to filter. `osr` keeps unit variances, with the warning.

Dated `shocks` values may be separated by spaces or commas:
`values .02 -.01 -.01;` means three shocks. Parentheses delimit one arithmetic
expression, as in `values (.03-.01) (-.01) (-.02+.01);`. A scalar still
broadcasts across a period range. Put addition/subtraction inside parentheses;
use commas or square brackets for a list instead of enclosing the entire list
in parentheses. Re-run deterministic scenarios that used space-separated signed
values in earlier versions.

### 4b. Tier 0: The Front End — Macro Preprocessor, AST Parser & Symbolic Differentiation (v2.7.0)

Starting with `puremacro 2.7.0`, the DSGE engine includes a front end for a documented subset of Dynare model files, using the core scientific-Python dependencies:

#### Dynare Macro Directives
`puremacro.dsge` natively preprocesses Dynare macro directives before tokenization:
- `@#define VAR = EXPR`: define integer, float, boolean, string, or array constants.
- `@#for VAR in EXPR ... @#endfor`: iterate over integer ranges (`1:N`) or array literals (`["c", "k"]`).
- `@#if EXPR ... @#elif EXPR ... @#else ... @#endif`: conditional compilation based on parameter regimes or flags.
- `@#include "path/to/file.mod"`: recursive file inclusion with relative path resolution.
- `@{EXPR}`: string and value interpolation into equations and parameter assignments.

```python
mod_macro = """
@#define CALIBRATION = "baseline"
@#define SECTORS = ["agr", "mfg", "srv"]

var
@#for s in SECTORS
  y_@{s} c_@{s}
@#endfor
;
...
"""
m = dsge.load_mod(mod_macro)
```

#### Expression AST & Recursive-Descent Parser
- **Immutable Expression DAG**: Equations are converted into an immutable Directed Acyclic Graph (`Const`, `Var`, `Param`, `UnaryOp`, `BinOp`, `Call`), eliminating string manipulation and substring collision bugs.
- **Model-Local `#` Variables**: Supports declarations like `#MU = c^(-gamma);` and `#cbetabar = cbeta*cgamma^(-csigma);`. As in Dynare (Reference Manual, §4.5), a local is a *symbolic* shorthand: its expression is substituted wherever it is used, shifted in time when it appears as `MU(+1)` or `MU(-1)`, and it is never evaluated to a number at load time. A local built from parameters therefore follows them whenever the model is re-solved — `load_mod(..., params={...})`, `osr`, the widgets, analytic gradients, SMC and `model.estimate()` all see the new value (SW07's `constebeta` enters the model only through locals). `dag.evaluate_locals(params)` returns their numerical values. Up to and including 4.3.0, a local that depended only on parameters was frozen at the file's calibration, so every re-solve kept its load-time value.
- **Dated Exogenous Shocks (`e(-k)` and `e(+k)`)**: Lagged exogenous shocks `e(-k)` ($k \ge 1$) and anticipated news shocks `e(+k)` ($k \ge 1$) are supported in both `#` model-local variables and dynamic equations via automatic expansion into auxiliary state and lead variables (`AUX_EXO_LAG_*`, `AUX_EXO_LEAD_*`).
- **Parameter-dependent blocks & analytical `steady_state_model` evaluation**: `load_mod(..., params={...})` re-evaluates `steady_state_model` and `initval` at the merged parameters (Dynare re-runs `steady_state_model` at every parameter vector). `steady_state_model; ... end;` blocks are compiled into an $O(1)$ analytical evaluator (supporting sequential local helper assignments even when a helper shares a name with a `#` model-local expression); `compute_steady_state()` checks the analytical candidate against the dynamic residuals (`||f(y_ss)||_inf < tol`) and automatically falls back to nonlinear root-finding or homotopy continuation (`solve_algo`, `homotopy`) if residuals exceed `tol`. Large levels are judged by the terms of each equation: rounding in an identity measured in billions is accepted, and an Euler equation whose terms are `1/c` with a very large `c` must hold relative to them. When a residual is more than rounding (Dynare stops there), a `UserWarning` names the equation and the rejected values, which `steady_state_info["rejected_steady_state_model"]` keeps. Top-level assignments such as `beta = 1/(1+r);` are evaluated once when the file is read, as in Dynare, and do not follow an override of `r`.
- **Native `.mod` Command Execution (`execute_mod_commands`)**: `m.execute_mod_commands(data=...)` executes policy, smoothing, decomposition, and deterministic simulation commands declared in the `.mod` file—`planner_objective;` + `ramsey_policy;` (via `solve_ramsey_lq`), `optim_weights;` + `osr_params;` + `osr_params_bounds;` + `osr;` (via `solve_osr`), `histval;` + `endval;` (via `solve_perfect_foresight`), `calib_smoother;` (via `kalman_smoother`), and `shock_decomposition;` (via `historical_decomposition`)—returning a `DynareCommandResults` object (`.ramsey`, `.osr`, `.smoother`, `.decomposition`, `.perfect_foresight`, `.commands_executed`).

    The default legacy runner dispatches commands by category. Repeated
    `stoch_simul` declarations merge into a single invocation, and outer
    statements it does not recognize are skipped, with a `UserWarning` at load
    time that names them. Use [`inspect_mod`](dsge_mod_inspection.md)
    for a read-only compatibility report. The opt-in
    `load_mod(..., command_mode="ordered")` and
    `m.execute_mod_commands(ordered=True, data=...)` preserve each supported
    fixed-calibration simulation/smoother/decomposition invocation.
    `read_mod(...).execute_mod_commands()` adds the ordered deterministic workflow
    without an implicit solve at load time. Unsupported
    state changes are rejected before solving; calibration changes and other
    command programs require explicit Python workflows. A successful legacy
    `load_mod` call does not validate compatibility with the entire file.

- **Any Dynare name**: a parameter or variable named like a Python keyword (`lambda`, `yield`) parses and solves.
- **Special Operators**: Supports `STEADY_STATE(x)` and `diff(x)`. `STEADY_STATE` uses a fixed reference during trajectory and derivative evaluation; its expression cannot contain exogenous variables. Perfect-foresight terminal assignments follow the distinction between literal `endval` and `endval` followed by `steady` or `endval_steady`, both in direct solves and legacy `execute_mod_commands()` (including `simul`). Explicit Python `endval` or `y_end` overrides retain their documented precedence. The 5.7.0 extension supports the deterministic subset in the [nonlinear model guide](dsge_nonlinear.md), with separate setup and solver snapshots. See the [correctness advisory](ADVISORY.md). `EXPECTATION(k)(x)` is parsed, but its compiled residual raises `NameError`, so a model that uses it cannot be solved yet.
- **Transcendental Functions**: Full parsing and analytical differentiation for `exp`, `log`, `sin`, `cos`, `tan`, `normcdf`, `normpdf`, `erf`, `abs`, and `sign`.

#### Symbolic Differentiation & Common Subexpression Elimination (CSE)
- Exact analytical first-order Jacobians ($A_+, A_0, A_-, B_u$) and dynamic second-order Hessians ($H_f$) with zero numerical difference errors.
- Common Subexpression Elimination (CSE) prunes redundant algebraic operations by 30–70%, compiling dynamic derivatives into high-speed bytecode evaluators.

#### Fast Generalized Schur Sylvester Solver
- Both the second-order (`solve_generalized_sylvester_schur`) and third-order (`solve_order3_sylvester_schur`) state curvature Sylvester equations $(I_{n_x^k} \otimes \hat{A}) X + (h_x^\top)^{\otimes k} \otimes (A_+ F_{x+}) X = -R$ are solved in pure real arithmetic via the recursive Real Schur (Bartels–Stewart) decomposition $h_x = U_h T_h U_h^\top$ with $1 \times 1$ and $2 \times 2$ quasi-upper-triangular blocks and bounded LU caching.
- Solves large models like Smets-Wouters (2007) in **0.028 seconds** (down from 4.6s), avoiding massive dense Kronecker allocations (under 2 MB RAM vs 648 MB).

#### Model Introspection & LaTeX Export
- **Schema Diagnostics**: `m.model_info()` or `dsge.model_info(dag)` provides detailed inspection of dynamic lead/lag structures, variable classifications, and Jacobian sparsity.
- **Publication-Grade LaTeX**: `m.write_latex_dynamic_model("model.tex")` generates camera-ready LaTeX `\begin{align}...\end{align}` dynamic equations formatted with mathematical symbols.

### 5. Automated 2nd-Order Perturbation with Pruning (SGU 2004, Kim et al. 2008)

Solve second-order approximations directly from Python equations or `.mod` files:

```python
# Second order: pass order=2 to load_mod / build_dynare, or re-solve an existing model
sol_2nd = m.solve(order=2)              # PrunedDSGESolution (Kim-Kim-Schaumburg-Sims pruning)
print(sol_2nd.oo_dr.summary())          # ghx, ghu, ghxx, ghxu, ghuu, ghs2 in Dynare layout
```

This returns a `PrunedDSGESolution` solving the Schmitt-Grohé & Uribe (2004) generalized Sylvester system for $(H_{xx}, G_{xx})$ and the risk correction system for $(H_{\sigma\sigma}, G_{\sigma\sigma})$.

Using the pruning algorithm of Kim, Kim, Schaumburg & Sims (2008), the state space is decomposed into first- and second-order components:
$$x_t^{(1)} = G x_{t-1}^{(1)} + N u_t$$
$$x_t^{(2)} = G x_{t-1}^{(2)} + \frac{1}{2} H_{xx} (x_{t-1}^{(1)} \otimes x_{t-1}^{(1)}) + \frac{1}{2} H_{\sigma\sigma} \sigma^2$$
$$y_t^{(1)} = F x_t^{(1)} + L u_t$$
$$y_t^{(2)} = F x_t^{(2)} + \frac{1}{2} G_{xx} (x_t^{(1)} \otimes x_t^{(1)}) + \frac{1}{2} G_{\sigma\sigma} \sigma^2$$

Key capabilities:
- **Unconditionally Stable Simulation**: `sol_2nd.simulate(periods=200)` avoids the explosive sample paths typical of unpruned quadratic approximations. Its `sigma` multiplies the shock scale already declared in `shock_cov`, so `sigma=1` (the default) is the calibration.
- **Generalized Impulse Responses (GIRF)**: `sol_2nd.girf(shock="eps", size=0.01, horizon=20)` tracks state-dependent and non-linear impacts.
- **Ergodic mean and risky steady state**: `sol_2nd.ergodic_mean()` (alias `stochastic_steady_state()`) is the unconditional mean of the pruned solution; `sol_2nd.risky_steady_state()` is the zero-shock fixed point, where only the risk term ½ g_σσ σ² acts; `sol_2nd.risk_decomposition()` splits the mean into that risk term and the curvature terms ½ g_xx vec(Ω) and ½ g_uu vec(σ²Σ_u) (see [Higher-Order Perturbation, §2.4](dsge_higher_order.md)). The two can have opposite signs: in the RBC model of that section the ergodic mean of capital is above its deterministic steady state and the risky steady state is below it.

---

### 6. `puremacro-dynare` CLI Runner

`puremacro 2.2.0` introduces the `puremacro-dynare` command-line executable (`puremacro.dsge.cli`), allowing researchers and students to parse, solve, and simulate Dynare models directly from terminal or shell scripts:

```bash
# Basic solve and display policy rules
puremacro-dynare rbc.mod

# Solve to 2nd order with pruning and generate FEVD table
puremacro-dynare rbc.mod --order 2 --fevd

# Export camera-ready tables in all formats (Markdown, LaTeX, Typst) and save IRF plots
puremacro-dynare rbc.mod --irf 20 --format all --plot

# Run historical shock decomposition from an observable dataset
puremacro-dynare rbc.mod --shock-decomp us_macro_data.csv --plot
```

CLI options:
- `--order {1,2}`: Perturbation approximation order (default: 1).
- `--steady-only`: Display the steady state and stop, without tables or responses. The model must have a stable solution.
- `--irf <HORIZON>`: Compute impulse response functions up to specified horizon.
- `--fevd`: Compute analytical forecast error variance decomposition shares.
- `--shock-decomp <CSV>`: Perform Kalman-smoothed historical shock decomposition from observable data.
  The file needs one column for each series in `varobs`. The first column holds the dates, unless its header is a
  variable of the model: then it is a series. The table has one row for each variable and date.
- `--format {markdown,latex,typst,all}`: Output export format for tables.
- `--plot`: Render and display or save matplotlib impulse response plots.

---

### 7. OccBin: Occasionally Binding Constraints (ZLB)

`puremacro.dsge.occbin` implements the piecewise-linear solution method of Guerrieri & Iacoviello (2015) for models with occasionally binding constraints, such as the Zero Lower Bound (ZLB) on nominal interest rates or collateral borrowing constraints.

It computes the time path of regime switches between the reference (unconstrained) regime $M_1$ and the alternative (constrained) regime $M_2$ via backward recursion:

```python
import numpy as np
from puremacro.dsge import build_dynare, solve_occbin, OccBinConstraint

# Three-equation New Keynesian model. The constrained regime pegs the nominal
# rate at the zero lower bound (r = -r_ss in deviations from steady state).
params = {"beta": 0.99, "sigma": 1.0, "kappa": 0.1, "phi_pi": 1.5, "phi_y": 0.125, "rho_g": 0.8, "r_ss": 0.01}
variables = ["y", "pi", "r", "g"]
shocks = ["eps_r", "eps_g"]
steady_state = {v: 0.0 for v in variables}

def nk_taylor(lead, curr, lag, shocks_v, p):
    return [
        curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,          # dynamic IS
        curr.pi - p.beta * lead.pi - p.kappa * curr.y,                     # NK Phillips curve
        curr.r - p.phi_pi * curr.pi - p.phi_y * curr.y - shocks_v.eps_r,   # Taylor rule
        curr.g - p.rho_g * lag.g - shocks_v.eps_g,                         # demand shock process
    ]

def nk_zlb(lead, curr, lag, shocks_v, p):
    return [
        curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.g,
        curr.pi - p.beta * lead.pi - p.kappa * curr.y,
        curr.r - (-p.r_ss),                                                # rate pegged at the ZLB
        curr.g - p.rho_g * lag.g - shocks_v.eps_g,
    ]

m_ref = build_dynare(nk_taylor, variables=variables, shocks=shocks, params=params, steady_state=steady_state)
# A pegged-rate regime is indeterminate on its own; OccBin only needs its Jacobians,
# so the alternative regime is built with strict=False.
m_zlb = build_dynare(nk_zlb, variables=variables, shocks=shocks, params=params,
                     steady_state=steady_state, check_steady_state=False, strict=False)

# The constraint binds when the shadow rate falls below the bound
constraint = OccBinConstraint(variable="r", threshold=-params["r_ss"], operator="<")

horizon = 30
shock_seq = np.zeros((horizon, len(shocks)))
shock_seq[0, shocks.index("eps_g")] = -0.04        # contractionary demand shock at t=0

res_occbin = solve_occbin(m_ref, m_zlb, constraint, shock_sequence=shock_seq, horizon=horizon)
print(res_occbin.summary())
print("Periods at the ZLB:", res_occbin.binding_periods)
print("Regime per period (1 = constrained):", res_occbin.regimes)
res_occbin.plot()
```

`OccBinResult` attributes:
- `path` (also `simulated_path`, and `to_frame()` for a copy): DataFrame with the paths of all variables, indexed by date from 1.
- `regimes`: list with the regime of each date, 0 for the reference and 1 for the constrained one; `regime_history` is the same sequence as an array.
- `binding_periods`: number of dates at which the constraint binds.
- `converged`, `iterations`: whether the sequence of regimes was verified, and in how many iterations. Check `converged` before using the path.
- `.plot()`: Time-series plot with shaded intervals for the binding regime.
- `.to_latex()`, `.to_typst()`, `.to_markdown()`: Multi-format table exports.

`shock_sequence` has one row per date and one column per shock, in the order of `shocks`; a DataFrame or a mapping is read by shock name. Every row is known at date 1. Rows after `horizon` are ignored, with a warning when they are not zero.

---

### 8. Non-Linear Simulation & Perfect Foresight

`puremacro.dsge.perfect_foresight` implements the Boucekkine (1995) / Juillard (1996) stacked relaxation Newton-Raphson solver for non-linear deterministic transitions under perfect foresight.

Given a sequence of known or anticipated future shocks $\{u_t\}_{t=1}^T$, it solves the full non-linear system $f(y_{t+1}, y_t, y_{t-1}, u_t) = 0$ simultaneously using a block-tridiagonal sparse Jacobian solved via SuperLU:

```python
import numpy as np
from puremacro.dsge import solve_perfect_foresight

# Deterministic Ramsey model in levels:
#   1/c_t = beta / c_{t+1} * (alpha A_t k_t^(alpha-1) + 1 - delta)
#   k_t   = A_t k_{t-1}^alpha + (1 - delta) k_{t-1} - c_t
alpha, beta, delta = 0.33, 0.96, 0.10
r_ss = 1.0 / beta - (1.0 - delta)
k_ss = (alpha / r_ss) ** (1.0 / (1.0 - alpha))
c_ss = k_ss ** alpha - delta * k_ss

def ramsey(y_plus, y_curr, y_lag, exo):
    c_p, k_p = y_plus
    c, k = y_curr
    c_m, k_m = y_lag
    A = float(np.ravel(exo)[0])
    return [
        1.0 / c - beta / c_p * (alpha * A * k ** (alpha - 1.0) + 1.0 - delta),
        k - (A * k_m ** alpha + (1.0 - delta) * k_m - c),
    ]

# A +5% TFP boost in period 5, announced at t=0: consumption jumps before the shock arrives
n_periods = 100
tfp_path = np.ones(n_periods)
tfp_path[4] = 1.05

pf_res = solve_perfect_foresight(
    ramsey,
    y_init=np.array([c_ss, k_ss]),
    y_ss=np.array([c_ss, k_ss]),
    exogenous_path=tfp_path,
    n_periods=n_periods,
    variable_names=["c", "k"],
)
print(pf_res.summary())
pf_res.plot()
```

---

### 9. Bayesian DSGE MCMC Estimation

`puremacro.dsge.bayesian` provides a complete Bayesian estimation workflow with zero external compiled dependencies:

1. **Prior Specification**: Flexible prior distributions (`BetaPrior`, `GammaPrior`, `InvGammaPrior`, `NormalPrior`, `UniformPrior`).
2. **Mode-Finding**: Numerical maximization of the log-posterior likelihood via L-BFGS-B or Nelder-Mead.
3. **Laplace Approximation**: Numerical Hessian inversion at the posterior mode to construct the proposal covariance matrix $\Sigma_{\text{prop}}$.
4. **Adaptive Random-Walk Metropolis-Hastings (RWMH)**: Generates posterior draws with target acceptance rate tuning (Roberts-Gelman-Gilks 1997).
5. **Convergence Diagnostics**: Split-$\hat{R}$ (Gelman-Rubin) and Geweke spectral convergence tests, with the spectral density at zero estimated from a fitted AR model, as in R's `coda`.

```python
import numpy as np
from puremacro.dsge import estimate_dsge_bayesian
from puremacro.dsge.priors import BetaPrior, InvGammaPrior
from puremacro.state_space import StateSpaceModel, kalman_filter

# Observable: y_t = rho y_{t-1} + sigma eps_t, T = 300 (stand-in for your model's likelihood)
rng = np.random.default_rng(42)
y = np.zeros(300)
for t in range(1, 300):
    y[t] = 0.7 * y[t - 1] + 0.4 * rng.standard_normal()
y = y[:, None]

def log_likelihood(params):
    rho, sigma = (params["rho"], params["sigma"]) if isinstance(params, dict) else (params[0], params[1])
    ssm = StateSpaceModel(T=np.array([[rho]]), Z=np.array([[1.0]]), R=np.array([[1.0]]),
                          Q=np.array([[sigma ** 2]]), H=np.array([[1e-6]]))
    return kalman_filter(y, ssm)["loglik"]

priors = {
    "rho": BetaPrior(mean=0.6, std=0.15, lb=0.01, ub=0.99),
    "sigma": InvGammaPrior(mean=0.3, std=2.0, lb=0.01, ub=3.0),
}

bayes_res = estimate_dsge_bayesian(
    log_likelihood, priors,
    initial_params=np.array([0.6, 0.3]),
    n_draws=1000, n_burn=200, n_chains=2, seed=42,
)
print(bayes_res.summary())

# Prior vs posterior densities, and a camera-ready table
bayes_res.plot_priors_posteriors()
print(bayes_res.to_latex())
```

---

### 10. FEVD & Historical Shock Decomposition

`puremacro.dsge.decomposition` provides analytical Forecast Error Variance Decomposition and Kalman-smoothed Historical Shock Decomposition:

```python
# 1. Analytical FEVD across horizons [1, 4, 8, 16, 40]
fevd_res = m.fevd_result(horizons=[1, 4, 8, 16, 40])
print(fevd_res.summary())
print(fevd_res.to_latex())

# 2. Historical shock decomposition of a sample (here simulated from the model;
#    pass your observed data with one column per variable). A build() model is
#    log-linear unless linearize="level", so its data are logs.
data = np.log(m.steady_state) + m.simulate(periods=80, seed=1)
decomp_res = m.shock_decomposition(data)
print(decomp_res.summary())

# Stacked bar chart of the historical shock contributions
decomp_res.plot(variable="c")
```

