# Changelog

This file records user-visible changes per release. Internal refactors that don't change behaviour are listed under "Internal" so a returning user can see what shifted under the hood without surprise.

This changelog describes versioned source changes. Check
[PyPI](https://pypi.org/project/puremacro/) for published distributions.
Versions 5.3.0, 5.4.0 and 5.4.1 were tagged but not published to PyPI; their
additions are included in 5.4.2. Versions 5.8.0, 5.9.0 and 6.0.0 were tagged
but not published; their additions are included in 6.0.1, published on
2026-10-29. See the [release procedure](RELEASING.md).

## Unreleased

**Corrects wrong numbers that versions up to 7.1.1 returned in DSGE solution,
estimation and policy, dynamic programming, VARs, local projections, statistical
tests and finance; some defaults change, so check the list below before you cite
an earlier result.**

The [correctness advisory](docs/ADVISORY.md) ([aviso en
español](docs/es/ADVISORY.md)) gives, for each function, the condition under
which a result was wrong and the condition under which it stands.

### Recompute these results first

- **NUTS estimates** (`method="nuts"`, the default of
  `puremacro.dsge.estimate`): posterior standard deviations and credible
  intervals were too wide in every run. Estimate again.
- **`log_mdd("laplace")` and `model_comparison`** after `mode_compute="none"`, a
  search that started at the mode or a failed Hessian: the value was built from
  prior variances. Run the estimation again.
- **Estimates of a model with a unit root and an observed level**, such as log
  output: the likelihood of a parameter vector depended on the vectors evaluated
  before it, and the default mode search could report its starting values as the
  mode. Estimate again.
- **Models with a unit root and no `steady_state_model` block**, when `initval`
  is not the exact steady state or the model is solved at other parameters with
  `load_mod(params=...)` or `solve(params=...)`: the levels could depend on the
  order of the `var` line. Solve again.
- **`.mod` files whose `steady_state_model` block assigns a parameter**, for
  example to set hours to one third: the equations and the `shocks` block used
  the value declared above the model. Run again.
- **Steady states found numerically when marginal utility is below about
  0.01**, as with a risk aversion of 2 and a consumption above 10, a risk
  aversion of 7 and a consumption of 48, or levels in millions: the capital
  stock could be wrong without a message. This applies to `steady()`,
  `find_steady_state`, `read_mod(...).steady()`, `load_mod` on a file without a
  `steady_state_model` block, and `build` and `build_dynare` with `guess=`.
  Compute them again.
- **Estimates of a parameter that the `shocks` block uses**, such as `se` in
  `var e; stderr se;`: the shock kept its calibrated size, the posterior of `se`
  was its prior and the other parameters were biased. Estimate again.
- **`stoch_simul` with `hp_filter` or `bandpass_filter` at order 2 or 3**: the
  moments were not filtered. Use `order=1`, or set `periods` for simulated
  moments.
- **Paths with `mcp_bounds` and no stated equation**: the bound could relax the
  wrong equation and still converge. Add an `[mcp='...']` tag or `mcp_equations`
  and solve again.
- **DSGE shock decompositions and conditional forecasts** of models with unit
  roots, measurement error or log-linear units (`build()`), and smoothed shocks
  of models with unit roots: run them again.
- **Estimation with `method="piecewise_kalman"`** (a zero lower bound or another
  occasionally binding constraint) of any sample in which the constraint binds:
  estimate again. Measurement error had no effect, data in levels were
  misread, and with a right set-up the likelihood was still off in 6 of 48
  simulated samples, by up to 21 log points.
- **Optimal policy** when a second equation contains the policy rate, and every
  nonlinear `ramsey_model` problem: run again, with `policy_eq=` if an error
  asks for it.
- **`solve_aiyagari_endogenous`**: every result. Hours did not satisfy the labor
  condition, so labor was 4 to 7% too low and the interest rate up to 0.4
  points too low. Solve again.
- **Particle filters with small measurement errors** (standard deviations below
  about 0.01, or 0.1 in `bootstrap_particle_filter`): a fixed amount was added
  to the error variances, which moved the log-likelihood. Run again.
- **`SMCSampler` on data in decimals**, such as growth rates near 0.01: a
  measurement error with a standard deviation of 0.01 was added to every
  series, which flattened the likelihood. With series in thousandths the
  posterior was close to the prior. Estimate again.
- **`SMCSampler` on a model with a unit root**, such as a random-walk
  technology, **or with `measurement_error` given as an array**: no draw had a
  likelihood, so the posterior returned was the prior, with a log marginal
  likelihood of -700 per tempering stage. Estimate again.
- **`synthetic_control` on outcomes of about 1 or smaller, or above about
  200**: the donor weights were not the best fit, and above 200 they were far
  from it. Run again.
- **Panel local projections with entity and period effects on panels where
  each entity is seen in only a few of many periods**, such as a rotating
  survey (`panel_lp`, `panel_lp_dk`, `panel_lp_iv`), and `panel_lp_sigma_iv`,
  `panel_lp_two_shocks` and `panel_lp_level_vs_sigma` with `fe="two-way"` on
  any unbalanced panel: the effects were not fully removed. Estimate again.
- **`dp` models in currency units** solved by VFI or policy iteration with
  `crra` and gamma of about 3 or more: saving choices were arbitrary. Solve
  again.
- **`solve_hank_sequence_space` at its defaults**: steady-state assets,
  government debt and the tax rate were 13% too high. Run again.
- **Proxy SVARs**: `svar_proxy` bands were far too narrow at impact, and
  `proxy_svar` paired an instrument that did not cover the same periods as the
  data with the wrong dates. Pass dated series and run again.
- **`sign_restrictions`, `narrative_sign_svar` and `svar_sign_narrative`**: the
  bands contained no estimation uncertainty. Run again with the defaults.
- **`bayesian_lp` at its defaults**: the bands were hundreds of times too
  narrow. Discard them and estimate again.
- **Panel local projections and LP-DiD on panels with absent rows**: lags and
  horizons jumped over the gaps. Estimate again.
- **`pp_test` and `phillips_ouliaris`**: every Phillips-Perron statistic,
  p-value and decision, and cointegration tests on series whose changes are
  autocorrelated. Run again.
- **Growth at risk from `fit_skewt_to_quantiles`**: the fit often stopped early,
  which mostly affects expected shortfall. Fit again.
- **`jk_median_target` and `fetch_realized_vol`**: every value. Compute the
  shocks and download the volatility again.
- **`garch_midas`**: the fit could stop far from the maximum and still report
  convergence. `theta` was zero with decimal returns and realized volatility as
  the driver, and with an external driver in small units, such as growth in
  decimals. Fit again, also if your returns are in percent.
- **`tvar_fit` and `tvecm_fit` with two or more variables**: the threshold
  depended on the units of the variables, and `tvecm_fit` dated its threshold
  variable one period too early. Estimate again.

### Fixed

**DSGE solution and moments**

- First-order models whose variables are in very different units, about 1e5 apart
  or more, solve instead of raising `LinAlgError` or `KleinResidualError`, and
  so do models in which a zero coefficient is written as an expression that
  leaves rounding, such as `0.3-0.1-0.2`.
- A shock that feeds an explosive process is reported as "no stable solution"
  also when the count of unstable roots matches. `check()` no longer calls that
  case a unique equilibrium, whatever the value of `qz_criterium`, and it no
  longer calls a model singular because its variables are in very different
  units.
- First-order models in which two states move together, such as a stock and its
  value in the credit cycles of Kiyotaki and Moore (1997), have accurate decision
  rules, responses, variances and correlations, also with roots close to one. The
  rules then have large coefficients that offset each other, and the variances of
  version 7.1.1 could be wrong or negative. The same solution of the covariance
  equation now starts the filters of estimation, the smoother, OccBin and the
  particle filters. A warning appears when rounding reaches the fourth digit of a
  first-order response or of a variance, and the moments raise `LinAlgError` when
  it reaches the first digit, which at order 3 happens with much smaller
  coefficients.
- Three results of such models remain inaccurate. The third-order terms of the
  rule lose their fourth digit when the coefficients that offset each other are
  about 3,000, and in the model of Kiyotaki and Moore, where they are 900,000,
  the terms are wrong by a factor of thousands. `load_mod(order=3)`,
  `solve(order=3)` and `solve_third_order()` now warn and give the size of the
  error, measured by solving the model again with the steady state and the
  derivatives of the equations moved in their last digit; `irf`, `girf` and
  `simulate` use these terms. The means of second-order solutions can be wrong,
  and a warning now gives the size of the error in standard deviations.
  Likelihoods lose digits when the coefficients that offset each other exceed
  about 1e4. In all three cases, write the model with only one of the two
  states.
- `gensys()` returns `eu = (0, 0)` when a shock drives an explosive root that no
  expectation error offsets. It could return `(1, 1)` with coefficients of 1e16.
  Its verdict and its rules no longer depend on the units of the equations and
  variables, up to about 1e5 times larger or smaller than comparable ones. In
  units about 1e6 apart a coefficient could be half its value, and a model with
  one stable solution could be reported as having several. The default of `tol`
  is now 1e-12 instead of 1e-6.
- Decision rules and theoretical moments at orders 1 to 3 no longer depend on
  the units of the variables. Second- and third-order curvature terms could be
  wrong when variables whose units differ by about 1e4 (order 2) or 1e3 (order
  3) share an oscillating block, and third-order moments when a state was in
  units about 1e3 or more away from the others. Coefficients that are only
  rounding error do not influence the scaling. If the covariance equation of the
  states has no accurate solution, the moments raise `LinAlgError`.
- `load_mod` and `build_dynare` solve models whose levels are in dollars,
  persons or billions: a lag inside a ratio is no longer lost, well-posed models
  are no longer called singular, and a correct steady state is no longer
  rejected for rounding. A steady state is judged relative to the terms of each
  equation, because an Euler equation with tiny terms could pass at the wrong
  capital stock without a message. The solver tries again in the variables' own
  units and raises `SteadyStateError` if it cannot finish.
- Every function that finds or checks a steady state judges each equation by
  the size of its own terms, whatever the levels of its variables: `steady()`,
  `read_mod(...).steady()`, `find_steady_state`, `build`, `build_dynare`,
  `load_mod`, `solve_ms_dsge`, `model_diagnostics`, the rest points of
  `extended_path` and `simulate_surprise_shocks`, and the warning of
  `solve_perfect_foresight`, `solve_transition` and `extended_path(y_ss=...)`
  that the end of a path is not a rest point. The relative test used to
  need a level above 100 in the same equation. With a risk aversion of 10 and a
  consumption of 48, marginal utility is 1e-17, and `read_mod(...).steady()`
  returned a capital stock up to 8 times too large without a message. The
  warning about the end of a path compares a level far below one, such as
  marginal utility, with its own size. A level that is zero up to rounding,
  such as 1e-17 in `z = 0.9*z(-1)`, still counts as zero. Messages about such
  an equation give the residual as a share of its terms.
- `solve(params=...)`, `steady(params=...)` and every estimation compute the
  steady state at the new parameters to the last digits, in any units. Without a
  `steady_state_model` block it is searched for from the calibration. A large
  change of parameters is now taken in steps, so the search fails less often. It
  can still fail, or reach another steady state if there are several: write the
  block for a model you estimate.
- In a model with a unit root and no `steady_state_model` block, the variable with
  the unit root keeps the level of `initval`, and the levels that depend on it
  follow. `load_mod`, `read_mod(file).steady()` and `find_steady_state` moved it
  when `initval` was not the exact steady state, and `load_mod(params=...)`,
  `solve(params=...)` and `steady(params=...)` when the parameters changed, by
  an amount that depended on the order of the `var` line. A warning names the
  variable, and so does `steady_state_info["levels_kept"]`, which
  `solve(params=...)` now fills in. Without a guess, `find_steady_state` starts
  from the `initval` of a model from `read_mod`, not from ones.
- Parameters at which an equation has no real value, such as a fractional power
  of a negative number, raise `SteadyStateError`. `solve(params=...)` and
  `load_mod(params=...)` could raise a `TypeError` about complex numbers.
- A parameter that the `steady_state_model` block assigns, such as `chi`
  computed so that hours are one third, has the value of the block in the
  equations and in the `shocks` block, as in Dynare. `load_mod`, `read_mod`
  and `load_hank_mod` used the value declared above the model, without a
  message. The block is evaluated again whenever the parameters change: in
  `load_mod(params=...)`, `solve(params=...)`, `steady(params=...)`,
  `find_steady_state(params=...)`, `load_hank_mod` with parameter values and
  at every draw of an estimation. To change such a parameter, change the
  ones it is computed from. A value for the parameter itself, or a prior on
  it, raises an error, also when the value is the one the model already has:
  pass only the parameters you change, or leave out the names in
  `model.calibrated_parameters`. `osr`, `bayesian_irf`, `prior_predictive`,
  `identification`, `interactive_irf` and the gradient of
  `solve_differentiable_occbin` raise the same error when they are asked to
  vary it, and the lists of parameters that they choose by default leave it
  out. A line of the block that uses a name before the line that assigns it
  raises `ModelError` and names both; for a parameter it used the declared
  value.
- A price level that only cumulates inflation, `p = p(-1) + pi`, is accepted with
  the warning about unit roots when its starting values come from `initval`.
  `load_mod`, `build_dynare`, `solve()` and `steady()` raised
  `StructuralSingularityError` unless `allow_singular=True` was passed.
  With steady inflation other than zero the price level has no steady state, and
  they still raise the error.
- The derivatives of a model with `STEADY_STATE()` terms
  (`compute_decision_rule_derivatives`, `kalman_score`, the gradient of NUTS)
  include the steady state inside those terms, which they left out.
- `stoch_simul`, `LinearModel.solve` and `.mod` commands at orders 2 and 3 keep
  a state whose lag enters only through a product or a power, such as `z*w(-1)`;
  its means, variances and responses used to be zero. Expectations of nonlinear
  terms two or more periods ahead keep their full risk terms when the same file
  also runs a perfect-foresight command, which the correction in 7.1.1 did not
  reach.
- `hp_filter`, `bandpass_filter`, `one_sided_hp_filter` and `simul_replic` apply
  to simulated moments at orders 2 and 3, where they were ignored. Filtered
  theoretical moments of a nonlinear model above first order raise
  `NotImplementedError`, including `stoch_simul(hp_filter=1600);` in a `.mod`
  file run with `ordered=True`, whose omitted order means 2. Use `order=1` or
  set `periods`.
- HP- and band-pass-filtered moments and variance decompositions are accurate
  for models with persistent cycles: for an AR(2) with a 20-quarter cycle and
  modulus 0.995 the HP variance is 455.5 instead of 275.2. The `Infinity` row of
  the decomposition splits the filtered variance, and the tables name the
  filter. A unit root inside the pass band, or a band above the Nyquist
  frequency, raises `ValueError`.
- A variable that does not move has no correlations, autocorrelations or
  variance shares: they are NaN in `theoretical_moments()`, `stoch_simul` and
  `fevd`, at orders 1 to 3 and with `hp_filter` or `bandpass_filter`. A process
  whose shock has `stderr 0` now has a standard deviation of exactly zero; with
  other shocks active, version 7.1.1 gave it correlations of up to 1 at order 2
  and with filters, and shares of 0 and 100%. A ratio whose terms cancel, such
  as the labor share with Cobb-Douglas technology, had shares of 99.9 and 0.1%
  in one example. A product with such a constant is constant too: the squared
  gap between the labor share and its value had a correlation of 0.02 with
  output at order 2 with `pruning=True`. A variable also counts as constant
  when it moves by less than about 1e-12 of the terms of its equation, which
  cannot be told from rounding. In `stoch_simul(periods=...)` the correlations,
  skewness and kurtosis of the simulated sample of a constant ratio are NaN
  too. With a shock at `stderr 0` that call still stops at orders 1 and 2 with
  NumPy's "Matrix is not positive definite", as in 7.1.1: give the shock a
  small positive `stderr`. Autocorrelations no longer become NaN because a
  variance is below 1e-14.
- A Ramsey model without shocks reports zero variances in
  `theoretical_moments()`, `stoch_simul` and `fevd`. These calls stopped with
  NumPy's message about the dimensions of a matrix product.
- Models with a unit root keep exact risk-adjusted means and moments at orders 2
  and 3 for growth rates, constant ratios and other stationary variables.
  Variables that load on the unit root are NaN, and a warning names them.
  `theoretical_moments()` then asks for finite `fevd_horizons`, which
  `stoch_simul` uses by itself.
- `simulate()` at orders 2 and 3 warns about a unit root and raises for an
  explosive one. At order 3 it also raises when the shock array has the wrong
  number of columns, and warns when it has too few rows for the burn-in you ask
  for or when `sigma` does not apply to it. Third-order `girf()` warns about
  keywords it does not know.
- Third-order `girf()`, `irf()` and `stoch_simul(order=3)` average exactly over
  later shocks, as documented. Responses after impact were understated for
  variables that move mainly at third order, such as risk premia.
- A model solved with `qz_criterium=` keeps that threshold at orders 2 and 3, in
  `stoch_simul()`, `check()`, `bayesian_irf()`, `prior_predictive()` and
  `interactive_irf()`. `check()` no longer contradicts the solver near a unit
  root, and the unit-root warning appears for every unit root instead of
  depending on rounding.
- `model.solution.residual` of a model from `load_mod` or `build_dynare` is the
  measured residual instead of 0.0, and `diagnose_perturbation()` residuals do
  not depend on the units of the model.
- Parameters in a `.mod` file are computed in file order, as in Dynare: a
  derived parameter keeps the value its input had at that line, and each
  `shocks` block uses the values at its own position. Files that assign a
  parameter twice can change.
- `LinearModel.estimate` moves parameters that enter only the steady state, such
  as the mean of a series, in its default mode search. They stayed at their
  starting value.
- `solve(order=1, shock_cov=...)` on a solved first-order model uses the new
  covariance, which it ignored.
- `load_mod` and `read_mod` raise `ModelError` for unknown names in `params=` or
  `sigma=`, for a parameter without a value, and for a moment in the `shocks`
  block of a variable that is neither a shock nor observed. Expressions that
  reach for Python (attribute access, imports, built-in functions) are refused.
- A `.mod` file in which `var`, `varexo` or `parameters` lacks its `;`, or the
  model its `end;` or the `;` after its `end`, stops with an error that says
  what is missing and where. The messages spoke of a standard error for an
  endogenous variable, of nine equations for four variables, or of a parameter
  that the file does not declare. Without the `;` after `varexo e`, the
  parameters that follow, declared on that line or on the next or given a value
  as in `rho = 0.9;`, were read as shocks, and the model was solved with wrong
  responses. A value inside the statement, as in `parameters rho = 0.9;`, has its
  own error.
- `load_mod` asks for starting values, in an `initval` or `steady_state_model`
  block or in `guess=`, when the file has none and the search from zero fails. A
  model with `n = n(-1)^h*exp(e)` stopped with "array must not contain infs or
  NaNs"; the error now names the equation whose derivatives are not finite and
  the steady state where that happens.
- The warning about an `observation_trends` block of a `.mod` file quotes the block
  and gives the argument that does its work, with the slopes at the values of the
  parameters, for example `observation_trends={'y': 0.7}` in `estimate()`,
  `smoother()` and `forecast()`. It also names an estimated parameter that only
  this block uses, whose posterior would be its prior. Up to 7.1.1 the block was
  skipped without a message.
- Loaders warn about statements they skip and blocks they do not use, about a
  `states=` list that omits a lagged variable, and about a `steady_state_model`
  block that does not solve the model. Lags with a zero coefficient count as
  states, so Smets and Wouters (2007) has 20, as in Dynare; its responses do not
  change.

**Nonlinear paths and occasionally binding constraints**

- A bound in the perfect-foresight, surprise-shock, transition and extended-path
  solvers is paired with its equation by the `[mcp='...']` tag or
  `mcp_equations`. Without either, the call raises `ValueError` with the
  candidate equations and signs, unless only one equation can be relaxed. The
  choice used to depend on the order of the variables.
- `mcp=True` raises on a model with neither tags nor bounds instead of labelling
  the unconstrained path as constrained, and `extended_path` enforces the tags
  it used to ignore.
- Surprise-shock simulations converge after a bound starts to bind. Their plans
  end at the steady state for the last row of `baseline_shocks`, not at the
  declared one.
- Row 0 of a shock array is always date 1. An array with two extra rows raises,
  or warns when its first and last rows are zero, and extra nonzero rows warn.
- Shocks given as a DataFrame or a mapping, and states given as a mapping or a
  labelled Series, are matched by name in the path solvers,
  `LinearModel.simulate`, pruned simulations, the shock decomposition and the
  OccBin solvers. The same holds for `shock_tail` in `solve_transition`. Labels
  used to be ignored; now unknown names raise, and so does an omitted shock
  whose declared level is not zero.
- `extended_path` returns the dates you ask for when the shock array is longer
  than `periods`; it used to return the last dates labelled as the first. Any
  `order` other than 0 raises `NotImplementedError`, because it was never
  computed.
- `extended_path` and `simulate_surprise_shocks` compute and check the steady
  state of a model that only declares starting values. They warn or raise when
  an exogenous variable has a nonzero level at rest that the simulation would
  send to zero.
- The path solvers warn when the terminal boundary is not a rest point, such as
  the old steady state after a permanent change; pass `check_terminal=False`
  when the literal boundary is intended. Lowering `dampening` in
  `solve_perfect_foresight` with the direct solver no longer prevents
  convergence.
- `SimpleBlock` Jacobians include every lag and lead the block uses; at the
  default settings a third lag was dropped.
  `BlockDAG.solve_nonlinear_transition` solves the variables of a `SolvedBlock`
  instead of leaving them at their linear response, and raises on unknown shock
  names.
- `solve_hank_nonlinear_transition` moves the exogenous variables of a supplied
  model around their steady state, not around zero. A plain shock sequence
  reaches the first exogenous variable, with a warning that names it, instead of
  being dropped.
- `decompose_news` warns that its shares are per unit variance and depend on
  `max_lead` unless you pass `news_std`. OccBin solvers warn about nonzero
  shocks after the horizon, and `find_steady_state` raises on unknown exogenous
  names and warns when it finds no steady state.
- A constraint on a notional rate that the constrained model replaces gives the
  same path as one on the rate itself in every OccBin solver.
  `solve_multiconstraint_occbin` and `solve_nonlinear_occbin` ended the spell too
  early, and so did `solve_occbin` and `solve_pruned_occbin` in some models with
  interest-rate smoothing, habits or indexation. `solve_differentiable_occbin`
  let the rate go below its floor and still reported `converged=True`. Constrained models with a steady state of their own are linearised at
  the one of the reference model.
- `solve_nonlinear_occbin` at order 2 or 3 takes shocks after the first date as
  known at date 1 also when the constraint never binds, as `solve_occbin` does;
  they came as surprises. A warning says that the curvature is approximate with
  such shocks.
- `solve_differentiable_occbin` reports `converged=False` when the constraint
  still binds at the last date.
- OccBin solvers warn when the threshold of a constraint is not the value at
  which the constrained model holds the variable, for example 0 instead of
  `-i_ss` for a floor at zero.

**Estimation and inference for DSGE models**

- Posterior spreads from NUTS are no longer too wide. Its diagnostics measure
  saturation against the `max_tree_depth` you set and count trajectories stopped
  at a prior bound separately from divergences. A starting point with zero prior
  density raises.
- `initial_params` works in `model.estimate` and `puremacro.dsge.estimate` with
  every method. It was ignored with `method="kalman"`, and with `method="nuts"`
  without constraints. A name that is not a parameter of the estimation raises
  `ValueError`.
- `model.estimate`, `puremacro.dsge.estimate` and `estimate_dsge` refuse a
  `method=` they do not have and list the valid names. `method="ml"` or a
  misspelled name used to run the Bayesian estimation without a message.
- `model.estimate`, `puremacro.dsge.estimate` and `estimate_dsge` warn about an
  option that the chosen method does not read: the warning names it, says that it
  has no effect and gives the closest name. `measurment_error={"y": 0.1}` used to
  estimate the model without measurement error, and `draws=100` to run the
  default 10,000 draws, without a message.
- `model.estimate` stops at a name in `varobs` that the model does not have, lists
  the variables and gives the closest one, with every method. It said that the
  data lacked a column of that name or, when the data had one, that no parameter
  vector had a finite posterior; `method="nuts"` with a constraint raised
  `KeyError`.
- `model.estimate(observed_vars=[...])` uses those observables with every method.
  `method="kalman"`, and `method="nuts"` without a constraint, used the `varobs`
  of the file.
- The Laplace marginal likelihood is right when you supply the mode with
  `mode_compute="none"` and `initial_params`, and no longer depends on whether
  the data are in percent or decimals. `log_mdd("laplace")` and
  `model_comparison` raise when no Hessian could be used, and warn when the
  reported mode is more than 0.1 log points short.
- Standard errors at the mode from `estimate_dsge_bayesian` and
  `estimate_hank_whittle` are right for parameters in very small or very large
  units. `estimate_dsge` and `estimate_dsge_bayesian` report how many proposals
  the model could not solve and warn from 5%.
- `mode_hessian_inv`, the Laplace value and the Metropolis proposal of a model
  with a unit root use a curvature taken over steps that the rounding error of
  the likelihood does not blur. That error is now measured: the filter of such a
  model starts from a variance of 1e6, and with data in decimals its likelihood
  is good to about 1e-6. In a growth model with random-walk technology and log
  output in decimals the standard deviation of a persistence at the mode was up
  to 3.6 times too small, and it changed with the order of the `var` line.
  `mode_se` of `estimate_dsge_bayesian` takes the same steps: for an
  autoregression in decimals filtered from a variance of 1e6 it was 4% too
  small. Models filtered from their unconditional distribution keep their
  numbers.
- `mdd_se` of the SMC samplers reflects the variation between seeds; it was
  understated about 1.5 to 11 times. A warning says when the particles descend
  from only a few initial draws.
- An error inside a likelihood passed to `smc_estimate` is raised instead of
  returning the prior as the posterior. `ValueError`, `ArithmeticError`,
  `LinAlgError` and `RuntimeError` mark a draw the model cannot solve, and one
  such draw no longer stops `smc_sample` or `estimate_dsge_bayesian`. The
  samplers raise if no prior draw has a likelihood, and `smc_sample` if a custom
  schedule stops before the posterior.
- Estimating a model with a unit root gives every parameter vector the same
  likelihood whenever it is evaluated. The variable with the unit root keeps its
  calibrated level, or the one of the `steady_state_model` block; it used to move
  from draw to draw. The block is now used at every draw. Whether a draw is
  refused does not depend on earlier draws either.
- A parameter that the `shocks` block uses moves the variances, correlations and
  calibrated measurement errors when it is estimated, drawn or moved by a widget:
  `model.estimate`, `SMCSampler`, `identification` and `prior_predictive` kept
  those of the calibration. Dynare refuses such a file.
  `load_mod(params=...)` and `solve(params=...)` still keep the covariance of the
  file and warn. This holds for every `method` of `model.estimate`, the ones with
  a constraint and `"particle_smc"` included. `shock_cov=` and
  `measurement_error=` replace the values of the block, and an estimated
  `SE_<shock>`, `CORR_<shock>_<shock>` or `ME_<variable>` replaces the entry that
  it names; a warning then names an estimated parameter that only the block uses,
  and says to leave it out of the priors.
- A correlation declared with `corr a, b = c;` stays constant when the standard
  deviation of `a` or `b` is estimated, as in Dynare. Its covariance did, so the
  correlation moved with every draw. A covariance declared with `var a, b = c;`
  stays constant. A matrix passed as `shock_cov=` declares its correlations,
  whatever the file says. `identification()` follows the same rule. A draw whose
  variances and correlations do not form a covariance matrix is rejected.
- A model solved with `read_mod(file).solve()` keeps the `estimated_params` block
  of the file, as `load_mod(file)` does. Without it `prior_predictive()` and
  `SMCSampler` used priors of their own, `identification()` tested every
  parameter of the model, and `estimate()` said that the file has no such block.
- The starts in `estimated_params_init` and the bounds in
  `estimated_params_bounds` are used, as in Dynare. They were read and then
  ignored. The starts move the mode search of `estimate()`, and the bounds also
  limit the draws of `prior_predictive()` and `SMCSampler`. `identification()`
  tests a parameter without a prior at its start; one with a prior stays at its
  prior mean, or at the initial value in its own row.
- `load_mod` and `read_mod(file).solve()` warn when they cannot read an
  estimation block, for example because a prior contains an expression. The
  block used to be dropped without a message. `prior_predictive()` and
  `SMCSampler` warn when they use priors that neither you nor the file gave.
- `method="piecewise_kalman"` and `piecewise_kalman_filter` use the measurement
  error you declare, pass or estimate, which had no effect, and read the data in
  the units of the model, with the steady state in them. The regime of each date
  is checked with the data of that date, and a policy rate observed at its floor
  no longer adds a constant to the likelihood. The likelihood is the exact one
  when the observables reveal the shocks. With measurement error it usually
  equals that of Dynare 7.2 to four decimals; the guide says when it does not.
- The filter warns when no sequence of regimes agrees with its own path, when a
  constraint still binds at the end of `horizon` and when the data look like
  deviations, a policy rate that is often below its floor included. An observation the model cannot produce gives a likelihood of zero
  and a warning that names the series. The warning about a unit root also says
  that the estimates change when the data start far from the level of the model.
- `estimate_dsge(method="piecewise_kalman", constraint=...)` uses the piecewise
  filter; it used another likelihood without saying so. A floor at zero stays at
  zero when an estimated parameter moves the steady state of the rate. Options
  the method does not know raise `TypeError`, and `method="kalman"` or
  `"particle_smc"` with a constraint raises `ValueError`.
- `fixed_params` in `model.estimate` accepts a parameter that only the constrained
  model declares, such as the lower bound; it raised `ValueError`.
- `method="nuts"` with `constraint=` builds the constrained model from the policy
  rule and not from the first equation with the rate, and uses the declared
  measurement error and the steady state. Parameter values at which its path does
  not converge have no likelihood, and an error says so when that happens at the
  starting point; the likelihood used to be computed from a path that did not
  solve the model. A sample may end at the bound. The warning about parameters that
  cannot change this likelihood also names one that only the `shocks` block uses.
- `method="particle_smc"` uses the measurement error that the model declares or
  that you estimate, neither of which had any effect. The default of 15% of the
  standard deviation is only for the observables that have none. `prefilter`,
  `observation_trends` and `ridge` now work as with `method="kalman"`; they were
  dropped without a message. The same `seed` gives the same result. In
  `estimate_dsge(method="particle_smc")`, `ridge` is this option and no longer the
  constant that `smc_estimate` adds to the covariance of its proposals.
- `method="particle_smc"` with a second- or third-order solution solves the model
  again at every particle. It used the solution at the calibration, so the
  posterior was the prior. A model that cannot be solved again raises
  `ModelError`, and so does a prior for a name that the model does not have.
- `SMCSampler` takes `SE_<shock>`, `CORR_<shock>_<shock>` and `ME_<variable>` in
  `priors=` for any model, `build()` models included, and raises `ModelError` for
  a name that the model does not have. It ignored those that the
  `estimated_params` block of the file did not list.
- The default mode search of `model.estimate` and `estimate_dsge` goes on once
  from where its first run ended, and again when it runs out of iterations, when
  a step along one parameter would still gain more than 0.01 log points, and when
  the log posterior is not concave along one. It goes on in units of the standard
  deviation each parameter has at the point reached, until a round gains less
  than 0.001 log points. One run of 100 iterations was all, and it could report
  the starting values as the mode: its first step has length one in the units
  of the parameters, which can lead to where the model has no solution. With
  100 times log GDP and inflation in a trend-cycle model that happened at 8 of
  13 levels of the data between 0 and 1200, 14 log points below the mode. It
  could also stop on a ridge between two strongly correlated parameters: in the
  same model on 1966 to 2004 it stopped 0.39 log points below the mode, without
  a warning. `estimate_sw07()` now reaches the
  documented mode, 0.4 log points higher, with about one and a half times the
  likelihood evaluations. Warnings about ill-conditioned matrices at the trial
  points of the search are no longer shown; those at the reported mode are.
- An estimation of a model with a unit root shows the `klein_solve` warning about
  it once. Every solution of the model repeated it, hundreds of times in a short
  run, and the other warnings were lost among the copies.
- `mode_compute="csminwel"` searches in prior standard deviations, so it no longer
  stops far from the mode when parameters have different sizes: in the same New
  Keynesian model it stopped 437 log points short of Dynare's mode, with a warning.
- Observables in very different units, such as output in pesos next to hours as a
  fraction, are no longer refused as stochastically singular.
- When the reported mode is not a maximum, one warning says why: the search
  stopped early, the Hessian there is not positive definite, or one Newton step
  would gain more than 0.01 log points. It names `mode_compute="csminwel"` as
  the next thing to try, and a new start from the result only when the search
  used all its rounds. A search that stopped early at a maximum does not warn.
- Particle filters warn when they add measurement error you did not specify and
  report the observations that no particle comes near. They no longer modify the
  matrix passed as `measurement_error`, and `bootstrap_particle_filter` raises
  on an unknown observed variable.
- `particle_filter`, `tempered_particle_filter` and `bootstrap_particle_filter`
  use the measurement error you declare. `ridge` was added to its variances in
  the units of the data: 1e-6, or 1e-4 in `bootstrap_particle_filter`, more
  than the errors themselves in series measured in logs with little noise. It
  is now a share and is used only when the filter cannot run without it: a
  series declared with zero error gets that share of its sample variance and
  errors that are exactly related get that share of their own variances, each
  with a warning. The first states and the shocks are drawn from their exact
  covariance, which also had a fixed amount added. With the same `seed` a
  likelihood that was right now differs from the earlier one within its
  simulation error.
- `SMCSampler` uses the model and the measurement error you declare. It added a
  measurement error with a variance of 1e-4 (a standard deviation of 0.01, in
  the units of the data) to every observable, and at least 1e-5 whatever
  `ridge` was. With two series in thousandths the log-likelihood was 530 points
  too low and almost flat: the posterior mean of an autoregressive coefficient
  was 0.68, near its prior mean of 0.70, where the exact value is 0.75. With
  series of order one the posterior did not move and the marginal likelihood
  was up to 0.6 points too low. `ridge` is now used only for a model that has
  no likelihood without it, with a warning: fewer shocks and measurement errors
  than observables, or observables that are exactly related, such as the terms
  of an identity. Those results do not change.
- `SMCSampler` estimates models with a unit root. Every draw of such a model
  counted as a draw without a likelihood, so the posterior returned was the
  prior: in a test the posterior standard deviation of a coefficient was 0.16,
  as in its prior, instead of 0.06. The first state of those draws is now
  diffuse, as in `model.estimate`, and a warning says that the marginal
  likelihood then depends on that choice.
- `SMCSampler` reads `measurement_error` given as a vector of standard
  deviations in the order of `varobs`, as its docstring said. With an array no
  draw had a likelihood and the posterior returned was the prior. An array of
  another shape raises.
- `identification()` no longer counts rounding error as an explanation. In models
  that are not identified, `collinearity_r2` was too high and `strength` too low
  for the identified parameters, and both changed with the version of the
  numerical libraries. They no longer depend on the size of the shocks either:
  with shock standard deviations near 1e-6 every R² was reported as 0.
  One case is still not reliable and the docstring says so: a parameter of the
  unidentified combination that moves the moments less than about a millionth
  as much as the others. Leave it out of `params`.
- Particle filters and `method="particle_smc"` read logs for a log-linear
  `build()` model. The level of the steady state was used as the constant, which
  made the likelihood of log data meaningless.
- `estimate_dsge_var` warns when the best prior weight lies at an end of the
  search interval, and uses the log of the steady state as the prior mean of a
  log-linear model. `identification` prints unidentified parameters as joint
  changes, not as equations.

**Smoothing, decomposition and conditional forecasts**

- With more observed series than shocks, `smoother()` and `forecast(data=...)`
  raise `ValueError` when the data contradict the exact relation the model
  implies. When the data satisfy it, they return the smoothed states in any
  units of the data and warn that the log-likelihood is undefined.
  `measurement_error=` states the compromise explicitly.
- `compute_shock_decomposition` still accepts contradictory series. They share
  the disagreement in proportion to their own variance, whatever their units and
  column order, and the rest goes to the `residual` column with a warning.
- `shock_decomposition()` on a smoother result decomposes that run, with its
  shocks, measurement error, shock covariance, prefilter and trends.
  Contributions add up to the smoothed variable, and measurement error appears
  as the residual. A second smoother without those settings used to be run.
- The smoother, forecast and decomposition of a model with unit roots start from
  the exact diffuse prior, like Dynare's `diffuse_filter`. The spurious
  first-period shock is gone, and a warning says when the data cannot pin down a
  level. The log-likelihood is not comparable with earlier values.
- `conditional_forecast` on a `build()` model takes targets and returns
  forecasts and bands as values of the variables, dated as in `irf()`; log
  deviations used to be added to levels. `forecast()` still returns logs for a
  log-linear model. Shock decompositions of a log-linear model, or of its
  `decision_rules()`, read data in logs, as the smoother does, and warn about
  levels.
- Conditional forecast bands with `controlled_shocks` include the uncertainty of
  the other shocks; omit it to recover the earlier width. A nonpositive target
  for a log-linear variable, or a target the shocks cannot reach, raises. The
  band of an observed variable in `forecast()` always includes its measurement
  error, whichever variables you request.
- `puremacro-dynare model.mod --shock-decomp data.csv` and `--data` read the first
  column of the file as a series when its header is a variable of the model. It
  was always read as the dates, so in a file without a date column the first
  observed series was left out and the decomposition was wrong, without a
  message. `--shock-decomp` now stops if the file lacks a series of `varobs`.
  The tables have a row for each variable and date, with the name of the
  variable; they used to show the first variable only and did not name it.
  The column of dates is called `period` when the table already has a column
  with the name that the CSV gives to it. The program stopped with an error.
- A CSV whose lines end in a comma that the header does not have keeps each value
  under its own name in `puremacro-dynare`, `puremacro` and `puremacro-mcp`. Each
  column received the values of the next one, without a message. A line with
  other values that have no name stops the program with the number of the line.
  `puremacro-dynare` also stops, with exit code 1, when a series of `varobs` has
  no number in the file.
- `puremacro.uncertainty.diagnostics`, `puremacro.teaching.svar_panel` and
  `teaching.var_sm.fevd_cholesky` no longer add the package's own folder to `sys.path`.
  There it can hide other modules with the same names, also in worker processes.
- `--shock-decomp` and the command `shock_decomposition` of a `.mod` file ignore
  data columns that are not in `varobs`, as Dynare does. They used every column
  named after a variable of the model as an observed series, so the
  decomposition could differ from `calib_smoother` in the same file.
- `puremacro-dynare` returns 1, before it computes anything, when the file given
  to `--shock-decomp` does not exist or lacks a series, and 3 when the variance
  or shock decomposition fails, after it saves the other results. Both cases
  returned 0. With `--order`, `--irf` or `--steady-only`, a steady state that
  does not converge returns 3 with "Error solving model" instead of 2 with
  "Error parsing model".
- When a parameter assignment or a block such as `initval` fails between two
  commands of a `.mod` file, for example with a division by zero,
  `execute_mod_commands` raises `ModExecutionError` with the file and the line,
  and `error.results` has the results of the commands before it. It raised
  `ZeroDivisionError` or `ValueError` without them. `puremacro-dynare` returns 3
  in every such case, and `command_summary.json` has the message in `error`.
- `to_markdown()`, `to_latex()` and `to_typst()` of a shock decomposition write the
  name of the variable above its table. Without a variable they export the first
  variable of the model, and the table did not say so. `title=None` gives the
  table alone.
- `prefilter=True` warns when the data are not demeaned, and says how to demean
  around a trend when `observation_trends` is also given. Grouped decompositions
  stay finite with missing data.

**Optimal policy and regime switching**

- `discretionary_policy`, `lq_commitment`, `optimal_policy` and `ramsey_model`
  no longer replace the wrong equation when an identity contains the policy
  rate. If tags, left-hand sides and timing do not settle which equation is the
  rule, an error lists the candidates. An instrument that appears only in its
  own rule also raises.
- A loss written as text in `optimal_policy` can use parameters, common factors,
  scientific notation, `^` or `**`. Terms that cannot be used, and weights on
  variables that are not in the model in `discretionary_policy`, `lq_commitment`
  and `osr`, raise instead of being dropped. So do an unknown parameter in
  `planner_discount` and a covariance in `optim_weights`.
- `ramsey_model` solves nonlinear problems at the steady state of the optimal
  policy, as Dynare does, and replaces the policy rule when the `.mod` text
  contains one. It accepts one lead or lag in the objective and a text of any
  length, and raises for a nonlinear model built from Python functions or when
  the instrument cannot be identified.
- `solve_ms_dsge` with regime intercepts reports the correct unconditional
  variance, which was understated and could be zero. It warns when the model is
  indeterminate, and when a switching parameter is in no equation.
- Markov-switching `.mod` files keep their constants and declared variances, and
  nonlinear models are linearized at their steady state. Results are in levels,
  so a switching inflation target has an effect. Unknown parameters and lists of
  the wrong length raise.
- `osr` reports `converged=False` and warns when a rule has no finite optimum,
  and no longer stops at a corner of the bounds that is not the optimum.
- Commitment and discretion losses, and `osr`, work in models that include a
  price level or another unit root outside the loss. `lq_commitment` returns NaN
  with a warning, not zero, when the planner's problem has no unique solution.
- `inflation_bias` is the average inflation of the solved discretionary policy,
  so it is right for composite slopes, lagged inflation and other terms in the
  Phillips curve. It is NaN with a warning when its variables cannot be
  identified or the average does not exist.

**Dynamic programming and heterogeneous agents**

- Household models with `crra` give the same policies in dollars, thousands or
  millions. VFI and policy iteration used to return arbitrary saving choices for
  large incomes with gamma of 3 or more, and `validate()` passed. Reported
  values keep the declared level.
- The default `tol` works for income in any unit: solvers scale it when values
  or consumption are very small or very large. The same correction covers EGM,
  discrete-choice EGM, collocation, splines, finite elements, Epstein-Zin
  problems and the continuous-time solver, which used to cap consumption at
  large incomes.
- `solve_aiyagari_endogenous` solves the labor condition exactly, together with
  the budget, for every state and choice. It took four rounds between the two
  as the solution, so at the defaults hours were up to a third too low and
  labor was 0.865 instead of 0.934. With `frisch=0.8` and a long asset grid the
  interest rate was 2.4% instead of 2.7%. Log utility (`gamma=1`) works, and a
  warning says when the value function does not converge.
- `value()` of a `FEMProblem` solved with `method="euler"` is the value of its
  policy. It was iterated 100 times at most: with a quarterly discount factor
  of 0.99 it was off by up to 4% of its range.
- `dmp_irf` warns when the wage and unemployment paths have not converged, which
  happens with very rigid wages (`psi` above about 0.8). The last round was
  returned as the response without a word.
- EGM treats the top of the asset grid as an upper bound, so households near a
  binding cap no longer save too much.
- `dp.AR1`, `ar1(...)` in model files and `vfi.tauchen` warn when a chain with
  few states misses the persistence or variance you declared;
  `method="rouwenhorst"` matches both. `rouwenhorst`, `tauchen` and
  `farmer_toda` raise for persistence of one or more and for a nonpositive
  standard deviation.
- `dp` models, `krusell_smith`, the Aiyagari solvers and the examples in
  `puremacro.vfi` warn when more than 0.1% of households are at the top of the
  asset grid, and `validate()` then fails. The warning says when no grid is long
  enough because `beta*(1+r)` is at or above one. If the bound is part of your
  model, pass `tolerances={"boundary_mass": 1}`.
- The one-asset HANK steady state (`solve_hank_sequence_space`, `HANKModel`,
  `load_hank_mod` and `solve_hank_bridge`) gives the same warning when more than
  0.1% of households are at the top of the asset grid. Its numbers do not change.
- `validate()` tests the policy of life-cycle, discrete-choice, Krusell-Smith
  EGM and continuous-time solutions, and reports the largest Euler error between
  grid nodes. When no test is possible it says
  `NOT VERIFIED (optimality not checked)` and does not pass.
- The terminal check of a household-economy transition compares the asset gap with
  consumption per period, so `tail_tol` means the same in any currency unit. The
  gap used to be absolute: one economy could pass in millions and fail in
  dollars. A path that ends close to the tolerance can now be judged differently.
- The HANK `.mod` bridge returns NaN, not zero, for variables its built-in
  closure does not solve, and warns about equations in your `model` block that
  the results do not satisfy. `HANKModel` uses one asset grid for the steady
  state and the responses.

**VAR and SVAR**

- `svar_proxy` bands show the sampling uncertainty of the impact response; their
  width at impact was about a tenth of the correct one. Its variance
  decomposition no longer changes with `scale`, and its Anderson-Rubin bounds
  are in order when `scale` is negative. `scale=0` raises, and so does a
  bootstrap in which every draw fails.
- Bands from `sign_restrictions`, `narrative_sign_svar` and
  `svar_sign_narrative` include the estimation uncertainty of the VAR, so they
  are wider, above all beyond the first few horizons. `compare_irfs` labels the
  bands of `svar_sign_narrative` with the coverage they have.
- `proxy_svar`, `svar_proxy`, `proxy_svar_ar_set` and the `to_proxy_svar` and
  `to_lp_iv` methods match a dated instrument to dated data by date. An undated
  instrument must have one value per row or per residual. Other lengths, an
  instrument coarser than the data, several values per row, no matching row, or
  a time zone on one side only raise.
- VARs, VECMs, Granger tests and cointegrating regressions keep every coefficient
  when one variable is much larger than another, such as GDP in pesos or in
  millions of rupiah next to an interest rate. One was lost without a warning;
  this could start at a level of about 1e9 in monthly data and 1e7 in long daily
  samples.
- `engle_granger`, `fm_ols` and `dols` accept GDP in pesos or in millions of
  pesos next to a rate. They refused it, or refused it on one side of the
  equation only. An accounting identity in `engle_granger` and a constant
  regressor in `fm_ols` raise an error that says so.
- `proxy_svar` returns a full impact matrix `B` that reproduces the residual
  covariance in any unit; columns were dropped when residual variances were near
  1e-8 or smaller.
- `lag_select` and `select_lag_bic` choose the same order as the textbook
  criteria and statsmodels over orders 1 to `maxlags`; AIC and HQ used to choose
  too few lags. Missing values and unknown criterion names raise, and a warning
  says when the order leaves too few residual degrees of freedom.
- `fit_vecm` returns the residuals of the model with the cointegrating rank you
  ask for, plus the short-run coefficients, the intercept and the residual
  covariance. `johansen(Y, p=1)` tests a VAR with one lag instead of two.
  Invalid `p` and `r` raise.
- `bootstrap_bands(bias_correct=True)` applies the whole of Kilian's (1998)
  correction; the re-estimated coefficients were left uncorrected. Simultaneous
  bands (`band='sup-t'`) are centered on the estimate instead of the bootstrap
  median.
- `tvp_var_sv_fit` draws the contemporaneous coefficients from their posterior,
  so their intervals are no longer far too narrow, and `W_prior_scale` sets the
  volatility prior. Its volatilities and those of `bvar_sv` are no longer
  overstated for series in small units. `tvp_var_fit` and `tvp_var_sv_fit` warn
  when their default priors are too large for the data.
- `tvar_fit` and `tvecm_fit` choose the threshold that minimizes the log
  determinant of the residual covariance, so the units of the variables do not
  matter. The sum of squared residuals used before was dominated by the
  variables with the largest numbers. In `tvecm_fit`, `delay=1` now means the
  error-correction term of the previous period, as documented; it used the one
  before. Its regime covariances count the lagged differences among the
  coefficients; with `p` of 2 or more they were slightly too small.
- `non_gaussian_svar` and `svar_non_gaussian(method="fastica")` no longer end in a
  cycle between two matrices, which happened in 5% of samples of 200
  observations and more often with shorter samples or shocks close to normal.
  A warning says when the search does not converge.

**Local projections, tests and forecast evaluation**

- `synthetic_control`, in `puremacro.synthetic_control` and `puremacro.causal`,
  finds the best donor weights in any unit. The search stopped early with
  outcomes of about 1 or smaller, and failed with outcomes above about 200:
  an effect of 1 was then off by up to 7.
- `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `estimate_distributional_lp`,
  `spatial_lp` and `spatial_did` remove entity and period effects exactly in
  panels where each entity is seen in only a few of many periods; the means
  were removed 200 or 500 times at most, not enough there. `panel_lp_sigma_iv`,
  `panel_lp_two_shocks` and `panel_lp_level_vs_sigma` with `fe="two-way"`
  removed them once, which is right only in a balanced panel; they are now
  exact in every panel. The example `narrative_panel_lp` did the same and is
  corrected too.
- `pp_test` returns the Phillips-Perron statistic of the textbook formula and no
  longer changes with the units of the series. An unknown `regression` raises.
- ADF, Phillips-Perron, DF-GLS, Ng-Perron and Engle-Granger tests report
  MacKinnon p-values from 0 to 1 instead of values interpolated between three
  critical values and capped at 0.5. KPSS and Zivot-Andrews p-values stop at
  0.01 and 0.10, and `p_value_note` says so. For DF-GLS with a trend and fewer
  than about 200 observations read `decision`.
- `dfgls_test` uses the critical values of its own finite-sample distribution, so
  it rejects a unit root less often. Earlier decisions not to reject stand
  with 23 observations or more. With a constant and 40 observations, the 5% test
  rejected a true unit root 12% of the time.
- `phillips_ouliaris` corrects for serial correlation as Phillips and Ouliaris
  (1990) do; its size could be 0 or 80% instead of 5%. An exact relation between
  the series gives NaN instead of a test of rounding error.
- Unit-root, cointegration and structural-break tests raise an error that counts
  the missing values, instead of deciding on NaN. The decision of a unit-root
  test on a series without variation is `undefined`.
- `adf_test`, `dfgls_test` and `ng_perron_test` no longer choose so many lags that
  the regression fits a short series almost exactly. With fewer than 23
  observations the statistic could be of the order of -1e12, with a rejection.
  These tests and `zivot_andrews_test` raise an error when `lags` or `max_lag`
  uses up all the observations. `engle_granger` gives NaN with fewer than 12
  observations instead of an error about a singular matrix.
- `bayesian_lp` gives default credible bands of a sensible width: the prior VAR
  uses a pre-sample, the tightness has the published Gamma hyperprior, and the
  posterior variance allows for serial correlation. It warns when prior and
  likelihood use the same data, and when the selected tightness lies on the edge
  of its grid.
- `lp_iv`, `la_lp_iv`, `lp_state_dep_iv`, `olea_pflueger_f`, `anderson_rubin_test`
  and `instrument_influence` no longer change with the units of the data. With
  100 times the log of GDP, or GDP in levels next to a rate, the effective
  first-stage F and the Anderson-Rubin bounds could be wrong without a warning.
- `mean_group_panel_lp` keeps the countries whose variables have very different
  sizes; it left them out without a message. `cce_panel_lp`, `smooth_lp`,
  `bai_perron_regression`, `quandt_andrews_supF`, `romer_romer_clean` and
  `monthly_dl` keep every coefficient in any unit. The penalty that `smooth_lp`
  chooses does not depend on the units either.
- `lp_hac`, `la_lp`, `lp_iv`, `lp_asymmetric`, `lp_state_dep`,
  `lp_state_dependent`, `lp_moment_targets`, `panel_lp`, `panel_lp_dk`,
  `panel_lp_iv`, `lp_panel`, `lp_iv_lewbel`, `lp_did`, `bayesian_lp` and
  `estimate_distributional_lp` accept GDP in pesos next to a rate instead of
  raising "Try rescaling regressors". So do `cragg_donald_f`,
  `kleibergen_paap_f`, `hansen_j`, `lewbel_iv` and `weak_iv_summary`.
- Panel local projections, `lp_did`, `cragg_donald_f`, `kleibergen_paap_f` and
  `olea_pflueger_f` raise an error when the fixed effects or the controls explain a
  shock, a control or an instrument completely. Some of these calls returned numbers
  made of rounding error.
- Panel local projections and LP-DiD measure lags and horizons in periods, so an
  absent row gives the same result as a row with NaN. A period that no unit
  observes raises in most of them, and so do duplicated rows. Calendar codes
  such as 201012, trading days and dates stored as text are understood. The
  functions that call them change in the same way: `cce_mg_panel_lp`,
  `pooled_with_dk_se`, `run_experiment(method='panel_lp')`,
  `teaching.panel_lm.panel_lp`, `cum_irf_block_bootstrap`,
  `run_empirical_structural_workbench` and the commands `puremacro lp-grid` and
  `puremacro workbench` on panel data.
- `monthly_dl`, `make_dl_lags`, `climate_mediation_lp`, `lp_per_country`,
  `lp_state_dependent`, `derive_innovation_shock` and `build_innovation` also
  measure lags in periods. `monthly_dl` for a single region uses lags from the
  previous year, and `run_macro_monitor` treats a month or quarter that no
  country reports as missing. Duplicated periods raise in `monthly_dl` and
  `make_dl_lags`.
- Diebold-Mariano, Giacomini-White and Amisano-Giacomini tests of multi-step
  forecasts use the equal autocovariance weights of the papers and no longer
  reject too often. One-step results do not change.
- `model_confidence_set` and `rank_weight` raise when a loss, forecast or
  realized value is missing, instead of keeping every model or ranking it last.
- `combine_forecasts`, `nowcast.inverse_mse`, `nowcast.bates_granger` and
  `forecast.model_confidence_set` give the same weights and the same set in any
  unit. With variance forecasts of decimal returns, Bates-Granger weights were
  pulled toward equal weights and models that should be rejected stayed in the
  set.
- `diebold_mariano`, `giacomini_white` and `klic_amisano_giacomini` raise when
  two dated inputs do not cover the same dates, and when a value is missing. The
  scoring rules, the forecast combinations and `forecast_penalized` check the
  dates too. Rows were paired by position without a message.
- `forecast.crps_gaussian` scores a forecast with zero standard deviation with
  its absolute error; it gave zero, a perfect score. A negative standard
  deviation raises.
- `forecast_penalized` lists the selected predictors by their standardized
  coefficients. The list was empty for growth rates in decimals explained by
  variables in thousands, although the forecast was right. Its `summary()` also
  works when the columns have numbers instead of names.
- `bai_perron`, `bai_perron_regression` and `bai_perron_breaks` use the
  published sequential critical values and respect `alpha` (0.10, 0.05, 0.025 or
  0.01), so they find fewer spurious breaks. They warn when the residuals are
  autocorrelated.

**Growth at risk and regression tests**

- `f_test` returns NaN with a warning when the covariance of the restrictions is
  not valid. It could return a negative F with a p-value of 1. It also keeps
  every restriction when the coefficients have very different sizes, such as those
  of GDP in millions and of a rate. Restrictions
  accept names that contain a comma, such as `"L(x, 1) = 0"`.
- `skewt_cdf`, `skewt_ppf` and `SkewTFit.expected_shortfall` are accurate in
  heavy tails, and `fit_skewt_to_quantiles` reaches the best fit instead of
  stopping early. Growth-at-risk figures computed with these functions can
  change: in the bundled 2008Q4 example expected shortfall goes from -14.5% to
  -15.6%. A single quantile, missing values or equal quantiles raise.

**Finance, surprises and debt**

- `optimize_portfolio` and `markowitz_frontier` no longer guess the time unit of
  a covariance from the size of its numbers. They warn when it looks wrong next
  to the returns.
- `black_litterman` reports return, volatility, Sharpe ratio and CVaR in one
  time unit. With monthly inputs `cvar_95` was about 3.4 times too small.
- A target return that cannot be reached, expected returns without a covariance
  and a failed minimum-CVaR program raise an error; another portfolio used to be
  substituted. Weights that did not converge come with a `RuntimeWarning` and
  diagnostics in `metadata`.
- `method='risk_parity'` gives equal risk contributions when assets nearly
  offset each other or outnumber the observations. `method='max_sharpe'` and the
  tangency portfolio no longer stop at a portfolio with a negative Sharpe ratio
  when a better one exists.
- Covariances, views and weights with labels are matched by asset name. A
  covariance whose rows and columns are in different orders, a misspelled asset
  name, missing returns and, in the backtest, returns below -100% raise. Returns
  that look like percentages warn.
- `factor_attribution`, `classify_macro_quadrants`, `all_weather_portfolio` and
  the backtest benchmark pair dated series by date, not by row. Missing growth
  or inflation values and incompatible dates raise. Text dates are still paired
  in order, here and in `puremacro.asset_pricing`, now with a warning.
- `jk_median_target` returns the Jarociński-Karadi median rotation: the monetary
  and information shocks are orthogonal, add up to the rate surprise and
  reproduce the authors' published series. Missing or all-zero inputs raise.
- `aggregate_to_period` and `jk_poor_man` return NaN, not zero, for a missing
  surprise. `gk2015_surprise` asks for the days after the announcement, as
  Kuttner and Gürkaynak-Sack-Swanson do; the count documented before made
  surprises too small. Missing announcement dates raise.
- `fetch_realized_vol` returns annual units at both frequencies. Earlier values
  were too large by about 4.6 times (monthly) and 8 times (quarterly).
- `garch_midas` gives the same fit in any unit of the returns and of the driver:
  it works on standardized data. It starts from several values of `theta`, `w2`
  and the persistence and keeps the highest likelihood; in short samples it can
  still end at a local maximum. In the first `L` periods `tau` and `sigma` follow
  the first value of the driver; they were computed as if the driver were zero.
  Missing or infinite values and a constant driver raise. `bekk_fit`
  standardizes its series as well; with decimal returns it stopped near its
  starting values.
- Tables and summaries of `garch_midas`, `beta_midas` and `u_midas` show small
  coefficients instead of 0.0000.
- `fit_stochastic_dsa_from_data` warns when it scales down an estimated VAR and
  no longer treats rows on either side of missing data as consecutive.
  `spillover_index` reports missing rows and failed windows.

**Minimum versions of the dependencies**

- With NumPy 1.26, SciPy 1.10 and pandas 2.0, the oldest versions that the
  package accepts, `conditional_forecast()` and the `conditional_forecast` command
  of `.mod` files work instead of raising `AttributeError`. So do the dynamic
  trade solver with SciPy before 1.12, and `bartik` industry shares and reading
  stored results with a period index with pandas before 2.2.

**Data loaders, tables and pandas versions**

- `load_macro_quarterly`, the quarterly state and industry fetchers and
  `consensus_disagreement` work with pandas 2.0 and 2.1, which the package
  accepts. They used frequency names that exist only from pandas 2.2 on.
- LaTeX tables print `<` and `>` in names and cells. The default text font showed
  an inverted exclamation mark in place of `<`.

**Documentation**

- `load_macro_quarterly` describes its columns: `gdp_growth_annualized` is the
  growth of real GDP, not inflation as the text said, and the table has no price
  series. For prices use `load_macro_monthly`.
- The guide to estimation with a zero lower bound (`docs/dsge_higher_order.md`, section 4.3, and its Spanish version) has an example that runs and recovers the parameters behind its simulated data. The earlier one used arguments that do not exist and a threshold in levels.
- The Stata/MATLAB/Dynare comparison tables in `README.md` and `README.es.md` now show calls that run: `klein_solve(A, B, n_pre=..., C=C)`, `estimate_dsge_bayesian(loglik, priors, ...)`, `tests.unit_root.dfgls_test` and `sa.x11_arima` / `sa.deseasonalize_x13` (the tables named a removed argument order and `unit_root`, `sa.stl_sa` and `sa.x11_sa`, which do not exist).
- The third-order example in `docs/dsge_higher_order.md` runs with the installed
  package; it read a file that only a source checkout has. `docs/dynamic_models.md`
  and `docs/model_validation.md` install the latest version instead of 7.1.0.
- The `vfi.Model` deprecation warning, docstring, `dp` guides and notebook 21 no longer say the class will be removed in 6.0; it is still present and still deprecated in favour of `puremacro.dp`. The warning text changed accordingly.
- Notebook 67 explains why Kirkby's prices for Huggett's economy differ from ours at the credit
  limit of -8: his asset grid stops at 4 units, and our solution cut there agrees with his to within
  the step of his price grid. The earlier text said the grid explained less than a third of the
  difference, because EGM saved too much at the top of a short grid. Notebook 23 uses an asset grid
  that its households do not fill; the earlier one had 0.8% of them at the top.
- Notebook 23 shows the corrected equilibrium of `solve_aiyagari_endogenous`: an interest rate of
  3.38% instead of 3.18% and labor of 0.908 instead of 0.861. The two closing prompts of notebook 06
  run to the end; they stopped with an `AssertionError`. Notebook 15 says that the LP-DiD band misses
  the planted effect at the lead h = -3 as well as at h = 5, and the Spanish notebook 00 points to
  the cell that its first question changes. The warnings stored in the notebooks no longer show the
  folder of the computer that ran them.
- Notebook 07 shows the state-dependent responses that `lp_state_dep` returns: a trough of -0.875
  in recessions against -0.402 in expansions, with separate bands at 3 horizons. Its stored output
  and text (-0.832 against -0.398, 2 horizons) dated from before each regime had its own intercept
  and lag coefficients by default. Notebook 72 declares the size of the shocks of its first model
  and no longer stores the warning about them; its numbers do not change.

### Changed defaults

Each entry says how to recover the earlier computation. Most corrections that
appear only under Fixed have no such switch.

- **Chains in `estimate_dsge` and `nuts_sample`**: consecutive seeds no longer
  share chains, so draws for a given `seed` change.
  `chain_seeds=[seed + c for c in range(n_chains)]` restores the old streams.
- **Inverse-gamma priors in `estimated_params`**: a third parameter shifts the
  density, as in Dynare, and a fourth one on gamma, inverse-gamma and Weibull
  priors is ignored with a warning. To truncate instead, declare the values as
  `LB` and `UB`.
- **`mdd_se` and Laplace values**: the earlier figures are `mdd_se_iid` and
  `laplace_mdd(res.log_post_mode, res.mode_hessian_inv)`.
- **`.mod` files without shock variances**: the `stoch_simul` command uses zero
  variances with a warning, as Dynare does, and `calib_smoother` and
  `shock_decomposition` stop with an explanation. In Python, first-order
  responses still use a unit innovation, and other uses warn, including
  `extended_path`. Pass `shock_cov=np.eye(n)` or `sigma=1.0` for unit variances.
- **Data in `piecewise_kalman_filter`, `method="piecewise_kalman"` and
  `method="nuts"` with a constraint** include the steady state. Pass
  `prefilter=True` if yours are deviations from it.
- **Shock covariance and measurement error in `piecewise_kalman_filter`** are the
  declared ones. Pass `Q=np.eye(n)` and `H=np.zeros((k, k))`, for `n` shocks and
  `k` observed variables, for the earlier defaults.
- **Measurement error in the `shocks` block**: `var y; stderr s;` for an
  observed variable is used by the smoother, forecast, estimation,
  identification and shock decomposition. Pass `measurement_error={}` to ignore
  it.
- **`sigma=` with only some shocks**: the others keep their declared size
  instead of 1, and `execute_mod_commands(sigma=...)` reaches the smoother. Name
  the other shocks with the value 1.0 for the old result. With `sigma=` the
  shocks are uncorrelated, and a warning says when that drops a declared
  correlation.
- **Third-order responses**: pass `future_shocks="zero"` to `girf()` or `irf()`
  for the path without later shocks.
- **`qz_criterium`** in `check()`, `stoch_simul()` and the re-solving tools is
  the threshold the model was solved with. Pass `qz_criterium=1.000001` to
  `check()` for Dynare's default count.
- **Horizon of `solve_perfect_foresight` and `LinearModel.perfect_foresight`**:
  without `periods` it is 100 dates, or the number of rows of a longer array,
  which used to be cut. Pass `periods=100` to cut it.
- **`MSDSGEResult.simulate` and `inflation_bias`**: simulations draw shocks with
  the covariance the model was solved with; pass `shock_cov=np.eye(k)` for unit
  shocks. The inflation bias no longer takes its slope from a parameter called
  `kappa`; pass `kappa=` to evaluate the textbook formula at a slope of your
  choice.
- **HANK asset grid**: `solve_hank_sequence_space` and
  `MonetaryTransmissionSimulator` use 200 nodes. Pass `n_a=50` for the earlier
  numbers.
- **`svar_proxy` bootstrap** is the moving-block one. Pass `bootstrap='wild'`
  for the old band, with a warning.
- **Sign-restricted bands** draw the VAR from its posterior. Pass
  `bayes_draws=False` to rotate the OLS estimate only, also when explosive data
  make the default raise. In `svar_sign_narrative`, `alpha` is now the
  probability in each tail and must be below 0.5, so the default is a 68% band;
  for the old default band pass `alpha=0.08` as well.
- **`bayesian_lp`**: pass
  `training_fraction=0.0, hyperprior='flat', posterior_variance='nig'` for the
  old numbers. Results with a numeric `prior_lambda` do not change.
- **Panel standard errors** of local projections and LP-DiD include the
  finite-sample correction of Stata and fixest (clustered) or linearmodels
  (Driscoll-Kraay), with t critical values. Pass `small_sample_correction=False`
  to `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `cce_panel_lp`, `cce_mg_panel_lp`,
  `mean_group_panel_lp` or `lp_did` for the previous numbers, and
  `allow_index_gaps=True`, where the function has it, to count rows instead of
  periods. `pooled_with_dk_se`, `climate_annual_lp`, `climate_mediation_lp`,
  `run_experiment(method='panel_lp')` and `run_macro_monitor` return the
  corrected errors and do not have the first argument: call `panel_lp` or
  `panel_lp_dk` directly for the earlier numbers.
- **Multi-step forecast tests**: pass `kernel='bartlett'` for the old weights.
- **Threshold models**: pass `criterion='rss'` to `tvar_fit` or `tvecm_fit` for
  the earlier rule, and `delay=d + 1` to `tvecm_fit` for the threshold variable
  that `delay=d` used.
- **`ridge` in `nowcast.bates_granger`** is a fraction of the mean squared error
  of the forecasts. For the old meaning divide your value by that mean.
- **`ridge` in the particle filters** is a share of the variances and is used
  only for a series with zero measurement error or for errors that are exactly
  related. To add a fixed variance, include it in `measurement_error`.
- **`ridge` in `SMCSampler`** is added to the measurement variances only when
  the model has no likelihood without it. To add a fixed variance, include it
  in `measurement_error`.
- **Forecast comparisons with labels**: inputs whose dates differ raise. Pass
  arrays to pair them by position.
- **Portfolio units and cash**: `periods_per_year` is read from the dates, with
  a warning when it is not 12 and an error for several observations per day, and
  a covariance passed with returns is per period. Pass `periods_per_year=12`
  and, for an annual covariance, `cov_units='annual'`. Weights that sum to less
  than one leave the rest in cash in `backtest_portfolio` and
  `simulate_wealth_glidepath`; divide them by their sum for full investment.
- **Debt projections and spillovers**: `fit_stochastic_dsa_from_data` starts
  from the last observation, with `initial_state='mean'` for the previous start.
  In `spillover_index`, `fevd_horizon=H` is the H-step decomposition of Diebold
  and Yilmaz (2012); pass H+1 for an old value. H must be at least 1.

### Added

- `log_mdd` and `model_comparison` accept `normalize_prior=True`, the marginal
  likelihood under the prior truncated to its bounds, which is the one the SMC
  samplers report. They warn when the bounds leave out part of the prior mass.
  NUTS results can enter `model_comparison`.
- `model.estimate` and `estimate_dsge` accept missing observations as NaN and
  use the likelihood of the available entries. The particle filters and
  `estimate_sw07` still need complete data, and a column without any observation
  raises.
- Smoother results have `smoothed_variables` and `updated_variables`, every
  model variable at its own date, and `terminal_state`, the `x0` of a
  conditional forecast. `states` keeps the state that enters each period.
- `policy_eq` takes an equation tag or row number, also in `ramsey_model` and
  `LinearModel.ramsey_policy`. `MSDSGEResult.determinacy` says whether a
  Markov-switching solution is the only stable one in mean square.
- `cholesky_svar` and `proxy_svar` accept `bias_correct=True`, Kilian's (1998)
  bootstrap for persistent data.
- `lambda_bounds` in `estimate_dsge_var`, `orthogonalization='cholesky'` in
  `fevd_result`, `time_lags` in `panel_lp_dk`, `hac_lags` in `bai_perron` and
  `initial_state` in `simulate_stochastic_dsa` set what these functions used to
  fix or leave out. `lp_panel_regime_interaction` reports the p-value of the
  test that all regimes respond equally, which was always NaN.
- `gk2015_surprise` accepts `next_month_pre` and `next_month_post` for
  announcements in the last seven days of a month, and `black_litterman` accepts
  `periods_per_year`.

## 7.1.1 (2026-12-21)

**Corrected impulse responses for correlated shocks and forecasts of nonlinear expressions with distant leads.**

### Fixed

- Recompute `stoch_simul` responses and model variance decompositions if the
  declared shock covariance has off-diagonal entries. Orders 1–3 now use
  Cholesky columns in shock declaration order. Variance shares remain
  first-order approximations. Explicit single-innovation `irf` calls retain
  their meaning.
- Recompute stochastic second- and third-order solutions if .mod equations
  include nonlinear combinations of leads of two or more periods. Separate
  forecasts could lose conditional variance and covariance. The parser now
  forecasts the joint expression. See the [research advisory](docs/research_reliability.md)
  or [aviso en español](docs/es/research_reliability.md).

## 7.1.0 (2026-12-18)

**Solve and validate dynamic models from a file, compare Dynare policies
with global solutions and trace the effects of reforms across households.**

### Added

- [Diagnose and validate dynamic models](docs/model_validation.md) from a
  loaded file. Export the checks, calibration and source fingerprints.
  A changed included Dynare file now requires a reload.
- Reject Boolean accounting checks. Show the mass of households with welfare
  changes inside the reporting threshold, alongside winners and losers.
- [Compare four methods](docs/methods_lab.md) on the same growth model
  with an exact policy, then impose a binding capital floor.

- Load a model with `puremacro.load`, then solve, compare paired shock paths
  or estimate a stationary Bellman problem. Dynare comparisons use explicit
  recursive companions and report binding dates and off-grid accuracy.
- [Heterogeneous households](docs/dp_ha.md) support nonlinear transitions in
  Aiyagari and Huggett economies. [Structural estimation](docs/dp_estimation.md)
  covers exact moments, SMM and indirect inference.
- [Adaptive global policies](docs/dsge_adaptive.md) and [two-asset EGM checks](docs/dp_portfolio.md)
  report errors on additional states separately from iteration convergence.
- The KORV course script accepts `MAV_KLEMS_ROOT` for a split KLEMS archive.

- Couple [household decisions and market equations](docs/dp_economy.md)
  with declared unknowns, policy inputs, independent checks and welfare by
  initial state. Explore 21 payroll tax reforms in English or Spanish.
- Sparse global policies resolve fixed complementarity bounds and probe
  joint refinements. Portfolio refinement checks both dates and supports
  explicit upper-grid extensions. Both earlier strategies remain available.
- [A 13-chapter dynamic models course with three extensions](docs/dynamic_models.md) includes runnable
  notebooks in English and Spanish. Model training and search with controlled
  categorical probabilities, solve a pension reform across overlapping
  generations, and differentiate a stationary equilibrium with respect to
  model parameters. Sensitivities require a locally stable policy support.
- `dsge.solve_local_global` initializes global time iteration with a first-
  or second-order local rule from the same Dynare equations. Compare both
  policies on independent states, including binding constraints.

### Migration and fixes

- Dynare imports now shift each declared predetermined stock to end-of-period
  timing before building auxiliary variables. Recheck existing analyses that
  used `predetermined_variables` or compensated manually for the old timing.
  [Compare named first-order responses](docs/dsge_parity_surface.md) with
  `puremacro-dynare parity`. [A companion file](docs/dsge_recursive_mod.md)
  can reuse named model equations for global time iteration.
- The parser rejects fractional dates and duplicate stochastic moments in a
  single block. Changing a variance in a later block preserves previously
  assigned covariances unless explicitly replaced.
- [Declarative dynamic programs](docs/dp_modfiles.md) accept explicit Bellman
  choices, deterministic grid transitions, binary stochastic transitions and
  stationary policy iteration. [Examples](docs/dp_decisions.md) enumerate
  pure and mixed equilibria in a binary search model and measure changes
  in retirement dates across nested grids.
- Stationary grid policies account for periodic cycles and weights across
  recurrent classes. For finite lives, specify the newborn population when
  exogenous shocks have multiple stationary distributions. A [pension example](docs/pension_reform.md)
  compares payroll taxes and cohort welfare under two transition rules.

### Known issues

- The [examples gallery](docs/examples_gallery.md) covers 110 examples.
  Seven need additional data. The [Romer and Romer replication](docs/research_benchmarks.md)
  matches the GDP trough but misses the rounding interval for its t statistic.
  The comparison retains the published target and original tolerance.

## 7.0.0 (2026-12-06)

**The proposed 7.0.0 build carries forward the conditional VAR forecasts and
yield-curve prediction intervals from the published 7.0.0rc1.** For existing
analyses, the upgrade notes describe when a VAR forecast returns an infeasible
result and when a yield-curve fit raises an identification error.
[English upgrade notes](docs/1.0_path.md) · [Guía de actualización](docs/es/1.0_path.md) · [Published RC1](https://pypi.org/project/puremacro/7.0.0rc1/)

Ordinary DSGE perturbations of parsed models now check whether the equation has compatible derivatives through the requested order at a switching steady state. For example, `abs(x)^3` at zero admits a second-order solution. A third-order request raises `ModelError` and identifies the equation. Previous versions could return a spurious zero cubic coefficient. [Higher-order DSGE guide](docs/dsge_higher_order.md)

Macro Monitor masks macOS mounted-volume paths in connector error messages before exporting reports. The displayed error still identifies the failed operation.

Source builds (`python -m pip install .`) now declare PEP 639 SPDX license metadata (`license = "MIT"` and `license-files = ["LICENSE"]` with `setuptools>=77.0.3`), removing the `setuptools` deprecation warnings emitted during local builds; atomic JSON writers in the policy briefs preserve standard `umask` file permissions instead of leaving `0600` temporary-file modes; and optional `arch` volatility callers use uppercase `"AR"` / `"GARCH"` model literals compatible with `arch` 8.0 type stubs.

## 7.0.0rc1 (2026-12-03)

**The first 7.0 release candidate adds exact linear restrictions on VAR forecast paths and prediction intervals for yield spreads and averages.**

### Added

- Pass `LinearPathCondition` to a VAR conditional forecast or structural scenario to fix a weighted sum, spread or average across variables and horizons. The MCP tool accepts the same restrictions as JSON terms. [VAR scenario guide](docs/var_scenarios.md)
- Use `forecast_dns_contrast` or `DNSResult.forecast_contrast` to compute a Gaussian prediction interval for a weighted sum of Dynamic Nelson–Siegel or Svensson yields across maturities and dates. The result reports the contributions of terminal-state, factor-innovation and measurement uncertainty. A U.S. Treasury backtest compares observed interval coverage and forecast errors with persistence at one, three and six months. [Yield curve guide](docs/yield_curve.md) · [Backtest and replication instructions](tools/reference_validation/treasury_spread/README.md)

### Fixed

- With unconditional non-driving shocks, a VAR scenario now reports `infeasible` when the driving shocks match the target mean but cannot enforce the restriction for every realization. VAR forecast bands also retain small variances when the series are measured in small units.
- Joint restrictions on variables with different units now retain independent shock directions. For example, expressing GDP in dollars or trillions yields the same feasibility decision, implied shocks and yield covariance when a scenario also fixes a yield spread.
- Scenario intervals now use the conditional covariance even when a high-variance shock is pinned. Large finite variances are preserved, and a forecast whose mean or covariance exceeds floating-point range raises an error.
- A large shock needed by one VAR restriction no longer masks contradictory targets or unsupported shocks in another. Fixing every driving shock removes its contribution to forecast variance.
- Nelson–Siegel and Svensson fits and forecasts now raise an identification error when the maturity panel cannot distinguish the factors accurately enough to propagate covariance. Nearly equal Svensson decay rates could otherwise produce a zero-width spread interval.

### Validation

- A second Treasury spread backtest extends the original design through November 2026. For the 17 new six-month forecasts, the model's RMSE was 52.07 basis points compared with 40.28 for the last observed spread. The nominal 90% model interval covered 15 of 17 outcomes. [Data and replication](tools/reference_validation/treasury_spread/README.md)

## 6.7.0 (2026-12-01)

**Waggoner–Zha / Antolín-Díaz–Petrella–Rubio-Ramírez VAR conditional forecasts
and structural scenarios, ARRW (2018) uniform sign-and-zero SVAR sampler with
importance weights, Montiel Olea–Stock–Watson (2021) weak-IV-robust proxy-SVAR
AR confidence sets, Bayesian local projections, Dynamic Nelson–Siegel / Svensson
yield curves, local CI qualification tooling with lazy top-level imports, new
MCP tools, metamorphic conformance suites, and targeted DSGE-SMC / BVAR / LP
correctness fixes.**

### Added

- `puremacro.var.scenario` (`ConditionalForecastResult`, `var_forecast`,
  `conditional_forecast`, `structural_scenario`, re-exported from `puremacro.var`)
  implements Waggoner & Zha (1999) Gaussian conditional VAR forecasting and
  Antolín-Díaz, Petrella & Rubio-Ramírez (2021, *JME*) structural scenario
  analysis over `VarEstimateResult` fits, supporting driving vs. non-driving
  shock subsets (`free_shocks`, `non_driving="unconditional"` / `"zero"`),
  explicit `shock_paths` pins, SVD-based rank and feasibility gates
  (`status` in `{"exact", "rank_deficient", "infeasible"}`), KL-divergence and
  APR binomial `q` modesty diagnostics, `.to_frame()`, `.summary()`, `.plot()`,
  and bilingual guides (`docs/var_scenarios.md`, `docs/es/var_scenarios.md`).
- `puremacro.var.identify.arrw` (`sign_zero_arrw`, `ARRWResult`,
  `arrw_volume_element`, `log_arrw_volume_element`, re-exported from
  `puremacro.var.identify`) implements Arias, Rubio-Ramírez, and Waggoner
  (2018, *Econometrica*) Bayesian SVAR inference under sign and zero
  restrictions with Uniform-Normal-Inverse-Wishart posteriors (`prior="flat_niw"`
  and `prior="minnesota"`), Algorithm 2 sequential null-space orthogonal
  sampling, Section 4 / Theorem 3 scale-normalized manifold volume-element
  importance weights (`weights="importance"` or `"unweighted"`), Kish ESS and
  acceptance diagnostics, and bilingual guides (`docs/var_arrw.md`,
  `docs/es/var_arrw.md`).
- `puremacro.var.identify.proxy_robust` (`proxy_svar_ar_set`, `ProxyARSetResult`,
  re-exported from `puremacro.var.identify`) adds weak-IV-robust
  Anderson–Rubin confidence sets for Proxy-SVAR unit-effect impulse responses
  following Montiel Olea, Stock & Watson (2021, *Journal of Econometrics*),
  computing joint Newey–West / Eicker–Huber–White HAC covariances, exact
  per-horizon quadratic inequality classifications (`"bounded"`,
  `"union_of_rays"`, `"real_line"`, `"empty"`) with boundary endpoints,
  Olea–Pflueger first-stage effective $F$ diagnostics, plug-in delta-method CIs,
  and bilingual guides (`docs/proxy_svar_robust.md`,
  `docs/es/proxy_svar_robust.md`).
- `puremacro.lp.bayesian` (`bayesian_lp`, `BayesianLPResult`, re-exported from
  `puremacro.lp`) implements Ferreira, Miranda-Agrippino & Ricco (2023/2025,
  *REStat*) Bayesian Local Projections with per-horizon conjugate
  Normal–Inverse-Gamma priors centered on auxiliary VAR-iterated projection
  coefficients, empirical-Bayes marginal likelihood selection of $\lambda_h$
  (`prior_lambda="ml"`), analytical Student-$t$ credible bands, optional IID
  posterior draws, chronological index regularity enforcement, and bilingual
  guides (`docs/bayesian_lp.md`, `docs/es/bayesian_lp.md`).
- `puremacro.asset_pricing.yield_curve` (`nelson_siegel_loadings`,
  `svensson_loadings`, `fit_dns`, `forecast_dns`, `DNSResult`,
  `DNSForecastResult`, re-exported from `puremacro.asset_pricing`) implements
  Nelson–Siegel (1987) and Svensson (1994) yield-curve loadings, Diebold & Li
  (2006) two-step OLS + `VAR(1)`/`AR(1)` estimation, Diebold, Rudebusch & Aruoba
  (2006) Gaussian state-space maximum likelihood estimation over
  `puremacro.state_space`, multi-horizon yield curve forecasts, and bilingual
  guides (`docs/yield_curve.md`, `docs/es/yield_curve.md`).
- `puremacro.mcp_server` adds two bounded, read-only tools
  (`var_conditional_forecast` and `proxy_svar_ar_set`) with schema caps,
  JSON-safe serialization, and updated bilingual docs (`docs/mcp_server.md`,
  `docs/es/mcp_server.md`).
- `tools/local_ci.py` (`quick`, `track --paths ...`, and `full` local CI
  profiles writing `report.json`, `report.md`, and per-step `.log` files under
  `reviews/local-ci/`) and `tools/affected_tests.py` (AST import graph and
  reverse-dependency closure test selection), documented in `docs/local_ci.md`
  and `docs/es/local_ci.md`.

### Fixed

- `puremacro.dsge.smc` (`_draw_prior_particles`, `smc_estimate`, `SMCSampler`):
  delegated prior-particle draws to `puremacro.dsge.priors._sample_prior` and
  normalized `Mapping` prior specs via `ensure_prior` (with uniform
  `mean`/`std` interval inference), replacing boundary-clipped normal rejection
  and untruncated `beta`/`gamma`/`invgamma` draws with exact truncated
  sampling, Dynare `(mean, std) -> (s, nu)` inverse-gamma parameterization,
  real `weibull` support, fail-closed `ValueError` on unknown distributions, and
  guaranteed finite `log_prior` on every initial particle.
- `puremacro.var.bvar` (`_minnesota_log_marginal_likelihood`,
  `minnesota_optimal_lambda`, `minnesota_gibbs`, `_inv_wishart`): removed
  hardcoded unscaled ridges (`1e-8 * I` on `XtX_dummy`, `1e-12 * I` on
  `S_post`/`S_pri`/`S`, and unconditional `jitter_sig * I`) in favor of direct
  Cholesky factorization on positive-definite matrices, falling back to
  escalating relative per-diagonal jitter (`_JITTER_REL_LEVELS`, recorded in
  `_JITTER_DIAGNOSTICS` with a `RuntimeWarning`) only when Cholesky fails. On
  ordinary-scale panels, `minnesota_posterior` (`0.0`), `minnesota_gibbs`
  posterior means (`0.0`), `minnesota_optimal_lambda` selected
  `(lambda1, lambda2, lambda3)` (identical across checked fixtures),
  `_inv_wishart` draws (`<= 2.72e-11` relative), and `minnesota_gibbs` draws
  (`<= 6.87e-12` relative) remain unchanged within floating-point precision;
  `_minnesota_log_marginal_likelihood` and `minnesota_optimal_lambda["log_ml"]`
  shift by `-0.5 * n * log(1 + 1e-8 * intercept_prior_std**2)` (e.g.,
  `-0.009950` for `n=2`, `-0.014926` for `n=3`, `~2.8e-5` to `~8.4e-5`
  relative) because removing `1e-8 * I` eliminates a 1% ridge bias on
  `XtX_dummy[0, 0] = 1e-6`, restoring scale-Jacobian equivariance (`4.55e-13`
  residual error at `c = 1e-5`).
- `puremacro.lp` (`la_lp`, `la_lp_iv`, `lp_state_dep`, `lp_state_dep_iv`,
  `lp_asymmetric`, `smooth_lp`, `lp_smooth`, `lp_quantile`): validated
  `DatetimeIndex` and `PeriodIndex` inputs at every public entry point via
  `check_regular_index(..., cumulative=False, allow_gaps=True)` before any
  `.shift(...)`, `.reset_index(drop=True)`, or slicing, failing closed with
  `ValueError` on unsorted, reversed, duplicate, or `NaT` dated indexes while
  preserving existing `allow_gaps=True` behavior for strictly increasing gapped
  series; passed `cumulative=False` in `lp_state_dep(..., state_lag > 0)` so
  irregular-gap error messages no longer misreport `cumulative=True`.

### Internal

- `puremacro/__init__.py`: replaced eager top-level imports of
  `build_climate_panel` and `build_financial_panel` with a PEP 562 `__getattr__`
  lazy loader (preserving `__all__`, `__dir__()`, and `TYPE_CHECKING` stubs),
  cutting `import puremacro` cumulative `-X importtime` from 330–396 ms to
  6.5–7.7 ms while deferring `numpy`, `pandas`, and `pyarrow` loading until
  first attribute access.
- Added metamorphic and accounting conformance suites across LP, VAR/SVAR,
  Bayesian/SMC, state-space, and trade engines in
  `tests/test_conformance/test_metamorphic_{lp,var,bayes,statespace,trade}.py`.

**Known limitations** (guarded by `@pytest.mark.xfail(strict=True)`):
- `puremacro.var.identify.sign_zero`: sequential single-entry zero projection
  can perturb previously satisfied zeros on multi-row zero patterns; use
  `puremacro.var.identify.sign_zero_arrw` for exact multi-row zero
  restrictions.
- `puremacro.trade.optimal_tariffs.evaluate_national_welfare(..., metric="geary_khamis")`
  with `base_equilibrium=None`: remains unanchored to baseline international
  prices and scales linearly with nominal prices (use explicit
  `base_equilibrium=...` or Hicksian EV welfare metrics).
- `puremacro.asset_pricing.yield_curve`: Diebold & Li's conventional
  `lam = 0.0609` maximizes curvature at 30 months on the discrete 3–120m
  maturity grid while the exact continuous maximum lies at `~29.4463` months.

## 6.6.0 (2026-11-15)

**Empirical distributional LP–HANK household incidence bridge, dynamic trade
reallocation household incidence with OECD ICIO calibration, offline-first
LatAm & macro freshness monitor, identification-robust & SMM workbench extensions
with bilingual bundles, expanded CLI/MCP tooling, and answer-preserving CCE /
trade accounting speedups.**

### Added

- `puremacro.models.hank_distributional_bridge` (`EmpiricalGroupTargets`,
  `HANKGroupIRFResult`, `HANKDistributionalBridgeResult`,
  `extract_hank_group_irf`, `simulate_transfer_group_irf`,
  `solve_hank_group_irf`, `score_hank_distributional`,
  `bridge_hank_distributional`) bridges distributional/quantile LPs
  (`puremacro.lp.distributional`) and one-asset HANK solvers
  (`puremacro.models.hank_fiscal`, `puremacro.models.hank_sequence_space`)
  across cohort, cross-section, and fixed-bin tracking with fail-closed
  population-weighted conservation audits (`< 1e-10`), inequality-gradient
  metrics, bilingual EN/ES exports, and `SolverDiagnosticRecord` propagation.
- `puremacro.trade.reallocation_incidence` (`HouseholdGroupSpec`,
  `ICIOCalibrationAudit`, `ReallocationCalibrationResult`, `TransitionError`,
  `TransitionHouseholdIncidenceResult`, `calibrate_reallocation_from_icio`,
  `make_sector_household_groups`, `reallocation_tariffs_from_scenarios`,
  `evaluate_transition_household_incidence`) couples two-country, two-sector
  dynamic trade reallocation transitions (`puremacro.trade.reallocation`) with
  OECD ICIO aggregation and benchmark-normalized household demand (`fixed_baskets`,
  `cobb_douglas`, `stone_geary`, `ces`), computing period and discounted Hicksian
  EV/CV, Konus cost-of-living indices, CEV, and budget-weighted inequality spreads.
- `puremacro.macro_monitor` (`MacroMonitorConfig`, `MacroMonitorReport`,
  `run_macro_monitor`, `main`) composes connector freshness audits,
  `preflight_panel`, rolling AR(1) 1-step nowcasts, bounded
  `lp_sensitivity_grid` transmission checks, and bilingual EN/ES bundle exports
  (`monitor.md`, `monitor.html`, `monitor.json`, CSVs, and SHA-256 `manifest.json`)
  with strict RFC 8259 JSON serialization (`allow_nan=False`).
- `puremacro.workbench` (`run_empirical_structural_workbench`,
  `EmpiricalStructuralDossier`) integrates identification-robust moment tests
  (`moment_test`), exact 1D quadratic confidence set inversions
  (`moment_confidence_set`), sampled moment grids (`moment_grid`), `smm_fit`,
  standalone `.to_html()`, and `.to_bundle()` bilingual ZIP-portable manifests.
- `pyproject.toml` `[project.scripts]` exposes `puremacro` (`puremacro.cli:main`)
  and `puremacro-mcp` (`puremacro.mcp_server:main`); `puremacro.cli` adds
  `workbench`, `hank-fiscal`, and `robust-set` subcommands; and
  `puremacro.mcp_server` adds four read-only tools (`hank_fiscal_closures`,
  `cce_mg_panel_lp`, `identification_robust_set`, `run_workbench_dossier`).
- `playground/02_fiscal_tariff_hank_lab.py` (compiled alongside `00_start_here.py`
  and `01_workbench_demo.py` in `playground/build_playground.sh`), bilingual guides
  (`docs/hank_distributional_bridge.md`, `docs/trade_reallocation_incidence.md`,
  `docs/macro_monitor.md` and `docs/es/` mirrors) wired in `mkdocs.yml`, and
  conformance suite `tests/test_conformance/test_65_models_conformance.py`.

### Fixed

- `puremacro.trade.reallocation_incidence`: aggregates bilateral tariff
  schedules inside `(country, sector)` partitions by baseline expenditure weights
  and fails closed when final-demand consumption category `"C"` is absent.
- `puremacro.trade._accounting`: caches derived calibration parameter arrays
  keyed by a `blake2b` digest over scalar dimensions and array bytes so in-place
  array mutations invalidate stale cache entries while always returning fresh
  writable copies; regenerated
  `tests/fixtures/first_brief_tariffs/independent_validation.json` with identical
  numerical checks and updated SHA-256 provenance for `_accounting.py`.
- `puremacro.models.hank_fiscal`: tightened `_solve_fiscal_steady_state` EGM
  (`_SS_EGM_TOL = 1e-14`) and secant bond-market closure (`_SS_FISCAL_TOL = 2e-15`
  with best-iterate tracking) and avoided spurious `"line_search_stalled"` flags
  in `solve_hank_fiscal` when iterates are already inside `tol` at float64
  floor, eliminating `(1 + r_ss)^300` steady-state drift at `horizon=300, tol=1e-11`.

### Internal

- Vectorized and cached invariant computations in `puremacro.lp.cce` and
  `puremacro.trade._accounting`, verified equivalent to naive reference
  implementations within `< 1e-12` in `tests/test_conformance/test_65_models_conformance.py`.

## 6.5.0 (2026-11-14)

**Pyodide-safe empirical-to-structural workbench, unified CLI and stdio MCP
server, financed HANK fiscal closures, Pesaran CCE Mean Group local
projections, DSGE/IRF validation scorecards, structured solver diagnostics,
composite tariff labs, and sovereign SMM/trade batch fail-closed fixes.**

### Added

- `puremacro.workbench` (`run_empirical_structural_workbench`,
  `EmpiricalStructuralDossier`) provides a Pyodide-safe end-to-end research
  dossier combining panel preflight checks, baseline LP estimation, LP
  sensitivity grids, cross-specification IRF comparisons, structural moment-target
  scoring, prior–posterior MCMC diagnostics, and structured solver diagnostics
  with Markdown, LaTeX, Typst, JSON, and Matplotlib exports.
- `puremacro.cli` (`python -m puremacro.cli`, `create_parser`, `main`) adds a
  zero-optional-dependency CLI with subcommands `preflight`, `lp-grid`,
  `compare-irfs`, `scorecard`, `freshness`, and `doctor` (plus `--workbench`
  dossier execution).
- `puremacro.mcp_server` (`PUREMACRO_MCP_TOOLS`, `MCP_PROTOCOL_VERSION`,
  `UnknownToolError`, `list_tools`, `call_tool`, `serve_stdio`, `main`) adds a
  zero-extra-dependency stdio Model Context Protocol (MCP) JSON-RPC 2.0 server
  with dual NDJSON / `Content-Length` framing, `--allowed-root` /
  `PUREMACRO_MCP_ALLOWED_ROOT` read-only sandboxing, and eight bounded tools
  (`preflight_panel`, `lp_hac`, `lp_sensitivity_grid`, `compare_irfs`,
  `score_irf_against_targets`, `tariff_scenario_batch`,
  `connector_freshness_report`, `validation_scorecard`).
- `puremacro.data.preflight_panel` (`PreflightReport`, `PreflightFinding`)
  audits panel and time-series schemas, duplicates, time gaps, missingness,
  stationarity (`adf_test`, `kpss_test`), and residual seasonality
  (`residual_seasonality_F`), returning structured findings and tabular/JSON/plot
  exports.
- `puremacro.reports.compare_irfs` (`IRFComparisonResult`) and
  `puremacro.lp.sensitivity.lp_sensitivity_grid` (also exported from
  `puremacro.lp`) align and compare heterogeneous IRFs (point paths, bands,
  peaks, cumulative sums, RMSE, sign agreement) and sweep Cartesian grids of
  LP parameters and estimators.
- `puremacro.dsge.validation_scorecard` (`prior_posterior_comparison`,
  `score_irf_against_targets`, `PriorPosteriorComparisonResult`,
  `IRFScorecardResult`, re-exported from `puremacro.dsge`) adds truncation-aware
  prior-to-posterior summaries with Vehtari et al. (2021) rank-normalized
  split-Rhat and bulk/tail ESS alongside covariance-weighted Wald $\chi^2$ IRF
  scorecards against joint `MomentTargets` or marginal `LPResult` targets;
  `estimate_dsge` and `nuts_sample` also retain `priors` on
  `DSGEPosteriorResult` and `NUTSResult`.
- `puremacro.trade.scenarios` (`CompositeTariffScenario`,
  `ScenarioComparisonResult`, `combine_scenarios`, `summarize_scenario_batch`,
  re-exported from `puremacro.trade` and accepted by
  `compute_effective_rate_of_protection`) supports multi-importer/nested tariff
  packages with explicit conflict policies (`"last_wins"`, `"first_wins"`,
  `"error"`, `"max"`, `"sum"`) and multi-country Hicksian EV/CV, Geary–Khamis
  real GDP growth, and `compare_robust` summaries.
- `puremacro.solvers.diagnostics` (`SolverDiagnosticRecord`,
  `ConvergenceStatus`, `AccuracyStatus`, `SupportStatus`,
  `VALID_OVERALL_STATUSES`, `determine_overall_status`,
  `make_solver_diagnostic_record`, re-exported from `puremacro.solvers`)
  separates numerical convergence, equation accuracy, and domain support across
  `TradeEquilibriumResult`, `SovereignDefaultResult`, `SuddenStopResult`
  summaries, `VarEstimateResult`, `OneAssetHANKResult`, `HANKSecondOrderAudit`,
  and `SecondOrderHANKPolicy`, and integrates with
  `puremacro.validation.audit.audit_result`.
- `puremacro.models.hank_fiscal` (`FiscalHANKResult`, `solve_hank_fiscal`,
  `compare_fiscal_closures`) adds explicit financed fiscal-monetary closures
  (`closure="balanced_budget"` and `closure="debt_rule"`) under `"proportional"`
  or `"lump_sum"` taxes with machine-verifiable goods, government intertemporal
  budget, and Walras asset-market clearing residuals (`goods_market_residual`,
  `gov_budget_residual`, `gov_intertemporal_residual`, `asset_market_residual`).
- `puremacro.lp.cce` adds the opt-in Pesaran (2006) CCE Mean Group estimator via
  `cce_panel_lp(..., estimator="mean_group")` and convenience wrapper
  `cce_mg_panel_lp`, providing unit-specific regressions augmented with
  cross-sectional averages, Pesaran (2006, eq. 56) nonparametric standard errors
  (`cov_type="pesaran_mg"`), rank/`min_obs` checks, a 3-entity minimum guard,
  and explicit `excluded_entities_by_horizon` provenance.
- Remaining LP estimators (`lp_asymmetric`, `cce_panel_lp`, `lp_iv_lewbel`,
  `la_lp`, `lp_did`, `mean_group_panel_lp`, `lp_quantile`, `lp_state_dep`,
  `lp_smooth_transition_irf`, `lp_state_dep_iv`) now populate
  `attrs["specification"]` provenance (`n_obs_by_horizon`, `cov_summary`, etc.);
  `lp_did().estimates` and `lp_smooth_transition_irf` return `LPResult`.
- `puremacro.examples.first_brief_tariffs` adds `TradeBriefConfig`,
  `load_enigh_groups`, `load_groups`, `compute_sensitivity_grid`,
  `compute_brief`, and CLI flags `--enigh`, `--trade-elasticity`, and
  `--household-elasticity`; `puremacro.examples.sovereign_own_data_brief`
  (`SovereignBriefConfig`, `PreparedSovereignData`, `SovereignBriefResult`,
  `prepare_sovereign_data`, `compute_brief`, `run_brief`) adds an own-data
  sovereign default, Bohn fiscal-reaction, and stochastic DSA brief; and
  `puremacro.examples.tariff_composite_lab` (`TariffLegSpec`,
  `TariffPackageSpec`, `TariffLabConfig`, `TariffLabResult`,
  `default_tariff_packages`, `build_tariff_packages`, `load_lab_groups`,
  `compute_tariff_lab`, `run_tariff_lab`) adds comparative composite tariff and
  household incidence packages.
- Bilingual documentation and interactive demo: `docs/workbench_and_scorecards.md`
  (`docs/es/workbench_and_scorecards.md`), `docs/mcp_server.md`
  (`docs/es/mcp_server.md`), `docs/lp.md` (`docs/es/lp.md`) CCE-MG guide,
  `docs/models.md` (`docs/es/models.md`) `hank_fiscal` section and
  `solve_nonlinear_transition(..., shock_var="G")` scope note,
  `docs/first_brief_tariffs.md` (`docs/es/first_brief_tariffs.md`)
  ENIGH/microdata/grid guide, `mkdocs.yml` nav entries, and
  `playground/01_workbench_demo.py`.

### Fixed

- `puremacro.sovereign.smm` (`_stationary_access_exclusion_dist`,
  `_compute_stationary_or_simulated_moments`, `calibrate_fiscal_sovereign_smm`)
  now uses the exact `(access/excluded, b, y)` exclusion/reentry Markov chain
  matching `_fiscal_paths.simulate_paths` (including `theta` reentry and
  excluded-state spending), adds `boundary_choice_share_pct` support, selects
  `"dense"` `policy_search` when `rule.deficit_limit` is set, and fails closed
  on nonconverged solves, absorbed repayment/market-access mass, zero-variance
  `corr_pb_y`, nonfinite simulated paths, or malformed inputs instead of
  falling back to zeros or uniform weights.
- `puremacro.trade.scenarios` registers `CompositeTariffScenario` on
  `TariffScenario` (via `abc.ABCMeta`) so frozen solver entry points keep their
  signature while accepting composites, and guards `run_scenario_batch` and
  `summarize_scenario_batch` so unconverged baseline, scenario, or Geary–Khamis
  solves emit `RuntimeWarning`, skip warm-start propagation, and record `NaN`
  for affected real GDP growth and welfare aggregates.
- `puremacro.workbench` and `puremacro.cli` (`_prepare_lp_grid_context`,
  `_unwrap_lp_frame`) support `lp_did` in sensitivity grids, isolate
  time-series vs multi-unit panel runs, reject mixing incompatible estimator
  conventions in one grid, and unwrap `LPDiDResult.estimates` when serializing
  or scoring dossiers.
- `puremacro.mcp_server` adds panel `unit_col`/`time_col` support for `lp_did`
  in `lp_sensitivity_grid` (rejecting mixing `lp_did` with other LP estimators)
  and applies bounded CSV row/column/empty checks (`_read_bounded_csv`) across
  `data_path`, `compare_irfs`, `model_irf_path`, and `targets_path`.
- `puremacro.examples.sovereign_own_data_brief.compute_brief` forwards
  non-default `pb_max` when re-simulating Bohn fiscal-reaction DSA paths, and
  `puremacro.examples.tariff_composite_lab.load_lab_groups` preserves bundled
  ENIGH `file` and `sha256` provenance in `groups_meta`.
- `puremacro.sa.stl.residual_seasonality_F` guards non-positive degrees of
  freedom and zero within-group variance (`ss_within <= 1e-12`) by returning
  `(nan, nan, dof_num, dof_den)`.
- `README.md` and `README.es.md` fix the DSGE NUTS quickstart block to declare
  the AR(1) demand shock state `d` and call `model.simulate(...)`.

### Internal

- Extracted Pyodide-clean `adf_test` and `kpss_test` (with MacKinnon/KPSS tables
  and helpers) into `puremacro._unit_root_core`, re-exported in
  `puremacro.tests.unit_root`, so `puremacro.data.preflight_panel` adheres to
  the Pyodide core import contract.
- Vectorized quarterly Markov transition matrix chaining in
  `puremacro.labor_flows._quarterly_chain` (#227) and
  `puremacro.labor_flows_enoe.transitions_from_enoe` (#228), and replaced
  `.iterrows()` with `.itertuples(index=False, name=None)` in
  `puremacro.fetch.energy_transition._parse_ember_df` (#234).
- Added the `min-dependency-floor` CI job (`numpy==1.26.0`, `scipy==1.10.0`,
  `pandas==2.0.0`, `matplotlib==3.7.0`, `requests==2.31.0` on Python 3.11) in
  `.github/workflows/ci.yml` and aligned test frequency aliases (`QS`/`MS`) for
  `pandas==2.0.0`; added metamorphic solver conformance tests
  (`tests/test_conformance/test_metamorphic_solvers.py`) and LP specification
  contract tests (`tests/test_lp/test_lp_specification_standards.py`);
  documented the RR2010 Gate-5 tolerance excess (`3.925e-6`) in
  `docs/research_benchmarks.md`; added repo-root path setup to
  `tools/cache_migrate.py`; updated `tests/fixtures/public_api_snapshot.json`;
  and refreshed the 5-item JOSS attestation gate in `paper/paper.md`.

## 6.4.0 (2026-11-12)

**Reusable own-data fiscal policy briefs, bounded connector provenance and
freshness reporting, local-projection contracts and two-way fixed-effects panel
IV, and numerical/data correctness fixes across DSGE, sovereign DSA, weak-IV,
SMC, proxy-SVAR and trade.**

### Added

- `examples.first_brief_fiscal` adds reusable own-data quarterly fiscal brief
  configuration (`FiscalBriefConfig`, `prepare_fiscal_data`, `parse_quarterly_index`,
  `SHORT_SAMPLE_OBS`, `SHORT_REGIME_OBS`, and CLI flags `--config`, `--data`,
  `--date-col`, `--filter-col`, `--filter-value`, `--outcome`, `--policy`,
  `--instrument`, `--shock-mode`, `--deflator`, `--potential`, `--scaling`,
  `--state`, `--linear-only`, `--state-threshold`, `--state-op`, `--state-lag`,
  `--lags`, `--headline-horizons`, `--max-horizon`, `--citation`, `--title`,
  `--units`) supporting custom quarterly datasets, Gordon–Krenn trend/potential
  scaling, explicit `external_instrument` vs opt-in `blanchard_perotti`
  identification, linear-only or lagged state-dependent estimation, short-sample
  and short-regime guards, and portable bilingual (`en`/`es`) output bundles
  while preserving exact reproduction of the bundled Ramey–Zubairy (2018) brief.
- `fetch.freshness` (`connector_freshness_report`, `write_freshness_report`,
  `SUPPORTED_CONNECTOR_COHORT`, `FRESHNESS_STATUSES`, `RateBudget`, and
  `python -m puremacro.fetch.freshness`) adds bounded connector provenance,
  vintage-semantics, revision, and domain-identity reporting (`LF = E + U` on
  BLS LAUS, nominal/real/deflator consistency on OECD QNA, `[0, 100]%` share
  bounds and non-fixture provenance on energy transition) across `cache`,
  `recorded`, and rate-budgeted `live` modes, and `fetch.registry` registers the
  maintained cross-country panel builders (`wdi.panel`, `oecd.ana_panel`,
  `oecd.stes_panel`, `eurostat.na_panel`, `imf.nea_panel`, `bis.panel`,
  `rates.panel`, `ilostat.panel`, `pwt.panel`, `emissions.panel`).

### Fixed

- Deterministic Dynare shock lists retain space-separated signed values and
  successive parenthesized expressions. For example, `values .02 -.01 -.01;`
  now specifies three shocks instead of broadcasting their sum. Write arithmetic
  sums inside parentheses (`values (.02-.01);`); use commas or square brackets
  for lists, not one parenthesized list. Re-run affected deterministic scenarios.
- `var.identify.sign_zero` chooses one orientation per column and verifies every
  sign/zero restriction, orthogonality and covariance before reporting success.
  Malformed constraints now raise `ValueError`; zero sign values are invalid
  (omit an entry for no restriction). Finite-search failure is not proof of
  infeasibility. Recheck previously accepted impact matrices.
- BLS LAUS measure 04 maps to unemployment and 06 to labor force. Rebuild affected
  state/county panels and derived labor-force logarithms from their raw inputs;
  existing saved outputs are not automatically rewritten.
- Energy-transition downloads never substitute repository test fixtures for
  missing countries or failed downloads. Missing Ember electricity data emits
  `RuntimeWarning`; available observations and genuine WDI primary energy retain
  their source labels. Explicit offline data remains available through
  `csv_path`. Re-fetch outputs that could contain the old implicit fixture data.
- `dsge._sylvester.solve_generalized_sylvester_order3` retains the scalar factor
  `T1[0, 0] * T2[0, 0]` when pairing two real `1x1` Schur blocks with a `2x2`
  complex-conjugate block, and `dsge.local_accuracy.diagnose_perturbation`
  emits explicit warnings when normalized perturbation residuals exceed
  `residual_warning` (`1e-8` by default). Re-solve third-order DSGE models with
  mixed real and complex stable roots.
- `sovereign.dsa.simulate_stochastic_dsa(..., frequency="quarterly", exact_compounding=True)`
  converts annualized percentage rates to per-quarter compounding using
  `rate_convention="apr"` (`r_pct / 400`, default) or `rate_convention="effective"`
  (`(1 + r_pct / 100)**0.25 - 1`) across both Monte Carlo paths and the
  deterministic baseline instead of applying annual `/100` compounding per
  quarter. Pass `frequency="annual"` explicitly when simulating annual horizons.
- `inference.weak_iv.kleibergen_paap_f` computes the Kleibergen & Paap (2006)
  heteroskedasticity-robust reduced-rank (`rk`) Wald $F$-statistic for
  $H_0: \operatorname{rank}(\Pi) = k - 1$ (preserving $k = 1$ values while
  detecting multi-endogenous rank deficiency), `anderson_rubin_band` emits
  `RuntimeWarning` and returns `(nan, nan)` when no grid point is accepted, and
  `narrative.validate.weak_iv_summary` partials the intercept and exogenous
  controls consistently across `cragg_donald_f`, `kleibergen_paap_f` and
  `beta_2sls`.
- `inference.smc` and `dsge.bayesian` draw initial prior particles from the
  exact `[lb, ub]`-truncated prior distributions across all six `dsge.priors`
  families (`uniform`, `normal`, `beta`, `gamma`, `invgamma` types 1 & 2,
  `weibull`) in both `Prior` object and dictionary forms without `np.clip`
  boundary point-mass atoms, while preserving untruncated `Prior.logpdf` Dynare
  parity.
- `var.identify.proxy.proxy_svar` defaults to the Jentsch & Lunsford (2019,
  2022) centered moving-block bootstrap (`bootstrap="mbb"`, with optional
  `block_size` and `"iid"`/`"wild"` modes) for asymptotically valid confidence
  bands when reduced-form covariance is non-scalar.
- `trade.optimal_tariffs.evaluate_national_welfare(..., metric="geary_khamis")`
  evaluates raw state vectors through consistent producer/purchaser accounting,
  deflates net foreign investment `XN` by investment-category purchaser prices
  in `restore_capital_formation(..., p_fd=...)`, and anchors counterfactual
  Geary–Khamis real GDP to baseline international reference prices
  $\pi^{\text{base}}$ whenever `base_equilibrium` is supplied.
- `lp.lp_hac`, `lp.lp_iv`, `lp.estimate_distributional_lp`, and
  `lp.estimate_quantile_lp` enforce chronological regularity on `DatetimeIndex`
  and `PeriodIndex` inputs (rejecting duplicate, unsorted/reversed, or gapped
  dates by default unless `allow_index_gaps=True` with `cumulative=False`),
  reject `±np.inf` entries and conflicting canonical/alias arguments
  (`horizons`/`horizon`, `n_lags`/`lags`, `alpha`/`ci`), and record full
  specification provenance in `LPResult.attrs["specification"]` and
  `LPResult.metadata` alongside explicit weak-IV warnings in `LPResult.summary()`.
- `lp.panel_lp_iv` estimates genuine horizon-matched two-way fixed-effects 2SLS
  with structural second-stage residuals and entity-clustered sandwich standard
  errors instead of a two-step fitted-regressor plug-in, and
  `lp.estimate_quantile_lp` rejects unsupported panel (`unit_col` / `MultiIndex`)
  and non-HAC `cov_type` inputs instead of pooling rows and mislabeling
  `res.cov_type`.
- `narrative.sources._telemetry.connector_health()` no longer misclassifies
  live Latin American snapshot successes (`outcome="success", fallback_used="none"`)
  as fallbacks (`n_fallback=0`, preserving `n_fallback=1` for genuine fallbacks
  and non-success outcomes); `build_climate_panel` and `build_financial_panel`
  accept their documented block-selection flags (`include_emissions`,
  `include_energy`, `include_gdp`, `include_credit`), emit `RuntimeWarning` when
  an upstream block raises, and populate `panel.attrs["source_status"]` on every
  return path; and `fetch.realtime.bcb.fetch_bcb_vintages` applies a `<=10`-year
  `dataInicial`/`dataFinal` window by default for daily BCB SGS series (`'432'`)
  and accepts explicit `start_date`/`end_date` bounds.
- `inference` lazily loads `AdaptiveTemperingSchedule`, `SMCResult`, and
  `smc_sample` and `models` lazily loads `TradePolicySimulator` and
  `TradePolicySimulationResult`, decoupling `import puremacro.lp` from the DSGE
  and trade module graphs; `gar.skewt` uses its `_trapz` shim consistently for
  `numpy>=1.26` compatibility; GARCH wrappers pass lowercase `mean`/`vol`
  literals (`"ar"`, `"zero"`, `"garch"`) required by `arch>=9.0` typing; and
  Colab offload examples import `from puremacro.dsge import estimate_sw07`.

## 6.3.0 (2026-11-10)

**Research APIs for equilibrium derivatives, simulation-aware inference and
audited policy models, with shared integration contracts and bounded
second-order HANK.**

The new economic models are experimental bounded implementations. Existing
HANK entry points retain their approximation order; the new second-order API
has its own supported domain and audits. Sampled confidence sets, finite
horizons and discrete grids retain the limits documented in the API guides.

### Hardened

- Research APIs retain numeric arrays with immutable backing storage and own
  nested diagnostics. This also protects empirical `MomentTargets` reused by
  SMM and robust inference. Working copies and report tables remain writable.
- Equilibrium tolerances and trade/NK/sovereign scalar primitives reject
  strings, booleans, complex values and arrays with axes. Equilibrium labels and direction/transpose flags now have
  explicit validation. Trade and information audits reject malformed retained
  structures before indexing or broadcasting them, including mismatched trade
  boundary economies. Statistical modules declare their public exports.
- Added a reviewed argument-contract snapshot, composed equilibrium/SMM and
  information/measurement regressions, and executable EN/ES API guides.
  These ownership and validation changes preserve model closures, numerical
  equations and existing public entry points. They do not join the separate
  sovereign, banking, trade and information economies.

### Added

- Experimental second-order one-asset HANK on small full household grids:
  state curvature, anticipated-variance terms, pruned simulation, separate
  risk/dispersion means and nonlinear finite-grid audits. Derivative step
  refinement and resource limits reject unsupported calculations. Includes
  exact algebraic and finite nonlinear references, a signed-amplitude benchmark,
  and executable English/Spanish guides. Continuous-grid, global and welfare
  accuracy, reduced-basis curvature and two-asset/capital models remain
  unsupported; stochastic terminal-horizon sensitivity is retained.
- Shared dense equilibrium residuals and local sensitivities in `puremacro.core`:
  named/scaled equations, retained Jacobians, forward/transpose products and
  factorization reuse, explicit singularity and stencil diagnostics, and no
  silent regularization. Initial `linearize_projection` and `linearize_aiyagari`
  adapters cover built-in Chebyshev Euler growth and canonical continuous EGM
  Aiyagari with fixed grids/income chains. Includes bilingual guides and an
  executable example. Sparse operators and statistical confidence sets remain
  outside this initial interface.
- `puremacro.core.continue_equilibrium` traces dense, single-parameter
  equilibrium branches with pseudo-arclength predictors, damped Newton
  correctors, adaptive steps and retained rejected-step diagnostics. Refined
  fold candidates carry rank, transversality and curvature checks; declared
  regime changes and unresolved numerical failures terminate explicitly.
  Includes independent algebraic and model re-solve tests, bilingual guides,
  and a fixed-saving growth example with two folds and three equilibria.
  Disconnected-branch discovery, branch switching and stability inference
  remain outside this local continuation API.
- Simulation-aware SMM in `puremacro.structural`: fixed reproducible plans,
  retained joint replicates/counts/statuses, simulation-mean covariance, explicit
  data/simulation dependence, fixed pilot weights and fresh validation streams.
  Local sandwich inference separates sampling and simulation uncertainty and
  checks numerical regularity and derivative consistency. Includes correlated
  GLS and analytic time-series references, bilingual guides and a synthetic
  example. Legacy estimators, sovereign measurement conventions, adaptive
  budgets and weak-identification-robust confidence sets are outside this slice.
- Identification-robust point-null moment tests and continuous confidence sets
  for declared scalar affine/quadratic moment curves with constant covariance.
  Preserves disconnected components, singleton tangencies, empty/all-real sets,
  search-domain truncation and unresolved numerical cases. General candidate
  grids retain sampled tests without claiming complete continuous sets; the
  simulation adapter evaluates uncertainty at each hypothesized parameter.
  Includes analytic references, bilingual guides and an executable example.
  General nuisance profiling, singularity-robust methods and arbitrary-callback
  continuous inversion remain outside this initial supported class.
- Experimental `puremacro.trade.reallocation`: a joint two-country/two-sector
  perfect-foresight equilibrium with endogenous CES sourcing, capital investment
  and costly sector labor allocation. All adjustment costs use real goods;
  national households pool income, with financial autarky and lump-sum tariff
  rebates. Includes independent accounts/optimality audits, local terminal
  stability checks, retained horizon failures, approximate-tail consumption
  equivalents, bilingual guides and an executable four-case illustration.
  The initial sourcing-cost calibration 1.0 failed the terminal stability check;
  the illustrative default is explicitly amended to 0.1. No empirical,
  worker-specific welfare, global optimality or general MRIO claim is made.
- Dated Gaussian information sets in `puremacro.expectations`: group-specific
  signals, retained posterior means/covariances, exact redundancy handling,
  explicit ambiguous-rank rejection and independent information audits.
  `models.information_nk` applies them to a finite present-value NK forecast
  system with separate consumer/firm weights, coefficient-space audits,
  realized paths and group forecasts. Includes full-information and dense
  references, bilingual guides and a reproducible news/learning illustration.
  Only declared signals are processed; endogenous market learning, optimal
  attention, welfare and HANK integration remain outside this first slice.
- Experimental `puremacro.sovereign.banking`: a three-date contract economy
  with one-period sovereign debt, mandated domestic bond holdings, bank equity
  losses before private lending, and credit constrained by bank leverage.
  Exhaustive finite-state pure price/default enumeration retains multiple and
  zero-price equilibria, rejected portfolios and missing pure equilibria.
  Explicit highest/lowest price selection precedes discrete debt optimization.
  Includes independent sector/resource/optimality audits, analytic zero-exposure
  limits, bilingual guides and reproducible debt-grid/stress comparisons.
  Recursive debt dynamics, optimal portfolios, mixed equilibria and bank
  recapitalization remain outside this first slice.
- Experimental `puremacro.sovereign.adaptation`: finite-horizon, finite-grid
  debt/default and adaptation choices with predetermined disaster protection,
  depreciation and explicit free disposal. Risk-neutral lenders price both
  next debt and installed stock. External investment grants and one-period
  disaster-payment forgiveness enter government/household resource accounts.
  Includes full Bellman/pricing audits, exact probability propagation with
  separate default-entry/exclusion mass, consumption equivalents, bilingual
  guides and joint debt/stock grid and debt-domain sensitivity experiments.
  Hazard is exogenous; permanent exclusion and zero terminal continuation are
  maintained assumptions. Domestic banking, endogenous climate, donor welfare,
  reentry and infinite-horizon equilibrium remain outside this first slice.

### Fixed

- Expanded the English/Spanish NUTS notebook's sampling budget to four chains,
  500 warmup iterations and 1,000 retained draws per chain after the short
  example failed its convergence check on a hosted runner. The seed, R-hat,
  divergence and energy diagnostic thresholds are unchanged; longer sampling
  does not waive those checks.

### Changed

- Reduced HANK solvers now use real generalized Schur blocks by default;
  `schur_output="complex"` retains the previous decomposition for comparison.
  Both paths preserve determinacy, conditioning and equation tolerances, and
  full-grid household/market audits. Includes analytical conjugate-mode tests,
  comparisons across all three economic closures, and a reproducible benchmark
  that separates total solve time, decomposition time and process memory.
  Historical evidence retains its original hashes and archived source.

### Known issues

- The experimental second-order HANK benchmark accepts 22 of 24 amplitude
  cases. Shocks `-0.001` and `-0.0005` on its 20-asset grid fail the unchanged
  distribution audit. Check the returned audit rather than treating every
  simulated path as accepted; use smaller shocks only after their audits pass.
  Eight of ten finite nonlinear reference solves meet the declared tolerance;
  two coarse 12-asset cases retain their failures. Refine grids and terminal
  horizons before making accuracy claims. The benchmark does not establish
  grid convergence, infinite-tail accuracy, or welfare support.

## 6.2.0 (2026-11-05)

**Fiscal rules & debt-sustainability analysis, state-dependent LP & weak-IV HAC diagnostics, sequence-space optimal policy, SVAR identification, GIV, and investment-research workflows.**

### Added

- Experimental investment-research kernels in `asset_pricing`: lagged,
  self-financing long-only backtests with cash, costs, eligibility and JSON replay;
  Ledoit–Wolf covariance, bounded mean/minimum-variance allocation and frontier;
  causal technical indicators, momentum policies and a block-bootstrap max test;
  availability-dated fundamentals, financial ratios, FCFF/FCFE/dividend valuation
  and sensitivity; Brock–Hommes affine-belief dynamics with explicit fitness timing.
  No new runtime dependencies or bundled market data. Bilingual guides and
  executed notebooks document numerical checks, timing and unsupported extensions.
- `cumulative=True` on `lp_iv` and `lp_state_dep_iv` estimates integral
  multipliers directly: the outcome and the endogenous regressor become
  window sums over `0..h`, the instrument stays dated at `t`. Results carry
  the flag `is_cumulative` and "(cumulative)" method labels. Window sums need
  a regular index, so an irregular date or period index raises an error.
  ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- `python -m puremacro.examples.first_brief_fiscal [--lang es]` writes a
  bilingual fiscal policy brief on the Ramey-Zubairy historical data, with
  the pages `docs/first_brief_fiscal.md` and `docs/es/first_brief_fiscal.md`.
  It reports linear and slack/no-slack cumulative spending multipliers at 2
  and 4 years, quotes weak cells by Anderson-Rubin sets, runs the
  experiment without WWII under the RZ rule and reports a concentration
  diagnostic. The page numbers come from a frozen record, refreshed with
  `tools/reference_validation/refresh_fiscal_brief.py` and checked by the tests.
- `RZ_CONTROLS` is public in the Ramey-Zubairy example; `_CTL` stays as an
  alias.
- `olea_pflueger_f`, `anderson_rubin_test`, and `msw_bands` in
  `puremacro.inference.weak_iv` accept `lags: int | None = None` for
  Bartlett-HAC long-run covariance estimation (matching `lp_iv` when
  `lags=h+1`), and `olea_pflueger_f` accepts `controls` so raw `x` and `z` can
  be residualized inside the helper. ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- `instrument_influence(z, controls=None, weights=None)` in
  `puremacro.inference.weak_iv` (also re-exported from `puremacro.inference`)
  computes per-observation shares of residualized instrument variation
  $\tilde{z}_t^2 / \sum_s \tilde{z}_s^2$, effective sample size
  $1 / \sum_t w_t^2$, and max share / top indices to flag outlier-driven first
  stages. ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- `lp_state_dep`, `lp_state_dep_iv`, and `lp_garch_state` accept
  `state_lag: int = 0` to shift the regime state column by `state_lag` periods
  before evaluating transition weights $F(s_{t-\text{state\_lag}})$.
  `lp_state_dep_iv` also reports Sanderson–Windmeijer (2016) conditional
  first-stage F statistics (`cond_f_H`, `cond_f_L`) and uses them for
  `first_stage_f_H` / `first_stage_f_L` when `transition="logistic"`.
  ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- Archived Arellano (2008) calibration: grid convergence established.
  `check_arellano_grids --calibration archive` keeps the author's exclusion
  timing, Fortran default-real literals and midpoint-refined 200-node grid.
  Under the public ladder's pre-registered tolerances and precision rule, 797 to
  6,369 debt nodes and 321/641 income states pass both final refinements. The
  standard design left one bound unclassified (debt/output, income direction);
  it is kept in the record. On converged grids spread volatility is about
  2.9 pp against the published 6.36, and the trade-balance–spread correlation
  about 0.82 against 0.43. Spread volatility still falls along the income
  direction: extrapolation places its limit 0.07–0.14 pp lower. Nothing is
  recalibrated. Record: `tests/fixtures/arellano_2008/archive_grid_convergence.json`;
  [guide](docs/arellano_replication.md).
- `puremacro.sovereign.FiscalRule` and `solve_fiscal_sovereign_default(rule=...)`:
  debt ceilings, deficit limits, escape clauses and soft (penalty) rules,
  priced by lenders. Ceilings, escapes and penalties use the certified
  monotone search; deficit limits use the new `policy_search="exhaustive"`
  (or `"dense"`). States a hard rule leaves without an admissible choice raise
  `ValueError` naming them, or default for sure with `infeasible="default"`.
- Predictions about the rules were registered before any rule solve
  (`tests/fixtures/sovereign_fiscal/rule_predictions_protocol.json`) and
  measured on a coarse 401 x 21 grid by
  `tools/reference_validation/check_fiscal_rule_predictions.py`; the guide
  reports each verdict, including the one that did not hold.
- Debt-sustainability analysis (`puremacro.sovereign`):
  `simulate_stochastic_dsa` (reduced-form debt fan charts with a
  `FiscalReactionFunction`), `estimate_fiscal_reaction_function` and
  `fit_stochastic_dsa_from_data` (Bohn-style reaction estimates feeding the
  simulation), and `simulate_fiscal_dsa` / `compare_fiscal_rules_dsa`
  (transitions of solved fiscal models from high initial debt, with common
  random numbers across rules). `StochasticDSAResult` and
  `FiscalReactionEstimateResult` follow the result-object conventions. The
  structural trajectories are illustrative 401 × 21 calculations, not
  grid-converged.
- `calibrate_fiscal_sovereign_smm` (`SovereignSMMResult`): simulated method of
  moments for the fiscal sovereign model through `structural.fit_structural`,
  with `structural.ags_sensitivity` (`AGSSensitivityResult`) for
  Andrews–Gentzkow–Shapiro sensitivity. Local inference is withheld, with a
  warning, when the moment Jacobian is rank-deficient or a parameter sits on a
  bound.
- Sequence-space policy (`puremacro.dsge`): `ssj_ramsey`, `ssj_osr` and
  `ssj_welfare_decomposition` (linear-quadratic Ramsey and optimal simple rules
  on supplied sequence-space Jacobians); `solve_risky_steady_state` and
  `solve_precautionary_obc` (Coeurdacier–Rey–Winant risky steady state and a
  precautionary occasionally binding constraint).
- Policy counterfactuals (`puremacro.lp`): `mckay_wolf_counterfactual` and
  `barnichon_mesters_opp`, from estimated policy-shock impulse responses.
- SVAR identification (`puremacro.var`): `svar_heteroskedastic`,
  `svar_non_gaussian`, `svar_proxy` and `svar_sign_narrative` (`SVARResult`),
  and `estimate_functional_var` (`FunctionalVARResult`) for yield curves and
  distributions.
- `puremacro.inference.estimate_giv` (`GIVResult`): granular instrumental
  variables.
- `puremacro.portfolio`: covariance shrinkage, mean-variance and target-return
  optimization, efficient frontiers, hierarchical risk parity, Black–Litterman,
  macro-quadrant classification and an all-weather allocation, factor
  attribution, rebalancing backtests with transaction costs and Monte Carlo
  wealth glidepaths.
- Bilingual guides for these additions and showcase notebook 76
  (`notebooks/76_bilingual_macro_showcase.py` and `_es.py`).

### Changed

- `lp_state_dep` and `lp_state_dep_iv` take `interact={"all", "intercept",
  "none"}`, default `"all"`: the constant and every control (lags and
  contemporaneous controls) are interacted with the regime weight, as in
  Ramey–Zubairy (2018, eq. 2) and the direct projections of
  Auerbach–Gorodnichenko (2013). With a threshold transition the point
  estimates equal one regression per regime. **Behaviour change:** 6.1.0 and
  earlier pooled the intercept and the control coefficients across regimes;
  `interact="none"` reproduces those results (relative difference below
  1e-9 on the bundled Ramey–Zubairy snapshot). `lp_garch_state` inherits the
  new default. ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- Both functions also return `diff_HL`, `se_diff_HL` and `p_diff_HL` (HAC test
  of β_H = β_L) and the effective regime sizes `n_eff_H`, `n_eff_L`.
- The Ramey-Zubairy example: the headline is now at h = 7 and 15 (the 8- and
  16-quarter integrals), which reproduce Table 1. The state layer is one-step
  `lp_state_dep_iv`, with standard errors. Weak-IV diagnostics use the HAC
  effective F and the HAC Anderson-Rubin set, so the example no longer uses
  the non-HAC helpers of `inference.weak_iv`. Teaching assertions that did not hold under HAC statistics were
  replaced: the slack F does not collapse at long horizons (55.9 at h = 20),
  and the robust set is wider than the conventional band in the no-slack
  regime (1.28 times at h = 7), not in the slack regime (1.02). The figure is
  regenerated. The linear and no-slack headlines, whose instrument is weak
  (effective F 16.0 / 12.0 and 7.3 / 10.8), are reported with their
  Anderson-Rubin 90% sets. **Compatibility:** scripts that read
  `run_rz_replication()`'s output must be updated. The `robust` dict's keys
  are now `h`, `regime`, `beta`, `se`, `conv_lo`, `conv_hi`, `ar_lo`, `ar_hi`,
  `ar_set_type` and `f_eff`; `msw_lo`, `msw_hi`, `beta_2sls`, `se_2sls`,
  `n_slack`, `ar_at_point` and `ar_at_zero` are gone. `ar_horizon` now
  defaults to 7, in the no-slack regime (it was 12, in the slack regime).
  `linear` is now an `LPResult` indexed by h. New keys: `state_dep` (the
  `lp_state_dep_iv` result) and `expansion_iv` (`lp_iv` on the no-slack
  quarters, with Anderson-Rubin sets).

### Fixed

- Pooled controls biased the regime coefficients. On the bundled
  Ramey–Zubairy snapshot, `lp_state_dep_iv` erased the slack/no-slack gap once
  World War II is excluded (0.70/0.69 against 1.07/0.49 with everything
  interacted) and returned explosive estimates on the post-1947 sample
  (+2538 at 16 quarters).
- `lp_state_dep_iv` and `lp_smooth_transition_irf` no longer swallow estimation
  errors: a horizon that cannot be estimated emits a `RuntimeWarning` naming
  the horizon and the exception, and its row is NaN. `lp_smooth_transition_irf`
  also emits a `DeprecationWarning` directing callers to
  `lp_state_dep(..., transition="logistic")`.
- `msw_bands` emits a `RuntimeWarning` and returns `(nan, nan)` when the
  Anderson-Rubin confidence set is empty on the grid (instead of silently
  returning the argmin point estimate), and warns when the accepted set touches
  the grid boundary (unbounded/truncated) or is disconnected.
  ([#217](https://github.com/jalonso1979/puremacro/issues/217))
- Docstrings: `lp_state_dep_iv` explains how to obtain Ramey–Zubairy's
  integral multiplier instead of claiming to estimate it directly; both
  functions state that the state is used as dated (Ramey–Zubairy and
  Auerbach–Gorodnichenko date it at t−1), that the high regime is the one with
  high values of the state, and that the index must be contiguous (blank the
  shock or instrument instead of dropping rows). The Ramey–Zubairy example no
  longer says that pooling moves results "at the second decimal", and
  `docs/lp.md` / `docs/es/lp.md` document `interact` and the new columns.
- The Ramey-Zubairy example no longer reads a missing unemployment rate as
  "no slack": `slack_l` stays NaN.
- The SSJ guide example called `ssj_ramsey` with keywords it does not accept;
  it now uses `target_weights` and `baseline_paths`.
- The fiscal grid ladder's solution cache no longer tries to store the
  non-array `FiscalSovereignResult.rule` field.
- Python 3.11 floor typing in `ssj_ramsey` (Gate 8).

### Internal

- CI runs the test suite in parallel. Run serially, the suite took about 122
  of the 128 minutes of the longest leg while the runner's other cores sat
  idle. Each leg now runs
  `pytest -n auto --dist loadfile --no-loadscope-reorder`, with one BLAS
  thread per worker and the slowest test files started first
  (`_HEAVY_FIRST` in `tests/conftest.py`). `pytest-xdist` joins the `dev`
  extra; a plain `pytest` still runs serially.
- mypy, the release gate and the strict docs build run in their own `checks`
  job beside the test legs. A new commit on a pull request cancels that pull
  request's CI run in progress; pushes to main and release runs are never
  cancelled.
- Under `pytest -n`, workers hand the socket guard's blocked attempts to the
  controller, so the end-of-run summary still lists them
  (`tests/test_parallel_runs.py`).
- `solve_sovereign_default` now calls a private Bellman core parameterized by
  resources, a choice utility and an income-only flow. Results are
  bit-identical to 6.0.1 (pinned against a verbatim copy of the 6.0.1 solver,
  dense and monotone, short- and long-term debt). The independent
  sovereign-extension record was regenerated: every check and number is
  unchanged, only source hashes differ.
- The monotone and exhaustive policy searches accept column and transition
  penalties; without them every operation is unchanged. Income-column
  batching in the monotone search passes the column penalty per batch.

## 6.1.0 (2026-11-03)

**Reliability & Scale Release: Sovereign grid convergence (25,601x1,281), certified fast Arellano monotone solver, HANK with productive capital & matrix-free Newton-GMRES, DSGE solution workbench, and household trade adjustment.**

This release establishes full sovereign grid convergence through 25,601 × 1,281
uniform nodes and curved grid refinements, provides an exhaustively certified
monotone search solver for Arellano models, introduces the immutable DSGE
solution workbench with `.mod` replay, adds matrix-free Newton-GMRES and
productive capital to two-asset HANK, and delivers empirical household trade
incidence analysis on Mexican ENIGH 2022 microdata.

### Added

- `solve_sovereign_default(debt_grid=...)` accepts explicit nonuniform debt
  coordinates with an exact zero. Default-grid equilibria and random paths
  retain pinned legacy parity; supplied coordinates survive maturity
  restructuring, and their price tangents use nonuniform PCHIP weights.
  A separate fixed-support curved-grid experiment evaluates the high-reentry
  brief scenario with unchanged simulation design and moment tolerances.

- Bounded the short-term monotone policy search's workspace by batching
  independent income columns. Values, choices, equilibrium metadata and random
  paths retain exact parity with the pinned original algorithm. Extended
  sovereign grid convergence studies through 25,601 × 1,281 uniform nodes and
  curved grid refinements (`tests/fixtures/sovereign_brief/sensitive_grid_convergence.json`
  and `curved_grid_convergence.json`), retaining all failed crossed refinements
  through 12,801 × 1,281 without relaxing moment tolerances or rewriting
  historical source provenance.

- DSGE workbench with immutable experiments, explicit `.mod` replay, Python/HTML
  export, unit/timing-aware comparisons and separate accuracy evidence. The IRF
  widget clears stale curves and exports after failed or unapplied edits, reports
  actionable failures and supports batched changes with Apply mode. Deterministic
  Krylov runs expose cooperative cancellation and accepted-path recovery.
  [Guide](docs/dsge_workbench.md).

- Reduced household marginal-value controls join distribution compression, so
  Jacobians and Schur systems are built directly in reduced coordinates.
  Full-grid audits expose omitted equations and insufficient ranks. Conditional
  nonlinear corrections re-solve after each observed shock and separately
  check horizon and branching refinements. Productive-capital two-asset HANK
  adds investment, installation costs and endogenous returns with independent
  market/resource accounts and an author-code capital-block reference. These
  remain local/finite-tree research solvers, with household grid errors reported
  separately. [Reduction](docs/hank_reduction.md),
  [continuation](docs/hank_nonlinear_continuation.md),
  [capital](docs/hank_capital.md).

- Solved local stochastic HANK policies with constraint- and market-moment-
  preserving distribution reduction, Schur determinacy checks and held-out
  full-distribution audits. Nonlinear finite trees can use that solved
  first-order stochastic terminal policy. A two-asset consol economy clears
  both asset markets and accounts for coupons, capital gains and portfolio
  adjustment resources. Failed compression audits remain visible; these are
  local solutions, not global or second-order aggregate-risk calculations.
  [Guide](docs/hank_recursive.md).

- `HANKEquilibriumWorkspace` and `solve_hank_equilibrium`: matrix-free
  Newton-GMRES solves the coupled one-asset finite-history household and market
  equations with analytic EGM/distribution tangents, a reusable sparse
  preconditioner and explicit warm starts. Numerical failures retain the last
  feasible iterate; the dense reference remains unchanged. This extends the
  computational backend, not the model's terminal or stochastic closure.
  [Guide](docs/hank_optimized.md).

- Observed ENIGH 2022 household policy studies retain source hashes, survey
  weights, zero-spending exclusions and household-level welfare. Explicit
  budget-neutral compensation supports signed per-household transfers.
  Robust policy comparisons report dominance and minimax regret over complete
  assumption grids, with no implicit probabilities or failed-cell deletion.

- Conditional dynamic CES sourcing accounts for procurement and quadratic
  adjustment resources. Finite household consumption paths report CES/CRRA
  consumption equivalents under explicit financing. These are conditional
  incidence experiments, not national dynamic GE or causal tariff estimates.

- Finite-tree aggregate-risk HANK solves household choices before future shocks
  are revealed, with one distribution per history and explicit firm valuation
  and terminal closures. Deterministic paths reduce to the existing published
  one-asset model; this does not certify stationary stochastic HANK.

- `calibrate_one_asset_hank` and `solve_one_asset_hank`: the published ABRS
  one-asset equilibrium with endogenous labor, debt revaluation, asset/labor
  clearing and nonlinear Phillips curve. Independent author-code fixtures
  check the published 500×7 calibration and both shock signs. A fixed-tolerance
  study extends income refinement to 31 states and checks assets and horizons;
  failed intermediate refinements remain visible. The existing reduced HANK
  API keeps its original closure. [Guide](docs/hank_equilibrium.md).

- Added `puremacro.inference.gmm`, a public generic GMM engine: user moment
  functions, two-step, iterated, identity or user weighting, Bartlett HAC
  long-run covariance (package default bandwidth), analytic or numerical
  Jacobians, sandwich standard errors, Hansen J and Wald tests. Returns
  `GMMFitResult`. Linear IV estimates, standard errors and J match
  linearmodels `IV2SLS`/`IVGMM` and `inference.hansen_j` to 1e-8.
  Optimizer stopping is invariant to common changes of moment units, and a
  rank check rejects unidentified parameter combinations before inference.

- Added `puremacro.asset_pricing` (macro-finance): `to_returns`,
  `excess_returns`, `compound` and annualization helpers; `risk_summary`
  (Sharpe ratio with a Lo 2002 HAC standard error, Sortino, moments,
  drawdowns); `value_at_risk` / `expected_shortfall` (historical, normal,
  filtered GARCH) and `var_backtest` (Kupiec, Christoffersen);
  `time_series_test` (GRS and HAC Wald); `fama_macbeth` (Fama-MacBeth,
  Shanken and Newey-West se); `sdf_gmm` and `hj_distance` (Jagannathan-Wang
  p-value); `ccapm` (Hansen-Singleton) with FRED helpers
  `fred_consumption_growth` and `fred_risk_free`. Inputs are refused when they
  contain NaN/inf, look percent-scaled or mix frequencies. Estimates match
  statsmodels and linearmodels to 1e-8 where definitions coincide; the
  remaining differences are documented. Multi-period historical VaR/ES compound
  simple returns; SDF/HJ reject rank-deficient systems before inference. Bilingual guide `docs/asset_pricing.md`.

- Added `puremacro.fetch.kenfrench_factors.fetch` for the Fama-French three-
  and five-factor, momentum and 25 size/book-to-market files. Data are
  downloaded into the user cache and never bundled (registry entry
  `kenfrench.factors`, not redistributable). A network test reproduces the
  Fama and French (2015) GRS of the three-factor model on the 25 portfolios
  (3.57 against the published 3.62).

- `puremacro.sovereign.solve_fiscal_sovereign_default`: a fiscal block on the
  short-term Arellano solver. A fixed tax share `tau` funds public spending
  `g = tau*y - b + q(b', y) b'`, valued as `psi * v(g)` next to private
  consumption `(1 - tau) y`. `FiscalSovereignResult` adds spending,
  primary-balance and debt-to-output policies, private consumption, and a
  `simulate()` built on a vectorized path engine with common random numbers.
  The certified monotone search is the default. With `tau=1` and private
  consumption off the solver is bit-identical to `solve_sovereign_default`.
  `tau` and `psi` have no defaults; `tau=0.2, psi=1` is an illustrative
  calibration, not fitted to any target. Guide:
  [fiscal block](docs/sovereign_fiscal_rules.md).

- `check_arellano_grids.paired_comparison` accepts a `tolerances` mapping;
  its default is unchanged.

- A bilingual sovereign-risk policy brief,
  [`docs/brief_sovereign_risk.md`](docs/brief_sovereign_risk.md) (Spanish:
  `docs/es/brief_sovereign_risk.md`). It shows how the market-reentry
  probability, income volatility and income persistence move average debt,
  spreads, default frequency and the value of market access in the validated
  short-term Arellano model. These are illustrative comparative statics of the
  public calibration, not a claim about any country. Every number is shown with
  its 95% interval across 16 seeds and its paired 3,201 -> 6,401 grid change.
  The original frozen sweep, `tests/fixtures/sovereign_brief/sweep.json`,
  retains two scenarios that fail its grid criterion; the brief reports their
  further refinements separately. Quarterly-income debt ratios divide by four
  when expressed relative to approximate annual GDP.

- `puremacro.sovereign.ergodic_moments(result, *, periods=500_000,
  seeds=range(1979, 1995), burn=1_000)`: raw ergodic debt (% of mean quarterly
  income), mean spread,
  annual default-entry frequency and spread SD, per seed and with 95%
  t-intervals. It reproduces `SovereignDefaultResult.simulate` draw for draw
  and runs 16 x 500,000 quarters in seconds. Continuing exclusion is not counted
  as default.

- `puremacro.sovereign.value_of_market_access(result)`: the
  consumption-equivalent value (in %) of market access at zero debt, compared
  with permanent autarky without a default cost.

- Example `python -m puremacro.examples.first_brief_sovereign`:
  `--scenario theta=0.15` (one scenario on the baseline's 6,401 x 641 grid),
  `--sweep --coarse` (all seven scenarios at 801 x 161 in minutes, with a
  coarse-grid caveat), `--output DIR`, `--lang en|es`, `--grid`, `--periods`,
  `--n-seeds`, `--from-record PATH`, and `--freeze PATH` for maintainers.

- Added a first policy brief, `python -m puremacro.examples.first_brief_tariffs`:
  a 10% US tariff on Chinese goods solved with the exact trade engine on the
  bundled OECD ICIO 2019 table, reporting national EV with its purchaser-price,
  factor-income and fiscal split, one alternative assumption (`--experiment
  sigma=2`) and household incidence under proportional and equal rebates. The
  default household groups are synthetic, labelled "SYNTHETIC, method
  illustration only"; no survey data ship, and `--groups CSV` takes your own.
  Outputs carry a manifest with versions, the table's citation and hash, solver
  settings, convergence and timings. New bilingual page "Your first policy
  brief" shows the frozen result, which a test re-renders from the fixture.
  Credit the table as OECD (2023), OECD Inter-Country Input-Output Tables.

### Fixed

- Independently validated the tariff brief's positive consumption EV with a
  separate Leontief equilibrium solver and direct flow/budget/EV checks for
  `sigma=0` and `sigma=2`. The national record now includes investment and
  spending-abroad quantity changes at baseline prices; bilingual guides explain
  the final-use reallocation and frozen resource-balance/closure checks. The
  default tariff covers all modeled sectors including services; the CES input
  composite substitutes across all country-sector inputs. Both descriptions
  are corrected without changing the recorded equilibrium results.

- Independently checked the stated long-term sovereign operator, haircut/maturity
  states and collateral-planner policies on small grids. Long-term simulation,
  spread diagnostics and survival pricing now use the debt-choice probabilities
  used by the smoothed pricing operator; `policy_b` remains the modal choice.
  Short-term values, prices and simulations retain exact 6.0.1 parity. The
  long-term operator is explicitly documented as a quantal-policy approximation,
  with its deterministic-optimality gap exposed.

- Replaced prescribed collateral diagnostics with reproducible simulated
  measurements. Amplification uses weighted consumption drops at identical
  debt/capital states; undefined cases return `NaN` with a status, and no 1.35
  fallback or lower bound remains. Crisis frequency and grid binding are distinct;
  capacity averages the actual product `kappa*q*k_next`. Infeasible consumption
  grids are rejected, and final Bellman residuals certify both policy problems.

- Haircut-only restructuring reuses the original equilibrium; maturity changes
  preserve its numerical budget and reject nonconvergence. Recovery starts at
  the selected income state and reports debt-grid rounding. The legacy survival
  spread `risk_premium_component` is documented as a compounding adjustment,
  with independent risk-free/constant-hazard checks. Bilingual notebook 73 and
  guides now use the corrected measurements and state their validation scope.

- `solve_sovereign_default` now calls a private Bellman core parameterized by
  resources, a choice utility and an income-only flow. The value and pricing
  fixed points retain exact 6.0.1 parity for dense and monotone short-term debt
  and the smoothed long-term operator. Short-term paths are also unchanged;
  long-term paths now follow the pricing operator’s debt-choice probabilities.

- Sovereign brief resumes validate the baseline and scenario overrides before
  reusing a cached case, preventing stale results from being relabeled.

- Fiscal grid caches now include the effective calibration and policy-search
  settings in both solution and simulation identities. The 6.0.1 parity harness
  independently pins the legacy simulation algorithm on each platform; archived
  floating-point data allow only the documented cross-platform rounding bound.

- Sovereign brief outputs use explicit UTF-8 and portable resource diagnostics.
  Custom scenarios appear in figures, and effect directions compare numerical
  values while treating indistinguishable displayed values as flat.

- Tariff-brief resource diagnostics work on Windows; reruns remove obsolete
  generated experiment tables and Spanish figures use decimal commas.

- Faster annual-to-quarterly panel expansion preserves duplicate precedence,
  missing-value handling and provenance; BVAR-SV forecasts reuse their design
  matrix with unchanged seeded paths.

- Course scatter charts support arrow keys, Home/End and Escape. Lab CSV buttons
  retain bilingual accessible labels; button transitions respect reduced motion.

### Internal

- Certified fast Arellano monotone solver: divide-and-conquer monotone search
  in `tools/reference_validation/_arellano_monge.py` and `tools/reference_validation/arellano_2008.py`
  solves in $O(n_b \cdot n_y \log n_b)$ while matching author Fortran and
  certified against exhaustive Bellman evaluation to 1e-11 (`tests/test_arellano_2008_study.py`).

- Sovereign grid convergence study automation and test fixtures: `check_sovereign_sensitive_grids.py`
  and `check_sovereign_curved_grids.py` paired with frozen verification records
  (`tests/fixtures/sovereign_brief/sensitive_grid_convergence.json` and `curved_grid_convergence.json`),
  covered by `tests/test_sovereign_sensitive_grid_record.py` and `tests/test_sovereign_curved_grid_record.py`.

- `tools/reference_validation/check_fiscal_grids.py`: a paired-seed grid
  ladder for the illustrative fiscal calibration, frozen in
  `tests/fixtures/sovereign_fiscal/fiscal_grid_convergence.json`.

- Bilingual roadmap/API guidance now describes the published 6.1.0 release.
  CI checks native/Windows typing before numerical tests and verifies
  representative workflows from a clean installed wheel before publish.


## 6.0.1 (2026-10-29)

**Reliability release: corrected sovereign timing and model fidelity, a
grid-converged Arellano benchmark, and a certified fast sovereign solver.**

This is the first version published to PyPI since 5.7.1. The 5.8.0, 5.9.0 and
6.0.0 tags were never published (the 6.0.0 release failed CI on Python 3.11
typing), so installing 6.0.1 from 5.7.1 also brings everything listed under
those three versions below.

### Fixed

- Fixed sovereign simulation timing: a successful reentry draw permits the
  current period's repayment/default decision, matching the Bellman equation.
  Public simulated paths now start and reenter at zero debt on saving grids.
  Solver-generated grids preserve both bounds and the requested size while
  including an exact zero node; mixed saving/borrowing grids need at least
  three points. Reentry probabilities must be finite and within [0, 1].
  Simulation metadata states timing, seed, sample and annualization conventions.
- Sovereign default now supports `sigma_eps=0`, uses stationary mean income for
  the Arellano penalty, reenters at zero debt even on grids allowing saving, and
  returns default decisions consistent with the final values. Spread correlations
  are reported without sign changes; undefined correlations are `NaN` with status
  metadata. No grid-average statistics substitute for missing simulation data.
- Sovereign restructuring preserves the original income discretization,
  default-cost calibration, recovery assumptions and solver settings. Recovery
  paths use the model's actual default output and return to zero debt.
- Model adapters now evaluate the supplied first-order DSGE or BlockDAG
  likelihood. Scores use native Kalman sensitivities or central differences of
  native Whittle likelihoods; they are not universally end-to-end DualArray AD.
  Observed data and parameter names are checked. Unsupported native operations
  fail explicitly instead of returning synthetic substitutes. `model=None`
  demonstrations emit warnings.
- The default nonlinear HANK DAG and aggregate-risk calculations are explicitly
  reduced demonstrations with prescribed response formulas and moments. Unknown
  nonlinear models and unsupported aggregate-risk model/steady-state arguments
  are rejected. The legacy `asymmetry_ratio` is an unclipped nonlinear/linear
  peak ratio, not an independently solved opposite-shock comparison.
- Fixed Python 3.11/NumPy 2.4 type-checking, retired notebook imports and isolated
  offline LLM-cache replay. Corrected bilingual guides and notebook explanations,
  including bridge identity checks and separately computed policy scenarios.
  Notebook 73 distinguishes grid and simulated statistics, uses the long-term
  risk-free price and labels maturity extension as a fractional duration change.
  Collateral amplification diagnostics and term-structure residual components
  retain explicitly documented experimental limitations.

### Added

- `solve_sovereign_default(policy_search="monotone")`: for short-term debt, a
  monotone policy search replaces the dense n_b × n_b × n_y tensors (about
  210 GB each at 6,401 × 641), returns the same values as the dense search (and
  the same policies except at exact value ties between choices with different
  bond proceeds), and is certified after convergence by a blocked exhaustive search (a gap above
  1e-11 raises). The converged 6,401 × 641 public design now solves in 28
  minutes and 2.4 GB, matching the independent reference solution. The default
  remains `"dense"`; convex utility (gamma < 0) is rejected. Price-schedule
  derivatives `dq_db` are now computed in one vectorized step instead of a
  per-node loop; values agree with the loop up to rounding (about 1e-15).
- Arellano grid convergence: the independent reference solver gains a monotone
  policy search certified by an exhaustive Bellman check, which makes debt grids
  of 6,401 nodes affordable. For the public calibration, grid convergence is now
  established at 6,401 × 641 under the pre-registered paired-seed tolerances,
  after the registered precision escalation. The passing record is frozen and
  machine-checked against the bilingual guide. At the archived calibration the
  published spread volatility halves on fine grids, the pattern documented by
  Hatchondo, Martinez and Sapriza (2010). `run_arellano_study --income-states`
  reproduces the 161- and 321-state rows. Notebook 73 states that grid
  resolution is part of the result.
- Added an offline Arellano (2008) validation study using actual archived Fortran
  and MATLAB/Octave references, published-moment comparisons, independent-seed
  simulation intervals and debt/income grid refinements. The bilingual guide
  records the archived calibration's grid sensitivity and distinct
  exclusion/measurement conventions; no published-moments replication or new policy result is claimed.
- Added independent public-calibration parity and paired-seed economic grid
  convergence checks, separating discretization shifts from simulation error.
- Independent matched-grid references cover short-term deterministic-default
  equations and one-asset household policies, distributions and Jacobians.
  These checks do not certify complete published calibrations or policy moments.

### Internal

- Release gate: a default-on Gate 8 runs mypy under the Python 3.11 floor
  interpreter, natively and as `--platform win32`; `--no-tests --mypy-floor`
  adds it to the fast run. The v5.4.0 and v6.0.0 tags passed every local gate
  and failed only the 3.11 CI legs on typing. The release procedure now pushes
  `main` and waits for green CI before the tag. The headless fan-chart test
  closes stray figures before asserting that none leak.

## 6.0.0 (2026-10-25)

**Major Release: Unified Differentiable Model Protocol, Vectorized Tempered SMC Engine, Global Nonlinear HANK with Aggregate Risk, Quantitative Sovereign Default & Sudden Stop Suite, Distributional Local Projections with Exact Adding-Up, Integrated Spatial Climate IAM, and Bilingual Flagship Showcase Notebook 72.**

### Added

- `puremacro.core.protocol` (`DifferentiableModel`, `StateSpaceProtocol`, `wrap_differentiable_model`, `LinearDSGEAdapter`, `BlockDAGAdapter`, `DynamicSpatialAdapter`, `NowcastDFMAdapter`) provides a unified five-method differentiable modeling protocol (`.impulse_response()`, `.simulate()`, `.loglik_and_grad()`, `.counterfactual()`, `.to_interactive_html()`) interoperable with `DualArray` forward automatic differentiation score gradients.
- `puremacro.inference.smc` (`smc_sample`, `SMCResult`, `AdaptiveTemperingSchedule`, `TemperingStageDiagnostics`, `ImportanceWeights`, `RWProposal`, `MALAProposal`, `HMCProposal`) provides a vectorized, tempered Sequential Monte Carlo estimation engine with adaptive ESS targeting, MALA/HMC analytical score gradients, and marginal data density ($\ln p(Y)$) recovery.
- `puremacro.dsge.hank_nonlinear` (`solve_hank_nonlinear_transition`, `solve_hank_aggregate_risk_order2`, `NonlinearHANKTransitionResult`, `HANKAggregateRiskResult`) provides global nonlinear sequence-space general-equilibrium transitions with Good Broyden rank-1 Jacobian updates and 2nd-order aggregate risk perturbation with Winberry–Reiter moment reduction.
- `puremacro.sovereign` (`solve_sovereign_default`, `solve_sudden_stop`, `decompose_spread_term_structure`, `evaluate_debt_restructuring`, `SovereignDefaultResult`, `SuddenStopResult`, `RestructuringResult`) provides quantitative sovereign default under short- and long-term debt, extreme-value taste shocks, `DualArray` dilution derivatives $\partial q/\partial b' \le 0$, Mendoza (2010) collateral sudden stops, spread term-structure decomposition, and debt restructuring counterfactuals.
- `puremacro.lp.distributional` (`estimate_distributional_lp`, `estimate_quantile_lp`, `bridge_hank_distributional_irf`, `DistributionalLPResult`, `DistributionalBridgeResult`) provides functional and distributional local projections enforcing exact cross-sectional adding-up constraints ($\max_h |\sum_b \beta_{b,h}| < 10^{-12}$) via null-space projections, Driscoll–Kraay panel covariance inference, and structural HANK decile bridges.
- `puremacro.climate.spatial_iam` (`SpatialClimateIAM`, `solve_spatial_climate_iam`, `SpatialClimateIAMResult`) couples dynamic spatial trade and migration hat-algebra with a mass-conserving multi-box carbon cycle, regional temperature damage functions, Carbon Border Adjustment Mechanisms (CBAM), and analytical Golosov et al. (2014) Pigouvian carbon taxes.
- Showcase Notebook 72 (`notebooks/72_macro_v6_flagship_workflows.py` and `notebooks/72_macro_v6_flagship_workflows_es.py` + compiled `.ipynb` builds) uniting all six v6.0.0 tracks with a 3-panel publication figure, 14-check scorecard, and interactive parameterized exercises.

### Removed

- Scheduled v6.0.0 deprecations permanently removed:
  * `puremacro.lp.garch_utils` (migrated to `puremacro.lp._garch_utils`).
  * `SigmaObject` in `puremacro.sigma.sigma_numpy` (migrated to `puremacro.volatility.sigma.SigmaObject`).

## 5.9.0 (2026-10-25)

**Pure-NumPy forward AD (`DualArray` / `HyperDualArray`), generalized nonlinear DAG Sequence-Space Jacobians & Whittle HANK estimation, 2nd/3rd-order pruned nonlinear OccBin, Baqaee–Farhi 2nd-order network aggregation, dynamic spatial migration hat-algebra, mixed-frequency nowcast news gradients, self-auditing `PolicyStudio` counterfactual grids, zero-server interactive HTML5/SVG explorer, and bilingual showcase notebook 71.**

### Added

- `puremacro._autodiff` (`DualArray`, `HyperDualArray`, `seed_dual_vector`,
  `jacobian_forward`, `value_and_grad`, `hessian_forward`, `dual_solve`,
  `dual_sylvester_solve`) provides a pure-NumPy vectorized forward-mode automatic
  differentiation engine supporting `@` (`__matmul__`), NumPy ufuncs, implicit
  linear solves, and Sylvester equations, wired into
  `puremacro.vfi.analytic_gradients` (`diff_method="autodiff"`) and
  `puremacro.dsge._gradients.sylvester_order2_tangent`.
- `puremacro.dsge.ssj_dag` (`SimpleBlock`, `HetBlock`, `SolvedBlock`, `BlockDAG`,
  `SSJDAGResult`) and `puremacro.dsge.hank_estimate` (`hank_loglik_whittle`,
  `estimate_hank_whittle`, `estimate_hank_irf_matching`, `HANKEstimationResult`)
  for composable general-equilibrium Sequence-Space Jacobians, damped quasi-Newton
  nonlinear DAG transitions, continuous-time HJB/KFE `HetBlock` integration, and
  frequency-domain Whittle / IRF-matching HANK estimation.
- `puremacro.dsge.occbin_nonlinear` (`solve_nonlinear_occbin`,
  `NonlinearOccBinResult`) extending piecewise-linear OccBin to 2nd- and 3rd-order
  pruned perturbation systems with precautionary risk shifts.
- `puremacro.trade.network_macro` (`baqaee_farhi_decomposition`,
  `solve_exact_ces_network_prices`, `NetworkMacroDecompositionResult`) for
  Baqaee–Farhi (2019, 2020) 2nd-order nonlinear input-output macro aggregation,
  analytical macroeconomic Hessians, and markup allocative efficiency wedges.
- `puremacro.spatial.dynamic_hat` (`DynamicSpatialHatModel`,
  `solve_dynamic_spatial_hat`, `DynamicSpatialHatResult`) for Caliendo–Parro–Rossi-Hansberg
  (2019) dynamic spatial migration hat-algebra transitions.
- `puremacro.study.studio` (`CounterfactualGrid`, `PolicyStudioCell`,
  `PolicyStudioResult`, `run_policy_studio`) and
  `puremacro.reports.result_to_interactive_html` for self-auditing counterfactual
  grids and zero-server interactive HTML5 + inline SVG explorers.
- Bilingual showcase notebook 71 (`notebooks/71_frontier_macro_workflows.py` and
  `notebooks/71_frontier_macro_workflows_es.py`) and end-to-end verification suite
  (`tests/test_e2e_frontier_v59.py`).

## 5.8.0 (2026-10-24)

**Exact Sylvester factorization reuse, sparse transition JVP caching, separable Chebyshev fitting, and constrained Newton–Krylov.**

### Added

- Ordered `.mod` execution now supports mid-script parameter reassignments between
  commands, multi-lag indexed `histval` (`k(0)`, `k(-1)`, ...) and lead-indexed
  `endval` mapped onto parser-generated `AUX_LAG_*` / `AUX_LEAD_*` / `AUX_EXO_LAG_*` /
  `AUX_EXO_LEAD_*` variables, and CLI execution via
  `puremacro-dynare execute <file.mod> [--outdir DIR] [--data CSV]` (or
  `puremacro-dynare <file.mod> --ordered`).
- `diagnose_perturbation(solution, max_curvature_order=3)` reports higher-order
  Schur-block conditioning (`schur_block_condition`), full Kronecker curvature
  operator conditioning (`curvature_operator_condition`, `curvature_coupling_amplification`,
  `curvature_conditioning`), normalized Sylvester equation residuals
  (`sylvester_residuals` for `ghxx`, `ghs2`, `ghxxx`, `ghxss`, `ghuss`), and
  work counts (`sylvester_work` / `SylvesterWorkCounts`).
- `solve_perfect_foresight(..., linear_solver="krylov")`, `solve_transition`, and
  `StackedProblem` now support `terminal_policy` / `terminal_jacobian` and
  `mcp=True` / `mcp_bounds` / `mcp_equations` via active-row preconditioned
  semismooth Newton–Krylov, with physical bound/complementarity diagnostics
  (`physical_mcp_feasibility`, `physical_complementarity_residual`,
  `physical_residual_norm`), `physical_scale` / `normalized_horizon_tolerance`,
  and compiled sparse derivative value-reuse across Newton steps (`TrajectoryJacobian`).
- `solve_time_iteration` and `EquilibriumProblem` add analytic expected-residual
  Jacobian callbacks (`transition_jacobian`, `residual_jacobian`, and automatic
  compiled equation derivative reuse in `EquilibriumProblem.from_model`),
  domain-safe feasible backtracking (`trial_rejections` in `history` and
  `callback_evaluations`), separable 1D Kronecker LU Chebyshev fitting
  (`collocation_matrix_allocated`, `storage_bytes`), and batched shock integration.
- Bilingual showcase notebook `notebooks/70_nonlinear_dsge_workflows_and_accuracy.ipynb`
  (`notebooks/70_nonlinear_dsge_workflows_and_accuracy_es.ipynb`) demonstrating
  exact Sylvester conditioning diagnostics, separable Chebyshev global time
  iteration with analytic Jacobians, matrix-free Newton–Krylov MCP and
  `terminal_policy` transitions, and ordered `.mod` execution with mid-script
  parameter reassignment and lag-indexed `histval`, plus Sylvester residual and
  LU cache-reuse checks in `notebooks/68_third_order_perturbation_trust.ipynb`.

### Fixed

- The higher-order Bartels–Stewart Sylvester solver (`puremacro.dsge._sylvester`)
  now keys its LU cache by exact IEEE-754 floating-point values (`float` and
  4-tuples of `float`) instead of 12-decimal rounded scalars, eliminating the
  near-unit-root factorization collision reported in 5.7.1.
- `_compile_dag_derivatives` and `TrajectoryJacobian` now key their compiled
  derivative caches by symbolic equation structure rather than `id(dag)`,
  preventing stale cache hits after garbage collection.

## 5.7.1 (2026-10-23)

**Fix the opt-in course test bootstrap and publish the retained 5.7.0 features.**

Version 5.7.0 was publicly tagged but was not published to PyPI. Its public tag
and source history remain unchanged. This patch retains the 5.7.0 features
below, including the earlier unpublished 5.6.0 development changes; it does
not change the numerical solvers or economic notebook equations.

### Fixed

- The opt-in T02_F macro-finance notebook test now bootstraps the current
  checkout under test instead of executing the frozen 5.5.0 course bootstrap
  against a newer package. The original course notebook keeps its historical
  edition pin.
- The scheduled/manual showcase notebook test now selects the `showcase`
  suite explicitly, matching its documented discovery scope. Its assertions
  and test identity remain unchanged; historical course validation retains
  its separate execution records.
- The eight amended T02_A–D notebooks and their current setup instructions now
  pin the package, models and helpers to `v5.7.1`. Their new offline execution
  record is separate from the preserved 5.7.0 release-source and development
  records.

### Known issues

- The pre-existing higher-order Sylvester LU cache rounds scalar keys to
  12 decimal places, so distinct Schur products can reuse a factorization.
  A determinate analytic model with roots near `0.9999998` shows relative
  second-/third-order coefficient errors up to approximately `3.8e-7`.
  The existing near-unit-root warning does not quantify this curvature error.
  There is no general drop-in public-API workaround: validate affected
  higher-order coefficients against an independent analytic/dense reference
  and do not assume full floating-point precision near unit roots. Exact cache
  keys and independent operator regression checks are targeted for **5.7.2**;
  that correction is planned, not included here. The
  [release record](https://github.com/jalonso1979/puremacro/releases/tag/v5.7.1)
  includes a public-API reproducer. This example does not demonstrate a general
  unit-invariance failure.

## 5.7.0 (2026-10-23)

**Use one nonlinear model for ordered `.mod` programs, deterministic transitions and comparable local/global policies.**

This release also includes the 5.6.0 development changes below; 5.6.0 was not published to PyPI.

### Added

- `dsge.read_mod` and `NonlinearModel` retain equations, timing and source
  metadata without requiring a perturbation solution. The same residuals feed
  steady states, local approximations, perfect foresight and global policies;
  Python equation callbacks and models without innovations are supported.
- Ordered deterministic `.mod` programs preserve `initval`, `histval`, `endval`,
  steady states, deterministic shock declarations and repeated
  `perfect_foresight_setup`/`perfect_foresight_solver` snapshots. Unsupported
  commands and options fail preflight rather than disappearing from execution.
- `solve_transition` adds adaptive continuation in shocks, terminal values and
  calibration, economic domains, equation/variable scaling, explicit terminal
  policies and budgeted horizon checks. `solve_announced_path` separates news
  from later surprises. Compiled equations supply analytic path derivatives;
  MCP equation mappings and retained audit evidence expose binding constraints.
- Global time iteration connects explicit state/control mappings of the same
  equations to Chebyshev, Smolyak and linear interpolation, Gaussian quadrature,
  constraints and finite refinement budgets. Independent policy audits report
  equilibrium/KKT errors, infeasibility and probability leaving the domain.
  Local orders 1–3 can be evaluated and compared on the same audit points;
  conditioning diagnostics supplement the existing determinacy checks.
- English/Spanish guides explain mathematical timing, shapes, solver selection,
  compatibility limits, runnable examples, diagnostics and reproducibility.
- MAV T02_A–D in English and Spanish use the new workflows, with common model
  helpers and a fresh-process offline execution runner. T02_A compares equation
  stacking, `.mod` transitions, announcement timing and local/global policies;
  T02_D uses the library transition solver for irreversible investment.

### Fixed

- The MAV neoclassical and RBC `.mod` examples now retain future marginal utility
  inside the Euler expectation. Perfect-foresight paths and first-order rules
  are equivalent, while higher-order stochastic solutions now use the stated
  expected marginal return instead of a certainty-only consumption ratio.
- Corrected English/Spanish stacked Newton-Krylov documentation and the module
  and architecture descriptions to reflect the existing perfect-foresight and
  extended-path integration, supported options and numerical failure behavior.
- One-asset EGM now checks the affine budget and supported consumption constraint
  structurally, including intermediate local expressions. Nonlinear budgets,
  asset-dependent custom functions and extra constraints can no longer pass
  merely because they agree at asset grid nodes, then produce invalid continuous
  policies or nonfinite life-cycle values. The next-asset coefficient is checked
  independently of income scale at each calibration, age and discrete choice.
  Custom functions of exogenous income remain supported; general resource
  equations and constraints remain available through VFI.

### Known limits

- These are supported subsets of the Dynare language and solution workflows.
  Global policies require explicit state/control mappings and a chosen domain;
  convergence or passing a finite audit does not establish a globally unique
  equilibrium. Newton-Krylov currently rejects MCP and terminal-policy callbacks.
- The amended T02_A–D notebooks pin their source, models and helpers to `v5.7.0`.
  Their execution evidence covers local Python; it does not certify Colab, Juno
  or a browser notebook session. The full original course remains pinned to 5.5.0.

## 5.6.0 (2026-10-22)

**Write dynamic programs in `.mod` files and preserve complete empirical studies and model scenarios.**

### Added

- Dynare-style dynamic-programming files: `dp.load_mod`, `dp.solve_mod` and
  `puremacro-dp` compile explicit state grids, income processes, objectives,
  constraints and aggregates to the existing VFI, EGM and HJB engines. Loading
  validates without solving; scripts/macros/includes are unsupported. Packaged
  growth, household and lifecycle examples and English/Spanish guides are included.
- `puremacro.study` records explicit LP/recursive-VAR specifications, input
  transforms and units, identification assumptions, effective samples and audit
  evidence. Portable checksum-verified archives and Markdown/LaTeX/Typst reports
  retain inputs; model scenarios remain distinct from statistical estimates.
- Editable HANK aggregate equations with `closure="model"`, explicit household
  input/output mappings and declared shock paths. Homogeneous affine aggregate
  equations can use linear household Jacobians or nonlinear household transitions
  with bounded Broyden iterations. Two-asset EGM solutions now simulate joint
  household panels with bilinear policies and consumption from the budget.
- Rank-normalized folded split R-hat, between-chain bulk/tail ESS and mean MCSE,
  integrated into NUTS summaries. Frozen actual ArviZ reference outputs cover
  offsets, scale differences, ties, heavy tails and serial dependence. Degenerate
  draws are unavailable rather than reported as healthy convergence.
- Narrative signal document/cluster draws, separately labelled specification
  sensitivity, train/holdout calibration and full-path callback propagation.
  Measurement uncertainty remains distinct from estimator sampling uncertainty.
- Optional spatial-LP circular block-pairs bootstrap-t inference with explicit
  stationarity and common-support estimates; a separate GVAR bootstrap reference
  for the stronger independent-country null, refitting both estimation stages.
  Default asymptotic diagnostics remain unchanged. Reproducible size/coverage/power
  experiments retain failures and Monte Carlo uncertainty.
- Three offline workflow templates: a frozen OECD/FRED Mexican recursive VAR,
  a DP household transfer experiment, and an OECD ICIO tariff counterfactual.
  Inputs, units, assumptions and audit limits are retained in report archives.
  Executed English/Spanish notebook 69 covers all three studies, response plots,
  report exports, archive reloads and seeded reproducibility checks.
- Perfect-foresight and nonlinear HANK path audits, plus explicit finite
  refinement ladders with solve/cost budgets. Missing paths or Euler evidence
  remain visible; default auditing never re-solves a model.
- `linear_solver="krylov"` in standard perfect-foresight and extended-path calls,
  with validated options, retained diagnostics and no silent direct-solver
  fallback. Workload scaling benchmarks record numerical checks, repeated
  timings, environment and the scope of memory measurements.

### Known limits

- The new spatial and GVAR bootstrap references are experimental and specific to
  their stated nulls and sampling assumptions. Preset simulations show spatial
  simultaneous undercoverage (88.5% in one design with nominal 95% coverage) and
  weak GVAR power against one integrated leakage alternative (3%). See the
  bilingual dependence-bootstrap guide for the full results and uncertainty.
- Editable HANK closures require homogeneous affine aggregate equations, even
  when household transitions are nonlinear. DP `.mod` files use PureMacro's
  own supported dialect, not a Dynare dynamic-programming extension.
- Numerical convergence and reproducible archives do not establish economic
  validity or causal identification.

## 5.5.0 (2026-10-22)

**Inspect model compatibility and numerical accuracy, and correct steady-state trajectory references.**

### Added

- `puremacro.dsge.inspect_mod` and `puremacro-dynare inspect` report supported,
  ignored, unresolved and unsupported syntax without numerical evaluation or
  solving. Deterministic JSON/text reports retain source locations, include and
  macro-loop provenance, data requirements and bounded preprocessing failures.
- Opt-in `load_mod(command_mode="ordered")` and
  `model.execute_mod_commands(ordered=True)` preserve separate fixed-calibration
  simulation, smoother and shock-decomposition invocations, their explicit and
  effective options, variable selections and full result snapshots. Unsupported
  programs fail preflight; numerical failures retain completed invocation evidence.
  The default legacy runner is unchanged.
- `puremacro.validation.audit_result` separates solver convergence, recomputed
  equations, distribution stationarity, derivative checks and refinement evidence.
  Initial adapters cover stationary one- and two-asset EGM, first-order DSGE and
  existing dynamic-trade certificates. Reports export DataFrames, Markdown and
  strict JSON with explicit `not_checked`/`unsupported` states.
- Household audits expose budget and Euler/KKT maps, worst-state coordinates,
  stationary-weighted error quantiles and mass at artificial grid bounds.
  `DerivativeCheck`, `ResidualCheck` and `RefinementCheck` support explicit
  experiments; default audits never re-solve, refine or use the network.

### Fixed

- `STEADY_STATE(expr)` now uses a fixed reference in nonlinear trajectory and
  derivative evaluation, including perfect foresight/MCP, surprise shocks,
  extended path and OccBin. It previously used current path values despite its
  zero derivative, potentially producing wrong paths ([#177](https://github.com/jalonso1979/puremacro/issues/177)).
  Native Dynare fixtures cover the reported example, an RBC fiscal rule and
  terminal assignments; see the bilingual correctness advisory.
- A bare `.mod` `endval` retains literal terminal values; following `steady` or
  the supported `endval_steady` option requests a terminal equilibrium solve.
  Residual callbacks retain unrelated defaults and propagate their own errors.
  Exogenous variables inside `STEADY_STATE()` are explicitly rejected, as in Dynare.
- Two-asset EGM recognizes its supported resource equation structurally, binds
  asset roles and parameter aliases consistently, and reads discount/curvature
  parameters from the declaration. Arbitrary budget functions cannot be accepted
  solely because they match a finite set of probes.
- Empty Bartik base-year shares avoid pandas/PyArrow's empty-key join failure
  while retaining key dtypes and the numeric share schema.
- Flat-cache migration commits bounded insertion batches before removing any
  original files; existing database keys retain their source files, and a
  transaction failure leaves all originals available for recovery.
- Colab offload links show keyboard focus and hover states. CSV downloads in
  the teaching labs have descriptive English and Spanish accessible labels.

### Performance and maintenance

- Quarterly-to-monthly panel projection batches repeated work while preserving
  mixed date formats, local calendar dates, numeric conversion, output columns
  and duplicate precedence.
- VAR bootstrap lag stacks and BVAR-SV forecast buffers avoid repeated
  concatenation, preserving seeded results. Narrative keyword scoring reuses a
  bounded cache of escaped, whole-word patterns without changing overlap or
  negation rules.
- Consolidated regression coverage for weighted statistics, country codes,
  Markov closed classes and transient states, cache migration and panel projection.
  Broad refactors and a slower document-store batching proposal were not adopted.

### Scope

- Ordered `.mod` execution supports literal options and fixed calibration;
  policy, perfect-foresight, HANK and interleaved state changes require their
  explicit Python workflows. Compatibility inspection is not numerical validation.
- Audit tolerances describe individual checks, not an overall accuracy guarantee.
  Coarse household grids can pass budget/stationarity checks while failing moment
  refinement. Expensive derivative and grid/horizon experiments require opt-in.

## 5.4.2 (2026-10-22)

**Release of the 5.4.1 changes.** The `v5.4.1` tag was never published:
python-dateutil 3.0.0 appeared on PyPI 26 minutes before the tag, and with it
pandas 3.0.6 cannot localise any dateutil timezone (pandas reads a UTC offset
that dateutil 3 returns as `None`), so a store test that builds a dateutil
timestamp failed on the release run. No library code changes.

### Internal

- `test_dateutil_named_timestamp_retains_zone_offset_and_nanoseconds` skips, with
  the reason, when the installed pandas cannot do arithmetic on a dateutil
  timestamp. pandas fails before puremacro is involved, so the store path the
  test covers is unreachable for that combination; it runs normally with
  python-dateutil 2.x or a pandas release that supports dateutil 3.

## 5.4.1 (2026-10-20)

**Python 3.11 typing and Windows CI compatibility, plus the defect fixes from the
20 October 2026 review.** This patch includes the 5.3.0 and 5.4.0 feature set. The `v5.4.0` tag failed five of the nine CI legs
and was never published: the type-checking gate failed on all three Python 3.11
legs, where pip resolves NumPy 2.4 (NumPy 2.5 requires Python 3.12) and its
stubs differ from NumPy 2.5's, and the three Windows legs also failed on
Windows-only code paths. No numerical result changes in the library; the course
model `rbc_canonico.mod` is recalibrated (see Fixed).

### Fixed

- Make QR-only array returns, spatial Boolean reductions, tariff-export labels,
  and plotting-axis containers explicit to the type checker across NumPy 2.4
  and 2.5. Numerical algorithms and tolerances are unchanged.
- Convert the bounded SMC rejection-draw count to a Python integer, preserving
  the seeded draws and subsequent random-number sequence.
- Guard the POSIX-only `resource` and `os.sysconf` fallbacks in the GPU memory
  report and the runtime capability probe behind `sys.platform`, so mypy on
  Windows no longer reports them. Windows already took the zero and `None`
  paths through the caught exceptions.
- Read and write the course-site build's HTML, JavaScript and JSON files as
  UTF-8 explicitly. On Windows the default code page (cp1252) could not decode
  the accented characters in the lab pages and the build failed.
- Resolve the symlink itself, not its `os.readlink` target, in the research-guard
  symlink test; Windows returns the extended-length `\\?\` form from `os.readlink`
  and `Path.resolve()` keeps that prefix when the input already carries it.
- `lp_moment_targets` accepts both the pandas 2 (`'Q'`, `'M'`, `'Y'`) and pandas 3
  (`'QE'`, `'ME'`, `'YE'`, which need pandas 2.2 or later, or `'QS'`/`'MS'`/`'YS'`)
  offset spellings of `frequency` for a `DatetimeIndex`, builds the comparison
  grid at the index's own resolution (a regular index stored at second or
  microsecond resolution was refused as non-consecutive on pandas 2.x), and
  reports an unrecognised alias with its own `ValueError` naming the index kind
  instead of pandas' internal message, including the `AttributeError` pandas
  2.0/2.1 raise for an offset alias such as `'QS'` on a `PeriodIndex`.
  `PeriodIndex` callers using period aliases and the `structural_irf_matching`
  example were already correct.
- `HANKModel.simulate(nonlinear=True)` and `solve_hank_bridge(..., nonlinear=True)`
  on the built-in two-asset household (`hetagent_block` with `assets = 2`, no
  `household_model`) now raise `NotImplementedError` instead of silently
  returning the linear sequence-space transition with `converged=True`. The
  Broyden solver covers the built-in one-asset household only; the DP-bridge
  rejection already existed.
- `CaliendoParroModel.solve_counterfactual` and the `TradePolicySimulator.simulate_*`
  methods that call it issue a `RuntimeWarning` when the wage tatonnement stops
  at `max_iter` without converging; they used to return `converged=False`
  silently. Returned values are unchanged. `max_iter` must be an integer >= 1
  (`ValueError`); `max_iter <= 0` used to crash with an `UnboundLocalError`. This
  warning and the HJB one below point at the caller's line, as the Krusell-Smith
  warning does.
- `solve_hjb_achdou` (and `dp.Model.solve(method="hjb")`) emits a `RuntimeWarning`
  naming the iteration cap and the final sup-norm when `max_iter` is exhausted
  instead of setting `converged=False` silently; the returned `HJBSolution` is
  unchanged.
- The course model `curso/notebooks/modelos/rbc_canonico.mod` sets `mu = 1.455567`,
  the value its header, `initval` block and lesson T02_B derive for `l_ss = 0.33`.
  The shipped `0.822516` made `steady;` walk away from the `initval` to
  steady-state hours of 0.443 and a 0.285% impact response of hours to a
  one-standard-deviation TFP innovation, instead of the 0.393% the RBC lab and
  T02_B report; the `initval` `w` moves to the analytic 2.020270. The notebooks
  and the lab were unaffected because they recalibrate `mu` themselves.
- `tools/release_check.py --examples` (Gate 5) accepts a FAIL listed in the new
  `tests/known_example_failures.json` when the reason recorded in
  `docs/examples_gallery.json` still starts with the entry's `reason_prefix`,
  reporting it as `known FAIL (documented)`; an unlisted FAIL or a drifted reason
  still fails the gate, and a listed example that now passes is reported for
  removal, mirroring `tests/known_failures.json`. The only entry is the RR2010
  example's published t-statistic rounding miss; the example still exits
  nonzero and the gallery still records it as FAIL, so the gate can now pass
  without hiding anything.

### Documentation

- Align the citation abstract with supported local execution and best-effort
  browser execution through Pyodide.
- Explain the native `.mod` runner's category-based dispatch, merged repeated
  simulations, and possible omission of unrecognized outer statements in both
  English and Spanish. Full source-order execution remains a future improvement.
- Record in `RELEASING.md` the two gaps the local pre-tag gate left open: it ran
  under one Python (3.13, NumPy 2.5 stubs) and one platform. The pre-tag recipe
  now also runs mypy under the oldest supported interpreter and with
  `--platform win32`.
- The README, `docs/dsge_v3.md`, `docs/hank_nonlinear.md` (English and Spanish) and
  the `puremacro.dsge.hank` docstrings state that the HANK bridge's `model;`
  block is parsed onto `HANKModel.dag` but not solved: the closure is the
  built-in Phillips curve and Taylor rule on the declared `beta`, `kappa`,
  `phi_pi` (`alpha_ab` for two-asset) with a single monetary shock path, and the
  `shock` argument only labels the result (a `transition_paths` column appears
  only for a declared `varexo`). A test in
  `tests/test_v300_hank.py` pins this so the docs and the behaviour move in step.
- `docs/dp.md`, `docs/es/dp.md` and the `dp.Model.solve()` docstring describe the
  household-solver non-convergence contract: the one-asset `vfi`/`egm` engines
  and DC-EGM carry no `converged` field and raise `RuntimeError` when `max_iter`
  is exhausted; the two-asset EGM solver and `solve_hjb_achdou` emit a
  `RuntimeWarning` and return the last iterate with `converged=False`, as does
  the Krusell-Smith loop at `max_outer`; `dp_sequence_jacobian` and
  `dp_nonlinear_transition` refuse an unconverged two-asset household.
  `docs/vfi_hjb_continuous.md` and its Spanish twin no longer say the HJB solver
  does not warn.
- `docs/structural_bridge.md` and its Spanish twin state which `frequency`
  aliases `lp_moment_targets` accepts for a `PeriodIndex` and a `DatetimeIndex`;
  `docs/policy_simulators.md` and its twin note the new non-convergence warning.
- `RELEASING.md` (Gate 5 row) and `CONTRIBUTING.md` (Gate 5 section) describe
  `tests/known_example_failures.json` and the pinned reason prefix.
- Course text pass: the syllabus table in `T00_syllabus{,_es}.ipynb` lists the
  labs that exist (`T04_C`, `T02_E`/`T02_F`, `T05_G`, `T00_B`; no `T04_B`) with its
  stored output re-rendered in step; the Colab hints for `puremacro.text` (T03_D,
  T03_E, T03_F, T09_B) and the comments around the `puremacro.dp` fallback
  (T03_A, T06_A, T06_B) name the pinned development commit `4a726629` the course
  README declares instead of an unpinned repository install, and no longer call
  5.x unpublished; the browser playground's start page describes the companion
  lessons as Spanish-only and the notebooks as network-free rather than "fully
  synthetic"; the inline `multi_shock_mod` in `T02_B` (EN/ES) now carries the
  same `mu = 1.455567` as the model file (the notebook already overrode it
  through `params=`, so its outputs are unchanged).

### Internal

- The dedicated CI mypy step runs on Ubuntu/Python 3.11 as well as 3.12, so the
  NumPy 2.4 stub line is type-checked outside the test suite too.
- `tests/test_curso_models.py` loads all seven course `.mod` files under
  `curso/notebooks/modelos`, solves the six determinate ones with
  `stoch_simul(order=1, irf=40)` (the horizon four of the files use;
  `new_keynesian_3eq.mod` ships `irf=20` and `nk_zlb_ref.mod` carries no
  `stoch_simul` line), treats `nk_zlb_cons.mod` as the documented
  `BlanchardKahnError` / `strict=False` regime, checks every `initval` block
  against the solved steady state and pins the calibration targets the files
  document. Previously no test loaded any course model.
- `release_check.gate_examples_gallery` gained a `known_failures_path` keyword
  (default `None`, previous behaviour) and `load_known_example_failures`;
  `tests/test_release_check.py` gained eleven regression tests, including one
  that runs Gate 5 on the committed gallery with the repo allowlist.
- `tests/test_course_text_consistency.py` parses the course notebooks and
  `playground/00_start_here.py` statically: every lab id the syllabus names has a
  notebook, every shipped lab is in a module row, the stored table output matches
  the source, the start page names only notebooks the build copies, and every
  `git+` install hint in the course pins the README's commit.
- Regenerated `curso/site/diapositivas/index.html` and the trade lab's cache-busting
  hash from the committed sources: the slide index still listed the page counts
  and sizes of the PDFs replaced on 18 October, so every course-site build (and
  every `tests/test_e2e_upgrade.py` run) rewrote both tracked files.
- Six pre-existing HJB tests that exhaust `max_iter` on purpose now expect the
  new warning or use a converging iteration budget; `_caller_stacklevel` moved
  to the dependency-free `puremacro/_warnings.py` so the trade and HJB solvers
  can use it without importing the continuous-time VFI module.

### Known limitations

- Nonlinear general-equilibrium transitions (`nonlinear=True`) are implemented
  for the built-in one-asset household only; two-asset models, built-in or
  through the DP bridge, raise `NotImplementedError` and keep the linear
  transition (`nonlinear=False`).

## 5.4.0 (2026-10-20)

**Validated two-asset DP bridges, analytic DSGE scores, and release hardening.** This release includes the 5.3.0 additions and fixes the CI failures that blocked publication of that tag.

### Added

- Two-asset `dp.Model.solve(method="egm")` for the supported infinite-horizon liquid/illiquid household with CRRA utility and convex adjustment costs, with stationary distributions, model-local evaluation, and declared aggregate Jacobians and nonlinear household transitions. Unsupported rewards, budgets, constraints, and model configurations raise explicit errors instead of silently solving the built-in household.
- Analytic Kalman score and state-space sensitivity checks against numerical derivatives, including zero-calibrated persistence, fixed or stationary initialization, and zero shock standard deviations.
- Experimental `solve_pruned_occbin`: verified linear OccBin reduction with anticipated shocks, and slack second-order paths with a single initial innovation. Nonlinear binding regimes and nonlinear anticipated paths remain unsupported and raise `NotImplementedError`.
- Bilingual graduate exercise catalogs for showcase notebooks 66–68, a portable course publication script, and JOSS architecture and overview figures.

### Fixed

- Removed a circular `__wrapped__` reference on `LinearModel.stoch_simul` that broke signature inspection, and preserved the parser's existing options dictionary while retaining requested variables in native command metadata.
- Preserved fractional band-pass periods in `stoch_simul` and Baxter–King filter metadata, including narrow bands that integer rounding previously collapsed.
- Preserved legacy list-returning HJB result mapping methods and excluded private class metadata from dictionary access.
- Kept NUTS finite-difference probes within prior bounds; restored state normalization for zero-lag calibrations and numerical derivative fallback for nonanalytic model equations.
- Tempered particle filtering retains pure risk drift and cross terms in higher-order transitions and initializes all pruned state components consistently.
- Two-asset evaluation distinguishes current assets from next-period choices and respects declared aggregates and discount factors. Narrow asset-grid lotteries preserve wealth. Convergence requires a stationary distribution, not just normalized mass. Unsupported panel simulation and nonlinear GE bridges now fail explicitly.
- **Bridge timing correction:** explicit `A="a"` aggregates now mean current assets, consistently with `2*a` and `dp.Model`. Use `A="a(+1)"` to retain the 5.3.0 bridge's end-of-period saving convention; undeclared default `A`/`B` aliases still mean saving.
- Trade regularization rejects unknown keyword arguments; tariff optimization rejects ambiguous multi-country sequences instead of taxing only their first member. Structural local projections reject complex shock sizes instead of discarding imaginary parts.
- Explicitly empty course LLM fallback-cache lists no longer re-enable environment-configured fallbacks.
- Course figure presets and notebook inventory checks cover the new notebooks; release integration tests use the active interpreter and exclude downstream private-research checks from the public package.

### Internal

- Restored package-wide static type checking and added a CI mypy step, with numerical regression coverage for behavioral changes discovered during review.
- Updated the public API snapshot, documentation, manuscript assets, and synchronized release metadata. The release gate now fails closed when pytest exits unsuccessfully without parseable failure identifiers.

### Known limitations

- The existing RR2010 example intentionally exits nonzero: independent software parity, GDP response, and trough horizon pass, but its published t-statistic comparison remains outside the unchanged 0.005 tolerance by about 0.000003925. Optional examples Gate 5 therefore remains failed; this empirical discrepancy is preserved and documented in `docs/research_benchmarks.md`.
- The two-asset EGM adapter is specialized, not a general two-state optimizer. Panel simulation, discrete-choice SSJs, and nonlinear general-equilibrium transitions through the DP bridge are not implemented.
- Nonlinear constrained second-order OccBin requires regime-specific curvature and consistency checks; the experimental entry point rejects those cases rather than reporting a spurious converged path.

## 5.3.0 (2026-10-17)

This release extends `puremacro.dp`, `puremacro.dsge`, and the heterogeneous-agent sequence-space bridge with continuous-time and Krusell–Smith simulation, user-registered functions, declarative `dp.Model` Fake-News Jacobians, dated exogenous shocks and native policy/decomposition commands in `.mod` files, Real Schur Sylvester solvers up to 3rd order, a Tempered Particle Filter, and fast score gradients for NUTS.

### Added

- `puremacro.dp`:
  - `DPSolution.simulate()` now supports continuous-time HJB solutions (`method="hjb"`, using exact matrix-exponential transitions $\exp(Q\,\Delta t)$ for `"poisson"` jump processes and Euler–Maruyama steps with boundary reflection for `"diffusion"` processes) and Krusell–Smith aggregate-uncertainty solutions (`"vfi+ks"`, `"egm+ks"`, evolving aggregate state paths $(Z_t, K_t)$ under the converged log-linear forecast rule and interpolating the 4D policy `pol[i_Z, i_e, i_a, i_K]`).
  - `DPSolution.elapsed`: wall-clock solve time in seconds (`float`) recorded across all solver backends (`vfi`, `egm`, `hjb`, `vfi+ks`, `egm+ks`, and finite-horizon life-cycle backward induction).
  - `DPSolution.to_microframe(columns=None, *, age=None)`: converts the stationary or life-cycle grid-node distribution (`sol.dist > 0`) directly into a `puremacro.micro.MicroFrame` with `SurveyDesign.weights_only("weight")` (`unit="node"`), attaching states, policies, value function, and model `local` expressions (`local_grids`).
  - `Model.functions(**callables)`: registers user-defined vectorised Python/NumPy callables (`f(x, ..., xp=np)`) usable inside `local`, `subject_to`, `aggregate`, `clear`, and `Panel` evaluation across VFI, EGM, and HJB (and in `reward` for `method="vfi"`), with automatic routing to the active array backend (`xp`).
- `puremacro.models.hank_sequence_space` & `puremacro.dsge.hank`:
  - `dp_sequence_jacobian(model_or_sol, inputs, outputs=None, T=300, dx=1e-4)` and `dp_nonlinear_transition(model_or_sol, input_paths, outputs=None)` compute Auclert, Bardóczy, Rognlie & Straub (2021) Fake-News sequence-space Jacobians `J[Y][X]` of shape `(T, T)` and exact non-linear MIT-shock transition paths directly from a declarative `puremacro.dp.Model` or solved `DPSolution`.
  - `HANKModel`, `load_hank_mod`, and `solve_hank_bridge` accept `household_model=dp_model` to wire any declarative 1-state `dp.Model` into general-equilibrium HANK DAGs and `.mod` bridges without hand-writing a custom household class.
- `puremacro.dsge`:
  - Dated exogenous shocks (`e(-k)` lags for $k \ge 1$ and `e(+k)` news leads for $k \ge 1$) are supported in both `#` model-local variables and dynamic equations via automatic auxiliary state and lead expansion (`AUX_EXO_LAG_*`, `AUX_EXO_LEAD_*`) in `puremacro.dsge.parser`.
  - Analytical $O(1)$ compilation and evaluation of `steady_state_model; ... end;` blocks (supporting sequential local helper assignments even when a helper shares a name with a `#` model-local expression), with automatic validation against dynamic residuals and fallback to nonlinear root-finding / homotopy continuation (`solve_algo`, `homotopy`) when residuals exceed `tol`.
  - Native execution of Dynare `.mod` command blocks (`planner_objective;`, `ramsey_policy;`, `optim_weights;`, `osr_params;`, `osr_params_bounds;`, `osr;`, `histval;`, `endval;`, `calib_smoother;`, `shock_decomposition;`) via `DSGEModel.execute_mod_commands(data=...)` returning `DynareCommandResults` (`.ramsey`, `.osr`, `.smoother`, `.decomposition`, `.perfect_foresight`, `.commands_executed`).
  - Recursive Real Schur (Bartels–Stewart) generalized Sylvester solvers for 2nd- and 3rd-order perturbation tensors (`solve_generalized_sylvester_schur` and `solve_order3_sylvester_schur` in `puremacro.dsge._sylvester`), solving $(I_{n_x^k} \otimes \hat{A}) X + (h_x^\top)^{\otimes k} \otimes (A_+ F_{x+}) X = -R$ in pure real arithmetic via $1 \times 1$ and $2 \times 2$ quasi-upper-triangular blocks with bounded LU caching.
  - Tempered Particle Filter (`tempered_particle_filter` and `particle_filter(..., method="tempered")` in `puremacro.dsge.particle_filter`, following Herbst & Schorfheide 2019) for 1st-, 2nd- (`PrunedDSGESolution`), and 3rd-order (`Order3PrunedSolution`) DSGE state-space models, with adaptive $\phi$-bisection bridging to match `target_ineff`, systematic/stratified/residual/multinomial resampling, and vectorised RWMH mutation steps (`ParticleFilterResult.n_tempering_stages`).
  - Fast score gradients in `nuts_sample` and `estimate_dsge(..., method="nuts")` (`puremacro.dsge.nuts`, `puremacro.dsge.estimate`): `grad_log_post_fn` for custom/analytic score gradients, plus `grad_method` (`"forward"`, `"central"`, `"complex"`), `grad_eps`, and `vectorized_grad=True` reusing cached baseline evaluations ($d$ extra evaluations per leapfrog step under `"forward"` vs $2d$ under `"central"`) with automatic interior step reflection near prior bounds.
- `puremacro.llm`:
  - Two-tier read-only + writable completion caching via `open_cache([student_cache, course_cache])` and `CompletionCache(path, fallback_paths=...)` (or `$PUREMACRO_LLM_FALLBACK_CACHE`): lookups consult the primary writable cache first and then read-only fallback tiers without creating or modifying fallback files, while new completions are stored only in the primary cache.

### Fixed

- `puremacro.dp`: Fixed life-cycle (`T=N`) policy and value indexing when `DPSolution.local(...)` or `DPSolution.simulate()` evaluates expressions referencing endogenous choices (`sol.policy[name][t]` and `sol.V[t]` instead of indexing along the exogenous shock axis), and routed `Panel` derived-column evaluation through the model's registered `functions`.
- `puremacro.forecast`: `forecast_penalized` standardizes the target as well as the predictors. The penalty, the selected predictors and the forecast depended on the units of the target, for example percent or decimals, when `0 < alpha < 1` or `adaptive=True`. `optimal_lambda` now refers to standardized data, so it changes even where the forecast does not. See the [correctness advisory](docs/ADVISORY.md).
- `puremacro.dsge`: Fixed `steady_state_model;` local helper assignments that shadow `#` model-local expression names so analytical steady-state evaluation preserves local assignments before evaluating dynamic equations.

## 5.2.0 (2026-10-16)

`puremacro.trade` is back. 5.0 and 5.1 shipped without it; this release brings the multi-country, multi-sector trade library back with consistent producer/purchaser accounting as its only accounting, a new bundled OECD table built by a script that ships with it, and no built-in defaults for the table: every dimension, country and sector comes from the table or from an argument. Code written for the 4.x trade API needs the changes listed under "Removed relative to 4.8.1" and "Changed relative to 4.8.1".

### Added

- `puremacro.trade` with the static model (`calibrate_trade_model`, `solve_trade_equilibrium`, `solve_equilibrium`, `TariffScenario`, `run_scenario`, `run_scenario_batch`, Geary-Khamis PPP), Hicksian welfare (`compute_hicksian_welfare`), audited policy recovery (`solve_policy_equilibrium`), optimal tariffs and Nash tariff games (`optimal_tariffs`, `game`), Caliendo-Parro (2015) exact hat algebra (`CaliendoParroModel`), the flexible CGE (`solve_flexible_trade_equilibrium`: nested CES technology, Stone-Geary demand, Armington sourcing, Atkeson-Burstein markups, capacity margins), policy analytics, the exact nested-CES block Newton (`ces_newton`), household demand systems and distributional incidence (`household`, `distributional`), audited parameter continuation (`continuation`), the reduced local-stability diagnostic (`stability`, experimental), native MRIO tables (`mrio`), the condensed one-factor Leontief tariff model (`condensed`), the perfect-foresight dynamic MRIO (`dynamic`, experimental), plots and the optional torch/MLX solvers (`gpu`). `models.TradePolicySimulator` returns with it.
- A bundled table, `puremacro/trade/_datafiles/icio_oecd2023_2019_isic_g20.npz`: the OECD Inter-Country Input-Output tables, 2023 edition, reference year 2019, summed into the 19 G20 member countries plus a rest of the world and the 20 sections of ISIC Rev.4 (shape 403 x 460). `load_icio_data()` reads it by default (`source="oecd_isic"`) and labels it with the table's own codes. `puremacro/trade/_datafiles/SOURCES.md` gives the OECD citation, the terms of use, the concordance and the checksums of the source and of the bundled file. If you publish results computed from it, cite the OECD.
- `tools/build_icio_isic.py` rebuilds that table byte for byte from the OECD file; `--download` fetches the OECD's `2016-2020_SML.zip` (about 85 MB) once into `~/.cache/puremacro/oecd_icio` (or `$PUREMACRO_OECD_ICIO_DIR`). `tools/reference_validation/validate_oecd.py` takes the same option.
- `puremacro.trade.data.synthetic_icio_table(nc, ns, *, nfd=3, seed=0)` builds a seeded synthetic table of any size in the library's layout, with nonnegative final-use shares and positive investment for every seed, and `synthetic_codes(nc, ns)` gives its labels (`C01...`, `S01...`). The tests run on it instead of a real table.
- Docs (EN/ES): `trade_accounting`, `trade_welfare`, `trade_policy`, `trade_continuation`, `trade_stability`, `trade_household`, `trade_distributional`, `trade_ces_newton`, `trade_condensed`, `trade_mrio`, `trade_dynamic`, `trade_gpu`; the trade sections of `spatial_and_trade_ge`, `policy_simulators`, `STRUCTURAL_VALIDATION_STATUS` and `ADVISORY`. Notebooks 55 and 61-65 (EN/ES), the example `puremacro/examples/distributional_trade_ge.py`, the OECD/accounting/welfare/Hicksian validators in `tools/reference_validation/` and three trade cases in the validation gallery.

### Removed relative to 4.8.1

- The legacy accounting. `accounting="legacy"` (the 4.x default), `tariff_revenue_mode="legacy_national"` and the precedence and compatibility switches that went with it are gone from every entry point, `gpu` included; consistent accounting is the only one, so the same call can give different numbers than in 4.x. `accounting="legacy"` raises `ValueError` saying so; a removed keyword raises `TypeError` naming it.
- Named scenarios and the scenario registry (`SCENARIOS`, the canonical-scenario constants and lookup functions, `ExtendedTariffScenario`, `run_tariff_scenario`). `run_scenario`, `solve_keller_pac` and `policy_analytics` take a `TariffScenario` or explicit tariff arrays; a string raises `TypeError("named scenarios were removed; build a TariffScenario")`.
- The 4.x bundled table, the bundled reference solutions and results workbook, their loaders and constants (the reference-solution and workbook loaders, `available_reference_scenarios`, `bundled_icio_path`, `bundled_reference_path`, `bundled_workbook_path`, `load_raw_45sector_icio`, `BUNDLED_ICIO_PROVENANCE`, `OECD2020_ICIO_PROVENANCE`), and that table's code lists (`CANONICAL_COUNTRY_CODES`, `CANONICAL_SECTOR_CODES`, `CANONICAL_SECTOR_NAMES`, `get_country_codes`, `get_sector_codes`, `get_sector_names`). `load_icio_data(source="legacy")` raises `ValueError` naming the bundled source and `synthetic_icio_table`.
- The real-world tariff benchmark (and its re-export in `game`), the analysis stubs and result classes built on the named scenarios (among them `EVDecompositionResult`), the two `ScenarioBatchResult` table renderers for the named scenarios, `plot.plot_country_impacts` and `plot.plot_tariff_escalation_curve`, the `"harberger"` welfare metric (it now gives the "Unknown welfare metric" `ValueError`), and `flexible.compute_homothetic_final_demand`.
- In `mrio` and `condensed`: the coarse tariff rules (`coarse_tariff_rates`, `CoarseTariffResult`), the sector concordance of the 4.x table and its code and name constants, the numbered model labels, `condensed.measures.aggregation_gaps` and the `w_<code>` alias.
- `puremacro.trade.extensions` (scenario extensions built on the named scenarios) and `puremacro.trade.tables` (LaTeX tables of the named scenarios) do not return.

### Changed relative to 4.8.1

- No paper defaults. Dimensions are read from the table (any number of countries, sectors and final-use categories); the fiscal-recycling and capacity branches of `solve_trade_equilibrium` and `solve_flexible_trade_equilibrium` need their country and sector named and raise `TypeError` naming the missing argument; `compute_unilateral_optimal_tariff` and `compute_welfare_payoff_matrix` take their countries as required arguments, and `solve_multilateral_nash_tariffs` and `evaluate_national_welfare` raise `TypeError` without them; the Geary-Khamis numeraire is a country argument, and `GearyKhamisResult`'s summary has no fixed-country PPP row. `ICIOData` needs its country and sector codes.
- Renamed without aliases: the fold helpers are `solve_fold_continuation` and `solve_fold_continuation_step` (they take the stiff coordinate as an argument; the info key is `idx_stiff`), and `CondensedMeasuresResult.headline()` is `key_measures()`.
- `solve_flexible_trade_equilibrium` is rebuilt on the consistent accounting; at default settings its equations are those of `solve_trade_equilibrium`. `method="quasi_condensed"` on `solve_trade_equilibrium` raises `NotImplementedError` pointing to the flexible solver.
- `gpu`: `BatchedJacobianEvaluator(calib, tau_a, taufd_a, ...)` evaluates the consistent-accounting residuals and no longer takes the national tariff-rate vectors; `solve_homotopy_continuation` has no national-rate targets.
- `get_country_code` raises `IndexError` for a position outside the table instead of inventing a code.
- `solve_fold_continuation_step` raises `ValueError` for an `idx_stiff` outside `[0, nc)`; it used to warn and use country 0.
- The condensed path of `solve_flexible_trade_equilibrium` keeps `iterations` within `max_iter`: Newton stops when its line search finds no decrease (`metadata["newton_stalled"]`). Before, a solve that could not converge ran Newton up to 21 times with the full `max_iter` each and could report more iterations than `max_iter`.
- In that condensed path, the tariff homotopy runs only on the iteration budget the direct attempt leaves unused; with fewer iterations left than homotopy steps it is not tried.
- When that condensed solve fails, `iterations` counts the homotopy stages as well as the direct attempt (`metadata["tariff_homotopy_steps"]` is 0 when a homotopy was tried and did not converge).
- `TradePolicySimulator.from_icio(year, *, tables=None, ...)` calibrates to the table of `year` (from `tables`, or the bundled 2019 table) and raises `ValueError` listing the available years for any other year.

### Fixed

- `CaliendoParroModel` mapped the codes USA, CHN and DEU (and ROW) to positions 0-2 whatever the model's own country order, and `manuf`/`serv` to sectors 0-1. Countries and sectors are now found by their own codes (exact, then case-insensitive) or by position; an unknown code raises `KeyError`.
- `TradePolicySimulator.from_icio(year)` ignored `year` and returned the `nafta_china` preset.
- `condensed.table.infer_merchandise_mask` counted utilities (ISIC D and E) as merchandise, and accepted composite sector labels whose content is not documented; those now need an explicit `merchandise_mask`.

## 5.1.0 (2026-10-15)

First 5.x final release. `puremacro.dp` simulates panels of individual histories and reports exact inequality statistics, and it is now the stable way to declare dynamic-programming models; `vfi.Model` is deprecated and will be removed in 6.0. It also carries everything in the 5.0 pre-releases below: the research material is no longer part of the package (4.8.1 is the last release that contains it), `puremacro.llm`, and the review-defect fixes.

### Added

- `DPSolution.simulate(n_agents, periods, seed=..., init=..., burn_in=..., record=...)` simulates individual histories from a `puremacro.dp` solution (discrete VFI and EGM, infinite horizon and life cycle, with or without a discrete choice and taste shocks) and returns a `dp.Panel`. One seeded PCG64 generator draws, each period, the discrete-choice uniforms, then the shock uniforms, then the survival uniforms, so the same seed gives a bit-identical panel. Infinite-horizon panels start in the stationary distribution by default; life-cycle panels start with newborns and apply the declared survival (`panel.alive`). `n_agents * periods` above 5e8 raises `ValueError` with the memory it would need. Continuous-time (HJB) and Krusell-Smith solutions raise `NotImplementedError`.
- `dp.Panel`, a container for simulated histories: `to_frame`, `to_microframe`, `cross_section`, `path`, and `mean`, `quantile`, `gini`, `top_share` and `summary` pooled over periods or grouped `by="t"` or `by="age"`. Dead agents keep their rows and are left out of every statistic.
- Exact statistics on the solved distribution: `DPSolution.gini`, `top_share`, `quantile` and `lorenz`. The Gini is the standard weighted Gini on the Lorenz curve, `1 - sum_i w_i (L_i + L_{i-1})`, the same function as `MicroFrame.gini` (negative values allowed, NaN when the total is not positive). In a life cycle, `age=j` uses one cohort and `age="all"` returns one value per age. Krusell-Smith solutions raise `ValueError` (they have no stationary distribution).
- `DPSolution.population_shares()` gives each age's population share in a life cycle with survival applied. `sol.distribution` still gives every cohort mass 1; the pooled statistics weight cohorts by these shares.
- `docs/dp.md` (EN/ES) has two new sections, "Panels and inequality" and "Porting from vfi.Model". `dp` moves from Experimental to Stable in `ARCHITECTURE.md`.

### Fixed

- `vfi.simulate_panel` raises `TypeError` for a policy that is not an integer array of grid indices. It used to cast a float policy (for example a continuous EGM policy in asset levels) with `astype(np.intp)`, which silently truncated it to wrong indices. Use `DPSolution.simulate` for such solutions.

### Deprecated

- `vfi.Model` issues a `DeprecationWarning` when constructed and will be removed in 6.0. Declare the model with `puremacro.dp`; `docs/dp.md`, "Porting from vfi.Model", shows the translation, and the `dp` version of notebook 21's model picks the same policy on every grid node.

### Changed

- The deprecated `puremacro.lp.garch_utils` module and `puremacro.sigma.sigma_numpy.SigmaObject` announced removal in 5.0.0; they now name 6.0.0, together with `vfi.Model`, so a minor release removes nothing.
- Notebook 21 (EN/ES) declares its precautionary-savings model with `puremacro.dp` instead of `vfi.Model`. It now prints mean assets 6.5733 and a wealth Gini of 0.3494, the exact values of the stationary distribution. It used to print 6.6767 and 0.3924, which came from a 2000-household, 100-period simulation; that Gini was computed after subtracting the minimum asset holding, so it was not the standard Gini. The notebook adds a simulated panel whose cross-sectional Gini converges to the exact value, and its text no longer claims vectorised Bellman updates or pluggable Numba/MLX/CuPy backends.

## 5.0.0a2 (2026-10-14)

Second 5.0 pre-release: the last defects from the September notebook review, the Stock-Yogo tables in full, and a test suite whose timing and network checks no longer depend on the CI runner.

### Added

- `inference.stock_yogo_cv` covers 3 to 30 instruments for the TSLS relative-bias test (it covered 3 to 8 and returned None for 9 to 30). A new keyword-only `criterion="size"` returns the TSLS Wald-test size critical values for 1 to 30 instruments at maximal size 10/15/20/25%. Both tables are for one endogenous regressor, from Stock and Yogo (2002, NBER Technical Working Paper 284, Tables 1 and 2). The bias criterion still returns None for one or two instruments.
- `gali_difference_spec()` in `puremacro.examples.empirical_benchmark_replications` returns the VAR data and the `bq` result for Galí's (1999) difference specification.

### Fixed

- The empirical-benchmark example and showcase notebook 35 (EN/ES) fed hours per capita in levels to `bq`, whose default cumulates every response, so the plotted hours response was a running sum (+12.2 at h=20). Both now use Galí's (1999) difference specification (productivity growth and the first difference of hours, cumulated to levels). On the bundled 1948-2026 data, hours fall 0.83% on impact and settle near -0.40%; productivity rises 0.68% on impact and settles near +0.81%. The notebook prose follows these numbers.
- Notebook 35 (EN/ES), Mertens-Ravn section: the text now quotes the notebook's own printed responses. GDP is -0.74% on impact with a trough of -1.13% at h=3, where the text claimed -1.5% to -2.5% and a multiplier the notebook does not compute. The federal funds rate rises 0.15 pp on impact, where the text said the Fed lowers it. A note says the first-stage F of 6.79 flags a weak instrument. The `load_gali1999` docstring gives the bundled sample (1948Q2-2026Q1, 312 quarters).
- `cycles.hamilton_filter` raises `ValueError` when the sample is too short to identify Hamilton's (2018) regression (T < h + 2p + 1: T <= 16 at h=8, p=4; T <= 48 at h=24, p=12). It used to return a cycle that was exactly zero, because the regression fitted exactly. It also raises `ValueError`, not `LinAlgError`, for NaN or inf input and for invalid `h`/`p`, checked after the `horizon`/`lags` aliases are resolved.
- `dynpanel.ab_gmm` and `dynpanel.bb_gmm` no longer raise `LinAlgError` when a GMM weight matrix is singular, for example with uncollapsed instruments on unbalanced panels with staggered start dates (step 1), or system GMM with year dummies on Stata's abdata (step 2). They use the Moore-Penrose generalized inverse, as xtabond2 does (Roodman 2009), record the rank in `GMMResult.notes` and issue a `RuntimeWarning`. Two-step results with a singular step-2 matrix depend on the generalized inverse and can differ from xtabond2's. Full-rank fits are bit-for-bit unchanged.
- Notebook 46 (EN/ES): the two-asset HANK section states the adjustment cost the solver implements, chi(d,a) = chi_0/(1+chi_1) |d|^(1+chi_1)/(a+a_bar)^chi_1, and its stored outputs come from the current solver: impact consumption is +0.0031 (the notebook still showed -0.0038 from before 4.4.0).
- The Mertens-Ravn proxy-SVAR example prints the published one-instrument 10% maximal-size cutoff 16.38 (it printed a hand-typed 16.4). The Stock-Yogo citations say NBER TWP 284 Tables 1 and 2, and the docstring no longer claims that the F > 10 rule corresponds to 3 instruments at 10% bias (that cell is 9.08).

### Changed

- `data.hamilton_filter` is a thin wrapper around `cycles.hamilton_filter`, the single implementation. Its signature and named `cycle`/`trend` return are unchanged.
- When instrument columns are linearly dependent, `GMMResult.n_instruments` and `hansen_j_df` count the linearly independent instruments (xtabond2's `e(j)`, df = j - k). A singular step-2 matrix does not reduce the degrees of freedom.

### Internal

- Every absolute wall-clock assertion in the tests goes through `budget()`/`budget_ms()` in `tests/_timing.py`, so `PUREMACRO_TIMING_SCALE` widens all of them on CI. Repeated measurements take the best of N after a warm-up instead of the worst. Ratio checks stay unscaled. `tests/test_test_quality.py` fails when a timing measurement is compared with an unscaled number. This removes the SW07 repeated-solve flake and the other unscaled ceilings.
- A new `benchmark` marker covers pure performance checks (speed-up ratios, sub-millisecond and widget-latency checks, SW07 and Sylvester timing). The default run deselects them; the opt-in workflow runs them weekly and on every release tag.
- The test suite runs offline and without the developer's API keys by default. An autouse guard refuses non-loopback connections and DNS lookups in any test not marked `network`, `replication` or `local_llm` and lists every refused attempt at the end of the run. Tests get a missing credentials file and no service key variables, which fixes the order-dependent `test_missing_key_raises_before_any_request`. Five tests that reached eur-lex, OECD or GitHub during a default run no longer do.
- The 16-thread SQLite cache stress test takes the write lock once per writer and sets a busy timeout on every connection, removing the intermittent "database is locked" failure on Windows runners.
- `tests/test_nb46_staleness.py` checks that notebook 46's stated cost formula and stored two-asset outputs match the library.

## 5.0.0a1 (2026-10-14)

This pre-release removes material that is not part of the library and prepares the 5.0 line. 4.8.1 remains on PyPI for anyone who needs what was removed.

### Removed

- The trade/MRIO modules (`puremacro.trade`, `puremacro.models.trade_policy`), their data, notebooks and docs are no longer part of puremacro. The validation gallery therefore has 110 cases in 15 subsystems (the four trade cases are gone), the `gpu` extra is gone with the accelerated trade solvers, and the wheel no longer bundles the OECD input-output table. Users who rely on the trade modules should stay on 4.8.1, the last release that contains them.
- The research studies and applications that had been added to the package since 4.4.0 are no longer part of puremacro: the SW07 estimator studies and their examples, the household incidence application and its dataset, and the cross-country forecasting application and its page. The DSGE fertility model, the identification spec-curve notebook and its panel, the state-dependent local-projection section of notebook 18 (Beveridge curve) that read that panel, and the internal project records (reviews, plans, specs, technical reports) were also removed. 4.8.1 is the last release that contains them. `puremacro.structural` (`MomentTargets`, `fit_structural`, the canonical LP designs), `validation.run_research_benchmarks` and the Romer–Romer (2010) replication stay.

**Declarative dynamic programming front end (`puremacro.dp`).** Declare states,
shocks, choices, a reward, constraints and an optional market-clearing condition
as equations in Dynare expression syntax (parsed by the `.mod` parser), and
`Model.solve()` compiles them to `VFIProblem`, `FiniteHorizonProblem` or
`stationary_equilibrium`. No return-function closures, grid broadcasting or
positional parameter lists. Aiyagari, Huggett, the life-cycle and two-asset
examples written as `dp` models reproduce `vfi.examples` exactly (same prices,
policies and value functions). `vfi.Model` stays supported: `dp` has no panel simulation or Python-callable utilities yet.

**Endogenous grid method for `dp` models.** `Model.solve(method="egm")` compiles
a one-asset model whose budget is `c + a(+1) = R*a + y(z)` to `vfi.solve_egm`.
The compiler checks that form (symbolically for the reward, numerically on the
grid for the budget and constraints) and raises `ModelSpecError` otherwise.
Marginal utility is the symbolic derivative of the reward, so felicities other
than CRRA work (closed-form inverse for `crra` and `log`, bisection otherwise).
Stationary equilibria warm-start each price evaluation. On the Aiyagari example
the equilibrium takes 0.8 s against 4.6 s for discrete VFI, and the EGM value
function is closer to a 1,500-point VFI solution. `vfi.solve_egm` takes
`u_prime`/`u_prime_inv` (any concave felicity) and a `c0` warm start; CRRA calls
are unchanged, and its inversion step is public as `vfi.egm.egm_step`.

Life-cycle models (`horizon(T)`) also solve with `method="egm"`: one EGM step per
age, with age-varying returns, income and parameters, survival, and an optional
terminal value (its slope taken by finite differences). Two-period log-utility
models match their closed form to 1e-12. On the 40-age example the EGM mean
assets by age are within 0.02 of a 1,191-point VFI solution, against 0.22 for
VFI on the same 120-point grid. Value functions interpolate linearly between
nodes, which understates them where they are most curved (near the borrowing
limit with gamma = 2).

A discrete choice (`discrete("h", ...)`, deterministic, no taste shocks) also
compiles to EGM, in both life cycles and infinite horizons: the Euler inversion
for each option is followed by an upper envelope over all segments between
adjacent endogenous points, with the borrowing-limit and top-of-grid corners
admitted only where their Kuhn-Tucker condition holds. The reward may depend on
the option (`crra(c, gamma) - chi*h`) and so may income; the return on assets
may not. A dominated option reproduces plain EGM to 1e-8. On a 30-age
labour-supply model the EGM value function on 100 points is less than half as
far from a 793-point VFI solution as VFI on 100 points, and the two methods agree
on a fine grid (work share by age within 0.02). Aggregates over the discrete
choice converge slowly in the grid for either method because the
distribution's mass sits on grid nodes. `vfi.DCEGMProblem` is unchanged: its
horizon repeats one stationary step and returns only the first period, so it
cannot carry age-varying income or survival.

`Model.taste_shocks(scale)` adds type-I extreme value shocks to the discrete
choice (solved by `method="egm"` only): values are log-sums, choices logit, the
Euler right side averages marginal utility over options and the distribution
splits mass by choice probability, so `mean("h")` is the participation rate.
The last period matches the closed-form logit to 1e-12 and a two-period model
matches a 200,001-point brute-force maximisation to 1e-5.

**Continuous-time `dp` models (`method="hjb"`).** Declare `control("c")`,
`drift("a", "r*a + w*e - c")`, `discount_rate("rho")` and `dp.Jump` shocks
(Poisson generators; several are combined as their product chain), and
`solve()` compiles to `vfi.solve_hjb_achdou`. The compiler checks that the
drift is linear in the control with slope -1 and derives u' and its inverse from
the reward. Prices and `clear()` work as in discrete time, with aggregates
integrated against the KFE density; `distribution` is the mass at each node.
The household matches `solve_hjb_achdou` to 1e-12 and the continuous-time
Aiyagari equilibrium matches `solve_aiyagari_continuous_hjb` (r* to 1e-9).
`solve_hjb_achdou` takes `income` (any (Na, Ne) drift before consumption) and
`utility`/`u_prime`/`u_prime_inv`; default calls are bit-identical.
`Model.solve(method=None)` picks `"hjb"` for a model with a drift and `"vfi"`
otherwise.

**Aggregate risk in `dp` models (Krusell-Smith).** `aggregate_shock("Z", ...)`
and `aggregate_state("K", grid, mean="a")` add the Krusell and Smith (1998)
forecast-rule fixed point, with prices and technology written as model
equations (any firm, any household reward). With the same grids and starting
distribution, the Cobb-Douglas model reproduces `vfi.krusell_smith` bit for bit
(forecast coefficients and capital path). `solve("egm")` solves the household
by EGM and simulates with continuous policies: on a 100-point asset grid it
converges in 36 outer iterations (24 s) to `b1` = 0.965 and 0.969 with R^2 above
0.9999. Discrete VFI policies sit on grid nodes, so on a 60-point grid
simulated capital never moves and the regression is degenerate; at its
defaults (200 points) `vfi.krusell_smith` had not converged after its 60 outer
iterations (470 s, `b1` = 0.897 and 0.954). Loop options go in
`solve(ks=dict(T=..., burn_in=..., seed=..., damping=..., tol=..., max_outer=..., mu0=...))`.
Both `vfi.krusell_smith` and dp's loop now raise a `RuntimeWarning` when they stop
at `max_outer` without converging (they used to return `converged=False`
silently), and when simulated capital never moves under aggregate risk, the
degenerate regression above, which would otherwise pass `tol` and look converged.

`vfi.solve_egm` and dp's EGM accept a return on assets that varies with the
exogenous state (`r` of shape (n_z,); Euler u'(c) = beta E[(1 + r') u'(c')]).
Scalar-`r` calls are unchanged.

### Added

- `puremacro.fetch.registry` lists every data source (series, panels, vintage providers, microdata and the narrative text connectors) with its auth level, credential, terms and whether results may be redistributed; `registry.load(id)` returns the fetcher. `puremacro.fetch.micro` adds `fetch_acs_pums` (Census ACS PUMS, 80 replicate weights, chunked past the API's 50-variable cap), `fetch_cps_basic` (weights only) and `fetch_scf` (Fed SCF summary extract, five implicates, 999 replicate weights) and `fetch_enigh` (INEGI ENIGH, Mexico, 2016+; strata and PSUs, so standard errors come from Taylor linearisation, `SurveyDesign(method="taylor")`). Each returns a `MicroFrame` whose `mean`/`total`/`quantile`/`share` give replicate standard errors, combined across implicates by Rubin's rules. The Census fetchers set the codebook's not-applicable codes (N/A, Not in Universe, Blank, Don't Know, Refused, CPS "Met No Conditions To Assign", including CPS earnings codes served with implied decimals as `-0.01`; e.g. `WAGP == -1` for persons under 15) to `NaN` by default, read from the endpoint's `variables.json`, so they no longer enter means and totals as values; `na_to_nan=False` keeps the raw codes and `MicroFrame.codebook` lists every labelled code.

- `MicroFrame.ratio`, `gini` and `top_share`: ratio of means (or of `q`-quantiles) of two columns, the Gini coefficient and the share held by the top `p`, with the same replicate/implicate standard errors as `mean`. Taylor designs (ENIGH) raise `NotImplementedError` for these rather than return an estimate without its standard error.

- **Worked example: an Aiyagari economy calibrated to the SCF** (`python -m puremacro.examples.scf_aiyagari`). It fetches one SCF wave, estimates wealth-to-income ratios and concentration moments with replicate standard errors, calibrates `beta` of a `dp` Aiyagari model (EGM) to one ratio and reports the untargeted moments next to the data, with the target's sampling error carried through `beta` by the delta method. On SCF 2025, with `beta` calibrated to median wealth over median income (2.63), the model gives a wealth Gini of 0.59 against 0.82, a top 1% share of 0.06 against 0.31 and a top 10% share of 0.38 against 0.72. The mean wealth-to-income ratio (8.52) is out of reach for `beta < 1` (at most 7.55, with r < 0).

- **Narrative corpus is now stored and exportable.** `harvest_narrative_corpus`
  used to keep nothing: its SQLite table was never written (and had no text
  column), and `use_cache`/`db_path` were ignored. A harvest given `db_path=`,
  `store=` or `use_cache=True` (default path: `narrative_corpus.db` beside the
  HTTP cache) now upserts into a `CorpusStore`; without them it stays in memory
  and writes nothing to disk. The store keeps full
  text (latest version, with a flag and the previous hash when a document
  was edited; see `store.revised()`) and a log of harvest runs; `store.load()`
  returns the accumulated corpus. `NarrativeCorpus` gains `to_frame(metadata=
  "promote"|"json"|"drop")`, `to_jsonl`/`from_jsonl` (no dependency),
  `to_parquet`/`from_parquet` (`io` extra), `from_frame`, `from_records` (any
  connector's output, including query-driven ones), and a provenance
  `manifest()` written next to every export, with `verify_manifest` to check a
  re-harvest against it.
- **New `puremacro.text`: tokenizer, segmentation and a sparse document-term
  matrix.** `build_dtm(texts, languages=...)` returns a `DocumentTermMatrix`
  whose `X` is a `scipy.sparse.csr_matrix` with a row-aligned `docs` frame;
  `.filter(min_df, max_df, max_features, terms)`, `.tfidf()` (scikit-learn's
  definition), `.aggregate(by="country", freq="MS")` (term-count panels),
  `.transform(new_texts)`, `.to_tidy()`, and `.save(dir)` writing `X.mtx` +
  `vocab.txt` + `docs.csv` for R (`Matrix::readMM`, quanteda, stm). The default
  `RegexTokenizer` keeps numbers and percentages ("25", "5.25%"; or masks them
  with `numbers="mask"`) and picks stop words from each document's language
  (en, es, pt, de, fr, it). Any `callable(text, language) -> list[str]` (spaCy,
  NLTK) can replace it. `NarrativeCorpus.dtm(...)` and
  `NarrativeCorpus.segment("paragraph"|"sentence"|callable)` build on it.
- `puremacro.llm`: one entry point for local language models (MLX, llama.cpp, Ollama and
  OpenAI-compatible servers) with a device-independent completion cache and memory-based model
  selection. MLX is selected on the iPad under Juno, where `mlx` and `mlx-lm` import; a
  completion there is not yet verified on a device.
  - `complete(prompt, *, model="default", engine="auto", mode=None, system=None,
    max_tokens=256, temperature=0.0, json_mode=False, timeout=120.0, base_url=None,
    cache=None)` and `chat(messages, **kw)`. `engine="auto"` takes the first available of MLX,
    llama.cpp, Ollama on port 11434 and OpenAI-compatible servers on ports 8080 (llamafile,
    llama-server) and 1234 (LM Studio); `base_url=` or `PUREMACRO_LLM_BASE_URL` names one
    server instead.
  - Modes `auto` (cache, then model, then store), `cache` (cache only; a miss raises `CacheMiss`,
    an unreadable cache `CacheUnavailable`; no engine, socket or model) and `off` (model only),
    from `mode=`, else `PUREMACRO_LLM_MODE`.
  - `CompletionCache` (SQLite, `~/.cache/puremacro/llm_cache.sqlite` or `PUREMACRO_LLM_CACHE`)
    keyed on the canonical model alias and the prompt before any chat template, so a row written
    by one engine answers the same call on any other; `export`, `merge` and `stats` to ship one.
    `export(since=...)` takes any ISO 8601 form (`Z`, offsets, fractional seconds) and compares
    in UTC; an answer that is not valid UTF-8 is returned but not stored; a cache path that cannot
    be read raises `CacheUnavailable` in cache mode rather than counting as a miss.
  - `complete()` refuses a `temperature` that is negative, not finite or not a number, and an
    `engine` name it does not know (`validate_engine_name` is public), before the cache is read.
  - A model ladder of three Qwen3 models (Apache-2.0): `qwen3-1.7b` (`small`), `qwen3-4b`
    (`default`, the reference model) and `qwen3-8b` (`large`). `pick_model()` sizes the model to
    the device's memory (`device_budget_gb()`), `ModelTooLarge` refuses a model that does not
    fit, and `PUREMACRO_LLM_MODEL` changes what `default` means. The four models of 4.8.1 keep
    their names.
  - The Qwen3 thinking is switched off on every engine and any `<think>` block left is removed
    (`strip_thinking`).
  - `report()` lists the host, memory, budget, engines, chosen model, cache and mode.
  - `pip install "puremacro[local-llm]"` now also installs `huggingface_hub`, through which
    llama.cpp fetches the registry's GGUF files, and installs `mlx-lm` only on Apple silicon
    (`platform_machine == 'arm64'`), so the extra no longer fails on an Intel Mac, where `mlx`
    has no wheel.
  - The `local_llm_uncertainty` notebooks and the `_tutor.py` copies still show the 4.8.1 model
    names (`qwen2.5-3b-instruct`, `qwen2.5:3b` and the tutor's `qwen2.5:3b-instruct`), which
    still resolve; they are synced in a separate change.

### Changed

- `narrative.topics.TfidfVectorizer` now builds its matrix sparse, so memory
  scales with non-zero cells rather than documents x terms. Its default
  tokenizer and its dense return value are unchanged (results match the
  previous version to 1e-14); pass `sparse_output=True` or `tokenizer=` to opt
  in. `NMF` accepts sparse input, and `DynamicTopicModel` uses it.
- `fetch.cdc_births_state` and `fetch.cdc_births_county` no longer default to a data directory outside the repository. `PUREMACRO_FERTILITY_ROOT` must name the directory that holds the natality extracts; when it is unset, `fetch_monthly`, `fetch_quarterly`, `fetch_yearly` and `fetch` raise `NatalityRootError`, which names the variable, and nothing is written. `build_subnational_panel` then builds without births, as it already did when the files were missing. The county loader's artifact paths are `nchs_artifact_path()` and `combined_artifact_path()` instead of module constants.
- The `fetch` HTTP helpers (`fetch._http.cached_get`, the FRED CSV reader, the CDC natality readers) send a `puremacro/<version>` User-Agent instead of the name of the monorepo the package came from.

- The score cache of `narrative.indices.llm_prob_kernel` now takes its path from
  `PUREMACRO_LLM_SCORES_CACHE` (the default, `~/.cache/puremacro/llm_scores.sqlite`,
  is unchanged). It used to read `PUREMACRO_LLM_CACHE`, which now names the
  completion cache of `puremacro.llm`. They are different caches with different
  tables, and one file for both would let each get in the other's way. If you had
  pointed `PUREMACRO_LLM_CACHE` at a score cache, set the new variable instead.

- The local narrative backends go through `puremacro.llm.complete`, so they read and fill the
  completion cache and follow the mode:
  - `LocalBackend`, `LocalProvider`, `get_default_backend` and `get_default_provider` default to
    `model="default"` (`qwen3-4b`; it was `qwen2.5-3b-instruct`), take a new `mode=` argument,
    and resolve no engine when they are built, so a cache-backed `score_llm` or
    `llm_prob_kernel` runs with no engine installed. `base_url` defaults to None:
    `PUREMACRO_LLM_BASE_URL`, then the default local servers.
  - They check `engine` and `mode` when they are built (`PUREMACRO_LLM_MODE` included): a
    misspelt name raises `ValueError` there, as the engine resolution of 4.8.1 did, and not at
    the first record.
  - `LocalBackend`'s `json_mode` now defaults to False: the prompts ask for a JSON array, which
    llama.cpp's object-only JSON mode cannot produce.
  - `LocalProvider.name` is `"local"` and its `model` the canonical alias, so the score cache of
    `llm_prob_kernel` is shared by every engine. Score-cache rows written by 4.8.1, keyed on the
    engine name, no longer hit.
  - `OllamaBackend` and `OllamaProvider` default to the registry alias `qwen3-4b`: the server
    still gets `qwen3:4b`, and the cache is shared with `LocalBackend("default")`. An explicit
    Ollama tag passes through unchanged and keys the cache on the tag.
  - `OllamaBackend` and `OllamaProvider` now default `base_url` to None, so
    `PUREMACRO_LLM_BASE_URL` applies to them as it does to `LocalBackend(engine='ollama')`;
    without the variable they still use the local Ollama server.
  - In `cache` mode `score_llm` raises `CacheMiss` / `CacheUnavailable` for a record the cache
    does not hold, instead of dropping it. `score_llm` also raises `ModelTooLarge` instead of
    dropping every record as malformed.
  - `get_default_backend` / `get_default_provider` look for engines with
    `puremacro.llm.engines.available_engines(base_url=…)` (in `cache` mode, nothing is probed).
    The print lines `[puremacro] local LLM backend: engine=…`,
    `[puremacro] local LLM provider: engine=…`, `[puremacro] using MockBackend (zero events).`
    and `[puremacro] using MockProvider.` are replaced by the install hint (when no engine is
    found) plus one status line,
    `[puremacro] local LLM: mode=<mode> engine=<name|cache|mock> model=<alias>`.
  - The example `puremacro.examples.narrative_local_llm` uses `"default"` and
    `ollama pull qwen3:4b`.
- `puremacro.narrative._local_engines` is now a compatibility re-export of `puremacro.llm`. Its
  `chat` reads the completion cache, and its `base_url` defaults to None
  (`PUREMACRO_LLM_BASE_URL`, then the default local servers) instead of Ollama's URL.
  `MODEL_ALIASES` is a read-only view of `puremacro.llm.MODELS` built from the registry, with
  exact GGUF file names instead of globs: adding an entry to it changes nothing, and a custom
  model id passes through to the engine unchanged. `HTTPEngine()` keeps its 4.8.1 defaults
  (Ollama API at http://localhost:11434).
- Local engines: MLX is chosen whenever `mlx` and `mlx_lm` can be imported, on any platform;
  llama.cpp offloads every layer to the GPU (`n_gpu_layers=-1`; it ran on the CPU) and loads
  registry files through `huggingface_hub`, which finds a downloaded file offline; `engine="auto"`
  also tries OpenAI-compatible servers on ports 8080 and 1234; and a server URL ending in `/v1`
  (LM Studio's documented form) is accepted.

### Fixed

- The MLX engine was never selected on iPadOS: it required `platform.system() == "Darwin"` and
  `platform.machine() == "arm64"`. Engines are now chosen by what can be imported.
- `score_llm`:
  - It aborted the whole corpus when an event's implementation date fell in the announcement
    quarter, or `horizon_quarters` was 0. Such events now get an empty implementation profile
    (implemented at the announcement), and any event `NarrativeEvent` refuses is dropped as
    malformed instead of raising.
  - Answers with `"sign": +1` (not valid JSON, but what the prompt's own schema line suggests)
    or wrapped in `{"events": [...]}` are now parsed, instead of yielding zero events.
- The llama.cpp ids of 4.8.1 were filename globs (`*Q4_K_M.gguf`), and the one for
  `qwen2.5-3b-instruct` matched no file on macOS and Linux, where matching is case-sensitive.
  Registry entries now name the exact file.

- `fetch.registry` listed the 67 narrative text connectors as `redistributable=True`, although their terms are marked `unaudited`. They are now `redistributable=False` until someone reviews them.

- `test_t2_f22_sw07_order2_repeated_solve_stability` compared its wall time with a fixed 0.20 s instead of going through `tests/_timing.budget`. CI's `PUREMACRO_TIMING_SCALE` therefore did not apply, and the test failed on Ubuntu with Python 3.11 in two PR runs on 2026-10-12 (0.48 s and 0.52 s; the other samples took 0.11 s).

- `fetch._http.cached_get` gains `params=` and `secret_params=`; an API key passed as a secret parameter is no longer written into the cache file name, the manifest, or HTTP error text.

- `harvest_narrative_corpus` fixes that changed what the narrative corpus contains:
  - In a fresh session `harvest_narrative_corpus` returned an empty corpus: it
    looked connectors up with `getattr(sources, module_name)`, which is `None`
    until the lazily loaded submodule has been imported, and skipped them
    silently. Connectors are now imported on demand.
  - Three registry entries named functions that do not exist (`us_federal_register`,
    `us_dod_contracts`, `uk_obr`) and harvested nothing; fixed.
  - Connectors that yield legacy `(date, text, url)` 3-tuples (the RSS/Atom
    helpers: `uk_hmt`, `uk_obr`, `de_bmf`, `fr_tresor`, `it_mef`, `eu_ecfin`,
    `ca_dof`, `us_treasury`, `us_dod_contracts`) were rejected by the schema
    check, so these sources were always empty. They are now accepted.
  - The per-record `doctype` that 33 connectors emit was ignored (harvest read
    `doc_type`); both are now read.
  - A failing connector was swallowed by a bare `except`. Failures are now in
    `corpus.harvest_report` and raise a warning (`on_error="warn"|"raise"|"ignore"`);
    the documents a connector yielded before failing are kept, as before.
  - Newly registered: `us_treasury`, `mas`, `macro_blogs`, `bluesky`; and, via
    `QUERY_SOURCE_REGISTRY` + `source_kwargs`, `gdelt`, `google_news`, `reddit`,
    `hackernews`, `local_csv`. Unknown source names now raise instead of being
    dropped silently.
  - Harvested `doc_id`s now also hash the record's explicit title (or `id`), and
    records sharing a key but differing in text all get text-qualified ids, so
    the ids do not depend on feed order (a reordered `us_warn` feed no longer
    shows up as revisions). A key with a single text keeps its plain id, which is
    what lets the store flag revisions; if a second text later appears under that
    key, both records get new ids and the old row stays in the store.

- `kalman_filter` / `kalman_smoother` with `diffuse_states=[...]` (exact-diffuse initialisation) returned wrong filtered and smoothed states, covariances and log-likelihood whenever a diffuse state's loading was not 1. Four defects, each now checked against an exact batch posterior and the closed-form diffuse log-likelihood (2,400 random 3-state / 2-observable models agree to ≤4e-7 relative error, previously wrong in most of them):
  - The diffuse-step update of the finite covariance scaled `K0 K0'` by `F_* / F_inf` instead of `F_*` (Koopman and Durbin 2000; Durbin and Koopman 2012, §5.2). The two agree only when `F_inf = 1`, as in the local-level `Z = 1` examples and tests. A local level with `Z = 2` gave a first-period variance of 0.0625 instead of `H / Z² = 0.25`.
  - Correlated measurement errors (non-diagonal `H`) were ignored during the diffuse phase, which processes a period's observations one at a time using only `H[k, k]`. Each period is now rotated onto the eigenvectors of `H` first.
  - A fully missing period during the diffuse phase did not carry the diffuse part through the transition (`P_inf ← T P_inf T'`). This changed the log-likelihood for a stationary diffuse state and the filtered states when `T` moves the diffuse direction.
  - The test for a diffuse direction was an absolute `F_inf > 1e-12`. With small loadings, a genuine diffuse direction fell below it; with large ones, the rounding residual of a resolved `P_inf` passed it and triggered spurious diffuse updates, sometimes with non-finite output. `P_inf` is now carried in factored form `A A'`, with one column per diffuse direction not yet pinned down by data. A diffuse update removes one column exactly, so no residual is left in a resolved direction. The cut-off compares `A'z` with its own rounding bound `|A|'|z|`, so it follows the loadings' units and keeps genuine diffuse directions however small their scale (nearly collinear loadings, or a diffuse component shrunk by `T`). Directions that `T` annihilates are dropped by a numerical-rank test on `T A`, with each state scaled to its rounding bound `|T| |A|`. A direction that `T` only shrinks therefore stays diffuse however far below the others it falls; before, `T = diag(1, 1e-16)`, or `diag(1, 1e-4)` over four missing periods, dropped it, which moved `a_filt` by up to 0.46 and `loglik` by 37. Once no column is left, the standard multivariate recursion (which also stores `F` and `K`) takes over. From there `kalman_smoother` uses its Durbin–Koopman recursion. Before, a positive rounding residual in `P_inf` could keep every period on the exact-diffuse path, and with it the smoother on its RTS step: this happened for 43 of 200 random 3-state models over 20 periods.

  The diffuse-period log-likelihood term `-0.5 (log 2π + log F_inf)` is unchanged, but later periods' `F_*` depend on the corrected `P_*`. **`loglik` therefore changes whenever `F_inf ≠ 1`**. Results are unchanged (to rounding) when every diffuse step has `F_inf = 1` (e.g. a local level with `Z = 1`), `H` is diagonal and no period in the diffuse phase is fully missing. No other library code passes `diffuse_states`. Tests in `tests/test_state_space_coverage.py` (`TestExactDiffuseNonUnitLoadings`, `TestExactDiffuseEdgeCases`).
- `kalman_smoother` with `diffuse_states=[...]` returned wrong `a_smooth` and `P_smooth` in every period that ended with part of the diffuse prior still unresolved. It ran the Rauch–Tung–Striebel recursion there on `P_pred` / `P_filt`, which hold only the finite part `P_*` of the covariance while the diffuse phase lasts (the diffuse part `P_inf` was never returned). Those periods now follow the exact initial smoother of Durbin and Koopman (2012, §5.3), the `r⁽⁰⁾, r⁽¹⁾, N⁽⁰⁾, N⁽¹⁾, N⁽²⁾` recursions, run backwards over the filter's observation-by-observation steps, including its rotation onto the eigenvectors of a non-diagonal `H`. They start from the Durbin–Koopman recursion's `r` and `N` at the end of the diffuse phase, with the `1/κ` terms at zero. The periods after the diffuse phase were already exact and are unchanged.
  - Checked against the batch GLS posterior of `α_1..α_T`, with zero prior precision on the diffuse indices of `α_1`. Before the fix:
    - A local linear trend with level and slope both diffuse was off by 0.18 in `a_smooth` and 0.17 in `P_smooth` at t = 0.
    - An AR(0.5) diffuse state loaded with `Z = 1.5` and `y[0]` missing was off by 0.18 and 2.6 at t = 0.
    - With `T` swapping two states and `y[0]` missing, it was off by 0.041 and 1.09 over t = 0, 1.
  - All three now agree to ≤2e-15, as does a 3-state model with correlated `H` and a value missing inside the diffuse phase (≤2e-14 in `P_smooth`).
  - Over 2,898 random models (1–4 states, 1–3 observables, random diffuse subsets, a quarter of the values missing, diagonal or correlated `H`), the median relative error is 5e-14 and the 99th percentile 5e-8.
  - Ten models exceed 1e-6 against a 60-digit evaluation of the same posterior (worst 3e-2 in `P_smooth`, at most 1e-5 in `a_smooth`). In nine of them some observation resolves a diffuse direction while barely loading on it: `F_inf` is at most 2e-4 of `(|z|' sd)²`, where `sd` holds the standard deviations of the `P_inf` entering the period, against a median of 1 over all the models (the tenth, at 2e-6, has 1.5e-2). The backward pass then cancels terms of order `1/F_inf²`.

  Results are unchanged when the diffuse prior is fully resolved within the first period, as in a local level with `Z = 1` (`python -m puremacro.examples.exact_diffuse_kalman`), and without `diffuse_states` (bit-identical). Tests in `tests/test_state_space_coverage.py` (`TestExactDiffuseSmoother`).
- The exact-diffuse filter took a period's observations in the order given, so a diffuse step that barely loads the direction it resolves could come before an observation that loads it strongly. That step leaves a large `P_*` for the next observation to cancel, and the smoother's expansion in `1/κ` then cancels terms of order `1/F_inf²`. Results depended on the order of the observables. In the test model a row loads the last diffuse state with weight 1e-5 and comes first; filtering with the rows swapped moved `P_filt` by 8e-8, and `a_smooth` was 6e-7 off the GLS posterior.
  - Within each diffuse period the filter now takes first, among the observations that still carry diffuse information, the one with the largest `F_inf / F_*`. That ratio is free of the units of `y`, of the states and of the scale of the diffuse factor. The order does not change the exact result.
  - Over the 2,898 random models of the previous entry, models above 1e-6 fall from ten to five and the worst error from 3e-2 to 2e-3. Each of the five left has a weak diffuse step in every order of its observables (smallest `F_inf / F_*` between 2e-8 and 1e-4, the same in every order): its diffuse loadings are nearly collinear within a period.
  - Reversing the observables moves the log-likelihood by at most 5e-8 relative (2e-7 before).
  - Filter output is bit-identical for 2,238 of 3,000 random models and within 1.4e-12 for 99%.
  - Tests: `test_invariant_to_the_order_of_the_observables`, `test_weakly_loaded_observation_before_a_strong_one`.

### Documentation

- New guides, each with a Spanish twin and with code blocks that CI runs: `docs/dp.md` (declarative dynamic programming: VFI, EGM and DC-EGM, continuous time, Krusell-Smith, and what `dp` does not cover yet), `docs/micro_data.md` (the source registry, the ACS, CPS, SCF and ENIGH providers, design-based standard errors and the SCF-calibrated Aiyagari example) and `docs/text_analysis.md` (corpus storage and export, the tokenizer and the sparse document-term matrix). README, README.es and the site navigation link them. `docs/CREDENTIALS.md` now names the microdata providers as the `census` key's consumers.
- The JOSS paper (`paper/paper.md`) describes `puremacro.dp`, the survey microdata and the text tools, uses the SCF example as its worked case, and adds dolo to the state of the field. It stays within the 1,750-word limit (1,730 by `tests/test_paper.py`'s count).
- New guide `docs/local_llm.md` (Spanish twin `docs/es/local_llm.md`): what runs where, installation per platform (iPad, Mac, Windows, Linux, Colab), the model ladder with licences, the modes, shipping a completion cache, the environment variables, the iPad notes and `report()`. Its model-free code blocks run in CI. `docs/tablet.md` gains a section "Local models on the iPad"; README, README.es and the site navigation link the guide, and the README's local-model section now describes `puremacro.llm`.

- Course lesson T02_F (Gertler-Karadi 2011, English and Spanish) reports percent deviations from `to_frame(units="pct")`. It multiplied level deviations by 100 and labelled them %, so it printed capital at -28.66% and bank net worth at -67.88% on impact where the true figures are -5.06% and -49.15% (`docs/ADVISORY.md`, 2026-09-30). The scorecard, the policy table, the three figures, the figures quoted in the text and the lesson's own checks are corrected; the spread in annualised basis points and Q, whose steady state is 1, were already right. The lesson now installs `puremacro>=4.4,<5`, the first versions with `units="pct"`. `tests/test_notebooks/test_curso_t02f_units.py` pins the printed values and, under `-m slow`, re-runs the lesson.
- `docs/monetary_transmission.md` (English and Spanish) documents `MonetaryTransmissionSimulator` and the HANK vs. RANK browser lab, which used to share a page with the removed trade simulator. The page prints the simulator's own values, attributes the 60–80% indirect share to Kaplan, Moll and Violante (2018) and describes the lab as plain JavaScript (d3 and KaTeX from a CDN); recipe 1's shock is a 25 bp quarterly (100 bp annualized) hike.
- README, README.es, ARCHITECTURE.md, `docs/index.md`, `docs/VALIDATION.md` (110 cases in 15 subsystems) and the JOSS paper describe the library without the removed material. `docs/STRUCTURAL_VALIDATION_STATUS.md` points its MATLAB caveat at `tools/reference_validation/README.md`.

### Internal

- `tools/research_guard.py` and `tests/test_no_research_content.py`: a guard that scans the tracked tree and built sdists or wheels for material that does not belong in the public repository (generic forbidden directory prefixes, the SHA-256 digests of moved paths and of a private name list, and machine-specific paths such as a user's home directory), with the tests that pin its behaviour. The guard names no project; `python tools/research_guard.py --git` runs it locally.
- `playground/dist/`, a stale JupyterLite build, is no longer tracked; GitHub Pages rebuilds it.
- `pyproject.toml` and `MANIFEST.in` drop the removed packages, their data files and the `gpu` extra (its torch and `mlx` pins served only the removed solvers; the MLX engine of `puremacro.llm` comes with the `local-llm` extra, and the `accel`/`backend` and `cuda` extras are unchanged).
- The notebook integrity test restores matplotlib's `rcParams` after exercising `_nbstyle.apply_style()`, so `tests/test_dsge/test_diagnostics.py::test_check_unit_circle_plot` passes in any test order.
- `.gitignore` no longer lists LaTeX intermediates of a directory that is not part of the repository.
- `tools/release_check.py` reads a PEP 440 pre-release heading (`## 5.0.0a1`) from this file, so the version-sync gate compares `5.0.0a1` across the five version-bearing files instead of reporting `5.0.0` against `5.0.0a1`; `tests/test_release_check.py` pins every reader on a pre-release value. The deprecation-target tests for the `puremacro.lp.garch_utils` and `SigmaObject` shims compare `packaging` versions, so their 5.0.0 removal stays in the future of 5.0.0a1.

## Releases before 5.0

The complete changelog of earlier releases is not part of the public repository. Development before 0.92.0 (2026-07-20), the first public release, was private.

- **4.8.1** (2026-10-11) — Cross-platform cartridge verification (NPZ creator-OS metadata no longer causes false checksum mismatches), shipping the cross-country panel builders, portable `DataFrame.attrs` provenance and v2 cartridges prepared for 4.7.0 and 4.8.0.
- **4.8.0** (2026-10-10; not on PyPI) — Portable panel provenance: `DataFrame.attrs` survive storage and cartridge verification. Legacy v1 cartridge verification failed on the Windows CI targets and the release workflow blocked the upload; 4.8.1 carries the correction.
- **4.7.0** (2026-10-07; not on PyPI) — Cross-country macro panels: ten one-call panel builders for the World Bank (WDI), the OECD (annual and quarterly national accounts, short-term indicators, labour force and vacancies), Eurostat, the IMF data portal, the BIS, ECB/FRED rates and yields, ILOSTAT, the Penn World Table and the Maddison Project, through urllib with an on-disk cache and one `(code, date)` contract; `splice_sources`; and repairs to the BIS, Eurostat, ILOSTAT and OECD-LFS readers.
- **4.6.0** (2026-10-04) — The validation gallery runs inside Pyodide, the Smets–Wouters Table 2 (training-sample) marginal-likelihood computation is implemented and checked against Dynare 8, and the opt-in slow, reference and replication tests gate every release.
- **4.5.0** (2026-10-03) — Honest convergence and corrected numbers: the wrong-number and false-success known issues of 4.4.0, each checked against an independent reference.
- **4.4.0** (2026-10-02) — Empirical-to-structural estimation (`puremacro.structural`: `MomentTargets`, `fit_structural`, canonical LP designs with joint HAC covariance), independent research benchmarks, a matrix-free stacked Newton-Krylov solver for perfect-foresight transitions (`dsge.stacked_newton`), and the verified fixes of the 30 September library review.
- **4.3.0** (2026-09-20) — Audited structural solvers: `docs/STRUCTURAL_VALIDATION_STATUS.md` states each surface's acceptance contract, evidence and limits, with five models checked against live Dynare 7.0 at orders two and three.
- **4.2.0** (2026-09-18) — Dual-theme grayscale card styling for every notebook (`_nbstyle.py`, synchronized between the showcase and course trees) and a polish pass over the notebook corpus.
- **4.1.1** (2026-09-17) — Restores the fallback exception handling that 4.1.0's explicit exception tuples had dropped across 142 files.
- **4.1.0** (2026-09-17; not on PyPI) — Latin America real-time nowcasting with the Bańbura–Modugno news decomposition, interactive Double ML (IRM and DML-IV), the HANK vs. RANK monetary transmission simulator with its browser lab, showcase notebooks 59 and 60, and three wrong numbers fixed (HP-filtered theoretical moments, LP-IV standard errors, stationary distributions of nearly decomposable chains).
- **4.0.1** (2026-09-16) — An attribution notice for the third-party data that 4.0.0 had started redistributing; no code change.
- **4.0.0** (2026-09-16) — MATLAB removed from the reproduction path: every documented result reproduces with Python and the installed package alone, and the `matlab/` companion toolbox is gone (a major release because public API was removed).
- **3.4.0** (2026-09-15; not on PyPI) — `.to_typst()` export parity across result objects, implicit continuous-time HJB and adjoint KFE solvers (`vfi.hjb_achdou`), hardened multi-constraint OccBin, Double/Debiased Machine Learning (`causal.dml`), and Latin American real-time connectors.
- **3.3.0** (2026-09-13) — Continuous dynamic programming (Chebyshev collocation, FEM Galerkin, shape-preserving splines, Smolyak grids, DC-EGM), Deep Macro PINNs, quantitative spatial general equilibrium (Allen–Arkolakis 2014), and `pyarrow`/`openpyxl` moved to the `io` extra so the base install resolves inside Pyodide.
- **3.2.1** (2026-09-11) — Documentation overhaul and the live MkDocs site on GitHub Pages; PyPI metadata aligned.
- **3.2.0** (2026-09-11) — Applied macroeconomist showcase suite (notebooks 47–50) and the global climate, energy, commodity and financial data ecosystem with modular panel builders.
- **3.1.0** (2026-09-10) — Optimal policy under discretion and commitment, DSGE-VAR, news shocks, nonlinear particle filtering and Markov-switching DSGE; the Dynare macro processor, live IRF parameter sliders and rank identification criteria.
- **3.0.0** (2026-09-09; not on PyPI) — Exact analytic likelihood gradients, pure-Python HMC/NUTS Bayesian estimation, and the heterogeneous-agent (HANK) sequence-space bridge.
- **2.9.0** (2026-09-09) — Dynare parity, Tier 3: the `stoch_simul` filtering and simulation surface, extended path (Fair–Taylor 1983), forecasting and shock decompositions, the parity dashboard and CLI.
- **2.8.0** (2026-09-08) — Dynare parity, Tier 2: order-3 perturbation and pruning, deterministic transitions and a semismooth Newton MCP solver, multi-constraint OccBin with a piecewise Kalman filter, SMC and particle filtering, nonlinear Ramsey policy and BGP detrending.
- **2.7.0** (2026-09-08) — Dynare parity, Tier 0: a native macro preprocessor, recursive-descent AST parser, symbolic differentiation with common-subexpression elimination and a fast Sylvester solver replace the regular-expression front end.
- **2.6.0** (2026-09-07) — Two tracks: a Dynare `.mod` file becomes estimable (posterior, diagnostics, robust steady state and policy regimes), and native regression and inference replace `statsmodels` for the calls an applied notebook makes.
- **2.5.0** (2026-09-06) — Spatial econometrics phases 2–4 (spatial models, panels and local projections, spillover-robust DiD), the wavelet package split, `simex_ols` and runtime helpers; `wavelet_coherence` now discards boundary-contaminated coefficients by default.
- **2.4.0** (2026-09-05) — `puremacro.spatial`, phase 1: spatial weights, Moran's I and Geary's C, Conley and space-time HAC, Conley errors for panel local projections, and shift-share IV with Adão–Kolesár–Morales errors.
- **2.3.1** (2026-09-05) — Correctness release after a full audit of 2.3.0: the DSGE engine solves lead/lag systems, decision-rule control rows are aligned, Blanchard–Kahn violations raise, and the Gertler–Karadi responses are the documented ones.
- **2.3.0** (2026-09-05; not on PyPI) — Narrative sign restrictions, honest DiD sensitivity bounds, smooth local projections, nonlinear sequence-space HANK transitions, the Gertler–Karadi (2011) banking-frictions DSGE and BVAR with stochastic volatility, each with a bilingual guide.
- **2.2.0** (2026-09-05) — The `puremacro-dynare` command-line tool, the sequence-space Fake News algorithm and targeted transfer simulations, and the frontier Dynare showcase notebooks (41, 42).
- **2.1.0** (2026-09-04) — FEVD and historical shock decomposition, OccBin occasionally binding constraints, deterministic perfect-foresight simulation and the Bayesian DSGE estimation pipeline.
- **2.0.1** (2026-09-04) — Packaging and PyPI release update for 2.0.
- **2.0.0** (2026-09-04) — A unified result architecture (`LPResult` and `.plot()`/`.to_latex()`/`.to_typst()`/`.to_markdown()` on every result object), standardized estimator signatures (`lags`, `horizon`, `ci`), the Dynare-compatible solver with second-order pruning, and full type completeness.
- **1.10.0** (2026-09-03) — Three estimator fixes affecting every earlier release: `dols` omitted the contemporaneous term, `fm_ols` dropped the lag-0 block of the long-run covariance, and `kleibergen_paap_f` was `n²` too large.
- **1.9.0** (2026-09-02) — `ana_by_activity` (annual value added and labour input by ISIC activity, with `chain_volume` for additive volumes), the ISIC breakdown of the quarterly labour block, and the seven-estimator fix that reached every release from 0.92.0 to 1.8.0.
- **1.8.0** (2026-08-23) — The longest quarterly national accounts panel the sources support (Spain to 1970, Japan to 1955), spliced onto the OECD spine with the evidence for every join reported.
- **1.7.0** (2026-08-23) — Real-time data: an accessor that returns the archive, six vintage providers behind one panel, the news-vs-noise test as a first-class estimator; cross-country revision work grows from 2 to 34 usable countries.
- **1.6.0** (2026-08-23) — The capital stock the production functions assumed, a panel that imports without a network stack, and two silent data defects fixed (one variable carrying two scales, five countries publishing the wrong kind of volume).
- **1.5.0** (2026-08-22) — Two hours series wrong by an order of magnitude, a labour fetch that no longer drags the national accounts behind it, and the retirement of a route that reached only a third of the block.
- **1.4.0** (2026-08-21) — The labour input the quarterly national accounts measure, which `qna_panel` could not reach.
- **1.3.2** (2026-08-20) — A DSGE solver that no longer depends on the BLAS, an Aiyagari routine that solves, a suite that passes on Windows, and the worked national-accounts example.
- **1.3.1** (2026-08-20) — The `requests`-free fetch path that 1.3.0 was tagged one commit too early to include, and a cartridge path that survives pandas 3.
- **1.3.0** (2026-08-20) — All three measurements of GDP in one panel, availability-driven country discovery, one price reference year across countries, and the expenditure, output and income identities scored inside their own flows.
- **1.2.0** (2026-08-19) — Capability detection, browser networking, portable data cartridges, resumable estimation and a DSGE model DSL, plus a corrected Klein policy function.
- **1.1.0** (2026-08-16) — Quarterly national accounts historical vintages, Mankiw–Shapiro news-vs-noise testing, and multilingual narrative harvesting across 50+ institutional sources.
- **1.0.0** (2026-08-15) — GARCH-MIDAS volatility, business-cycle bandpass filters and Beveridge–Nelson decomposition, weak-IV robust Anderson–Rubin sets for LP-IV, panel LP block bootstrap with sup-t bands, a 73-case validation gallery across 13 subsystems, and the Rosetta Stone syntax cheatsheet.
- **0.96.0** (2026-08-08; not on PyPI) — Six-package base install (`requests` and `pyarrow` promoted out of the extras), a local-install, Spanish-only course companion, sup-t simultaneous IRF bands, the Galí (1999) and Kilian (2009) replications, and the district-level Beige Book uncertainty index.
- **0.95.0** (2026-07-24) — Published to PyPI without a changelog entry of its own; the work since 0.92.0 is recorded under 0.96.0.
- **0.94.0** (2026-07-24) — Published to PyPI without a changelog entry of its own; see 0.96.0.
- **0.93.0** (2026-07-24) — Published to PyPI without a changelog entry of its own; see 0.96.0.
- **0.92.0** (2026-07-20) — First public release (the version had been cut privately on 2026-05-30): free local-LLM backends for narrative scoring (`score_llm` and `llm_prob_kernel` run at $0 locally through MLX, llama.cpp or an Ollama server), on top of the estimators, data layer and `puremacro.vfi` built during the private period.
