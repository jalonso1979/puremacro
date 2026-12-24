> 🇬🇧 English · 🇪🇸 [Español](es/ADVISORY.md)

# Correctness advisories

A correctness advisory is issued when a released version of puremacro
returned a **wrong number** — not a crash, not a missing feature, but an
answer that looked well-formed and was not. The distinction matters
because a crash is self-reporting and a wrong number is not: it goes into
a table, a figure, a referee report.

Each advisory names the affected versions, the exact condition under
which the error **vanishes** (so you can rule your own run in or out
without re-running it), and what to do.

---

## 2026-12-22 — Corrections across DSGE, dynamic programming, VAR, local projections and finance, fixed in the next release after 7.1.1, versions up to 7.1.1

**Fixed in the next release after 7.1.1** (see `CHANGELOG.md` for the full list, the
changed defaults and how to recover each earlier computation).
The tables name the functions that returned a wrong number, or an interval that did
not have its stated meaning, together with the condition that triggered it and the
condition under which an earlier result stands. The letters (a), (b) and (c) refer to
the same case across the columns of a row. The sizes of the errors come from test
models and simulations, and will differ in other models. A row that gives no first
version applies to versions up to 7.1.1.

If you use only a few functions, search this page for their names. A result whose
function is not listed, or that meets the condition in the third column, does not
need to be recomputed because of this advisory.

### DSGE solution and moments

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve(order=2)`, `solve(order=3)`, `solve_dynare_2nd_order`, `solve_dynare_3rd_order` and everything computed from them | Variables measured in very different units that belong to the same oscillating (complex-root) block, for example debt in millions and an interest rate. Curvature terms and risk-corrected means were wrong from a ratio of units of about 1e3 at order 3 and 1e4 at order 2. | First-order solutions, and models whose variables have similar magnitudes. | Solve again. To check a result on an older version, rescale the variables to similar magnitudes and compare. |
| `load_mod` and `build_dynare`: levels in very large units | A lag that enters through a ratio, such as `Y/Y(-1)`, was ignored once the level exceeded about 1e10, and from about 1e7 when growth has a small coefficient in its equation. | Levels below about one million. | Recompute the responses and moments of growth rates in models with levels in currency units or persons. The news, OccBin and Ramsey solvers do not use the new scaling. |
| Numerical steady states: `steady()`, `read_mod(...).steady()`, `find_steady_state`, `load_mod` on a file without a `steady_state_model` block, `build(..., guess=...)`, `build_dynare(..., guess=...)`, and a `steady_state_model` block or `steady_state=` value that is wrong | An equation whose terms are tiny, such as an Euler equation in `c^(-gamma)`, passed an absolute tolerance at the wrong capital stock. The terms are tiny when levels are in large units, and also at levels of order ten when risk aversion is high: `c^(-gamma)` is 1e-12 at a consumption of 48 with gamma 7. In a growth model with a starting guess up to 30% off, `read_mod(...).steady()` was wrong without a message in most runs with capital above about 1e6 at gamma 2 and 1e4 at gamma 4, and with output near 1e9 at gamma 1. With marginal utility written as a variable of the model and a consumption of 48, it was wrong in 2 of 150 runs at gamma 7 and in all 150 at gamma 10, with capital up to 8 times its value. The size at which this started depends on the function: `find_steady_state` was wrong in up to 4% of runs at a marginal utility of 0.001, with capital up to 29% off; `steady()`, `load_mod` and `build_dynare` by about 0.1% at 1e-4 and by more than 1% from about 3e-6; `read_mod(...).steady()` from about 1e-8; `build`, which stopped with an error in most runs below 1e-4, from about 1e-9. | At the steady state the smallest term of the equations, usually marginal utility `c^(-gamma)`, is above about 0.01. Or the steady state comes from exact formulas. | Compute the steady state again. Every function that finds or checks a steady state now judges each equation by the size of its own terms, and an error or a warning says so when one does not hold. |
| Orders 2 and 3 through `.mod` commands, `LinearModel.stoch_simul` or `LinearModel.solve` | Models in which a lag enters only nonlinearly, such as `z*w(-1)` or `v(-1)^2`. The term was dropped and its means, variances and responses were zero. | Every lagged variable also has a nonzero first derivative at the steady state, or the model was solved directly with `load_mod(order=2)` or `build_dynare(order=2)`. | Run again and compare the states of the solution with the variables that appear with `(-1)`. |
| `load_mod`, `build_dynare` and `NonlinearModel.solve` with an explicit `states=` list | A lagged variable left out of the list lost its persistence, with no message. | `states=` was not passed, or it named every variable that enters with a lag. | Drop `states=` or complete the list. The call now names the missing variables in a warning. |
| Second- and third-order solutions of files with nonlinear leads of two or more periods | The file also runs a perfect-foresight or `simul` command. The conditional variance of the joint payoff was dropped, so means and risk terms were wrong. The correction in 7.1.1 did not reach these files. | The file has no deterministic command, has no nonlinear lead beyond `(+1)`, or is solved at order 1. | Run the stochastic part again. Deterministic paths do not change. |
| `theoretical_moments()`, `ergodic_moments()` and the moment tables of `stoch_simul` | States in very different units: third-order tables from a ratio of about 1e3, second-order tables with `pruning=True` from about 1e5, and first-order tables of models with ten or more states whose units span about 1e12. | States have similar magnitudes, for example log deviations. Decision rules and simulations did not have this defect. | Recompute the tables. On an older version, compare them with a long `simulate()` run. |
| `theoretical_moments()`, `stoch_simul`, `ergodic_moments()` and unconditional losses of policy rules (`lq_commitment`, `discretionary_policy`); the start of the filter in `estimate_dsge`, the smoother and the particle filters | Models in which two states always move together and the rule has large coefficients that offset each other, for example a stock of land and its value as collateral. With coefficients of about 700 the variance was wrong in the fourth digit, or in the third with a root of 0.98; with 7,000 it could be half its value, and with 70,000 it was close to zero or negative. With coefficients below 100 it was still wrong, by up to 20%, when one root was above 0.999. In the model of Kiyotaki and Moore (1997) the variance of the multiplier was 50.5 instead of 81.7, and its mean at order 2 was -150.5 instead of 0.28. SciPy printed "An ill-conditioned matrix detected" only in some of these cases. | The coefficients in `decision_rules()` are below about 100, at most one root of the solution is above about 0.9 in modulus and none is above about 0.999 (`check()` lists the roots). First-order decision rules and impulse responses did not have this defect. | Compute the moments, the losses or the estimation again. On an older version, compare the variances with a long `simulate()` run. Means at order 2 can still be wrong, and a warning now gives the size of the error. Likelihoods are still inaccurate with coefficients above about 10,000: write the model with only one of the two states before you estimate it. |
| Third-order solutions of `load_mod(order=3)`, `build_dynare(order=3)`, `solve(order=3)`, `solve_third_order()` and `solve_dynare_3rd_order`, with their `decision_rules()`, `irf`, `girf` and `simulate` | The same models: two states always move together and the rule has large coefficients that offset each other. The third-order terms were wrong without a message: in the fourth digit with coefficients of about 3,000, by 0.5% with 20,000 and by 4% with 40,000. In the model of Kiyotaki and Moore (1997), with coefficients of 900,000, the third derivative of land with respect to the shock was 5.7e15 instead of 1.1e12. The first- and second-order terms were right. | The coefficients in `decision_rules()` are below about 1,000; the third-order terms are then right to six digits. | Solve the model again. The terms are computed as before, but a warning now gives the size of their error, measured by solving the model again with the steady state and the derivatives of the equations moved in their last digit. If it appears, do not use third-order responses or simulations of that model: write it with only one of the two states. |
| `check()` (`dsge.check` and the method of a solved model) | Models solved with `strict=False` in which the number of explosive roots is right but the rank condition fails, for example a policy rule that is too weak together with an explosive shock process. The table said "unique stable equilibrium" although there was no stable solution, or there were several. | The model was solved with the default `strict=True`, which refuses these models, or `model.is_determinate`, which reads the solver, is true. | Run `check()` again. Dynare reports the same models with "The rank condition is NOT verified". |
| `bayesian_irf()`, `prior_predictive()`, `check()` and `interactive_irf()` on a model solved with `qz_criterium=` | A root between one and the value you passed. These functions used their own threshold, so they counted the root as explosive and left out the draws that had it. In one test `determinacy_rate` of `bayesian_irf()` was 0.33 instead of 1, and `check()` said that the model has no stable solution. | `qz_criterium=` was not passed to `load_mod`, `build_dynare` or `solve`. | Run again. These functions now use the threshold of the model. |
| `model.solution.residual` of a model from `load_mod` or `build_dynare`, and `diagnose_perturbation()` | The first was always 0.0, whatever the accuracy of the solution. The residuals of the second changed with the units of the model. | You did not use these numbers to judge a solution. | Read them again. |
| `gensys()` | (a) A shock that drives an explosive root while the expectation errors do not reach it: `eu` could be `(1, 1)`, with coefficients of about 1e16. (b) Variables in very different units, with each equation in the units of its variable. In units about 1e6 apart a coefficient could be half its value although `eu` was `(1, 1)`: 0.5 instead of 1 in `x = 0.5*x(+1) + 0.4*z(+1) + e`, `z = 0.3*x(+1) + 0.5*z(+1) + e`. With units of 1e3 and 1e-3 the same model, which has one stable solution, was reported as `(1, 0)`. | (a) The entries of `G` and `Impact` have ordinary sizes. (b) Variables of similar magnitude. `klein_solve`, `build` and `load_mod` do not use `gensys()`. | Solve again. `eu = (0, 0)` now means that no stable solution exists, as long as the units are at most about 1e5 times larger or smaller than comparable ones. |
| `ergodic_mean()`, `stochastic_steady_state()`, `risk_decomposition()` and `theoretical_moments(fevd_horizons=...)` with finite horizons, on second- and third-order solutions | Models with a unit root, such as random-walk technology or a price level. Levels showed means and variances of order 1e13 to 1e15, and the means of growth rates could be wrong (0.036 instead of 0.625 in one example). | All roots of the first-order transition lie inside the unit circle. | Discard risk-adjusted means computed earlier for models with a unit root. Levels are now NaN, and growth rates and constant ratios are exact. Write trending variables in logs: the log difference of a variable approximated in levels is not stationary beyond first order. |
| `theoretical_moments().correlation`, the same table of `stoch_simul`, and the correlations, skewness and kurtosis of `stoch_simul(periods=...)` | Variables that are constant in the model. Their correlations came from rounding noise. (a) A ratio whose terms cancel, such as the labor share with Cobb-Douglas technology, on second-order solutions: 0.95 with output in one example. Also a variable built from such a constant, like the squared gap between that ratio and its value, or that gap times another variable, with `pruning=True`: 0.02 with output and 0.13 with capital in two examples. (b) A process whose shock has `stderr 0` while other shocks are active: any value up to 1, in most calibrations of a small New Keynesian model at order 2, in about half of them at order 1 with `hp_filter` or `bandpass_filter`, and in a few at orders 1 and 3 without a filter. (c) The simulated sample of such a variable: its skewness and kurtosis were rounding noise at every order, and at order 1 the correlation of the labor share with output was 1.0 in one example. | The variable moves. A constant shows a standard deviation of about 1e-16 or less; the gap between two variables that are always equal can show 1e-8 of their standard deviation. | Ignore correlations, skewness and kurtosis of such variables. They are now NaN at every order and with filters, and the standard deviation of a variable that no shock reaches is exactly zero. |
| Variance decompositions of a variable that does not move: `fevd`, `fevd_result`, `compute_fevd` and the tables of `theoretical_moments()` and `stoch_simul` | Rounding error was reported as variance shares. (a) Only zero-variance shocks can move the variable: 0 and 100%. (b) A ratio whose terms cancel, such as the labor share with Cobb-Douglas technology: 99.9 and 0.1% in one example. | The variable moves: its standard deviation is not about 1e-16 or less. | Read those rows as undefined. They are now NaN. |
| `girf()`, `irf()` and `stoch_simul(order=3).irfs` on third-order solutions | Responses after the impact period of variables that move mainly at third order, such as risk or term premia. They were understated, by up to about 60% in the examples examined. | First- and second-order responses, and the impact period at any order. | Recompute. `future_shocks="zero"` in `girf()` or `irf()` reproduces the earlier numbers. Dynare defines third-order responses differently and matches neither version. |
| `stoch_simul` with `hp_filter` or `bandpass_filter` at order 2 or 3 | Theoretical and simulated moments were not filtered. This includes a `stoch_simul(hp_filter=1600);` command in a `.mod` file run with `ordered=True`, whose omitted order is 2. `simul_replic` was also ignored. | `order=1`, or no filter was requested. | Recompute with `order=1`, or with `periods` above zero for filtered simulated moments. In one RBC example the unfiltered standard deviation of output was 1.96 times the filtered one. |
| First-order `theoretical_moments(hp_filter=...)`, `theoretical_moments(bandpass_filter=...)` and `stoch_simul` with these options | Models with persistent complex roots. HP and band-pass errors could have either sign. For a 20-quarter cycle the HP variance was too low by 0.8% at modulus 0.98, 12% at 0.99, 40% at 0.995 and 73% at 0.998. For an 8-quarter cycle it was 28% too high at 0.99. | No complex root has a modulus above about 0.97. The Smets-Wouters model is not affected. | Recompute filtered moments, in particular if they were matched to data. |
| Variance decomposition returned with `hp_filter` or `bandpass_filter` | The `Infinity` row split the unfiltered variance. | The model has one shock, or no filter was used. | Recompute the table. The dominant shock can change. |
| Files without a declared shock variance: the commands `stoch_simul`, `calib_smoother` and `shock_decomposition`, and moments, filters or orders 2 and 3 in Python | Every shock had a standard deviation of 1 without notice, so means, variances and risk corrections had an arbitrary scale. | The file declares variances, or `sigma=` or `shock_cov=` was passed. First-order responses from `irf()` do not change. | Declare the variances. To keep unit variances, pass `shock_cov=np.eye(n)` or `sigma=1.0`. |
| `sigma=` given to `fevd`, `fevd_result`, `theoretical_moments`, `stoch_simul`, `shock_decomposition` or `execute_mod_commands` | (a) A mapping that names only some shocks: the others got a standard deviation of 1 instead of their declared value. (b) `calib_smoother` run by `execute_mod_commands(sigma=...)` with its default `ordered=False`: `sigma=` was ignored, while `shock_decomposition` in the same call used it. | (a) The mapping named every shock, or `sigma` was a number or omitted. (b) `sigma=` was not passed, or `ordered=True` was used. | Run again. To change one size and keep a declared correlation, pass the full covariance with `shock_cov=`: with `sigma=` the shocks are uncorrelated, before and after this correction. |
| Parameter values read from `.mod` files (`load_mod`, `read_mod`, `pm.load`) | (a) A parameter derived from another one that is reassigned later used the later value, shock variances used the values at the end of the file, and an assignment that could not be evaluated was dropped without notice. (b) A misspelled name in `params=` was ignored and the baseline was returned. | (a) Each parameter is assigned once, in dependency order. (b) Every name in `params=` is a parameter of the model. | Check files that assign a parameter twice, and compare the parameters and the shock covariance with `M_.params` and `M_.Sigma_e` in Dynare. Unknown names now raise an error. |
| `load_mod`, `read_mod`, `load_hank_mod`, `pm.load` and everything computed from the model, on a file whose `steady_state_model` block assigns a parameter | A block that computes a parameter to reach a target, as in `chi = (1-al)*y/n^2/c;` so that hours are one third. The equations and the `shocks` block used the value declared above the model, without a message. In one growth model hours were 0.989 instead of 0.333, and the standard deviation of output was 0.0131 instead of 0.0044. The levels can hide the error: with a policy coefficient of 2 in the block and 1.5 declared, inflation responded on impact by 1.00 instead of 0.67. | Every name on the left-hand side of the block is a variable or a helper, not a name of the `parameters` statement. Otherwise, the declared value is exactly the one the block computes, and no parameter was changed afterwards or estimated. | Run again. The parameter now has the value of the block at every set of parameters, as in Dynare. To change it, change the parameters it is computed from: `load_mod`, `read_mod`, `load_hank_mod`, `solve`, `steady`, `find_steady_state`, the estimation and the functions that vary parameters, such as `osr` and `bayesian_irf`, raise an error if you give the parameter itself a value. |
| `.mod` files with an `observation_trends` block, read with `load_mod` or `read_mod` | The block was skipped without a message, so `estimate`, `smoother`, `forecast` and the shock decomposition used no trend. A parameter that only the block uses kept its prior as its posterior. | The file has no such block, or you passed `observation_trends=`. | Pass the `observation_trends=` that the warning now gives, and run again. Its trend is zero in the first row of the data; the one of Dynare is one slope there. |
| `.mod` files in which `varexo` and its names do not end with `;`, read with `load_mod` or `read_mod` | The statement that follows, on the same line or on the next, was read as more shocks. With `parameters` or an assignment such as `rho = 0.9;` there, those parameters became shocks equal to zero and the responses were wrong; a warning listed them as shocks without a variance. | `model.shocks` lists only the shocks of the model. | Add the `;` and run again. The file now stops with an error that gives the line. |
| `solve(shock_cov=...)` on a model that is already solved, with `order=1` or without `order` | Always. `load_mod`, `build_dynare` and `build` return a solved model, so the first call was affected too. So was a call on the result of an earlier `solve()`, such as `read_mod(path).solve().solve(shock_cov=...)`. The new covariance was ignored without a message, so moments, variance shares and simulations used the declared one. In one example a variance was 5.3 instead of 21.1. | The covariance was passed to `load_mod` or `build_dynare`; or `solve` was called on the object that `read_mod` or `pm.load` returned, not on the result of an earlier `solve()`; or the call also passed `params=`; or the order was 2 or 3. | Run again. |

### Nonlinear paths and occasionally binding constraints

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| Bounds passed without their equation: `solve_perfect_foresight`, `simulate_surprise_shocks`, `extended_path`, `solve_transition`, `solve_announced_path` | `mcp_bounds` without `mcp_equations` or tags. The relaxed equation depended on the order of the variables, so a lower bound on the interest rate could relax the IS curve, and a borrowing limit the budget constraint. The path converged and its diagnostics were clean. | The result has `converged` equal to `True`, and the equation was tagged and read with `mcp=True`, `mcp_equations` was passed, or the position of the variable happened to match the right equation. Without convergence the path was wrong even with tags, above all in `simulate_surprise_shocks` and with a `y_init` away from the steady state. | Solve again with the tag or with `mcp_equations`; the error lists the candidate rows. In one New Keynesian example output at date 1 was -0.0007 instead of -0.252. |
| `mcp=True` with nothing to enforce: `solve_perfect_foresight`, `extended_path`, `simulate_surprise_shocks` | Models without `[mcp]` tags and without bounds, and every `extended_path` call that relied on tags. The unconstrained path was returned as a constrained one. | Bounds were passed, or `solve_transition` was used. | Look at `binding_periods` in saved results: an empty dictionary means that no bound was enforced. Solve again with tags or bounds. |
| `simulate_surprise_shocks` with `baseline_shocks`, or on a model from `load_mod` with a nonzero exogenous level in `initval` | Every plan ended at the declared steady state instead of the one for the last row of the baseline. The error is large with short plans (consumption 0.512 instead of 0.582 at date 1 with 10 dates) and small with 100 dates. The models from `load_mod` also started from the steady state at zero. | No baseline was passed and exogenous variables rest at zero, `y_ss` and `y_init` were passed, or the declared steady state holds at the last row of the baseline. | Run again without `y_ss`, or pass `y_ss` from `model.steady(exo_values=...)`. |
| Shock arrays in `solve_perfect_foresight` | Arrays with exactly `periods+2` rows: the first and last rows were dropped, so a shock at date 1 disappeared and the others moved one date earlier. Without `periods`, arrays of 102 rows had the same problem and longer arrays were cut to 100 dates. | The array had exactly `periods` rows, or two boundary rows by design. | Pass one row per date, with row 0 for date 1, and run again. `solve_stacked_newton_krylov` keeps its documented trimming. |
| Labelled shocks and states: path solvers, `LinearModel.simulate`, pruned simulations, shock decomposition, OccBin solvers, `shock_sequence` in the differentiable OccBin likelihood, and `shock_tail` in `solve_transition` | A DataFrame or Series whose labels are not in declaration order: the values went to another shock or state. Unknown shock names in `LinearModel.simulate_surprise_shocks`, in the `sigma` mapping of `extended_path` or in `BlockDAG.impulse_responses` were skipped. | Labels followed the declared order, or plain arrays in that order were used. | Compare the column order with `model.shocks`, and the order of a labelled state with `model.states`. Run again if they differ. |
| `extended_path` | (a) More shock rows than `periods + burn`: the last dates were returned, labelled 1, 2, 3 and so on. (b) No declared steady state, or an exogenous variable whose level at rest is not zero: zero was used as the steady state, or every plan expected that level to fall to zero after the current date. (c) Any `order` other than 0 was accepted and changed nothing. | (a) Exactly `periods` or `periods + burn` rows, or shocks drawn internally. (b) `y_ss` was passed, or the model has a `steady_state_model` block or came from `load_mod` and its exogenous variables rest at zero. | Run again. Write an exogenous level as a parameter plus an innovation. Describe results obtained with (c) as certainty-equivalent. |
| `SimpleBlock` and `BlockDAG`: linear responses | Blocks with more than `max_lag` lags or `max_lead` leads (2 by default), for example a four-quarter average. The extra terms were missing from the Jacobian and from every general-equilibrium response. | No block used more than two lags or leads, or `max_lag` and `max_lead` covered them. | Recompute impulse responses, moving-average matrices and likelihoods that use such blocks. |
| `BlockDAG.solve_nonlinear_transition` and `solve_hank_nonlinear_transition` with a `SolvedBlock` | The variables of the solved block stayed at their linear response while the result reported convergence. | The graph has no `SolvedBlock`. | Run nonlinear transitions of graphs with solved blocks again. |
| `solve_hank_nonlinear_transition` | (a) A supplied `BlockDAG` with an exogenous variable whose steady state is not zero, such as productivity equal to 1: the nonlinear path used the deviation as if it were the level. (b) A plain shock sequence with the default `shock_var='r'` on a model in which `r` is not exogenous, the built-in demonstration included: the shock was dropped and the path was flat. | (a) Every exogenous variable is zero at rest; `linear_paths` was right. (b) `shocks` was a mapping with an exogenous name, or `shock_var` named one. | Run again. In (b) pass a mapping or name the variable in `shock_var`. |
| `decompose_news` | Shares read as the importance of news. Every component had unit variance, so the shares followed from `max_lead`. | The shares were read as the propagation of innovations of equal size. `news_irf` is not affected. | Pass `news_std` with estimated standard deviations. |
| Occasionally binding constraints whose variable is a notional rate that the constrained model replaces, such as `i_notional < -i_ss` with `i` held at the floor: `solve_occbin`, `solve_pruned_occbin`, `solve_multiconstraint_occbin`, `solve_nonlinear_occbin`, `solve_differentiable_occbin` | The constraint was released as soon as it bound, so the rate went below its floor or the spell was too short. The result had `converged=False`, except in `solve_differentiable_occbin`, which reported `converged=True`: in 26 New Keynesian examples its output at date 1 was off by 1% at the median and 5% at most, and the rate went up to 0.18 below a floor of -1. In one example `solve_multiconstraint_occbin` gave a fall in output of 2.21 at date 1 instead of 3.13. `solve_occbin` and `solve_pruned_occbin` were right in some models and wrong in others with interest-rate smoothing, habits or indexation: in one of them output fell by 5.21 instead of 5.93 and the rate went below its floor. | The constraint was on the rate itself. A result of the first four functions also stands if it had `converged=True`; one of `solve_differentiable_occbin` does not. | Solve again. A constraint on the notional rate now gives the same path as one on the rate. |
| `solve_nonlinear_occbin` with `order=2` or `order=3` and shocks after the first date | On a path that never reaches the bound, the later shocks came as surprises. `solve_occbin`, and `solve_nonlinear_occbin` itself when the bound is reached, take them as known at date 1. In one example the path was off by up to 0.013, against 0.0002 for `solve_occbin`. | All the shocks are at date 1, the constraint binds at some date, or `order=1`. | Solve again. In a nonlinear model the curvature is still approximate when there are later shocks, and a warning says so; `solve_perfect_foresight` with `mcp_bounds` gives the exact path. |
| `solve_differentiable_occbin` with a constraint that still binds at the last date | The path assumes that the constraint stops binding right after `horizon`, and `converged` was `True` all the same. | The last element of `weights` is below 0.5, and the constraint was on the rate itself, not on a notional rate. | Solve again with a longer `horizon`. `converged` is now `False` in this case. |
| `solve_occbin`, `solve_pruned_occbin`, `solve_multiconstraint_occbin`, `solve_differentiable_occbin`, `solve_nonlinear_occbin` and `piecewise_kalman_filter` with a constrained model that is nonlinear and has a steady state of its own | The constrained equations were linearised at that steady state and not at the one of the reference model. The path converged without a message. In one example output at date 1 was -0.473 instead of -0.444. | The constrained model is linear in its variables, or its steady state is the one of the reference model. | Solve again. |
| `OccBinConstraint` with a threshold in levels, for example `threshold=0` for a floor at zero | Thresholds are deviations from the steady state, so 0 means that the constraint binds whenever the rate is below its steady state. No message said so, and the guide to estimation with a zero lower bound suggested a level. | The threshold was `-i_ss`, or the steady state of the variable is zero. | Solve or estimate again with the threshold as a deviation. A warning now gives both numbers when the threshold is not the value at which the constrained model holds the variable. |
| `solve_perfect_foresight` after a permanent change | Shocks that keep a new value until the last date, without `y_end=` or `endval`. The path must then end at the old steady state. In a growth model with productivity 10% higher for good, capital was 40.6 at date 95 of 100, and its new steady state is 32.7. | The exogenous variables return to their initial values, or `y_end=` or `endval` gave the new steady state. | Pass the new steady state in `y_end=`, for example from `find_steady_state(model, exo_values=...)`, and run again. The computation has not changed; the call now warns. |
| Arguments without effect: the OccBin solvers, `find_steady_state`, and `girf()` and `simulate()` of third-order solutions | These were ignored without a message: (a) shocks after date `horizon` in an OccBin solver; (b) a name in `exo_values=` of `find_steady_state` that the model does not have; (c) a misspelled argument of `girf()`; (d) `sigma=` in `simulate()` for the shocks you pass, whose size it did not change. (e) `find_steady_state` also returned the point where its search stopped when that point was not a steady state. | (a) `shock_sequence` has at most `horizon` rows. (b) The names are those of the model. (c) and (d) The arguments were spelled as documented, and `sigma=` was not passed together with `shocks=`. (e) The equations of the model hold at the returned point. | Correct the argument and run again. These calls now warn or raise an error. |

### Estimation and inference for DSGE models

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| NUTS: `estimate_dsge(method="nuts")`, `model.estimate(method="nuts")`, `puremacro.dsge.estimate` (its default method), `nuts_sample`, `nuts_step` | Posterior standard deviations, credible intervals and tail probabilities, too large by an amount that grows with the step size. Variances were about 3 to 12% too large with default adaptation in the test models. R-hat and divergences looked clean. | Posterior means moved by up to about 5% of a posterior standard deviation when the posterior is skewed. Metropolis, SMC and particle results are not affected. | Run every NUTS estimate again and replace the reported spreads. |
| `method=` in `model.estimate`, `puremacro.dsge.estimate` and `estimate_dsge` | Any name other than `"kalman"`, `"nuts"`, `"piecewise_kalman"` and `"particle_smc"`, such as `"ml"` or `"mle"`. The call ran the Bayesian estimation with Metropolis and said nothing, so its numbers are posterior statistics and not maximum likelihood estimates. | `method` was one of those four names or was not passed. | Read the result as `method="kalman"`. The call now stops and lists the names. |
| Options of `model.estimate`, `puremacro.dsge.estimate` and `estimate_dsge` | Calls with `method="kalman"` or `method="nuts"`, the defaults of these functions, and a misspelled option, such as `measurment_error=` or `draws=`, or an option of another method. The option was ignored without a message and its default was used, so the call estimated another model or ran another number of draws. | Every option you passed is an argument of the function or an option of the method. | Run the call again and read its warnings. Each option without effect is named, with the closest valid name. |
| `observed_vars=` in `model.estimate` | Runs with `method="kalman"`, the default, or `method="nuts"` without a constraint, when the list differs from the `varobs` of the file. The argument was ignored and the estimation used `varobs`. | You passed `varobs=`, or called `puremacro.dsge.estimate`, or the two lists are the same. | Estimate again. |
| `initial_params` in `model.estimate` and `puremacro.dsge.estimate` | Runs with `method="kalman"`, or `method="nuts"` without a constraint. The argument was ignored: the mode search started from the declared initial values or the prior means, and with `mode_compute="none"` that point was reported as the mode. | `initial_params` was not passed, `estimate_dsge` was called directly, or the method was `"piecewise_kalman"`, `"particle_smc"` or NUTS with a constraint. If the search reached the same mode anyway, only the starting point differed. | Run again if you relied on the starting values or supplied the mode. |
| `log_mdd("laplace")` and `model_comparison` (its default method) after `estimate_dsge` or `model.estimate` | (a) Runs with `mode_compute="none"`, runs started at the mode, and runs whose Hessian failed or was not positive definite: the value was built from prior variances, 3 to 11 log points too high in the examples checked. (b) Data in decimals with a shock standard deviation below about 0.001: 0.15 log points too low at 0.0006 and 0.75 at 0.0005 in the examples, with no warning. | The mode search moved, no warning about the search or the Hessian was shown, and every estimated standard deviation was above about 0.002. | Run again. If the call warns that the mode is not stationary, continue with `initial_params=res.mode`. The old number is `laplace_mdd(res.log_post_mode, res.mode_hessian_inv)`. |
| `log_mdd` (Laplace and harmonic) with bounded priors | Comparisons between models whose priors are truncated differently, or between these values and SMC evidence. They differ by the log of the prior mass inside the bounds: 0.69 when half the mass is cut, 0.93 for the bundled SW07 priors. | The bounds cut off less than 0.1% of the prior mass, all models share the same priors and bounds, or Dynare's convention is what you want. | Pass `normalize_prior=True` for every model compared, or keep the default for all of them. |
| Mode found by the default search of `estimate_dsge` and `model.estimate`, by `estimate_sw07()` and by `mode_compute="csminwel"` | The default search stopped after 100 iterations, with a warning. With a unit root and log data in decimals it could also stop short of the mode without one. `estimate_sw07()` stopped 0.3 log points short, and `"csminwel"` 437 in one model whose parameters had very different sizes, with a warning. | The posterior draws do not have this defect. For the mode itself there is no simple condition. | Run again if you report the mode, the standard errors at the mode or `log_mdd("laplace")`. |
| `identification()`: the lines under "NULL SPACE PARAMETER COMBINATIONS" in `summary()` | They were printed as equations. In a model where only `a + b` matters, the text was `0.7071 * a - 0.7071 * b = 0`, which reads as `a = b`. The numbers are the direction in which the parameters can move together without changing the solution. | You used the ranks, `is_identified` or the table of parameters, or read the line as a direction. | Read the numbers as a joint change, or run again. |
| `estimate_dsge` and `nuts_sample` run with several seeds | Consecutive seeds reused whole chains, so agreement between runs and the pooled effective sample size were overstated. | A single run, or seeds at least `n_chains` apart. | Repeat the comparison. Each single Metropolis run was valid. |
| `estimate_dsge_bayesian`: `mode_se` | Parameters whose posterior standard deviation is below about 0.001 or above about 1000: 3% too small at 0.0001 with no warning, and 11 to 15 times too small around 1000. | Posterior standard deviations between about 0.001 and 500. The chains are drawn correctly in every case. | Run again if you report `mode_se`. |
| `estimate_hank_whittle`: `se` and `vcov` | Shock standard deviations in small units: with 60 observations the standard error was 1% too small for a shock of 0.001 and 28% too small for 0.0002. | Parameters of order 0.01 or larger. The estimates themselves are not affected. | Run again if you report standard errors of small shocks. |
| `mdd_se` from `smc_estimate`, `SMCSampler`, `smc_sample` and `estimate_dsge(method="particle_smc")` | The standard error of the marginal likelihood was understated about 1.5 to 11 times. The marginal likelihood is not biased, but it is less precise than reported. | The marginal likelihood and the draws stand; keep no earlier standard error. The old figure was close only when the step size of the HMC or Langevin moves had been tuned; at the default step sizes it was 1.7 times (HMC) and 4 times (Langevin) too small in a test with two parameters. | Run again, or repeat with several seeds and use their spread. Read Bayes factors of a few log points from single runs with caution. |
| `smc_estimate` with your own likelihood | A likelihood that raised an error at every draw returned the prior as the posterior, with a marginal likelihood of about -700 per tempering stage. | The posterior differs visibly from the prior and the marginal likelihood is not a multiple of -700. | Run again. The error is now raised. |
| Particle filters: `particle_filter`, `tempered_particle_filter`, `bootstrap_particle_filter`, `estimate_dsge(method="particle_smc")` | (a) `measurement_error` missing or incomplete, also when the file declares `var y; stderr s;`, which was not used: the log-likelihood is that of a model with added noise (15% of each series' standard deviation, or 0.1 for a missing name) and is not comparable with a Kalman likelihood without measurement error. (b) `particle_filter` called repeatedly with the same covariance matrix: the ridge (1e-6 by default) was added to that matrix at every call. (c) Any call: `ridge` was added to the variances of the measurement errors in the units of the data, 1e-6 in `particle_filter`, `tempered_particle_filter` and `particle_smc` (a standard deviation of 0.001) and 1e-4 in `bootstrap_particle_filter` (0.01). With declared standard deviations of 0.0005 the log-likelihood was 316.5 instead of 338.6, the Kalman value. | (a) `measurement_error` was given for every observed series. (b) A dictionary or a vector of standard deviations was passed, or the matrix was used once. (c) The declared standard deviations are above 0.01, or above 0.1 in `bootstrap_particle_filter`: the variances were then less than 1% too large. | (a) Pass `measurement_error` explicitly and recompute both sides of any comparison. (b) Build the matrix again and recompute. (c) Run again. Nothing is added now, except to a series declared with zero error and to errors that are exactly related; these get a share of their variances. |
| `SMCSampler` with a model and data | Any call: a measurement error with a variance of 1e-4 (a standard deviation of 0.01, in the units of the data) was added to every observed series, on top of `measurement_error`, and at least 1e-5 whatever `ridge` was. Data in decimals are affected most. With two series in thousandths (standard deviations of 0.0017 and 0.0011) the log-likelihood was 530 points too low and almost flat: the posterior mean of an autoregressive coefficient was 0.68, near its prior mean of 0.70, where the exact value is 0.75. With the same series in hundredths it was 0.765. | The series and the shocks have standard deviations of about 1 or more: the posterior did not move in the same test, and the log-likelihood and the marginal likelihood were up to 0.6 points too low (less than 0.01 when the declared measurement errors are 0.1 or more). A likelihood of your own passed as `log_lik` is not affected. | Estimate again. Nothing is added now, unless the model has no likelihood as declared: fewer shocks and measurement errors than observed series, or series that are exactly related, such as the terms of an identity. The call then warns and adds the same variance as before, so those results do not change. To add measurement error, declare it in `measurement_error`. |
| `SMCSampler` on a model with a unit root, or with `measurement_error` given as an array | (a) The solved model has a root on the unit circle at every draw, as with a random-walk technology, whatever series are observed. (b) `measurement_error` was an array, not a dictionary. In both cases no draw had a likelihood, so the posterior returned was the prior and the log marginal likelihood was -700 per tempering stage, with no error. In a test of (a) with 10 stages the reported value was -7000, and the posterior standard deviation of a coefficient was 0.16, as in its prior, instead of 0.06. | (a) The model is stationary at every draw. (b) `measurement_error` was a dictionary or was not passed. The log marginal likelihood is then not a multiple of -700. | Estimate again. (a) The first state of a draw with a unit root is now diffuse, as in `model.estimate`. Its marginal likelihood depends on that choice, so do not compare it with that of another model; the call warns. (b) A vector of standard deviations in the order of `varobs` is read now; an array of another shape raises. |
| Particle filters and `method="particle_smc"` with log-linear `build()` models | Data in logs. The level of the steady state was used as the constant, so the likelihood, the filtered values and any posterior built on them were wrong. In the test model the log-likelihood was -4000 instead of 104. | The model comes from `load_mod` or `build_dynare`, as all second- and third-order solutions do, or from `build(linearize='level')`, or `prefilter=True` was passed to `particle_filter` or `tempered_particle_filter` with demeaned data. `method="particle_smc"` ignored `prefilter=True`: see its row below. | Pass logs and run again. If you built the data as the level steady state plus a log deviation, use the log steady state plus the log deviation. |
| `estimated_params` blocks read by `load_mod` | `inv_gamma_pdf`, `inv_gamma1_pdf` or `inv_gamma2_pdf` with a nonzero third prior parameter, and gamma or inverse-gamma priors with a fourth one: the prior was truncated where Dynare shifts it or ignores the value. | Those fields are empty or the third one is 0, as in most files, the bundled SW07 one included. | Estimate again. To keep the truncated prior, declare the values as `LB` and `UB`. |
| `.mod` files with calibrated measurement error: `smoother()`, `forecast()`, `estimate()`, `identification()`, `shock_decomposition()` | `var y; stderr s;` for an observed variable was ignored, so smoothed shocks, forecasts, likelihoods and posteriors differed from Dynare's. | The file calibrates no measurement error, or `measurement_error=` was passed by hand. For estimation with `method="piecewise_kalman"`, see its own row below. | Run again. Pass `measurement_error={}` to reproduce the earlier numbers. |
| `estimate_dsge_var` | (a) `hat_lambda` near 5, or near the lower end of the search interval, was reported as an optimum. (b) Every result with an intercept for log-linear `build()` models: the prior mean used the level of the steady state. | `hat_lambda` is interior and the model is in levels. | Run again. If the call warns, pass wider `lambda_bounds`. |
| `model.estimate` and `LinearModel.estimate` with the default mode search | Parameters that change the steady state of an observed variable. The search did not see that part of their effect, so the reported mode was wrong, and often without a warning. A parameter that enters only the steady state, such as the mean of a series, could stay at its starting value: in a test with one autoregression the mean stayed at 0.80 instead of 0.93. A persistence or a discount factor is affected too when the model has a constant: with `x = c + rho*x(-1) + e` and `c` fixed, the mode of `rho` was 0.976 instead of 0.904. The error is largest for data in decimals, up to about 100 log points in tests. | No estimated parameter changes the steady state of an observed variable, for example because the data and the model are in deviations from the mean, or the search used no derivatives (`mode_compute="simplex"` or `"cmaes"`). | Estimate again whenever an estimated parameter enters the steady state of an observed variable, even if its mode differs from its starting value. |
| `model.estimate` and `SMCSampler` on a `.mod` or `build_dynare` model with a unit root | A level that contains the unit root is observed (log output, a price level) and some estimated parameter changes the steady state of any variable, such as mean growth or mean inflation. The level that the unit root leaves free moved from draw to draw, so the likelihood of a parameter vector depended on the vectors evaluated before it. In a test model the constant of observed output went from 0 to 591 within 12 draws. | Only growth rates and other stationary variables are observed, or no estimated parameter changes a steady state. | Estimate again. |
| `model.estimate`, `puremacro.dsge.estimate` and `estimate_dsge` with the default mode search (`mode_compute="lbfgs"`): `mode`, and the smoother, forecast, decomposition and `log_mdd("laplace")` taken there | The search could report its starting values as the mode, or stop between them and the mode. It happened when the first step of the search, of length one in the units of the parameters, reached values at which the model has no solution, most often in a model with a unit root. With 100 times log GDP and inflation in a trend-cycle model the reported mode was the starting values, 14 log points below the mode, at 8 of 13 levels of the data between 0 and 1200; at two of them without any warning. The search could also stop on a ridge between two strongly correlated parameters, where no step along one of them gains anything: in the same model on 1966 to 2004 it reported a trend shock of 0.53 instead of 0.21, 0.39 log points below the mode, without a warning. | `mode_compute="csminwel"` or `"cmaes"` gave the same mode. A maximum along every parameter in `mode_check` does not rule out a ridge. A chain that mixed well is valid wherever it started. | Estimate again. If the call warns that the reported mode is not a maximum, use `mode_compute="csminwel"`. |
| `mode_hessian_inv` and `log_mdd("laplace")` after `estimate_dsge`, `model.estimate` or `puremacro.dsge.estimate`, on a model with a unit root | Data in decimals. The filter of a model with a unit root starts from a variance of 1e6, which leaves the likelihood good to about 1e-6, and the curvature at the mode was taken over steps too short for that. In a growth model with random-walk technology and log output in decimals the standard deviation of a persistence was 0.09 to 0.18, depending on the order of the `var` line, against 0.26 to 0.36. In a random walk plus an autoregression it was between 20% too small and 14% too large. | The model is stationary. With the same data in percent, the random walk plus an autoregression was right to four digits. The draws are valid: this matrix only scales the proposal. | Estimate again if you report `mode_hessian_inv` or a Laplace value. |
| `load_mod`, `read_mod(file).steady()`, `find_steady_state`, `solve(params=...)` and `steady(params=...)` on a model with a unit root and no `steady_state_model` block | The levels in `initval` are not the exact steady state, or new parameters change it. The solver then moved the variable with the unit root too, by an amount that depended on the order of the `var` line, so every level that depends on it was wrong, and with them the responses and moments. With the steady state typed to four decimals in `initval`, `load_mod(file)` gave output of 0.521 or 0.481, depending on that order, instead of 0.544. In a growth model where technology is a random walk, a discount factor of 0.985 instead of 0.99 gave output of 6.96 when technology was declared first, and the right value is 5.68. | The model has no unit root, or the file has a `steady_state_model` block. Otherwise look at `steady_state`: the result stands if every variable with a unit root has the level that `initval` gives it, which is zero if `initval` does not name it. | Run again. The variable with the unit root now keeps the level of `initval`, also when the parameters change, and a warning names it. |
| `kalman_score`, `build_state_space_sensitivities`, `compute_decision_rule_derivatives` and `loglik_and_grad` of `wrap_differentiable_model(model)`, on a model with `STEADY_STATE()` terms | The derivative with respect to a parameter that changes the steady state left out its effect through `STEADY_STATE()`. In a New Keynesian model with an output gap in the policy rule, the score of the discount factor was -16,913 instead of 74,026. | The equations contain no `STEADY_STATE()`, or the parameter does not change the steady state inside it. The likelihood itself was right. NUTS uses this gradient only to propose, so it lost efficiency but the gradient did not bias its draws (the first row of this table does apply). | Compute scores and gradients again, and everything built on them, such as an information matrix or a search that used them. |
| `model.estimate`, `puremacro.dsge.estimate`, `SMCSampler`, `identification` and `prior_predictive` when an estimated parameter appears in the `shocks` block, as `se` in `var e; stderr se;` | Always. The shock kept its calibrated standard deviation at every draw, so the posterior of `se` was its prior and the other parameters absorbed the difference. In a test with one autoregression the persistence was 0.63 instead of 0.71, and the standard deviation 1.00 instead of 0.26. The same happened with parameters in a variance, a correlation or a calibrated measurement error. `bayesian_irf` is affected through the draws of such an estimation. | The `shocks` block contains numbers or parameters that are not estimated, or the standard deviation is estimated with `stderr e` in `estimated_params`. | Estimate again. |
| `model.estimate`, `SMCSampler` and `identification` when the file declares `corr a, b = c;` and estimates `stderr a` or `stderr b` | The covariance of the pair was held at its declared value, so the correlation changed with every draw. With `corr a, b = 0.4` and a standard deviation that moves from 0.5 to 0.9, the correlation used was 0.22. Dynare keeps 0.4. | The file declares no correlation between shocks, or estimates no standard deviation of a correlated shock. With `method="kalman"`, and with `method="nuts"` without a constraint, results that also estimate some `corr` stand. With `method="piecewise_kalman"`, `method="particle_smc"` or a constraint it is the reverse: results that estimate no `corr` stand, and those that estimate one change. | Estimate again. |
| `estimate_dsge(method="particle_smc")` and `model.estimate(method="particle_smc")` with an estimated measurement error (`stderr` of an observable) | Always. The estimated value never reached the filter: its posterior was its prior, and the other parameters absorbed the noise. The same `seed` also gave a different result in each run. | No measurement error is estimated. The result was then valid, although it could not be repeated. | Estimate again. |
| `model.estimate(method="particle_smc")` and `puremacro.dsge.estimate(..., method="particle_smc")` with `prefilter=True`, `observation_trends` or `ridge` | Always. The options were dropped without a message. Demeaned data were compared with the steady state of the model, and data with a trend with a model that has none, so the other parameters absorbed the difference. In a test with a mean of 3, the log-likelihood of demeaned data at the true persistence was -254 instead of -31. | None of the three was passed, or the only one was `prefilter=True` and the steady state of every observed variable is zero. | Estimate again. |
| `estimate_dsge(method="particle_smc")` and `puremacro.dsge.estimate` with a second- or third-order solution | Always. Every particle was evaluated with the solution at the calibration, so the posterior of the parameters of the model was their prior. | The model was of first order, or `estimate_dsge` received `observation_eq=` with a function that solves the model again. Direct calls of `particle_filter` are not affected. | Estimate again. |
| `SMCSampler` with `priors=` for `SE_<shock>`, `CORR_<shock>_<shock>` or `ME_<variable>` | The `estimated_params` block of the file does not list the name, or the model comes from `build()`. The name was ignored: its posterior was its prior, and the other parameters absorbed the difference. | The priors are those of the file, or name only parameters of the equations. | Estimate again. |
| `prior_predictive()`, `identification()`, `SMCSampler` and `model_diagnostics()` on a model that lost its `estimated_params` block | (a) Every model solved with `read_mod(file).solve()`. (b) Models from `load_mod(file)` when the block contains something the reader cannot read, such as an expression in a prior. `prior_predictive()` drew every calibrated parameter from a uniform distribution that spans 15% on each side of its value, `SMCSampler` used default priors for a few parameters, `identification()` tested parameters that the file does not estimate, and `model_diagnostics()` did not count an estimated measurement error. In a test with one autoregression the prior predictive standard deviation was 0.80 (5 to 95%: 0.68 to 0.95) instead of 0.79 (0.60 to 1.04). | The model came from `load_mod` and `prior_predictive()` lists the parameters of the block in `param_names`, or you passed `priors=` or `params=`. | Run again. A warning now names a block that cannot be read, and priors that nobody gave. |
| `estimated_params_init` and `estimated_params_bounds` blocks: `model.estimate`, `prior_predictive`, `SMCSampler`, `identification` | Always. Both blocks were ignored. (a) The posterior and the draws from the priors could lie outside the declared bounds. (b) The mode search started elsewhere. (c) `identification()` did not test a parameter without a prior at its start in `estimated_params_init`. | The file has neither block, or its bounds exclude no part of the posterior and the search reached the same mode. For (c), every estimated parameter has a prior: Dynare then tests the prior mean, as `identification()` did. | Run again. |
| `identification()`: `collinearity_r2`, `strength` and `normalized_strength`, and the `*_collinearity` tables | (a) The model is not identified (a rank below the number of parameters). The R² of the parameters outside the unidentified combination counted rounding error as one more explanation, so it was too high, `strength` was too low, and both changed with the version of the numerical libraries. In a New Keynesian model with seven parameters the R² of one was 0.995 instead of 0.876. (b) The effect of a parameter on the moments is below about 1e-12, as with shock standard deviations near 1e-6: the R² was reported as 0. | (a) Every criterion has full rank. (b) The shocks have the usual size in logs, decimals or percent. Ranks, singular values and the unidentified combinations do not change. | Run again. One case is still not reliable: a parameter of the unidentified combination whose `sensitivity` is less than about a millionth of the largest. Leave that parameter out of `params`. |
| `piecewise_kalman_filter`, and `estimate_dsge` and `model.estimate` with `method="piecewise_kalman"` | (a) Any measurement error: declared in the file, given in `measurement_error=` or estimated, by name or through a parameter of the `shocks` block. It never reached the filter. An estimated one returned its prior and the shocks absorbed the noise: in one test a shock standard deviation was 2.09 instead of 0.95. (b) Data in levels: they were read as deviations from the steady state, so parameters of the steady state had no effect and the rest adjusted. (c) A constraint on a notional rate: spells ended too early, with no warning. (d) Any sample in which the constraint binds: the regime was checked against the state before the data of the date. The likelihood was wrong in 6 of 48 simulated samples, by 0.2 to 21 log points, and in 4 of the 6 the result had `converged=True`. (e) A policy rate observed without measurement error: each date at the floor added about 11.7 log points. (f) `piecewise_kalman_filter` called without `Q`: every shock had a variance of 1, whatever the file declares. | None of the conditions applies: no measurement error, data as deviations from the steady state, a constraint on the rate itself, a rate at its floor that is not observed, `Q` given, and a constraint that never binds in the sample. When it binds, nothing in the old result tells whether (d) changed it. | Estimate again every model whose constraint binds in the sample, even if the set-up was right, with the data in the units of the model or `prefilter=True` for deviations. Do not compare likelihoods across versions if the rate is observed at its floor. |
| `estimate_dsge` and `model.estimate` with `method="piecewise_kalman"`: other options | (a) `constraint=` (one constraint, not a dictionary): the likelihood was the one of `method="nuts"`, which conditions on the shocks you pass and gives their variances no role. (b) Parameters that move the steady state of the bounded rate: the floor stayed at its starting value in deviations, so it moved in levels. | (a) `constraints={...}` was used. (b) No estimated parameter changes the steady state of the rate. | Estimate again. |
| `method="nuts"` with `constraint=` in `estimate_dsge`, `model.estimate` and `puremacro.dsge.estimate` | (a) No constrained model was passed: the one built by default read the threshold as a level and replaced the first equation with the rate, usually the Euler equation instead of the policy rule. (b) Data in levels were read as deviations. (c) Measurement error, declared or given, was ignored in favour of `sigma_meas`, 0.05 by default. (d) Shocks at many dates: the smooth path often did not converge, and the likelihood was computed from it without a message. That was so in 19 of 30 simulated samples of 60 dates, with values of output that had no meaning. (e) A sample that ends at the bound: the spell was cut at the last date. (f) A constraint on a notional rate that the constrained model replaces: the likelihood came from the path of `solve_differentiable_occbin`, which was wrong in that case. | (a) `m_constrained_dict` or `occbin_regimes` held the constrained model. (b) The data were deviations from the steady state. (c) The model declares none and none was given. (d) `solve_differentiable_occbin` with the same shocks and the estimated parameters gives `converged=True`. (e) The constraint is slack at the last date. (f) The constraint was on the rate itself. | Estimate again. For (d), use `method="piecewise_kalman"`. `prefilter=True` reads the data as deviations. An error asks for the constrained model when the equation to replace is not clear. |

### Smoothing, decomposition and conditional forecasts

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `model.smoother`, `model.forecast(data=...)`, `kalman_filter`, `kalman_smoother` | More observed series than shocks and measurement errors, or a series that is an identity of others. The log-likelihood was an artifact of a numerical regularization. When the data contradict the identity, the smoothed shocks, states and forecasts were artifacts of it too. When they satisfy it, the smoothed shocks lost precision for data in small units, such as growth rates in decimals. | There are at most as many series as shocks and none is an identity of others, or measurement error was included. With data of order one that satisfy the identity, the smoothed shocks were accurate. | Drop series, add shocks or pass `measurement_error`. Contradictory data now raise `ValueError`; with consistent data the smoothed states are returned with a warning. Do not use the log-likelihood of such a model, in any version: it is undefined. |
| `SmootherResult.shock_decomposition` | Runs whose smoother used `measurement_error`, `prefilter`, `observation_trends` or `shock_cov`. The contributions came from a second smoother without those settings. | The smoother used its default settings and the model is stationary and in levels. | Call `sm.shock_decomposition()` again. For the numbers of the default settings, call `compute_shock_decomposition(model, data)`. |
| `compute_shock_decomposition`, `model.shock_decomposition` and `shock_groups_decomposition` | (a) Data in logs for a log-linear `build()` model or its `decision_rules()`: the level of the steady state was used as the constant, and a spurious constant was attributed to the shocks and the initial condition. (b) Redundant series that contradict each other: the split of the disagreement depended on the units of each series. | (a) The model comes from `load_mod`, `build_dynare` or `build(linearize='level')`. (b) There are no redundant series, or the data satisfy the identity exactly. | (a) Pass logs and run again. (b) Run again and inspect the `residual` column. Contradictory series now share the disagreement in proportion to their own variance; `measurement_error=` states the split explicitly. |
| `to_markdown()`, `to_latex()` and `to_typst()` of a shock decomposition | Calls without a variable. The table is that of the first variable of the `var` statement, observed or not, and nothing in it named the variable. | You passed the variable, or the first variable of the model is the one you wanted. | Check which variable a saved table belongs to: `to_frame(name)` has the same numbers. The numbers have not changed; the table now starts with the name. |
| `puremacro-dynare` with `--shock-decomp` or `--data`, and the command `shock_decomposition` of a `.mod` file | (a) `--shock-decomp` with a CSV without a date column, and `--data` with such a CSV when the model file has no `varobs`: the first series was read as the dates and left out, so the contributions came from the other series. (b) A CSV or `data=` with columns for variables of the model that are not in `varobs`: `--shock-decomp` and `shock_decomposition` used them as observed series. (c) A CSV whose lines end in a comma that the header does not have, with either option: each series received the values of the next one and the last was empty. This also affects `calib_smoother`. (d) The table of `--shock-decomp`: it showed only the first variable of the model and did not name it. | (a) The first column holds dates or other labels, or the header is empty, as `DataFrame.to_csv` writes it. (b) The only variables of the model in the file are those in `varobs`. (c) The lines have as many commas as the header. (d) You read the table as the decomposition of the first variable in `var`. | Run again with the same file. In the earlier table, compare the column `actual` with your data and the first column with your dates. |
| Smoother, forecast and shock decomposition of models with unit roots | Smoothed shocks early in the sample, and the split of a trending variable between initial condition and shocks. The decomposition also changed with the units of the data. Forecast means moved slightly. | The model is stationary. In long samples, smoothed shocks after about the first 50 periods were close. | Run again. The log-likelihood of the smoother is now the exact diffuse one and is not comparable with earlier values, nor with the likelihood used by `estimate()`. |
| `SmootherResult.states` and `filtered_states` read as series at date t, and `smoothed_states.csv` from the command line | Models from `load_mod` or `build_dynare`. The values belong to the previous period. | The model comes from `build()`, or only `shocks` and `smoothed_obs` were used. | Use `smoothed_variables` and `updated_variables`, and `terminal_state` as the `x0` of a conditional forecast. |
| `model.forecast(variables=...)` with `measurement_error` | The band of an observed variable omitted its measurement error unless `variables` was omitted or listed exactly the observed series. | `variables` was omitted or equal to the list of observed series in the same order, or there was no measurement error. | Run again to get the wider band. |
| DSGE `conditional_forecast` | (a) Models from `build()`: all results of log-linear models, and the dating of the states in log and level models. (b) Bands and simulated paths when `controlled_shocks` names only some shocks, or with `method='minimum_energy'`: they understated uncertainty, 1.69 instead of 2.98 for one variable at the first horizon. | (a) The model comes from `load_mod` or `build_dynare`. (b) All shocks are controlled with the default method. Mean paths were right. | (a) Run again with targets as values of the variable, for example `1.10 * model.steady_state['c']`. (b) Run again; omit `controlled_shocks` to get the earlier Waggoner-Zha width. |
| Smoother, forecast, decomposition and `estimate` with `prefilter=True` and `observation_trends` | Data passed as `data - data.mean()`. The mean of the trend stayed in the data, so the smoothed shocks and the likelihood were wrong, with no message. | The data were demeaned around the trend, or only one of the two options was used with demeaned data. | With `trend = slope * t` for t = 0, 1, ..., pass `(data - trend) - (data - trend).mean() + trend` and run again. The computation has not changed; the call now warns. |

### Optimal policy and regime switching

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| Choice of the policy rule in `discretionary_policy`, `lq_commitment`, `optimal_policy` and `ramsey_model` | Models in which another equation contains the instrument, such as `i_ann = 4*i`, `rl = i` or `i = rl`, or in which the instrument is only reported and the rule sets another rate. The planner replaced the wrong equation, so losses and responses could be wrong with `converged=True`. | The policy rule is the only equation without expectations that contains the instrument and the instrument enters the rest of the model, or `policy_eq` was given as the correct row. | Run affected models again. If an error lists candidates, pass `policy_eq` with the tag or row of the rule, or tag it `[name='Policy rule']`. Pass it in any case when an untagged rule reacts to expected variables. |
| Losses given as text to `optimal_policy`, and weights in `discretionary_policy`, `lq_commitment` and `osr` | Text with parameter names, a common factor, scientific notation, `**`, products such as `x*x`, division, a weight after the square, a target written as `(x + 0.05)^2` or `(0.05 - x)^2`, or lagged terms: a different loss was solved without notice. When a variable had two terms, as in `pi^2 + 0.5*x^2 + 0.5*x^2`, only the last one was kept. A weight on a variable that is not in the model was dropped. | Every term was written as `x^2`, `0.25*x^2` or `0.25*(x - 0.05)^2`, with a plain decimal number in front; the terms were joined by `+`; and each variable has only one term and is in the model. Or the loss was a dictionary whose names are all in the model. | Run again. For smoothing terms define `di = i - i(-1)` in the model and weight `di`, or use `ramsey_model`. |
| `ramsey_model`, `LinearModel.ramsey_policy`, and `load_mod` on files with `planner_objective` | Nonlinear models or welfare objectives: responses and steady state were wrong. `.mod` text that contains the policy rule: the rule was kept. Also objectives with leads or lags, calls without `instruments=` when the instrument is in the objective, and a `planner_discount` naming an unknown parameter, which became 0.99. | The model is linear, the loss is quadratic and centered on the steady state, and either the text had no policy rule or a loaded model was passed with the instrument identified. | Run again. For nonlinear problems pass the `.mod` text or a model loaded from it. The earlier linear-quadratic approximation is not kept as an option. |
| `inflation_bias` from `discretionary_policy` and `optimal_policy` | Models whose Phillips curve is not `pi = beta*pi(+1) + kappa*x` with the planner's discount factor and a parameter `kappa` equal to its slope: composite slopes, lagged inflation, other terms in the curve, a parameter `kappa` with another meaning, or unconventional variable names, for which made-up values were used. A negative `y_star` gave zero. | The curve is the standard one with the planner's discount factor, its slope is the parameter `kappa`, `slope_pc`, `kap` or `pc_slope` or was passed, both variables have conventional names and a weight, nothing else is in the loss, and `y_star` is positive. | Run again. Pass `inflation_var` and `output_var` if a warning asks for them. To reproduce an old value, pass `kappa=` with the slope that was used. |
| `lq_commitment`: loss | Planner problems without a unique stable solution returned a loss of zero. | The loss was not zero. | The loss is now NaN with a warning. Add the weights that pin down the economy. |
| `osr` | Rules whose loss keeps falling as the coefficients grow were reported as converged at very large coefficients. With bounds, Nelder-Mead could stop at a corner that was not the optimum. A covariance in `optim_weights` was dropped. | The optimum is interior, or on a bound with a loss that restarting the search does not improve, and no covariance has a weight. | Repeat searches that used bounds or returned very large coefficients. Set bounds for the range that can be implemented. |
| `solve_ms_dsge` and `MSDSGEResult` | (a) `ergodic_cov` and the standard deviations in `summary()` with nonzero intercepts, equal across regimes or not: variances were understated or zero. (b) Indeterminate models were reported as stable with no flag, and some models without endogenous lags as unstable. (c) `simulate()` drew unit-variance shocks whatever covariance the model was solved with. | (a) All intercepts are zero; means, `T`, `R` and impulse responses were correct. (b) `determinacy` says `'determinate'` and the earlier run had converged. (c) The model was solved with uncorrelated unit-variance shocks, or `shock_cov` was passed to `simulate()` itself; passing it to `solve_ms_dsge` did not help. | Recompute variances, simulations and losses based on them, and read `MSDSGEResult.determinacy`. In an indeterminate model the reported responses are one choice among many. |
| `solve_ms_dsge` from a `.mod` file | Files with constants (for example a switching target), declared shock variances other than one, regimes numbered from 0 or named, misspelled switching parameters, or switching parameters that enter only through another parameter: the information was ignored. | The model is linear without constants, regimes are lists or numbered from 1, every switching parameter is in an equation, and shocks have unit variance. | Run again. Results now refer to the levels of the variables. If a warning says that a switching parameter is in no equation, list the parameters computed from it. |

### Dynamic programming and heterogeneous agents

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `dp.Model` and dynamic programming `.mod` files with `crra(c, gamma)` and `method="vfi"` or `"policy_iteration"` | Incomes in currency units with gamma above 2: consumption from roughly 1e3 at gamma 4 or 5, 1e5 at gamma 3 and 1e6 at gamma 2.5. Saving choices were arbitrary. At gamma 4 and income 5e4, mean assets were 64% (VFI) and 30% (policy iteration) too low, and `validate()` passed. | Income is normalized to about one, or gamma is 2 or less (checked up to incomes of 3e7). EGM policies did not have this defect. | Solve again, or divide income and the asset grid by typical income. |
| Stopping rules of `VFIProblem`, `Case2Problem`, `solve_vfi`, `solve_egm`, `solve_dcegm`, `EpsteinZinProblem`, `firm_value_with_exit` and the `dp` methods built on them | Models whose values or consumption are far below one in their own units. With a reward `c^(1-gamma)/(1-gamma)`, gamma 4 and income 5e4, the solver stopped after one iteration with zero assets. EGM with income 1e-6 missed mean assets by 2.1%, and the value of an Epstein-Zin problem was 2% too high. | Values and consumption are of order one or larger, or `tol` was already scaled to the size of utility. | Solve again. A tolerance scaled by hand still works. |
| Continuous-time household problems: `method="hjb"`, `solve_hjb_achdou` | Large incomes with gamma above one, from about 100 at gamma 4, 1e3 at gamma 3 and 1e5 at gamma 2, and incomes near 1e-6 with gamma of one or less. At gamma 4 and income 5e4 consumption was off by up to 99% and all households ended at the top of the grid, with `converged=True`. At gamma 2 the error was 4e-4 at 5e4 and total at 1e8. | Income is normalized to about one. The default calibration returns the same numbers. | Solve again or normalize income. |
| Bellman collocation, spline collocation and finite elements with built-in CRRA utility | Curvature above one with capital in large units. At curvature 4 and capital of about 1e5, next-period capital was wrong by roughly 10 to 40% with `converged=True`. | Capital and output are of order one, utility is logarithmic and capital is above about 0.01, or the Euler method was used and `converged` is `True`. | Solve again. |
| One-asset EGM with a binding top of the asset grid: `solve_egm`, `dp` with `method="egm"` | Households reach the top of the grid and saved too much near it. With a cap at 3 times income, mean assets were 1.26 instead of 1.12 and 15% of households sat at the cap instead of 9%. `dp_sequence_jacobian` and `dp_nonlinear_transition` start from the same policy and were affected too. | The policy stays below the top node. `validate()` already failed when it did not. | Raise the top of the grid. If the cap is intended, solve again. |
| `dp.AR1` with its default method (Tauchen), `ar1(...)` in `.mod` files and `vfi.tauchen` with few states | Persistent processes with too few states. With rho 0.9 and 5 states the standard deviation is 27% too high and persistence is 0.93. Assets relative to income were 69% too high in a household model, and the Aiyagari interest rate was 3.03% instead of 3.43%. | `method="rouwenhorst"` was used. More states help slowly: with 15 states at rho 0.9 or 30 at rho 0.98 the standard deviation is still 3% too high, and mean assets were 11% and 35% too high in a household model with a fixed interest rate. | Switch to `method="rouwenhorst"` and solve again. The numbers of the default method have not changed; it now warns when the standard deviation is off by more than 5% or the persistence by more than 10% of 1 - rho. |
| Asset grids that are too short: any `dp` model (Krusell-Smith included), `krusell_smith`, `solve_aiyagari_continuous`, `solve_aiyagari_endogenous`, `solve_aiyagari_continuous_hjb`, the household examples in `puremacro.vfi`, and one-asset HANK models with a short grid of your own (`solve_hank_sequence_space`, `HANKModel`, `load_hank_mod`, `solve_hank_bridge`) | More than 0.1% of households at the top node, which distorts means, inequality and prices while validation passed. At their defaults, `solve_aiyagari_continuous()` has 4.1% there and gives r = 1.98% instead of 1.75%, and `solve_aiyagari_endogenous()` has 3.5% and gives r = 3.08% instead of 2.74%. A HANK `.mod` file with `n_a = 40` and `a_max = 25` has 2.9% there and gives household assets of 6.8 instead of 5.8, while the response of output on impact is almost the same (0.34% and 0.35%). These numbers have not changed, except those of `solve_aiyagari_endogenous`, which are the corrected ones of the next row; the functions now warn. | The mass at the last asset node is negligible, as in `solve_aiyagari_continuous_hjb` at its defaults. | Check `sol.distribution[-1].sum()`, `sol.equilibrium.mass_at_a_max` or the key `mass_at_a_max`, and raise the top of the grid. If `beta*(1+r)` is at or above one, no grid is long enough. |
| `solve_aiyagari_endogenous` | Every result. Four rounds between the labor condition and the budget were taken as the solution, so hours did not satisfy the condition. At the defaults they were up to a third too low for some households, labor was 0.865 instead of 0.934 and capital 5.48 instead of 5.95; the interest rate, 3.04%, was close to the right 3.08%. With `frisch=0.8` and a long grid (`a_max=80`, `Na=360`) the rate was 2.41% instead of 2.72%. | Never. | Solve again. The results now agree with a separate solver based on endogenous grid points. |
| `FEMProblem(method="euler")`: `value()` | The value of the policy was iterated 100 times at most, too few when the discount factor is near one. In a quarterly growth model (`beta=0.99`, 2.5% depreciation) it was off by up to 0.2, 4% of its range. | `beta` is 0.96 or lower: the error was then below 0.05% of the range. The policy does not change, and `method="bellman"` was right. | Solve again if you compared values or computed welfare. |
| `dmp_irf` with rigid wages | `psi` above about 0.8. The rounds between wages and unemployment moved in a cycle, and the one reached after `fp_max_iter` of them was returned as the response. With `psi=0.85` the largest response of unemployment was 0.21 log points instead of 0.03. | `psi` is 0.8 or lower with the other parameters near the example: the paths were then right to 1e-5. | Run again. The function now warns. If it does, lower `fp_damping` and raise `fp_max_iter` until it does not: `fp_damping=0.1` with `fp_max_iter=2000` converges at `psi=0.9`. |
| `transition()` of economies declared in a `.mod` file (`economy` models): the terminal check | Assets measured in small units, such as millions, with a short horizon. The check compared an absolute asset gap with `tail_tol`, so a path that had not reached its terminal distribution could pass. In large units the same path failed with an error. | The path was solved with income per household of about one, or `terminal_asset_gap` is small next to consumption per period. | Solve again. The gap now counts as a share of consumption per period. Raise `periods` if the call reports a terminal mismatch. |
| `solve_hank_sequence_space` and `MonetaryTransmissionSimulator` at their defaults, and the bundled `hank_ssj.mod` | With 50 asset nodes, steady-state household assets, government debt (6.56 instead of 5.82) and the tax rate were 13% too high. The wealth share of the top 10% was 28.5% instead of 24.7%, and that of the bottom half 17.0% instead of 19.9%. | `n_a` was 200 or more, or only impulse responses or the aggregate MPC were used with the default parameters (they move by about 1% or less). With gamma 4 the response of inflation moved by 8%. | Recompute steady-state levels and wealth shares. With the new default the share of the top 1% is still about 5% too high; raise `n_a` if you report it. `n_a=50` reproduces the earlier values. |
| `HANKModel.simulate` and `solve_hank_bridge` with the built-in closure | (a) Declared variables other than `Y`, `C`, `r`, `pi` and `i` came back with zero responses and a zero steady state. (b) If the block omitted `n_a` or `a_max`, responses came from a 50-node grid and the steady state from a 100-node grid. | (a) Only `Y`, `C`, `r`, `pi` and `i` were read, or `closure="model"` was used. (b) Both `n_a` and `a_max` were declared. | Discard flat responses of other variables. Use `closure="model"` to solve your own equations. |

### VAR and SVAR

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `var.svar_proxy` | 6.2.0 to 7.1.1. (a) `ci_lower` and `ci_upper` with `n_boot > 0`: the band at impact was far too narrow. A nominal 90% band covered the true impact about 14% of the time in simulations with 200 observations. (b) `fevd` with `scale` other than 1 or -1: the shares grew with the size of the reported shock. (c) `ar_ci_lower` and `ar_ci_upper` with a negative `scale` came in reverse order. | (a) `n_boot=0`; point responses, `B0` and the first-stage F are not affected. (b), (c) `scale=1.0`, the default. | Recompute the bands with the default `bootstrap='mbb'`, and the variance decomposition. In (c), swap the two bounds. |
| `sign_restrictions` (`sign_restriction_svar`) and `narrative_sign_svar`: bands and medians; also through `fit_svar_country` and `fit_per_country` of `teaching.svar_panel` with `scheme='sign'` | 0.92.0 to 7.1.1, at their defaults. The bands held the VAR at its OLS estimate and contained no estimation uncertainty. They can be several times too narrow beyond the first few horizons. | `narrative_sign_svar` was called with `bayes_draws=True`, or the band was reported as quantiles within the identified set at the OLS estimate. | Recompute with the defaults. `bayes_draws=False` reproduces the old numbers; report those as rotation-only quantiles, not as a confidence or credible band. |
| `var.svar_sign_narrative` | 6.2.0 to 7.1.1. (a) The band held the VAR at its OLS estimate, like the ones above. (b) It covered 1 - `alpha` of the draws although `alpha` was documented as the probability in each tail: the default was an 84% band described as 68%. (c) `gk_lower` and `gk_upper` were described as Giacomini-Kitagawa prior-robust bounds. They are the extreme responses over rotations of the OLS estimate, without estimation uncertainty. | The band was reported as rotation-only quantiles with coverage 1 - `alpha`, and `gk_lower` and `gk_upper` as an estimate of the identified set. | Recompute with the defaults. If you passed `alpha` to get coverage 1 - `alpha`, pass half that value: 0.05 for 90%, 0.16 for 68%. For bounds that carry estimation uncertainty use `gk_robust_bands` or `gk_robust_bands_from_gibbs`. |
| `proxy_svar`, `Instrument.to_proxy_svar`, `NarrativeInstrument.to_proxy_svar`, `svar_proxy`, `proxy_svar_ar_set` and `mean_group_svar` with an instrument: every result | 0.92.0 to 7.1.1, when the instrument did not end in the same period as the data, or had the same length but different dates. `svar_proxy` and `proxy_svar_ar_set` accepted only the second case. The last values of the instrument were paired with the residuals by position. A first-stage F close to zero is the usual sign. | The instrument had one value per row of the data, or per residual, for the same periods. | Pass the data as a DataFrame and the instrument as a Series, both with a `DatetimeIndex` or `PeriodIndex`, and estimate again. Do not pass `z.values` from `aggregate_to_period(method='gk2015')`: that series runs one period past the last announcement. |
| `var.lag_select` and `select_lag_bic` | 0.92.0 to 7.1.1. AIC and HQ chose too few lags. BIC changes mainly in short samples, when the number of variables times `maxlags` is close to the number of observations. Data with missing values returned order 1, and a misspelled or upper-case criterion name returned the BIC choice. | The order was set by hand, or the current version returns the same order on your data. | Select the order again and estimate again if it changes. If `lag_select` warns about residual degrees of freedom, use the smaller `maxlags` it suggests: in very short samples the criteria favor long lags whatever the true order. |
| `var.vecm.fit_vecm` and `var.vecm.johansen` | 0.92.0 to 7.1.1. (a) `fit_vecm` residuals with `r` below the number of variables: they were those of the unrestricted VAR, the same for every `r`. (b) Either function with `p=1`: the result was that of a VAR with two lags. | (a) Only `alpha`, `beta` or `Pi` were used. (b) `p >= 2`. | Recompute covariances, impulse responses and diagnostic tests built on the residuals, and repeat tests with `p=1`. `coint_johansen` in statsmodels with `k_ar_diff=0` is not a valid reference for that case. |
| `bootstrap_bands` | 0.92.0 to 7.1.1. (a) `bias_correct=True`: the re-estimated coefficients were not corrected. With a root of 0.98 and 200 observations a nominal 90% band covered 67% at horizon 20, against 89% now. (b) `band='sup-t'`: the band was centered on the bootstrap median, so the whole path was inside less often than stated. | The default pointwise band without bias correction. | Recompute the bands. With persistent data and a few hundred observations add `bias_correct=True`, because the default band still covers less than its nominal level. |
| `tvp_var_sv_fit`: `A_draws` and anything built on them | Credible intervals of the contemporaneous coefficients, about three times too narrow in one example. A `W_prior_scale` other than 0.01 had no effect on the posterior. | There is only one variable and `W_prior_scale` was left at 0.01. | Run again. |
| Volatilities from `bvar_sv` and `tvp_var_sv_fit` | Series in small units. The conditional standard deviation from `bvar_sv` was about 5% too high at an innovation standard deviation of 0.005, 12% at 0.002 and 48% at 0.001. | Innovations have a standard deviation above about 0.01 for `bvar_sv` and 0.1 for `tvp_var_sv_fit`, for example growth rates in percent. | Run again with all the series on comparable scales, because the priors are in the units of the data. For the TVP samplers express the data in percent. |
| `var.identify.proxy.proxy_svar`: the matrix `B` | Data in small units, such as daily returns in decimals, or residuals that are highly correlated, such as the yields of nearby maturities in decimals. Columns of `B` were set to zero and `B B'` did not equal the residual covariance. | You used only the identified shock and its responses, which were right, or no column of `B` is zero. | Recompute historical decompositions and any use of the other columns of `B`. |
| `estimate_var` and everything built on it, `granger_causality`, `fit_vecm`, `engle_granger`, `fm_ols`, and the Bayesian, time-varying, global, threshold and Markov-switching VARs | One variable much larger than another or than the constant, such as GDP in pesos or in millions of rupiah next to an interest rate. A coefficient was lost without a warning. This started at a level of about 1e9 in monthly data with 12 lags, and about 1e7 in long daily samples. In one example a Granger statistic was -60 instead of 2.6. `engle_granger` and `fm_ols` usually raised an error instead. | All variables are in logs, rates or percent, or no variable goes above about one million (about 100,000 in daily samples with 20 or more lags). | Run again. On an older version, divide the large variable by a constant. |
| `var.regime.tvar_fit`: threshold, delay and everything estimated per regime | 0.92.0 to 7.1.1, with two or more variables. The threshold minimized the sum of squared residuals over equations, so the variables with the largest numbers decided it. Changing one variable from percent to decimals moved the threshold in about half of the simulated samples of 200 observations. | There is only one variable, or the current version returns the same threshold and delay on your data. | Estimate again. `criterion='rss'` reproduces the old numbers. |
| `var.regime.tvecm_fit`: threshold and everything estimated per regime | 0.92.0 to 7.1.1. (a) The threshold depended on the units of the variables, as in `tvar_fit`. (b) `delay=d` used the error-correction term of d+1 periods before instead of d. With a true delay of one, the average error of the threshold was 1.20 instead of 0.51 in simulations. (c) With `p` of 2 or more, `Sigma_low` and `Sigma_high` were too small because their divisor did not count the lagged differences: 4% with two variables, `p=2` and 50 observations in the regime. `girf` takes the size of the shocks from them. | Never for (b). For (c), with `p=1`. | Estimate again. `delay=d + 1, criterion='rss'` reproduces an old result at `delay=d`, except the covariances in (c). |
| `non_gaussian_svar` (`var.identify.non_gaussian`) and `svar_non_gaussian(method="fastica")` | The search for the independent shocks could end in a cycle between two matrices, and the last one was returned. With three shocks from a t distribution with 5 degrees of freedom this happened in 5% of samples of 200 observations, and a shock was typically 8 degrees away from the solution; with 100 observations and 8 degrees of freedom, in 25% of the samples and 16 degrees. | `svar_non_gaussian` with its default method. For the others, long samples with shocks far from normal: the search cycled in none of 200 simulated samples of 500 observations. | Estimate again. A warning now says when the search does not converge. |

### Local projections, tests and forecast evaluation

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `tests.unit_root.pp_test` | Every Phillips-Perron statistic, p-value and decision. The error is large when the residuals are autocorrelated, and it changed with the units of the series. | The statistic and the decision with `lags=0`. The p-value was wrong with any `lags`. | Recompute every Phillips-Perron result. Do not rely on old rejections: in one example the statistic was -2.85 and the correct value is -0.55. |
| `p_value` of `adf_test`, `dfgls_test`, `ng_perron_test`, `kpss_test` and `zivot_andrews_test`, the medians of `data.preflight_panel`, and the p-values in the tables of `teaching.integration_checks.unit_root_table` and `uncertainty.diagnostics.build_diagnostics` | Linear interpolations between three critical values, floored at 0.005 and capped at 0.5. A true p-value of 0.78 was printed as 0.29. | You used the statistic or the `decision` field. On complete data with variation these are unchanged for KPSS, and for ADF except in the short samples of the next row; for DF-GLS see the row on its `decision`. | Recompute p-values that you report, average or use in a multiple-testing correction. For KPSS and Zivot-Andrews read `p_value_note`: 0.10 can mean larger than 0.10. For DF-GLS with a trend and fewer than about 200 observations use `decision`. |
| `adf_test`, `dfgls_test` and `ng_perron_test` with automatic lags, `data.preflight_panel`, which uses the first, and `zivot_andrews_test`: short samples | Fewer than 23 observations at the default `max_lag=8`, or fewer than 14 in `zivot_andrews_test`. So many lags could be used that the regression fitted the series almost exactly, and the statistic had no meaning. For one random walk of 20 observations, `adf_test` with a trend gave -1e12 and `reject`; the correct result is -2.0 and `accept`. About one decision in six changed in that design. | `lag_used` is at most `(T - 7) / 2` with `T` observations; with 23 observations or more this always holds at the default `max_lag`. For `zivot_andrews_test`, there were 14 observations or more at the default `max_lag`. | Run again and compare with `lags=1`. With 20 to 30 observations the automatic lag still makes `adf_test` reject a true unit root 10 to 20% of the time at the 5% level; `zivot_andrews_test` with a trend, 9 to 15%. |
| `kpss_test`, `zivot_andrews_test`, `bai_perron`, `bai_perron_regression` and `quandt_andrews_supF` with missing values, and `adf_test`, `dfgls_test`, `ng_perron_test` and `kpss_test` of a series that does not vary | The statistic was NaN or infinite and the tests still gave an answer: the decision was `accept`, the number of breaks was zero and the p-value of `quandt_andrews_supF` was 1. | The data had no missing values and the series varies. | Fill or cut the missing values and run again. These functions now raise an error, and the decision for a constant series is `undefined`. |
| `var.vecm.engle_granger`: `adf_p` | The p-value was a normal approximation. Under the null it rejected 7% of the time at 5% and 14% at 10%. | You used the t statistic with cointegration critical values. | Recompute. Evidence of cointegration at 5% or 10% may disappear. |
| `lp.bayesian_lp` with the default settings or `prior_lambda='ml'` | Credible bands, standard errors and point estimates. With the defaults the bands were hundreds of times too narrow and almost never contained the true response. With `prior_lambda='ml'` and a training fraction they were also too narrow. | `prior_lambda` was a number. | Discard published bands and significance statements from these calls and estimate again. `training_fraction=0.0, hyperprior='flat', posterior_variance='nig'` reproduces the old numbers. The new bands can still fall short at 20 periods with very persistent data. |
| Panel estimators: `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `mean_group_panel_lp`, `cce_panel_lp` (integer periods), `lp_panel_regime_interaction`, `lp_did`, `lp_iv_lewbel`, `estimate_distributional_lp` (panel), `spatial_lp`, `regress.lp.lp_panel`; and the functions that call them: `cce_mg_panel_lp`, `pooled_with_dk_se`, `run_experiment(method='panel_lp')` of `puremacro.experiment` and of `puremacro.teaching.experiment`, `teaching.panel_lm.panel_lp`, `cum_irf_block_bootstrap`, `run_empirical_structural_workbench`, and the commands `puremacro lp-grid` and `puremacro workbench` on panel data | A unit has absent rows inside its sample: a lag or a horizon jumped over the gap, which changes estimates and standard errors. In simulations with 15% of the rows missing the response at horizon 6 was 0.12 instead of 0.18. | The panel is balanced, or its missing observations are rows with NaN. The estimates then stand; for their standard errors see the row on few units or periods. | Estimate panels with absent rows again. `allow_index_gaps=True`, where the function has it, reproduces the old row counting. |
| `climate_annual_lp`, `climate_mediation_lp`, `monthly_dl`, `make_dl_lags` | (a) A region has absent rows; `climate_annual_lp` and `climate_mediation_lp` are also affected when rows contain NaN. In one simulation the lag-3 coefficient of `monthly_dl` was 0.26 instead of 0.42. (b) `monthly_dl` without `region_col` took lags within the calendar year only and lost the first months of every year. | Every region has a complete row for every period and, for `monthly_dl`, `region_col` is set. For the standard errors of `climate_annual_lp` and `climate_mediation_lp` see the row on few units or periods. | Estimate again. In `climate_annual_lp`, add a year that no region observes as NaN rows, or pass `allow_index_gaps=True` to count rows. |
| `panel_lp`, `panel_lp_dk`, `mean_group_panel_lp`, `lp_panel`, `lp_per_country`, `monthly_dl` and `make_dl_lags` with repeated rows | Two rows for the same unit and period, which a merge can create. Both entered the regression, and the lag of one was the other. In one simulation with 11% of the rows repeated, the response on impact from `panel_lp` was 0.90 instead of 0.97. | No row is repeated: `df.duplicated([unit, period]).any()` is `False`, or `df.index.duplicated().any()` if they are in the index. | Remove or aggregate the repeated rows and run again. These functions now raise an error. |
| `puremacro.uncertainty`: `lp_per_country`, `lp_state_dependent`, `derive_innovation_shock`, `build_innovation` | Countries with missing periods: lags counted rows. In one simulation the low-state response at horizon 4 was 0.44 instead of 0.21. NaN rows affected the two innovation functions as well. | Each country's series is complete between its first and last date. | Rebuild the innovations and estimate again. Observations that follow a missing period no longer have an innovation. |
| `puremacro preflight`, `lp-grid`, `workbench`, `compare-irfs` and `scorecard` from the command line, and the tools of `puremacro-mcp` that read a CSV | The lines of the file end in a comma (or a tab, in a TSV) that the header does not have. Each column received the values of the next one and the last was empty, so the estimates used other variables than those requested. | The lines have as many commas as the header, or the table came from Python, JSON or Parquet. | Run again with the same file. |
| `run_macro_monitor`: local projections | `y` or `x` is missing in some month or quarter: the row was dropped and the lags jumped over it. | The panel has several countries and no missing values of `y` and `x`. The responses then stand; for their bands see the row on few units or periods. | Run the monitor again. |
| Standard errors, bands and significance stars of `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `cce_panel_lp`, `cce_mg_panel_lp`, `mean_group_panel_lp`, `lp_did`, `climate_annual_lp`, `climate_mediation_lp`, `pooled_with_dk_se`, `run_experiment(method='panel_lp')` of `puremacro.experiment`, the panel projections of `run_empirical_structural_workbench`, `puremacro lp-grid` and `puremacro workbench`, and the local projections of `run_macro_monitor` | Few units or periods. With 8 units and 60 quarters, nominal 90% clustered bands covered 82% at impact and 70% at horizon 4. LP-DiD bands with 5 treated units out of 10 covered 57% at impact. First-stage F statistics of `panel_lp_iv` were too large. | The estimates do not change. Bands are now wider in every case: by about 2% or less with 100 units and 120 periods, 5% with 40 units, 11% with 20 and 32% with 8. In `panel_lp_dk` the number of periods matters too: about 7% with 30 periods, whatever the number of units. | Recompute, above all with fewer than about 30 units. Coverage improves to 91% and 82% in the first example and to 67% in the second, so LP-DiD bands with few treated units remain too narrow. `lp_iv_lewbel`, `estimate_distributional_lp` and `spatial_lp` still have no correction. `small_sample_correction=False` reproduces the old numbers in `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `cce_panel_lp`, `cce_mg_panel_lp`, `mean_group_panel_lp` and `lp_did`; `pooled_with_dk_se`, `climate_annual_lp`, `climate_mediation_lp`, `run_experiment` and `run_macro_monitor` do not have this argument. |
| First-stage and weak-instrument statistics: `mop_f` and the Anderson-Rubin bounds of `lp_iv` and `la_lp_iv`, `first_stage_f` of `la_lp_iv` and of `lp_iv` with several instruments, `cond_f_H` and `cond_f_L` of `lp_state_dep_iv`, and its `first_stage_f_H` and `first_stage_f_L` with `transition='logistic'`; and `olea_pflueger_f`, `anderson_rubin_test` and `instrument_influence` with controls | A variable with a large level in the regression: GDP in levels next to a rate, 100 times the log of GDP next to a rate in decimals, or 100 times the log of GDP in units of the currency (about 3,000), even next to rates in percent. The numbers were wrong without a warning, in some samples by more than 100%. With `transition='threshold'`, `cond_f_H` and `cond_f_L` could be wrong in any units. | Coefficients, standard errors and their bands were right. Except with a threshold, the statistics stand if all the variables are in logs with rates in decimals, or if all are rates and growth rates in percent. Regressions with 100 times logs have to be run again. With a threshold and `interact='all'`, `cond_f_H` and `cond_f_L` stand if they equal `first_stage_f_H` and `first_stage_f_L`, as they must. | Run again. An instrument that looked strong can be weak, and the reverse. |
| `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `lp_panel`, `lp_did`, `cragg_donald_f`, `kleibergen_paap_f` and `olea_pflueger_f` with a variable that the fixed effects or the controls explain completely; also through `pooled_with_dk_se`, `climate_annual_lp`, `climate_mediation_lp`, `run_experiment(method='panel_lp')`, `run_empirical_structural_workbench` and `run_macro_monitor`, which call the first two | A shock, control or instrument with no variation of its own, such as a shock that is constant within each country next to country effects. The result could come from rounding error, without a message. With one shock the standard error was enormous; with two instruments the first-stage F was half its value in one example. | Every shock, control and instrument has variation that the fixed effects and the controls do not explain. | Run again. These functions now raise an error that gives the position of the variable; drop it. |
| `mean_group_panel_lp`, `cce_panel_lp`, `cce_mg_panel_lp`, `smooth_lp`, `bai_perron_regression`, `quandt_andrews_supF`, `romer_romer_clean` and `monthly_dl` with variables in levels | (a) `mean_group_panel_lp` left out, without a message, the countries whose variables had very different sizes, such as GDP in billions next to a rate. (b) In the other functions a coefficient was lost when one variable was very large, such as GDP in units of the currency next to a rate. | (a) `n_entities_used` equals the number of countries with at least `min_obs` periods. (b) All the variables are in logs, rates or percent. | Run again. |
| `forecast.diebold_mariano`, `forecast.giacomini_white`, `forecast.klic_amisano_giacomini` | Statistics and p-values for `h > 1`. With overlapping errors the tests rejected equal accuracy 8 to 10% of the time at a nominal 5%. | `h = 1`. | Recompute multi-step comparisons, especially those with p-values between 0.01 and 0.10. `kernel='bartlett'` reproduces the old numbers. |
| `forecast.mcs.model_confidence_set`, `nowcast.combine.model_confidence_set`, `nowcast.combine.rank_weight` | One missing loss was enough for `forecast.mcs` to keep every model with a p-value of 1. The nowcast function gave all models zero weight, and `rank_weight` ranked the model with the missing value last. | The losses, forecasts and realized values were complete. | Check the inputs for NaN, drop the affected periods for all models and run again. |
| `forecast.combine_forecasts` and `nowcast.bates_granger`, `nowcast.inverse_mse`: weights and combined forecast | 0.92.0 to 7.1.1. (a) Bates-Granger: a constant of 1e-10 was added to the squared errors whatever their unit, which pulls the weights toward equal ones. For three variance forecasts of daily peso returns in decimals the weights were 0.95, -0.28 and 0.32 instead of 1.49, -0.71 and 0.22. (b) Inverse mean squared error: a floor of 1e-12 made models with smaller errors look alike. | (a) The root mean squared errors of the forecasts are above about 0.01, or above about 0.001 when the correlation between the errors of any two models is below 0.99. Point forecasts in percent always meet this. (b) Every root mean squared error is above 1e-6. | Run again. Multiplying forecasts and errors by 100 (by 10,000 for variances) before the call gives the correct weights in old versions too. |
| `forecast.mcs.model_confidence_set` on losses in very small units | 0.93.0 to 7.1.1. Differences between models smaller than 1e-12 counted as ties, so models that should be rejected stayed in the set with a p-value of 1. For squared errors of variance forecasts of decimal returns, p-values were wrong at a volatility of 0.3% a day and the set itself at 0.2% or less. When two models are nearly equal, such as two GARCH variants, p-values were wrong at any volatility: 1.00 instead of 0.79 at 2% a day. | The losses are errors, or squared errors, of forecasts in percent or in levels. For losses in other units, the result stands if the same call on the losses times 1e8 returns the same p-values. | Run again, or multiply the losses by a constant such as 1e8, which gives the correct set in old versions too. |
| `forecast.diebold_mariano`, `giacomini_white`, `klic_amisano_giacomini`, `crps_gaussian`, `crps_ensemble`, `combine_forecasts`, `losses_from_forecasts`, `forecast_penalized`, and the combinations and scores in `nowcast`: dated inputs | Two Series or tables of the same length with different dates, or the same dates in another order, were paired row by row without a message. In one example the Diebold-Mariano p-value was 0.67 instead of 0.08. | All inputs had the same dates in the same order, or were arrays that you had aligned. | Compare the indexes of your inputs. If they differ, put them in one table, drop the incomplete rows and run again; the functions now raise. |
| `forecast.crps_gaussian` with a standard deviation of zero | 0.92.0 to 7.1.1. The score was 0, a perfect forecast, instead of the absolute error. | Every `sigma` was positive. `nowcast.crps_gaussian` is not affected. | Run again. |
| `forecast.forecast_penalized`: `selected_features`, `summary()`, `to_frame()` and `plot()` | Coefficients below 1e-5 in the units of the data, for example growth in decimals on variables in thousands. Predictors in the model were reported as not selected. | You used only `forecast`, `coefficients` or `optimal_lambda`, which were right, or the target and the predictors are in similar units. | Take the predictors with nonzero `coefficients`, or run again. |
| `tests.breaks.bai_perron`, `tests.breaks.bai_perron_regression`, `uncertainty.bai_perron_breaks` | The selected number of breaks. Critical values fell as breaks were added, `alpha` was ignored and the number of regressors was not taken into account; 11 to 13% of samples with one true break got a second one. | You set `force_m`, or used the break dates for a number of breaks that you chose. `quandt_andrews_supF` is not affected. | Repeat the selection. For persistent series use `hac_lags='auto'`, because the default test assumes uncorrelated errors; it now warns. |
| `cointegration_modern.phillips_ouliaris`: `z_t` and `z_alpha` | Every `z_t`, and every `z_alpha` except with `lags=0`. The error is large when the residuals are serially correlated. In simulations without cointegration and with 250 observations, a 5% test never rejected when the changes of the series had an autocorrelation of 0.5, and rejected in 80% of the samples when it was -0.5. | `z_alpha` with `lags=0`. With `lags=0`, `z_t` was too close to zero by a factor of about 1 - 1/(2T): 0.2% with 250 observations. | Run every test again. The corrected statistics match those of `arch`. With strong negative autocorrelation the test itself still rejects too often. |
| `dfgls_test`: `decision` and critical values | A constant with any number of observations, or a trend with fewer than 50. The critical values were those of a very long sample. With a constant and 40 observations a 5% test rejected a true unit root 12% of the time. | The old decision did not reject the unit root, or it used a trend and 50 observations or more. The statistic does not change, except in the short samples of the row on automatic lags; there no earlier decision stands. For the p-value see the row on p-values. | Compare the statistic with the new critical values. |
| `OLSResult.f_test` and `ols(...).f_test` | (a) Standard errors clustered in two ways, or HAC standard errors with `kernel='uniform'` or a function of your own. The covariance of the restrictions could have negative eigenvalues. F was then negative with a p-value of 1, or positive and without meaning. (b) Joint tests of coefficients on variables of very different sizes, such as GDP in millions and a rate: one of them was left out, not always with a warning. | (a) The errors were clustered in one way, or not clustered with the default Bartlett kernel. (b) One coefficient was tested, or the variables tested are in logs, rates or percent. | Run again. In (a) the result is now NaN with a warning; test fewer restrictions, cluster in one way or use the default kernel. |
| `synthetic_control` in `puremacro.synthetic_control` and in `puremacro.causal`: weights, gap and placebo results | The outcome has values of about 1 or smaller, or above about 200. The search for the donor weights stopped early in the first case and failed in the second. With outcomes near 1,000 the pre-treatment fit error was typically 5 times the smallest possible one, and an effect of 1 was off by up to 7.2 in `puremacro.synthetic_control` and 1.7 in `puremacro.causal`. With outcomes near 1 it was off by up to 0.02 in `puremacro.causal`, and near 0.1 by up to 0.8. | The outcome has values between about 5 and 200, as an index or a percentage does: an effect of 1 was then right to three decimals. | Run again. The weights are now the same in any unit. |
| `panel_lp`, `panel_lp_dk`, `panel_lp_iv`, `estimate_distributional_lp`, `spatial_lp` and `spatial_did` with entity and period effects; `panel_lp_sigma_iv`, `panel_lp_two_shocks` and `panel_lp_level_vs_sigma` in `puremacro.teaching.garch_iv` with `fe="two-way"` | (a) Panels in which each entity is seen in only a few of many periods, such as a rotating survey. The means of entities and periods were removed 200 or 500 times at most, not enough there. With each entity seen in 6 of 60 periods, the response of `panel_lp` one period ahead was 0.25 instead of 0.11. (b) The three functions in `teaching.garch_iv` removed them once, which is wrong in any unbalanced panel: in one rotating panel the coefficient was 0.86 instead of 0.50. | The panel is balanced. For (a), also a panel with scattered gaps, in which most entities are seen in most periods. | Estimate again. The result now equals the regression with one dummy per entity and per period. |

### Finance, surprises and debt

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `portfolio.optimize_portfolio` and `markowitz_frontier` with returns and `cov` | The unit of `cov` was guessed from its size. A per-period covariance much larger than the sample's (stress windows, volatility forecasts) was read as annual, and an annual covariance of a calm sample as per period. Volatility and the Sharpe ratio were off by a factor of sqrt(`periods_per_year`), and Kelly weights differed from those the covariance implies. | No covariance was passed, expected returns were passed as a vector, or the per-period covariance was close to the sample's. | Run again. A covariance passed with returns is now per period. If yours is annual, pass `cov_units='annual'`; without it the result would now be wrong, with a warning in most cases. |
| `portfolio.optimize_portfolio(method='risk_parity')` | Assets that nearly offset each other (correlation close to -1) or more assets than observations. The solver stopped early without notice and the risk contributions were not equal; some were negative. | The covariance was well conditioned. As a check on an old result without binding bounds, `risk_contributions` are all 1/N. | Run again if `risk_contributions` of the old result differ from 1/N. |
| `portfolio.optimize_portfolio(method='max_sharpe')` and the tangency portfolio of `markowitz_frontier` | Results with a negative Sharpe ratio. The search could stop at a local optimum, in some cases although one asset beat the risk-free rate. | The reported Sharpe ratio was positive. | Run every case with a negative `sharpe_ratio` again. |
| `portfolio.optimize_portfolio` with a target return, without a covariance, or with `method='hrp'` | (a) A target outside the attainable range returned the nearest corner portfolio. (b) Expected returns without `cov` used a 20% volatility and zero correlation for every asset. (c) `method='hrp'` ignored `rf` in the Sharpe ratio, and ignored `cov` when returns were passed. | (a) The target was attainable. (b) A covariance or returns were supplied. (c) `rf=0` and no `cov`. | Check whether `expected_return` equals the target you asked for, and run again. Cases (a) and (b) now raise an error. |
| Portfolio functions given a labelled covariance or view | A covariance DataFrame whose assets were in another order than the returns or expected returns, or a Black-Litterman `P` given as a DataFrame or Series in another order. Labels were ignored and rows were read by position. | The labels were in the same order as the assets, or the inputs were plain arrays. | Run again. Labels are now matched by name, and a covariance with rows and columns in different orders raises an error. |
| `portfolio.black_litterman` | (a) `cvar_95` in every call: with monthly inputs it was about 3.4 times too small. (b) `expected_return`, `volatility` and `sharpe_ratio` were in the unit of the inputs although documented as annual. | (a) The inputs were annual and a monthly CVaR was wanted. (b) The inputs were annual. In both cases, only the weights or the posterior returns in `metadata` were used. | Run again. Pass `periods_per_year` (12 for monthly inputs, 1 for annual ones) to get annualized statistics. |
| Portfolio functions called without `periods_per_year` on data that are not monthly | `optimize_portfolio`, `markowitz_frontier`, `hierarchical_risk_parity`, `backtest_portfolio`, `simulate_wealth_glidepath`, `all_weather_portfolio` and `factor_attribution` annualized with 12. Daily volatility was too small by a factor of sqrt(21), and `'quarterly'` rebalancing happened every three rows. | The data were monthly or `periods_per_year` was passed. | Run again. The frequency of dated data is now recognized. For arrays without dates, pass `periods_per_year`. |
| `portfolio.backtest_portfolio`: weights and missing returns | A misspelled asset name was dropped and the other weights were rescaled to one. Weights that sum to less than one were rescaled too. A missing return gave a Sharpe ratio of 0.0. | All names matched, the weights summed to one and no return was missing. | Run again. The remaining weight is now cash that earns `rf`; divide the weights by their sum if full investment was intended. |
| `portfolio.factor_attribution`, `classify_macro_quadrants`, `all_weather_portfolio` and the backtest benchmark | Two dated inputs of equal length with different dates: rows were paired by position. Missing growth or inflation values were classified as `'deflationary_bust'`. | The inputs shared the same dates and had no missing values. | Run again. Dates are now matched. Dates stored as text are not: convert the index with `pd.to_datetime`. The same applies to `puremacro.asset_pricing`, where a `PeriodIndex` also needs `.to_timestamp()`. |
| `hfi.jk_median_target` | Every result. The function returned `(rate - asset)/sqrt(2)` and `(rate + asset)/sqrt(2)`, whatever the data. | Never. | Run again, and estimate again any VAR that used these shocks as instruments. |
| `fetch.yahoo.fetch_realized_vol` (`rv_m` and `rv_q` in `build_panel`) | Every value was too large by the square root of the number of trading days in the period: about 4.6 times monthly and 8 times quarterly. | The level did not matter. Standardized uses, such as the uncertainty composite, were affected only through the number of trading days. | Download the series again. An approximate repair divides old values by the square root of the number of daily returns in each period. |
| `hfi.gk2015_surprise`: day count | Surprises built as the documentation said, with the announcement day counted as remaining: the scale factor was T/(T-d+1) instead of T/(T-d), so surprises were too small, by 6% for 16 December 2008. | The days after the announcement were passed. | Pass `days_in_month` minus the day of the announcement. For the last seven days of a month, pass `next_month_pre` and `next_month_post`. The function cannot detect the old count. |
| `hfi.aggregate_to_period` and `hfi.jk_poor_man` | A missing surprise counted as zero, the same as a period without an announcement. | No surprise was missing. | Run again. Drop missing announcements first if you want them counted as no announcement. |
| `sovereign.fit_stochastic_dsa_from_data` and the sovereign brief on your own data | All projections: growth, the interest rate and the primary balance started at their sample means, not at the latest observation. An estimated VAR with spectral radius of 0.98 or more was scaled to 0.95 without notice. Rows on either side of missing data were treated as consecutive. | The latest observation was close to the sample mean, the VAR was clearly stationary and no row was incomplete. `simulate_stochastic_dsa` with explicit parameters is not affected. | Run again and read the new warnings. `initial_state='mean'` reproduces the earlier starting point. |
| `connectedness.spillover_index` | All values used one more forecast step than requested. The difference is large at short horizons (27.1 instead of 21.1 at one step in a simulated case) and falls slowly when the series are persistent. With a largest root of the VAR of 0.98 or 0.99, the total index moved by up to about 2 points at 10 steps, 0.9 at 20 and 0.5 at 30, and net spillovers close to zero changed sign. Panels with missing rows inside the sample also had false lags. | No row was missing inside the sample, the horizon was 20 or more and the largest root of the VAR is 0.9 or less: in simulations the indices moved by at most about 0.1 points and no net spillover changed sign. With a largest root of 0.7 or less the same holds from 10 steps. | Run again if the horizon was short, the series are persistent or rows were missing. `fevd_horizon=H+1` reproduces an old value at H. |
| `gar.fit_skewt_to_quantiles`, and growth at risk computed from its fit | The search often stopped early, with a skewness near zero. For the quantiles -4, 0.5, 2.4, 3.9 and 6.5 it gave a skewness of -0.03 instead of -0.91 and an expected shortfall at 5% of -7.1 instead of -8.7. | No simple condition: 43 of 60 random sets of quantiles had a worse fit than the best one, and `success` does not identify the good ones. | Fit every set again. Tail measures are the most affected. |
| `gar.skewt_cdf`, `gar.skewt_ppf` and `SkewTFit.expected_shortfall` | Numerical error at any number of degrees of freedom. Expected shortfall was cut at 30 scale units and came out 1.4 to 4.6% too small at the 5% tail, and 4 to 12% at the 1% tail, with 2.5 to 3 degrees of freedom. | The fit has four or more degrees of freedom and an error of about 1.5% in expected shortfall does not matter to you. Very small tail probabilities can be off by 5%. | Recompute expected shortfall. |
| `volatility.garch_midas` (`midas.garch_midas`): `theta`, `w2`, `tau`, `sigma` and the rest of the fit | 1.0.0 to 7.1.1. The search could stop before the maximum of the likelihood and still report `converged=True`. (a) Decimal returns with realized volatility as the driver (no `x_lf`): `theta` stayed at 0 and `w2` at its starting value, as if realized volatility had no long-run effect. (b) Returns in percent: the search could end at a lower maximum, sometimes with the opposite sign of `theta`; this happened in 16 of 48 short simulated samples with realized volatility and in 6 of 48 with an external driver. (c) Decimal returns and an external driver whose standard deviation is near one: `theta` was close, but `w2` stayed near its starting value. (d) An external driver in small units, such as growth in decimals: `theta` stayed at 0, in all of 12 simulated samples with decimal returns and in 5 of them with returns in percent. (e) An external driver in large units: `w2` stayed near its starting value and, when the standard deviation of the driver was near 1,000 or more, `theta` was a huge number without meaning and `loglik` was about -1e10. (f) In the first `L` periods, `tau` and `sigma` were computed with a driver of zero: with a driver near 5, `sigma` was 16% to 30% too low there in 12 simulated samples. | (a) to (e): only when `loglik` of the old result equals `loglik` of the current version on the same data. `converged` does not show it. (f): in the periods after the first `L`, or when the driver starts near zero. | Fit every model again. Between units, `theta` for realized volatility is per squared unit of the returns: for returns in decimals it is 10,000 times the value in percent. |
| `volatility.bekk_fit` | 0.92.0 to 7.1.1. Returns in decimals, or series in very different units: the search stopped near its starting values with `converged=True`. With a daily volatility of about 0.1% the log-likelihood was 3 to 10 units too low and `A` and `B` were still 0.22 and 0.95 on the diagonal. | The series have standard deviations near one, such as returns in percent. `ccc_fit`, `dcc_fit` and `garch11_fit` are not affected. | Run again. |
| Printed tables of `midas.u_midas`, `midas.beta_midas` and `volatility.garch_midas` | Small coefficients were shown as 0.000 or 0.0000, for example those of growth in decimals on a variable in thousands. | You read the coefficients from the attributes of the result, or no coefficient was shown as zero. | Print the table again. |
| `datasets.load_macro_quarterly`: column `gdp_growth_annualized` | The description said that it was inflation. It is the growth of real GDP at an annual rate, and the table has no price series. | You used it as GDP growth. | Estimate again any model that used it as inflation. For prices use `load_macro_monthly`. |

---

## 2026-12-22 — `forecast_penalized` depended on the units of the target, versions 1.1.0 to 5.2.0

**Fixed in 5.4.2.** `forecast.forecast_penalized` standardized the predictors
but not the target, while the ridge part of the elastic net, the adaptive
weights and the grid of penalties have a fixed scale. The same data in percent
and in decimals could therefore give a different penalty, a different set of
predictors and a different forecast. The target is now standardized as well, so
the result does not depend on its units, and `optimal_lambda` refers to
standardized data.

Measured on 5.2.0 with 120 observations and 30 simulated predictors, of which
four matter, multiplying the target by 0.001, 0.01, 1 and 100 and dividing the
forecast by the same number: the elastic net with `alpha=0.5, adaptive=False`
had 9, 6, 16 and 30 nonzero coefficients and forecast 3.55, 3.54, 3.34 and 2.89;
it now has 9 and forecasts 3.49 in all four cases. With the default arguments the
forecast went from 3.22 to 3.65; it is now 3.65 in all four.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `forecast_penalized`: `forecast`, `coefficients`, `selected_features`, `optimal_lambda` | The standard deviation of the target is not close to one, and `0 < alpha < 1` or `adaptive=True`. The default arguments meet the second condition. | The target had a standard deviation of one. In the example above, the plain Lasso (`alpha=1, adaptive=False`) and the plain ridge (`alpha=0, adaptive=False`) gave the same forecast, except the Lasso with a standard deviation of about 0.003; the adaptive Lasso gave the same forecast with a standard deviation of one or more. | Run again with 5.4.2 or later. On an older version, divide the target by its standard deviation before the call and multiply the forecast and the coefficients by it afterwards. |

---

## 2026-11-12 — Econometric, structural and data-provenance corrections in 6.4.0, versions up to 6.3.0

**Fixed in the published [6.4.0 release](https://pypi.org/project/puremacro/6.4.0/)** (see `CHANGELOG.md` for full details).
Eleven wrong-number or silent-substitution conditions across data connectors,
local projections, structural solvers and weak-IV/bootstrap inference are
corrected in 6.4.0:

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| Deterministic `.mod` `shocks; ... values` lists | Space-separated signed literals (`values .02 -.01 -.01;`) or successive parenthesized expressions were summed into one broadcast scalar | Comma-separated, bracketed or single-period shock specifications | Re-run multi-period deterministic scenarios that used space-separated signed values. |
| `var.identify.sign_zero` | Column orientation and full sign/zero/orthogonality verification could accept an impact column violating one restriction | Pure Cholesky or exact single-sign setups verified post hoc | Re-verify previously accepted sign/zero impact matrices. |
| BLS LAUS (`fetch.bls` / state-county labor panels) | Measure codes `04` (unemployment) and `06` (labor force) were swapped | Employment (`05`) and unemployment rate (`03`) | Rebuild saved LAUS panels and derived labor-force series from raw inputs. |
| Energy-transition fetch (`fetch.energy`) | Missing countries or failed Ember downloads silently substituted bundled repository test fixtures | Explicit offline `csv_path` or complete live downloads | Re-fetch saved energy-transition tables that could contain implicit fixture rows. |
| `dsge._sylvester.solve_generalized_sylvester_order3` | Third-order perturbation with mixed real (`1x1`) and complex-conjugate (`2x2`) stable Schur blocks omitted `T1[0,0] * T2[0,0]` on `(1,1,2)` triples | First/second-order perturbation, or third-order models with purely real Schur blocks | Re-solve third-order DSGE models with complex eigenvalues and check `diagnose_perturbation`. |
| `sovereign.dsa.simulate_stochastic_dsa` | Default `frequency="quarterly"` with `exact_compounding=True` divided percentage rates by `100` instead of quarterly `/400` (APR) or `(1 + r/100)**0.25 - 1` | `exact_compounding=False` or annual simulations | Re-run quarterly exact-compounding DSA trajectories; pass `frequency="annual"` explicitly for annual horizons. |
| `inference.weak_iv.kleibergen_paap_f` and `narrative.validate.weak_iv_summary` | Multi-endogenous ($k > 1$) calls did not form the Kleibergen–Paap (2006) reduced-rank (`rk`) Wald statistic; `weak_iv_summary` mixed partialled and unpartialled controls | Single-endogenous ($k = 1$) `kleibergen_paap_f` without exogenous controls in `weak_iv_summary` | Recompute multi-endogenous Kleibergen–Paap $F$-statistics and weak-IV summary tables. |
| `inference.smc` / `dsge.bayesian` prior initialization | Bounded priors clipped out-of-bounds draws via `np.clip`, placing point-mass atoms at `lb`/`ub` | Unbounded priors or priors with negligible tail mass outside `[lb, ub]` | Re-run SMC estimation when prior mass near `lb`/`ub` is material. |
| `var.identify.proxy.proxy_svar` | Default wild bootstrap under non-scalar reduced-form covariance $\Sigma_u$ misstated asymptotic band width (Jentsch & Lunsford 2019) | Point IRFs, or homoskedastic scalar covariance | Re-estimate proxy-SVAR confidence bands with default `bootstrap="mbb"`. |
| `trade.optimal_tariffs.evaluate_national_welfare(..., metric="geary_khamis")` | Raw state vectors, `XN` deflators and counterfactual reference prices were not anchored to baseline $\pi^{\text{base}}$ and investment purchaser prices | Non-GK welfare metrics | Recompute Geary–Khamis real-GDP counterfactual comparisons supplying `base_equilibrium`. |
| `lp.panel_lp_iv` | Used a two-step fitted-regressor plug-in instead of genuine horizon-matched two-way FE 2SLS with structural second-stage residuals | Linear panel LP (`panel_lp`) and time-series `lp_iv` | Re-estimate panel LP-IV regressions to obtain genuine two-way FE 2SLS point estimates and entity-clustered SEs. |

---

## 2026-10-22 — `STEADY_STATE()` used trajectory values, reproduced in 5.4.2

**Fixed in the published [5.5.0 release](https://pypi.org/project/puremacro/5.5.0/).** In a nonlinear trajectory, `STEADY_STATE(expr)` could
evaluate the expression at current path values although its derivative was
treated as zero. A rule such as `tax = rate * STEADY_STATE(output)` could then
change its reference as output moved. Solver convergence did not establish
that the intended equations had been solved.

Re-run affected perfect-foresight, MCP, surprise-shock, extended-path and OccBin
calculations with the correction. Models without this operator are unaffected
by this particular defect. The correction fixes the reference during path and
Jacobian evaluation. Exogenous variables inside the operator are rejected,
matching Dynare.

Terminal assignments also now retain their intended meaning: a bare `.mod`
`endval` supplies literal boundary values; `endval` followed by `steady` or the
supported `endval_steady` option requests a terminal equilibrium solve. The
native Dynare fixtures distinguish these cases with terminal values 3 and 2.
For Python calls, explicit `y_end` takes precedence; `endval` containing only
exogenous values requests a terminal steady-state solve.

See [issue #177](https://github.com/jalonso1979/puremacro/issues/177) and the
[committed reference fixtures](https://github.com/jalonso1979/puremacro/tree/main/tests/fixtures/dynare_issue_177).

---

## 2026-10-03 — the bundled ICIO table of versions up to 4.8.1 misplaced rest-of-world final demand, all versions to 4.8.1

**Not a solver defect; a second defect of the bundled data, found while
rebuilding it. The table is not shipped from 5.0.**

Rebuilding the bundled multi-country table from the public OECD release showed
two indexing defects in the aggregation that had produced it, in addition to
the damaged source recorded on 2026-09-22. In the block that reassembles the
table around the rest-of-world country (ROW), ROW's final-demand sales to the
other countries were written into the intermediate block, leaving ROW's
final-demand block empty, and the tax and value-added cells of ROW's own
final-demand columns were written into ROW's flow rows. Every number derived
from that table inherits both defects. Versions 4.6.0 to 4.8.1 also shipped a
second table, built from the clean OECD 2020 release with the corrected
aggregation (`source="oecd2020"`); 5.0 ships neither.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `load_icio_data()` without `source=`, or with `source="legacy"`, versions up to 4.8.1 | Any number computed from the returned table | `source="oecd2020"` (4.6.0 to 4.8.1) | From 5.0, `load_icio_data()` returns a table rebuilt from the MD5-checked OECD ICIO 2019 release (see [the trade data notice](spatial_and_trade_ge.md)); re-run on it or on a native table. `source="legacy"` raises `ValueError`. |
| The native readers (`load_oecd_icio_granular`, `puremacro.trade.mrio.read_oecd_native`) | None: they read the native files by labels | — | Unchanged. |

---

## 2026-10-02 — `minnesota_gibbs` Σ posterior degrees of freedom, versions 0.92.0 to 4.4.0

**Fixed after 4.4.0** (see the Unreleased section of `CHANGELOG.md`).
Bańbura, Giannone and Reichlin (2010; ECB WP 966, p. 12, eq. 7) add the
improper prior `|Ψ|^-(n+3)/2` to the dummy observations, which gives
`Ψ | Y ~ iW(Σ̃, T_d + 2 + T - k)`. `minnesota_gibbs` used `T_d + T - k`. The
posterior mean of Σ, `Σ̃ / (ν - n - 1)`, was therefore too large by the factor
`(ν - n + 1)/(ν - n - 1)`: 5.3% on a 3-variable VAR(1) with 39 observations,
1.0% on 3 variables, 4 lags and 200 quarters. Coefficient draws inherit the
scale through `Σ ⊗ (X*'X*)⁻¹`, so their posterior spread was too wide by about
half that percentage. The posterior mean of the coefficients (`A_mean`,
`intercept_mean`), `minnesota_posterior` and the marginal likelihood of
`minnesota_optimal_lambda` are unaffected.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `minnesota_gibbs` `Sigma_draws`, `nu_post`, posterior bands of `A_draws`/`intercept_draws` | always | point estimates from `A_mean`/`intercept_mean` | Re-run; the effect shrinks as `2/(T + T_d - k - n)`. |

### Are you affected?

```python
T, n = Y.shape                              # your data and lag order p
nu_old = (T - p) + (n * p + n + 1) - (n * p + 1)   # T + T_d - k as used by 4.4.0
(nu_old - n + 1) / (nu_old - n - 1) - 1     # relative overstatement of E[Σ | Y]
```

### What to re-run

- Credible bands of impulse responses, forecasts and variance decompositions
  computed from `minnesota_gibbs` draws, above all for short samples or large
  systems.

---

## 2026-10-02 — Spline and Smolyak solvers ignored `gamma` and solved log utility in their Bellman methods, versions 3.3.0 to 4.4.0

**Fixed after 4.4.0** (see the Unreleased section of `CHANGELOG.md`).
Three related errors in the built-in growth model of `puremacro.vfi.splines`
and `puremacro.vfi.smolyak`, checked against the Euler equation of the CRRA
model written out by hand:

1. Both read only `params["sigma"]`. `params={"gamma": 2}` (the spelling of
   `CollocationProblem`, `FEMProblem` and the discrete engines) silently solved
   log utility: Euler residual 0.151 (spline) and 0.0345 (Smolyak, 2 capitals)
   at the returned policy, which reported `converged=True`.
2. The spline Bellman solver (`method="bellman"`) used log utility for every
   curvature: residual 0.151 at `sigma=2`.
3. `solve_smolyak(method="bellman")` iterated on the closed-form policy
   `k'_m = alpha_m beta Y` of log utility with full depreciation and returned
   it with `converged=True` for any `sigma`, `gamma`, `delta` or `return_fn`
   (residual 0.0345 at `sigma=2`). It now raises `NotImplementedError` outside
   that case.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| spline and Smolyak `method="euler"` | `params` has `gamma` and no `sigma` | `sigma` given, or curvature 1 | Re-run on the fixed version, or pass `sigma`. |
| spline `method="bellman"` | `sigma` (or `gamma`) ≠ 1 | log utility | Re-run on the fixed version. |
| `solve_smolyak(method="bellman")` | `sigma`/`gamma` ≠ 1, `delta` ≠ 1 or a `return_fn` | log utility with full depreciation | Use `method="euler"`. |

### Are you affected?

```python
p = problem.params
curv = p.get("sigma", p.get("gamma", 1.0))
("gamma" in p and "sigma" not in p and curv != 1.0) \
    or (problem.method == "bellman" and (curv != 1.0 or p.get("delta", 1.0) != 1.0))   # True → re-run
```

### What to re-run

- Policies, value functions, marginal values and IFT gradients from these
  solvers with non-log utility (and, for Smolyak Bellman, partial
  depreciation).

---

## 2026-10-02 — `vif` on levels data with a constant, versions 2.6.0 to 4.3.0

**Fixed in 4.4.0.** `inference.collinearity.vif` reproduced statsmodels'
`variance_inflation_factor` operation for operation, including its auxiliary
regressions on the raw levels. When the regressors have means that are large
relative to their spread, those regressions cancel catastrophically and the
VIF loses digits, or all of them. With an explicit constant column a VIF is
exactly invariant to shifting any column, so the non-constant columns are now
computed on centered data; the result agrees with exact rational arithmetic
to within `0.33 * eps * max VIF` on test designs with means up to `1e9`.

Measured on 4.3.0 (statsmodels returns the same numbers): three standard-normal
regressors shifted to mean `1e7` gave 1.007122 for an exact 1.007165 (`4e-5`
relative); an interest rate next to a GDP series in yen (`2e15` scale) gave
0.053, which is impossible since every VIF is at least 1 (exact: 1.005); and
shifted random designs were up to 99% off.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `vif` | `exog` has an explicit constant column and regressors whose mean is large relative to their standard deviation (levels data) | regressors are near zero mean, or demeaned before the call; the constant column's own VIF; designs with no constant column | Re-run on 4.4.0. On affected designs the values now differ from statsmodels, which keeps the old error. |

### Are you affected?

```python
X  # your design, with a constant column
abs(X[:, 1:].mean(axis=0) / X[:, 1:].std(axis=0)).max()   # above about 1e5 → re-run
```

The 4.3.0 error grows with that ratio: below `4e-12` relative up to `1e5`,
`3e-8` at `1e6`, `1e-4` at `1e7`, and more when regressors are also nearly
collinear or trending (the GDP example above).

### What to re-run

- **Any collinearity screen on levels data** (GDP, price indices, population)
  computed with `vif` and an intercept. Demeaned or growth-rate data were not
  affected.

---

## 2026-10-02 — `solve_trade_equilibrium(method="quasi_condensed")` reported `converged=True` with a large residual, versions 4.2.0 to 4.4.0

**Fixed after 4.4.0.** The `quasi_condensed` branch of
`solve_trade_equilibrium` took its convergence flag from the quasi-condensed
(flexible) solver but its residual, flows and prices from the legacy
post-processing, evaluated at a pricing convention the quasi-condensed solve
does not use. The flag and the reported residual therefore disagreed: on a
2x2 test calibration with a 25% tariff and `tol=1e-10`, 4.4.0 returned
`converged=True` with `max_residual` 0.0487 (`residual_norm` 0.155); with
`sigma_y=0.5`, 0.498. From 5.0 the method belongs to the flexible solver only:
`solve_trade_equilibrium(method="quasi_condensed")` raises and names
`solve_flexible_trade_equilibrium(..., method="quasi_condensed")`.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_trade_equilibrium(..., method="quasi_condensed")` | any call | — | `x_sol` was the quasi-condensed solution and the flag was right for that model; the residual fields and the flows were not. Re-run with `solve_flexible_trade_equilibrium`. |
| same, with `sigma_y > 0` or an active `config` | flows, prices, CPI, terms of trade | — | These described the legacy model, not the solved one. |
| same, with `fiscal_closure`/`recycling_params`/`sigma`/`capacity_margins` | the setting was ignored by the solve | the setting was at its default | The returned equilibrium was not a solution of the requested model. |

`solve_flexible_trade_equilibrium` never used this branch; its own
`converged` and `residual_norm` were consistent.

### Are you affected?

```python
res = solve_trade_equilibrium(calib, ..., method="quasi_condensed")   # 4.2.0 to 4.4.0
res.converged and res.max_residual > res.metadata["tol"]   # True → the flag and residual disagreed
```

### What to re-run

- Any table built from the flows, prices, CPI or terms of trade of a
  `solve_trade_equilibrium(..., method="quasi_condensed")` result.

---

## 2026-10-02 — Flow properties of `FlexibleTradeEquilibriumResult` ignored the solved model, versions 4.2.0 to 4.4.0

**Fixed after 4.4.0.** The `exports`, `imports`, `cpi`, `terms_of_trade`,
`gdp` and `gdp_fc` properties of a `solve_flexible_trade_equilibrium` result
evaluated the legacy Cobb-Douglas/Leontief flow equations at `x_sol` with no
tariffs, whatever the call. Measured on 4.4.0, on a 2x2 test calibration with
a 25% tariff on intermediates from country B:

- legacy route (default configuration): exports `[60.73, 68.94]` against
  `[60.73, 69.19]` from `solve_trade_equilibrium` with the same arguments;
- quasi-condensed route, default configuration: exports `[55.87, 63.12]`
  against `[56.73, 64.26]` from a Newton solve of the same model;
- quasi-condensed route, `sigma_trade=5`: exports `[58.20, 59.86]` against the
  solved bilateral flows `[62.15, 58.26]`.

`cpi`, `terms_of_trade` and `gdp`/`gdp_fc` matched on the two
default-configuration cases; for an active configuration the legacy CPI and
terms of trade described a different model, and with `variable_markups=True`
`gdp` omitted markup profits. The properties now describe the solved model.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `exports`, `imports` | any tariff; any active configuration on the quasi-condensed route | no tariffs and the default configuration on the legacy route | Re-run. |
| `cpi`, `terms_of_trade` | active flexible configuration | default configuration | Re-run. |
| `gdp` | `variable_markups=True` | no markups | Re-run. |
| `welfare_decomposition` | — | always: it kept its historical proxy and values | Unchanged (still a proxy). |

### Are you affected?

```python
res = solve_flexible_trade_equilibrium(calib, ...)   # 4.2.0 to 4.4.0
tariffs = any(v is not None for v in res.metadata["tariff_inputs"].values())
tariffs or bool(res.metadata["active_flexible_settings"])   # True → re-run
```

### What to re-run

- Trade volumes, trade balances and terms-of-trade effects read from these
  properties for tariff scenarios or active flexible settings.

---

## 2026-09-30 — Smets-Wouters (2007) markup shocks, bundled data and replication targets, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0** (see the Unreleased section of `CHANGELOG.md`). Found by
the 30 September notebook review, like every entry dated 2026-09-30. Three
separate errors met in the Smets-Wouters (2007) evidence.

1. In the hand-coded model (`dsge.smets_wouters`), the price and wage markup
   processes were `spinf_t = crhopinf*spinf_{t-1} + epinf_{t-1}` and the same
   for `sw`/`ew`: no MA term and a one-quarter delay. SW07 (ECB WP 722,
   pp. 14-15) and the bundled Pfeifer `.mod` have `+ epinf_t - cmap*epinf_{t-1}`.
   `cmap` and `cmaw` therefore never entered the model, `estimate_sw07` returned
   their prior as their posterior, and the `epinf`/`ew` responses were wrong
   even at `cmap = cmaw = 0`. At the `.mod` calibration the inflation response
   to a unit `epinf` shock in quarters 0-2 was 0.932, 1.416, 0.255; it is 1.177,
   0.307, -0.060. The other five shocks were right.
2. The bundled `_sw07_data.csv` measured hours as `log(HOANBS/pop)`, 1/100 of
   SW07's `100*log(NFB average hours x employment / pop)`, and consumption and
   investment as chained PCE and inventories-inclusive investment rather than
   nominal PCE and fixed investment deflated by the GDP deflator (correlation
   with SW's own series: hours 0.950, investment growth 0.624). Every
   likelihood on the bundled data is affected, through the native model and
   through `sw07_pfeifer.mod` alike.
3. The replication targets -1673.72, -1686.09 and -2524.36 (log posterior,
   Laplace and harmonic-mean marginal likelihoods) were puremacro outputs cited
   as SW07 Tables 1 and 2, and the "mode" case compared the best of 200 MCMC
   draws with Table 1a posterior **means**. The cases also read their fixture
   from `tests/fixtures`, so they failed in an installed wheel (since 2.6.0).

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_sw07`, `smets_wouters._shock_irf` and anything built on them | Responses, FEVD or decompositions involving `epinf` or `ew` | The other five shocks (`ea`, `eb`, `eg`, `eqs`, `em`) | Re-run. The responses of all seven shocks now equal the `.mod` solution to 1e-12. |
| `estimate_sw07`, `sw07_observation.make_state_space` | Always: the model and the data both changed | Never | Re-estimate. Do not compare old and new log posteriors or marginal likelihoods. |
| `_sw07_data.csv` with `sw07_pfeifer.mod` (notebooks 41 and 42) | Any estimate, smoother, shock decomposition or marginal likelihood on the bundled data | Your own data | Re-run on the rebuilt file. |
| `dsge_estimation` replication cases (2.6.0 to 4.3.0) | Always | Never | The targets are now labelled puremacro regression values (-822.04, -902.83, -908.03); the mode case compares an optimised mode with the Table 1 Mode column (13 parameters, all within 6.2%). |

### Are you affected?

```python
import pandas as pd
from importlib.resources import files
d = pd.read_csv(files("puremacro.dsge") / "_sw07_data.csv", comment="#")
d["log_hours"].std()   # about 0.046: the 4.3.0 data; about 2.9: the rebuilt data
```

Any SW07 number computed on the 4.3.0 data, and any SW07 response to a markup
shock from the native model, is affected.

### What to re-run

- **Any SW07 estimation, marginal likelihood, smoother or shock decomposition**
  on the bundled data, native or `.mod`.
- **Any `solve_sw07` response, FEVD or decomposition** involving `epinf` or `ew`.
- **Any citation of -1673.72, -1686.09 or -2524.36 as SW07 results.** With the
  fixes, the optimised posterior mode on the bundled data has log posterior
  -822.04 and Laplace log marginal density -902.83. SW07's own -905.8 (Table 2)
  is computed over 1966-2004 with 1956:1-1965:4 as a training sample; since
  4.6.0 `sw07_laplace_mdd` reproduces that computation on the authors' data
  (presample and diffuse initialisation), giving -932.3, and Dynare 8 on the
  public replication files and the authors' own mode gives -923.1 with the
  file's options (puremacro at the same point: -922.4). The printed -905.8 is
  reproduced by neither and remains not a comparable target (see
  `docs/replication.md`).
- **In this repository:** notebooks 41 and 42 (English and Spanish),
  `docs/replication.md` and the JOSS draft cite the affected numbers.

---

## 2026-09-30 — `.mod` model-local variables frozen at the calibration, versions 2.0.0 to 4.3.0

**Fixed after 4.3.0.** A `.mod` model-local variable defined from parameters
only (`#cbeta = 1/(1+constebeta/100);`) was evaluated once, at the file's
calibration, and the number was inlined (from 2.7.0; the regex reader, the only
reader from 2.0.0 to 2.6.0 and a fallback since, stored it as a fake
parameter). Dynare substitutes the expression.
Every computation that re-solves the model at other parameter values therefore
used a hybrid model: parameters that appear directly in the equations moved,
the locals built from them did not.

In `sw07_pfeifer.mod`, `constebeta` enters the model only through locals, so
its likelihood was exactly flat and its posterior equalled its prior; `csigma`,
`ctrend`, `constepinf`, `calfa`, `cg`, `ctou` and `clandaw` entered only in
part. Re-solving at `csigma = 2.5` gave sd(y) = 30.1307 instead of 29.9343 (a
fresh load). On the current bundled data the log-likelihood at the
`estimated_params` initial values is -1766.35, not -1776.93, and `constebeta`
at 0.5 / 1.0 / 1.5 gives -1749.77 / -1794.92 / -1881.05 where all three used to
give -1776.93.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `load_mod(..., params=)`, `osr` and optimal-policy searches, parameter widgets, SMC, analytic gradients and NUTS, `identification()`, `LinearModel.estimate()` / `estimate_dsge` on a `.mod` model | The model has a `#` local whose right-hand side contains only parameters and numbers, and the computation moved one of those parameters | Results at the file's own calibration; locals that involve endogenous variables; models written as Python residual functions; the hand-coded `estimate_sw07` | Re-run with the fixed release. |
| `load_mod(..., params=)` with a `steady_state_model` or `initval` block | The block depends on an overridden parameter | No such dependence | It raised `SteadyStateError`; it now re-evaluates the block at the overrides. |
| Parameter or variable names that are Python keywords (`lambda`, `yield`) | Always | Other names | They raised `SyntaxError` or `ValueError`; they now parse. |

### Are you affected?

Look for a line starting with `#` in the `model;` block whose right-hand side
contains only parameters and numbers. If there is one, and you ran any
computation in the first row at parameter values other than the file's
calibration, you are affected.

### What to re-run

- **Any estimation, identification analysis, `osr` search, gradient or
  comparative-statics result** from such a `.mod` file.
- **In this repository:** notebooks 41 and 42 and curso T02_E
  (`sw07_pfeifer.mod`).

---

## 2026-09-30 — `identification()` evaluated at a mixture of the calibration and the requested point, versions 2.6.0 to 4.3.0

**Fixed after 4.3.0.** `dsge.identification` and `LinearModel.identification`
computed every reported quantity (ranks, `is_identified`, singular values,
condition numbers, null-space combinations, collinearity, Ratto strength) from
a mixture of the calibration and the point the user asked about. Each
structural column moved only its own parameter off the calibration; the shock
and measurement-error columns used the calibrated solution, with names-only
`SE_`/`CORR_` taken at 1 and 0 rather than the declared values; and the
one-sided fallback differenced against the calibrated solution (on an AR(1) it
returned -78,594.7 where the true value is 1.78). `prior_mc` jittered the base
values by 5% instead of drawing from the priors. Separately, `build_dynare`
detects the predetermined variables numerically at the calibration, so a lag
calibrated to 0 was dropped from every re-solve and every derivative with
respect to its coefficient was exactly zero.

Genuinely unidentified parameters could be reported as identified (a `k1*k2`
pair in a `.mod` whose prior means differ from the calibration showed ranks
2/2/2/2 instead of 1/1/1/1), and identified ones as unidentified: SW07's
`crhoms`, `crhopinf`, `crhow`, `cmap` and `cmaw`, calibrated at 0, had
sensitivity exactly 0, with ranks 29/31/29/29 of 36 on the default call instead
of 34/36/34/34.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `identification()` with `params={...}`, `p_dict`, `EstimatedParams` or a names list on a `.mod` with `estimated_params` | The analysed point (values, INITVALs or prior means) differs from the calibration | The point is the calibration and none of the rows below applies | Re-run. |
| The default call on a `.mod` with `estimated_params` | INITVALs or prior means differ from the calibration | They equal it | Re-run. |
| `prior_mc > 0` | Always | Never | Re-run; the identification rates were not prior-based. |
| A parameter on, or within one finite-difference step of, a declared bound | Always | Away from bounds | Re-run. |
| `build(..., linearize="level")` models | A positive steady state, even at the calibration | Log-linearised or zero-steady-state models | Re-run. |
| `SE_<shock>`, `CORR_<s1>_<s2>` or `ME_<obs>` given by name | The declared shock covariance is not the identity, or a measurement error is declared, even at the calibration | Identity covariance, no measurement error | Re-run; names-only `SE_`/`ME_` now use the declared values. |
| `build_dynare` / `load_mod` models | A lag coefficient is 0 at the calibration and an analysed parameter, or the requested point, makes it nonzero | No lag calibrated to 0 | Re-run. |
| `LinearModel.estimate(check_identification=True/"raise")` | Any of the conditions above at the estimation's starting point | As above | The pre-flight could let an unidentified model through or raise spuriously. |

### Are you affected?

Only results computed at the calibration, with no `prior_mc`, away from
bounds, on a model not covered by the last four rows of the table, were
correct. Otherwise re-run with the fixed release. Note that a requested point
with no unique stable solution now raises `ValueError`.

### What to re-run

- **Any identification analysis in the cases above**, including ranks and
  strength rankings reported for Smets-Wouters (2007).
- **In this repository:** notebook 45 calls `identification()` at the
  calibration, where the defect does not bite; its numbers are unchanged.

---

## 2026-09-30 — two-asset HANK sequence-space solver, versions 3.1.0 to 4.3.0

**Fixed after 4.3.0.** Results of the two-asset solver before this fix are not
valid. The household iteration never converged: it settled into a 2-cycle
(sup-norm change 0.39) while `converged` was always True. With the default
calibration β(1+r_a) = 1.0146 > 1, so all illiquid wealth sat at the grid
ceiling a_max = 30. The Fake-News Jacobians had no anticipation terms (their
strict upper triangles were zero) and no ex-ante date shift for r_b, and
wealth leaked where b' > b_max was clipped. The general-equilibrium response to
a monetary shock therefore depended on the horizon: after a 25 bp cut, impact
consumption was -0.0038 at T = 16, +0.0014 at T = 20, -0.0045 at T = 30 and
-0.0027 at T = 40, and the responses did not decay.

With the fix the same calls give +0.0031 at every horizon from 16 to 300 and
the responses decay; the steady state has A = 4.59, B = 0.61 and a
hand-to-mouth share of 0.39, with no mass at a_max. The defaults change (β
0.985 to 0.98, `r_b_ss` 0.01 to 0.005, `r_a_ss` 0.03 to 0.0125, `chi_0` 0.25 to
1.0, `a_max` 30 to 40, `b_max` 15 to 10, new `a_bar = 0.25`),
`steady_state["Y"]` is C + CHI, and the Jacobians are those of the household
sector closed by the income rule z_t N = Y_t - r^b_t B_{t-1} - r^a_t A_{t-1},
under which total wealth A + B is constant in equilibrium.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_two_asset_hank_sequence_space` | Always | Never | Re-run with the fixed release; its calibration differs, so compare shapes, not levels. |
| `solve_hank_bridge` on `hank_two_asset.mod`, `HANKModel` with `assets = 2` | Always | Never | Re-run. |
| One-asset solver (`solve_hank_sequence_space`, `hank_ssj.mod`) | — | Always: its results are bit-identical | Nothing to do. |

### Are you affected?

Any number from the three two-asset surfaces above on 3.1.0-4.3.0. An
illiquid-wealth steady state equal to `a_max`, or a response whose sign
changes with the horizon `T`, is the signature.

### What to re-run

- **Any two-asset HANK response, Jacobian or steady state.**
- **In this repository:** notebook 46 (English and Spanish) printed impact
  consumption -0.0038 while its text says it rises; the call now gives +0.0031.
  The fixed solver is a stylised teaching model checked against brute-force
  Jacobians, budget identities and horizon invariance, not against published
  two-asset results.

---

## 2026-09-30 — Markov-switching VAR estimation, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** The EM M-step of `var.regime.ms_var_fit` updated the
shared AR matrix by unweighted OLS, ignoring the regime covariances. When the
regime variances differ, that step does not maximise the EM objective: the
log-likelihood could fall across iterations and the fit stopped below the
maximum-likelihood estimate while reporting `converged=True`. An absolute ridge
of 1e-8 on every regime covariance also made the estimates depend on the units
of the data. The docstring claimed the function reproduces Hamilton (1989); it
estimates a different model, a switching intercept and variance (MSIH) with a
shared AR matrix.

On Hamilton's GNP growth data (K = 2, p = 4) the default call returned loglik
-180.48, not converged; its low-intercept regime had a positive intercept
(0.31), P(stay) = 0.87 and covered 66 of 131 quarters. The corrected fit gives
loglik -179.16, intercepts 1.21 and -0.06, P(stay low) = 0.79 and 35 low-mean
quarters. With one variable in units 1e-4 times smaller, the old fit lost 173
log-likelihood points.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `ms_var_fit` estimates, filtered and smoothed probabilities, and `girf` built on them | Regime variances that differ, or a variable with small absolute variance (for example rates in decimals) | Regime variances nearly equal and variables of unit scale (the bundled business-cycle example moves little: accuracy 98.0% to 97.2%) | Re-estimate; check `loglik_path`, `converged` and `sigma_at_floor`. |
| Claims that `ms_var_fit` reproduces Hamilton (1989) | Always | — | Use statsmodels `MarkovAutoregression(k_regimes=2, order=4, switching_ar=False)` for Hamilton's Table I. |

### Are you affected?

Re-fit with the fixed release and compare `loglik`: a higher value means the
old estimate was not the maximum. On the old release a result with
`converged=False`, or with `n_iter` equal to the cap (100 by default), is a
sign that it stopped early.

### What to re-run

- **Any `ms_var_fit` regime dating, transition matrix or regime-dependent
  response.**
- **In this repository:** notebook 16 and the example `ms_var_business_cycle`.

---

## 2026-09-30 — dynamic-panel two-step Windmeijer standard errors, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** `dynpanel.ab_gmm` and `dynpanel.bb_gmm` with the
defaults `two_step=True, windmeijer=True` computed their standard errors with
the derivative of the weight matrix evaluated at the step-2 residuals.
Windmeijer (2005) and Stata use the one-step residuals. Coefficients were not
affected. Separately, `collapse=False`, which is Stata's default layout, raised
`LinAlgError` ("step1 weight Z'HZ: matrix is not positive definite") for any
model with two or more lags of the dependent variable or with lagged exogenous
regressors, because an all-zero instrument column was kept.

Whatever the `collapse` setting, a weight matrix that is singular for any other
reason (for example an instrument column that is a linear combination of others,
which `collapse=False` on unbalanced panels and year dummies in system GMM both
produce) is now inverted with the Moore-Penrose generalized inverse, as xtabond2 does, and
the result's `notes` record its rank (a `RuntimeWarning` repeats it). In that
case `n_instruments` reports the rank of the step-1 weight matrix (xtabond2's
`e(j)`) rather than the number of columns of `Z`. Two-step results with a
singular step-2 matrix depend on the generalized inverse and may differ from
xtabond2; a singular step-2 matrix does not reduce `n_instruments` or the
Hansen J degrees of freedom.

On Stata's abdata example ([XT] xtabond Example 4), with the dead column
removed by hand, the old standard errors were 1.4% to 68% too large (`w`:
0.2602 against 0.1546), so inference was too conservative there. On the default
collapsed layout the error is usually below 2% and runs in either direction
(old against corrected: 0.554759 against 0.564362 for `ab_gmm` and 0.084758
against 0.082478 for `bb_gmm` on simulated panels; up to about 4% on abdata). The fixed `ab_gmm`
reproduces every published coefficient and standard error of xtabond Examples
1, 2 and 4.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `ab_gmm`, `bb_gmm` standard errors, z-statistics, p-values, intervals | `two_step=True` and `windmeijer=True` (the defaults) | `two_step=False`, or `windmeijer=False`; coefficient estimates in every case | Re-run and replace the reported standard errors. |
| `diagnostics.windmeijer_correction` called directly | Without the new `residuals_step1=` | With it | Pass the one-step residuals; the old call warns. |
| `collapse=False` | `lag_dep_var >= 2`, lagged exogenous regressors or gaps | Other layouts | It raised; it now prunes the dead columns, as Stata does. |
| A singular weight matrix (any `collapse`) | Linearly dependent instrument columns | Full-rank weight matrices | Moore-Penrose generalized inverse; `notes` record the rank and `n_instruments` reports it. Two-step results with a singular step-2 matrix may differ from xtabond2. |

### Are you affected?

Every two-step fit with the Windmeijer correction, that is every call with the
default settings. Only the standard errors and what is built on them change.

### What to re-run

- **Two-step dynamic-panel fits:** replace their standard errors. To match
  Stata `xtabond`, use `collapse=False` (and `two_step=False, robust=False` for
  its one-step homoskedastic VCE).

---

## 2026-09-30 — Minnesota prior mis-centred for λ₂ ≠ 1, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** In `var.bvar._build_minnesota_dummies`, the dummy
observations behind `minnesota_gibbs`, its marginal likelihood and
`minnesota_optimal_lambda` wrote each (lag, variable) cell once per equation,
and the last equation won. With the default λ₂ = 0.5 the own first lag of every
variable except the last one listed was centred on 0.5 instead of 1 (the random
walk), with prior s.d. λ₁λ₂ instead of λ₁; the last variable had λ₂ ignored in
the cross equations; and results depended on the column order. In the
tight-prior limit (λ₁ = 1e-4) `minnesota_gibbs` returned A1 = diag(0.5, 0.5,
1.0) instead of I. The conjugate Normal-inverse-Wishart prior cannot encode
λ₂ ≠ 1 at all: Bańbura, Giannone and Reichlin (2010) impose it "under the
condition that θ = 1". The validation case was pinned at λ₂ = 1, the one value
at which the bug cannot show.

The block is now BGR eq. (5); the NIW paths default to λ₂ = 1, and any other
value warns and uses 1. On a 3-variable VAR(1) with T = 200 and the defaults,
the Gibbs posterior mean of A1[0,0] moves from 0.501 to 0.545.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `minnesota_gibbs`, `minnesota_optimal_lambda`, their marginal likelihood | λ₂ ≠ 1, which includes the old default 0.5 | λ₂ = 1 | Re-run. For a posterior mean with λ₂ < 1, use `minnesota_posterior`; there is no NIW posterior with λ₂ < 1. |
| `minnesota_posterior`, `bvar_sv` | — | Always | Nothing to do. |

### Are you affected?

```python
res = minnesota_gibbs(...)   # your call on 4.3.0 or earlier
res["lambda2"]               # any value other than 1.0 (0.5 by default) → affected
```

### What to re-run

- **Any analysis built on `minnesota_gibbs` or `minnesota_optimal_lambda`.**
- **In this repository:** the examples `bvar_fan_chart` (h = 4 80% band
  [-0.876, +0.692] becomes [-0.947, +0.707]), `posterior_predictive_fan`,
  `mcmc_diagnostics` (chain mean of A1[0,0] 0.51 becomes 0.56),
  `gk_robust_from_gibbs` and `glp_lambda_search` (selected λ₁ 0.2 becomes 0.3).

---

## 2026-09-30 — synthetic DiD intervals, and silent DiD for outcomes in large units, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** Two defects in `did.synthetic_did`, and in
`sdid_multi_cohort` through its point estimates.

1. **Under-covering intervals.** `se`, `lo` and `hi` came from a bootstrap that
   resampled the donor units only and held the treated units fixed, with a
   percentile interval, so the treated units' own noise was left out. With one
   treated unit a nominal 90% interval covered the truth 50-67% of the time in
   Monte Carlo, and the reported `se` was about half the true s.d. (notebook-29
   design: mean 0.13-0.14 against 0.23-0.24). On the documentation example with
   8 treated units the `se` was 0.019 against a true s.d. of about 0.057.
2. **Silent collapse to difference-in-differences.** When SLSQP reported
   non-success, the weights fell back to uniform (1/N_co for ω, 1/T_pre for λ)
   without a warning, so τ̂ was the plain DiD estimate. SLSQP's tolerance is
   absolute, so this happened mainly for outcomes in large units (notebook-29
   data times 10 or more, levels in the hundreds). On the paper's California
   Prop 99 data puremacro returned -27.35, the DiD value, instead of the SDID
   -15.6.

The noise level σ̂ was also demeaned period by period rather than as in the
paper's eq. (2.2); point estimates move by about 1e-2 (notebook 29: -4.0940 to
-4.0827).

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `synthetic_did` `se`, `lo`, `hi` | Always | `n_boot=0` (no inference) | Re-run. The default is now the placebo estimator (Algorithm 4) for one or two treated units and the unit bootstrap (Algorithm 2) otherwise; report the placebo `se` for one or two treated units. |
| `synthetic_did` and `sdid_multi_cohort` point estimates | The weight solve failed: uniform weights | The weights are not uniform | Re-run; the fixed solver is scale-free and warns if unconverged. |
| All point estimates | Always, by about 1e-2 through σ̂ | — | Re-run if the second decimal matters. |

### Are you affected?

```python
import numpy as np
res = synthetic_did(...)                          # your call on 4.3.0 or earlier
np.allclose(res.omega.values, 1 / len(res.omega)) # True → the reported "SDID" was DiD
```

Every reported SDID standard error or interval is affected.

### What to re-run

- **Every SDID analysis**, point estimates for outcomes in large units and all
  intervals.
- **In this repository:** notebook 29 (English and Spanish; its stored 90%
  interval excludes the true effect), `docs/did.md` and the example
  `synthetic_did_california_prop99`, which uses simulated data despite its name.

---

## 2026-09-30 — Callaway-Sant'Anna aggregation, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0; the default changes.** `did.callaway_santanna` computed
its group-time effects ATT(g, t) correctly but aggregated them with **equal
cohort weights**, and presented the result as the Callaway-Sant'Anna
estimator. The paper weights every aggregate by cohort size (arXiv:1803.09015v4:
event study eq. 3.4; overall summaries eqs. 3.10-3.12). `att_overall` was the
plain mean of the post-treatment ATT(g, t) cells, which matches none of the
paper's overall parameters. The documentation disclosed the unweighted rule but
attributed it to CS, and the teaching material had the comparison backwards:
puremacro's own `sun_abraham` returned CS eqs. 3.4 and 3.10 exactly.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `att_event_study` | Two or more cohorts identify an event time and they differ in size | All cohorts at that event time have equal size, or equal ATT(g, g+e) | Re-run. Noiseless example: **2.0 against 2.6** at e = 0 with cohorts of 10 and 40 units. |
| `att_overall`, and the legacy dictionary's `overall_att` | Any heterogeneity in ATT(g, t) | Every ATT(g, t) is equal (then all overall summaries coincide) | Now θ^O_sel (eq. 3.11); `aggregation=` selects the others. Notebook 10: 1.1292 to 1.1379; curso T05_C: 7.890 to 6.391 (there `aggregation="simple"` keeps 7.890 and is the cell-average estimand). |

### Are you affected?

With the fixed release, `callaway_santanna(..., aggregation="unweighted")`
reproduces the old numbers exactly. Run it next to the default: where the two
differ, your old result was not the Callaway-Sant'Anna estimand.

### What to re-run

- **Any Callaway-Sant'Anna event study or overall ATT** on a panel whose
  cohorts differ in size and whose effects differ across cohorts or over time.
- **In this repository:** notebooks 10 and 15, curso T05_C and T05_D,
  `docs/did.md`, the example `did_callaway_santanna_demo` (1.0142 to 1.0278)
  and the 2.0 tour `00_whats_new_in_puremacro_2_0` (English and Spanish; overall
  ATT 1.1876 to 1.0904, its event study unchanged because its two cohorts have
  the same size).

---

## 2026-09-30 — Sun-Abraham standard errors, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** `did.sun_abraham` aggregated the per-cohort standard
errors as if the cohorts were independent, `sqrt(Σ w_g² se_g²)`. Every cohort's
2×2 comparison subtracts the same control units, so the cohort estimates are
correlated. Since 1.10.0 the bands `lo`/`hi` have been built from this `se`
(before 1.10.0 they had the separate error described in the 2026-09-03 entry),
so they inherited it. The error goes either way: with serially correlated or
trending errors the `se` was 0.74 times the Monte Carlo s.d. in our runs (0.62
in the verification), and 90% bands covered 77%; with iid errors at adjacent
cohorts it was up to 1.40 times too large. Point estimates stand.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| Event-study `se` (0.92.0 to 4.3.0), `lo`/`hi` (1.10.0 to 4.3.0) | Two or more cohorts contribute to an event time | One cohort per event time | Re-run; the `se` is now the bootstrap s.d. of the aggregate over joint unit-level draws (SA 2021, Prop. 6). |
| `att_overall` | No standard error was reported | — | Now `att_overall_se`/`_lo`/`_hi`. |
| `honest_did` fed with a Sun-Abraham event study | As in the first row | As in the first row | Re-run; pass `event_study_vcov` to `honest_did(sigma=)`. |

### Are you affected?

Any event time with more than one contributing cohort. In a unit-trend panel
the e = 0 `se` goes from 0.111 to 0.174 (closed form 0.170).

### What to re-run

- **Any Sun-Abraham event-study `se` or band** at an event time with more than
  one contributing cohort, and any `honest_did` run built on one.
- **In this repository:** notebooks 10 and 15 and curso T05_C.

---

## 2026-09-30 — lag-augmented local projections, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0; the default changes.** `lp.la_lp` (and `lp.la_lp_iv`,
from 4.0.0) added `extra_lags = max(horizons)` lags at every horizon, and gave
controls only `n_lags` lags; the method was credited to Plagborg-Møller and
Wolf (2021), with an unsourced "p_aug = p + h" rule. The lag-augmented local
projection of Montiel Olea and Plagborg-Møller (2021, *Econometrica* 89(4))
adds a single lag. The old default stays asymptotically valid, but its
finite-sample coverage is worse and its bands wider: at T = 228 it covered
0.79-0.84 against 0.84-0.87 for one extra lag (nominal 0.90). The estimate at a
given h also depended on the largest horizon requested, and `horizons=[0]` had
no augmentation.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `la_lp`, `la_lp_iv` point estimates and HC0 bands | `extra_lags` not passed, or any call with `controls=` | An explicit `extra_lags`, no controls | Re-run. Romer-Romer tax LP (T = 228, H = 20): 2-year response -3.15 becomes -2.86, and the peak moves from -3.15 at h = 8 to -2.87 at h = 10. |

### Are you affected?

```python
res = la_lp(df, y, x, horizons=H, n_lags=p)   # your call on 4.3.0 or earlier
res["p_aug"].iloc[0] > p + 1                  # True → the old default augmentation
```

Any call with `controls=` is also affected. To reproduce an old number exactly
with the fixed release, pass `extra_lags=max(horizons), control_lags=n_lags`.

### What to re-run

- **Any `la_lp` / `la_lp_iv` result** made with the default `extra_lags` or
  with `controls`.
- **In this repository:** notebooks 14 and 50, curso T04_A and T05_B,
  `notebooks/course` lesson 06, `docs/lp.md` and the example `la_lp_pmw_demo` (notebook 14's
  specification-curve median goes from -2.30 to -2.64).

---

## 2026-09-30 — fixed-b critical values, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** The hard-coded Bartlett fixed-b table behind
`inference.llsw_critical_value` and the `llsw_cv_90` key of
`inference.hac_fixed_b` did not match Kiefer and Vogelsang (2005, Table I). Its
comment cited Lazarus, Lewis, Stock and Watson (2018) Table 2, which holds
bandwidth constants, not critical values, and its two-sided 1% values came from
no published table. From about b = 0.1 the values were too small, and the
shortfall grows with b. The old code interpolated linearly between its wrong
b = 0.1 and b = 0.2 rows, so every b in between is affected: the two-sided 5%
value was 1% below the correct one at b = 0.10, 3% at b = 0.12, 5% at b = 0.15
(2.265 instead of 2.386), 9% at b = 0.2 and 14-20% from b = 0.3 (3.96 instead of
4.771 at b = 1). Tests therefore over-rejected and intervals were too narrow.
The two-sided 1% values were too small at every b from 0.05. Below b = 0.1 at
the 10% level, and up to b = 0.08 at the 5% level, the values were too large,
by up to 8% at b = 0.02, so those tests were conservative (a nominal 10% test
rejected 8.6% of the time at b = 0.05).

| b | Nominal 5% rejected | Nominal 10% rejected | Nominal 1% rejected |
|---|---|---|---|
| 0.05 | 4.5% | 8.6% | 1.1% |
| 0.10 | 5.4% | 9.9% | 1.5% |
| 0.12 | 5.7% | 10.3% | 1.6% |
| 0.15 | 6.2% | 11.0% | 1.8% |
| 0.2 | 7.0% | 12.1% | 2.1% |
| 0.5 | 9.3% | 15.4% | 2.9% |
| 1 | 8.8% | 16.3% | 1.8% |

(null rejection rates of the `hac_fixed_b` t-statistic against the old
`llsw_critical_value(b, alpha)`, iid N(0,1) data, T = 200, averaged over
200,000 draws of the variance estimate. With the corrected values the same
tests reject 4.8-5.0%, 9.5-10.1% and 1.0%.)

Lazarus, Lewis, Stock and Watson recommend the Newey-West bandwidth
S = 1.3√T, that is b = 1.3/√T. That b lies between 0.1 and 0.2 for T between
about 42 and 169.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `llsw_critical_value`, `hac_fixed_b(...)["llsw_cv_90"]` | b above 0.1 at any level (at 5%, from b = 0.1), the shortfall growing from about 1% at b = 0.1 to 9% at b = 0.2 (two-sided 5%) and more above; alpha = 0.01 from b = 0.05; below b = 0.1 at 10% and up to b = 0.08 at 5%, values too large (conservative) | The default b = 0.10 at alpha = 0.10: the old 1.86 compares with 1.861. `hac_fixed_b` now looks its value up at b_eff = (floor(bT) + 1)/T, which gives 1.871 at T = 200 and 1.902 at T = 50; the old 10% test rejected 9.9% and 10.4% of the time there. | Re-run the test or interval. Old and new two-sided values at b = 1: 3.05/3.96/6.29 become 3.764/4.771/7.083 at 10/5/1%. |
| `hac_fixed_b` standard errors, t-statistics, `vcov` | — | Always, apart from a one-lag rounding fix for b·T such as 0.29·100 | Nothing to do. |
| An alpha outside {0.2, 0.1, 0.05, 0.02, 0.01}, or b outside (0, 1] | It was silently snapped or clamped | — | It now raises `ValueError`. |

### Are you affected?

```python
from puremacro.inference import llsw_critical_value
llsw_critical_value(0.15, 0.05)  # 2.265 on 4.3.0 and earlier; 2.386 fixed
llsw_critical_value(1.0, 0.05)   # 3.96 on 4.3.0 and earlier; 4.771 fixed
```

If your b was above 0.1, or your level 1%, re-run. At b = 0.10 and the 5% level
the old test rejected 5.4% of the time at T = 200 and 5.8% at T = 50; decide
whether that margin matters for your result.

### What to re-run

- **Any test or interval built with `llsw_critical_value` or `llsw_cv_90`** at
  b above 0.1, or at alpha = 0.01. This includes the LLSW rule b = 1.3/√T for
  samples of about 42 to 169 observations. No notebook or example in this
  repository uses them.

---

## 2026-09-30 — AKM shift-share standard error, versions 2.4.0 to 4.3.0

**Fixed after 4.3.0.** `se_akm` of `bartik.shift_share_iv`, and therefore the
default `se`, t-statistic, p-value and interval, did not implement Adão,
Kolesár and Morales (2019) whenever the regression had unit-level controls
besides the intercept, or exposure shares that do not sum to one. The code
residualised the raw sector shocks on a share-weighted constant; AKM use X̂, the
regression of the control-partialled instrument on the shares (Remark 5,
eqs. 28 and 39). There was also no way to cluster sectors (eq. 40). The error
goes either way: on the ADH data of the ShiftShareSE vignette the standard
error was 0.1816 instead of 0.2101 (13.5% too small); on a synthetic case with
one regional control it was 0.4117 instead of 0.2120.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `shift_share_iv` AKM standard error and inference | Controls besides the intercept, or shares that do not sum to one | Intercept only and complete shares (for example the `docs/spatial.md` example) | Re-run. Pass `sector_clusters=` when shocks may be correlated within groups of sectors (3-digit SIC clusters reproduce the vignette's 0.2403730). `akm_shocks="residualized"` gives the old number. |

### Are you affected?

```python
import numpy as np
np.allclose(shares.sum(axis=1), 1.0)   # False → affected
# also affected if you passed controls besides the intercept
```

### What to re-run

- **Any AKM standard error, test or interval** from a regression with controls
  or incomplete shares. No notebook in this repository uses them.

---

## 2026-09-30 — MCMC diagnostics: Geweke z-scores and effective sample size, versions 0.92.0 to 4.3.0

**Fixed after 4.3.0.** `mcmc.geweke_z` estimated the long-run variance of each
segment with a Bartlett window of only 5-7 lags on the default segments, far
too short for autocorrelated MCMC output. With positively autocorrelated chains
(random-walk Metropolis and Gibbs, the only kind `estimate_dsge_bayesian`
passes to it) the variance was underestimated, so stationary chains were
declared non-converged far more often than the nominal 5%: with 5,000
stationary AR(1) draws, 9% of the time at φ = 0.5, 29-33% at 0.9, 46-49% at 0.95
and 76% at 0.99, against 6%, 7%, 9% and 19% now (7% at 0.99 with 50,000
draws). These were false alarms, not false passes. With antithetic chains the
old estimator was mildly conservative.

`mcmc.effective_sample_size` summed autocorrelation pairs from lag 1 with no
monotone step. It could never exceed n, and it returned exactly n whenever the
lag-1 plus lag-2 autocorrelation was negative, the typical case for antithetic
chains (true ESS about 3n at φ = -0.5).

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `geweke_z`, `geweke_z_<param>` and `geweke_z_max` of `estimate_dsge_bayesian` (from 2.1.0), `trace_summary` | Persistent chains: the absolute z-score was inflated | Chains with negligible autocorrelation | Re-run the diagnostics. `geweke_z(..., spectrum="bartlett")` reproduces the old numbers. |
| `effective_sample_size`, NUTS bulk and tail ESS | Antithetic chains; noisier for positively autocorrelated ones | — | Re-run; NUTS ESS shifts by a few percent (notebook 43: 87.2 to 90.6). |
| `gelman_rubin` | — | Always: it is the classic statistic, unchanged | Use the new `split=True`, or `trace_summary()["R_hat_split"]`, to detect within-chain drift. |

### Are you affected?

A |z| between 2 and about 5 on a long, well-mixed random-walk Metropolis
chain, reported by 4.3.0 or earlier, was probably a false alarm. On the
synthetic AR(1) Bayesian test model, `geweke_z_max` goes from 1.19 to 0.78.

### What to re-run

- **Convergence diagnostics** of Bayesian DSGE estimation and of any chain
  passed to `geweke_z` or `effective_sample_size`.
- **In this repository:** the example `mcmc_diagnostics` and notebook 43's ESS
  table.

---

## 2026-09-30 — real-time nowcast replays used later vintages, versions 4.1.0 to 4.3.0

**Fixed after 4.3.0.** With `as_of` set before the panel's last vintage,
`realtime_nowcast` computed its news decomposition (`forecast_old`, `revision`,
`news_table`, `revision_table`), `vintage_history` and `news_vs_noise_test`
against vintages published **after** `as_of`: the default baseline was the
panel's second-to-last vintage. When `as_of` was that vintage, the
decomposition was identically zero, and `summary()` could print "Analytical
Identity Error ... (< 1e-10)" while the error was about 1e-2. In an example
with five monthly vintages and `as_of` on the second, the decomposition changes
from forecast_old -0.0828 / revision +0.0270 (error 2.7e-2, baseline the fourth
vintage) to +0.1002 / -0.1560 (error 5.6e-17, baseline the first).

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `news_decomposition`, `vintage_history`, `news_vs_noise_test` | `as_of` earlier than the panel's last vintage | No `as_of` | Re-run the replay. |
| The point nowcast, `forecast_sd`, factors and loadings | — | Always: they were already point-in-time | Nothing to do. |
| Code reading `vintage_history["nowcast"]` | Always | — | Read `vintage_history["last_observed_value"]`: the column always held the last observed data value, never a model nowcast. |

### Are you affected?

Any pseudo-real-time replay that passed `as_of`. Calls without `as_of` change
only in the relabelled `vintage_history` columns.

### What to re-run

- **Any pseudo-real-time news decomposition or news-versus-noise test** made
  with `as_of`. Notebook 59 uses the latest vintage, so its numbers do not
  change; only its printed summary block does.

---

## 2026-09-30 — Gertler-Karadi units (2.3.0 to 4.3.0) and the sign of futures-price surprises (0.92.0 to 4.3.0)

**Fixed after 4.3.0.** Two conventions that the documentation did not state
led to wrong numbers.

1. `GertlerKaradiResult.irf` / `to_frame()` has always held **level**
   deviations x_t - x_ss, because the model is linearised in levels.
   Multiplying them by 100 and calling the result "%" is wrong for every
   variable whose steady state is not 1. At the default solve (OccBin, a -5%
   capital-quality shock), impact values in percent are: capital -5.06 (not
   -28.66; trough -13.49, not -76.38), net worth -49.15 (not -67.88),
   investment -7.10 (not -1.01), output -1.60 (not -1.35), consumption -0.65
   (not -0.35). Q is unaffected because Q_ss = 1.
2. `hfi.gk2015_surprise` returns `post - pre`, scaled, and its docstring
   accepted a futures **price** or an implied rate. With prices (quoted as
   100 - rate) the surprise came out sign-reversed: a 25 bp tightening gave
   -0.5 instead of +0.5. That flips proxy-SVAR responses (`proxy_svar` applies
   no sign normalisation by default) and swaps Jarociński-Karadi monetary and
   information shocks.

`aggregate_to_period` also sums surprises within the calendar month, whereas
Gertler and Karadi (2015, footnote 11) use a period average; results that claim
to replicate their monthly instrument should use the new `method="gk2015"`.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_gertler_karadi` results reported in percent | The level deviations were multiplied by 100 | Level deviations reported as such; Q | Use `to_frame(units="pct")`. |
| `gk2015_surprise` and what is built on it | Futures prices passed as inputs | Implied rates passed as inputs | Re-run with `quote="price"`, or pass implied rates. |

### Are you affected?

```python
res = solve_gertler_karadi()
res.to_frame()["K"].iloc[0]   # -0.2866: a level deviation (K_ss = 5.66), i.e. -5.06%, not -28.66%
```

For the surprise: if your inputs were prices near 95 rather than rates near 5,
your surprises have the wrong sign.

### What to re-run

- **Any Gertler-Karadi response reported in percent**, and **any proxy-SVAR or
  information-shock decomposition** built from price-quoted surprises.
- **In this repository:** curso T02_F (English and Spanish) printed the
  mis-scaled numbers, and the example `hfi_gertler_karadi` used a pure-noise
  instrument quoted as prices.

---

## 2026-09-30 — Blanchard-Quah responses of variables in levels, all versions (documented behaviour, now selectable)

**Changed after 4.3.0; the default is unchanged.** `var.identify.bq_svar`
cumulates the response of every variable, which is right only when every
column of `Y` is differenced, and its result docstring called the output the
"level response of each variable". For the canonical Blanchard-Quah system
(Δlog GNP, unemployment rate in levels), the unemployment response came back as
a running sum that converges to a nonzero constant instead of returning to
zero, and so did its bands; in a known-DGP check it gave +0.687 at h = 40
against a true 0.000. The behaviour was documented, so this is not an error in
the sense of the rules below, but it misled teaching material.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `bq_svar` responses and bands | A column of `Y` in levels | Every column differenced | Pass `cumulate=[indices of the differenced columns]`, for example `cumulate=[0]`; the choice applies to the point estimate and every bootstrap draw. |

### Are you affected?

If any variable in your Blanchard-Quah VAR entered in levels and you read its
`bq_svar` response as a level response, you are affected. Differencing the
response afterwards (`np.diff`) recovers the point estimate but not the bands.

### What to re-run

- **Blanchard-Quah responses of variables in levels**, and their bands.
- **In this repository:** `teaching.bq_canonical.bq_gdp_urate`, curso T02_B
  (which cumulated a second time), `notebooks/course` lessons 02 and 05, the example
  `gali_1999_hours`, and notebook 35 (hours in levels).

---

## 2026-09-30 — continuous Aiyagari: household policy, market clearing and `converged`, versions 3.3.0 to 4.3.0

**Fixed after 4.3.0.** `solve_aiyagari_continuous` stopped the household EGM
silently after 500 iterations, returned `converged=True` unconditionally, and
ignored `solver` and unknown keyword arguments; its wrappers
`AiyagariContinuousModel.solve` and `AiyagariContinuousEquilibrium.solve`
defaulted to a Brent tolerance `xtol=1e-6`, too loose for the documented
clearing tolerance of 1e-4. Where β(1+r*) is close to one, the returned policy
was not the fixed point, and the reported market-clearing error, computed from
that policy, understated the true excess demand: 1.6e-2 true against -2.5e-6
reported in the documented example, 1.67e-2 against 5.95e-4 for
`AiyagariContinuousModel(n_z=3).solve(N_k=150)`, -2.9e-3 against 1.4e-9 at
β = 0.995. The error in r* is small in every case checked, at most 0.0006
percentage points (documented example 0.039421 to 0.039416), with K* moving by
about 4.5e-4 and the Gini by about 5e-4.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_aiyagari_continuous` and the wrappers | n_z = 3 calibrations with ρ_z = 0.9 (the documented example and the transition-document steady state), quarterly β ≥ 0.99, large `a_max`, or the wrappers' old `xtol` | The default calibration (n_z = 5): r within 1e-9; notebook 52 (r to 1e-9, K to 1e-7); notebook 67 (r to 1e-10) | Re-run; check `eq.converged`, `eq.metadata["egm_iterations"]` and `eq.metadata["clearing_ok"]`. |
| `solve_aiyagari_continuous` with `solver="collocation"` or `"fem"` | Always: the result was EGM's | — | It now raises `ValueError`. |
| `solve_continuous_transition` with a permanent shock | Its terminal steady state had the same cap and tolerance | Transitory shocks | Re-run permanent-shock transitions; the terminal steady state now uses the same loop and tolerances. |

### Are you affected?

Re-solve with the fixed release: if `eq.metadata["egm_iterations"]` exceeds
500, the old result was computed with an unconverged household policy.

### What to re-run

- **Steady states computed with n_z = 3, with β ≥ 0.99, or through the wrappers
  with their old default**, and transitions built on them.

---

## 2026-09-30 — `steady()` returned structurally singular steady states silently, versions 2.6.0 to 4.3.0

**Fixed after 4.3.0.** `dsge.steady(solve_algo="block")` is the default path of
`build()`, `build_dynare()` and `load_mod()`. When the static system had no
complete equation-variable matching but a full-system `hybr` solve converged,
it returned that point with no warning. Such a point is one arbitrary member of
a continuum of steady states and depends on the guess: in `{x-1, 2x-2, x+y}`
with `z` in no equation, `z` came back as the guess plus 0.769133 (1.0 gave
1.769133, 7.5 gave 8.269133); a random walk `y' = y + eps` with `c = 2y`
returned `(1.5, 3.0)` from the guess `(4, 3)` and `(0, 0)` from `(1, 0)`.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `steady()`, `build()`, `build_dynare()`, `load_mod()` | Structurally duplicated equations (a subset of equations involving fewer variables than equations), or a variable absent from the steady-state system | Every model with a complete matching: its results are unchanged | These now raise `StructuralSingularityError`; the reported levels were set by the guess. |
| The same, unit-root structure (every over-determined equation reads 0 = 0) | Always | — | Same answer, now with a `StructuralSingularityWarning` saying the level is free. |

Numerically collinear equations whose incidence is complete (`x + y = 2` and
`2x + 2y = 4`) are still not detected: the check is structural.

### Are you affected?

Re-run the steady state with the fixed release. A `StructuralSingularityError`
or `StructuralSingularityWarning` means the old steady state was one arbitrary
point of a continuum. To get the old point, with the warning, pass
`allow_singular=True` to `steady()`, `build()`, `build_dynare()` or `load_mod()`,
or wrap the call in `with allow_structural_singularity():`
(`from puremacro.dsge.steady import allow_structural_singularity`). A built
model keeps the solver's report as `model.steady_state_info`.

### What to re-run

- **Any model that produced a steady state and has either structure above**, and
  everything computed from it.

---

## 2026-09-30 — optimal-policy solvers: silent zero bias, placeholder losses and an inert flag, versions 2.6.0 to 4.3.0

**Fixed after 4.3.0.**

1. **Silent zero bias** (3.1.0 to 4.3.0). `DiscretionaryPolicyResult.stabilization_bias`
   was exactly 0.0, with no warning, whenever the internal `lq_commitment`
   solve raised or the chosen commitment loss was NaN, and `summary()` omitted
   the line. A reported bias of exactly 0.0 may therefore be a failed
   comparison. Values at well-posed calibrations are unchanged
   (1.513166984879534 at notebook 66's baseline).
2. **Meaningless unconditional loss.** For a model whose closed-loop transition
   has a unit root, the commitment `loss` could be a finite number with no
   meaning (4.9e15 for a unit-root cost-push shock). It is now NaN.
3. **`osr` placeholders.** `loss_initial` was set to the `penalty` argument
   (1e6) when the baseline moments failed, with only a UserWarning; `loss_opt`
   was silently the optimiser's last objective (possibly a 1e8 penalty) when
   the model could not be re-solved at the returned coefficients; and
   `variance_reduction_pct` was 0.0 wherever a variance was missing, so
   `summary()` printed "Loss reduction: 0.00%". All three are now NaN with a
   `RuntimeWarning`.
4. **The `timeless` flag did nothing.** `lq_commitment` and `ramsey_model`
   always returned the law of motion shared by the Ramsey plan and the timeless
   rule, responses and `conditional_loss` from the steady state, where the two
   coincide, and `loss` averaged over the stationary distribution. Code that
   passed `timeless=False` expecting another initial condition got the same
   result.
5. **`osr` accuracy.** With SciPy's default Nelder-Mead tolerances, `osr` found
   the optimal-rule allocation only to about 1e-5 when the optimum lay on a
   bound (up to 2.7e-5 at random Clarida-Galí-Gertler calibrations). Losses
   were accurate to 2.5e-10, and coefficients reported to four decimals are
   unaffected.
6. **Citation.** Documentation and docstrings credited the low-β reversal of
   the unconditional ranking to Jensen and McCallum (2002); it is Sauer (2010,
   Prop. 2).

### Are you affected?

```python
res.stabilization_bias == 0.0   # on 4.3.0: possibly a failed comparison, re-run
osr_res.loss_initial == 1e6     # the penalty placeholder, not a loss
```

Any `variance_reduction_pct` of exactly 0.0, and any code that relied on
`timeless=False`, are affected as described.

### What to re-run

- **Stabilization biases of exactly 0.0, `osr` results with placeholder
  losses, and `osr` allocations quoted beyond five significant digits.**
- **In this repository:** notebook 66's numbers are unchanged; only its
  citation for the low-β reversal changes.

---

## 2026-09-30 — the "stochastic steady state" of a pruned solution is the ergodic mean, versions 2.0.0 to 4.3.0

**Clarified after 4.3.0; no number changes.** `stochastic_steady_state()` of
`PrunedDSGESolution` (2.0.0 onwards) and `Order3PrunedSolution` (2.8.0 onwards)
returns E[x] and E[y] of the pruned solution. Its name and docstring ("risk-adjusted
steady state") suggested the zero-shock risky steady state. The ergodic mean is
the precautionary risk term ½ g_σσ σ² plus curvature times dispersion
(½ g_xx vec Ω + ½ g_uu vec σ²Σ_u), a Jensen effect that is present even when
g_σσ = 0. The numbers were always correct as ergodic means.

Reading them as the risky steady state, or as precautionary shifts, is wrong.
In the RBC model of `tests/fixtures/dynare_live/rbc.mod`, capital's ergodic mean
is +0.0785% of its steady state, while the risky steady state and the risk term
are -0.0045% (Dynare's own ghs2 for capital is -9.76e-5). In the 2.0 tour only
1.79e-5 of the 6.77e-4 log-capital shift is the risk term.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `stochastic_steady_state()` | Its output described as a risky steady state or a precautionary effect | Described as the ergodic (unconditional) mean | Use `ergodic_mean()` for the mean, `risky_steady_state()` for the zero-shock fixed point and `risk_decomposition()` to see which term drives the shift. |

### Are you affected?

Only if you interpreted the output as the risky steady state or as a
precautionary effect; `risk_decomposition()` in the fixed release shows how
much of the shift is risk and how much curvature.

### What to re-run

- **Nothing numerically.** Reword any "precautionary" claim based on it.
- **In this repository:** notebook 68 §4, curso T02_B ("Precautionary Premium"
  of capital +0.07711%, whose risky steady state is -0.02807%), the 2.0 tour §7
  and `docs/dsge_build.md` use the label.

---

## 2026-09-30 — trade solver diagnostics and the Hicksian policy closure, versions 4.2.0 and 4.3.0

**Fixed after 4.3.0.** Diagnostics that described a different object from the
one returned, and a closure that the policy searches could not reach.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| The fold-continuation step (`solve_fold_continuation_step` from 5.0; named differently in 4.3.0) | `max(abs(dw)) > max_disp`, so the step is clamped: `(residual, converged)` described the unclamped step; a clamped step was reported with a machine-zero residual and `converged=True` although its residual was the whole right-hand side. The default stiff-country index pointed at a different country than documented | Unclamped steps, with the country index passed explicitly | The fixed release reports the returned step's residual; `return_info=True` gives the unclamped values. From 5.0 the stiff country is named by code. Without an evaluation function the step is an exact linear solve, uniformly rescaled: a bounded step, not a stabilised solution. |
| `solve_keller_pac` docstrings and `metadata["fold_points"]` (4.3.0) | The docstrings claimed a fold where Newton diverges; PAC records none there and Newton converges there. `fold_points` listed every step with `tau_lambda <= 0`, one entry per remaining step for one factor-price stall | — | Do not cite PAC as traversing a CGE fold. Read the merged events and their `kind`: `factor_price_boundary` is a corner where a factor price goes to zero, not a fold. |
| Hicksian `compute_unilateral_optimal_tariff`, `solve_multilateral_nash_tariffs`, `compute_welfare_payoff_matrix` (4.3.0) | Nonzero baseline foreign balances: only the numeraire closure was reachable, so payoffs depended on which country was listed first (A's EV from a 10% tariff on a two-country test table: 2.6308% or 2.4952%) | Zero foreign balances | Pass `foreign_saving_units="world_income"` and a baseline solved with it: 2.5404% in either order. |
| Boundary labels (`metadata["boundary"]`, `["best_response_boundaries"]`, 4.3.0) | `tariff_max <= tol`: replies at the ceiling were labelled `"lower"` | Ceilings above `2*tol` | Fixed: the nearer bound is used. |
| `compute_stone_geary_final_demand` (4.2.0 and 4.3.0) | Subsistence spending above the budget: the bundle `c_bar` overspent silently (169% at μ = 0.9 and 5% of benchmark income on a 2x2 table) | Σ_s μ_s θ_s0 below tanh(3)/3 ≈ 0.332 | A `RuntimeWarning` is now emitted; check the budget. |

### Are you affected?

For the fold-continuation step: `max(abs(dw)) == max_disp` on a returned step
means it was clamped and its reported residual was not its own. For the
Hicksian searches: re-run with the countries listed in the other order; if a
payoff changes, the closure was order-dependent.

### What to re-run

- **Any clamped fold-continuation step reported as converged**, and any fold
  claim based on `fold_points`.
- **Hicksian tariff searches** on tables with nonzero foreign balances.

---

## 2026-09-23 — third-order theoretical moments, versions 2.8.0 to 4.3.0

**Fixed after 4.3.0** (see the Unreleased section of `CHANGELOG.md`).
`Order3PrunedSolution.theoretical_moments()`, and the `theoretical_moments`
that `stoch_simul(order=3)` returns, reported the **first-order** covariance,
correlations and autocorrelations of a third-order solution. The Skewness and
Kurtosis columns were fixed at 0 and 3 for every variable. The docstring said
the moments matched Dynare's `stoch_simul` at order 3, and
`docs/dsge_higher_order.md` described exact closed-form skewness and kurtosis.
The Mean column was right: it carries the second-order risk correction, which
is the exact mean of the pruned third-order solution under Gaussian shocks.

The error is of order sigma^4 against a variance of order sigma^2, so it is
small when shocks are small and first-order terms dominate. On the RBC model of
`tests/fixtures/dynare_live` the variances of output, consumption and capital
are 0.15%, 0.10% and 0.17% larger than the first-order values. A variable with
no first-order response was reported with zero variance and undefined
autocorrelations. In `correlated_cubic.mod`, `y` has variance 0.788 and lag-1
autocorrelation 0.475; in `quadratic_feedback.mod`, 0.0283 and 0.742.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `theoretical_moments()` of an order-3 solution: covariance, correlation, autocorrelations (2.8.0 to 4.3.0) | Any nonzero second- or third-order coefficient | The Mean column; a solution whose higher-order coefficients are all zero | Re-run with the fixed release, which returns the exact pruned-state-space moments. |
| Its Skewness and Kurtosis columns | Always: they were placeholders | Never | The fixed release reports NaN. Use `ergodic_moments()`, which estimates both from a pruned simulation. |
| `stoch_simul(order=3)` | Its `theoretical_moments` block, as above | Simulated moments (`periods > 0`), impulse responses and decision rules | As above. |

`ergodic_moments()` raised `KeyError: 'Std.Dev'` in the same versions, so it
returned no numbers. Moments computed from `simulate()` are unaffected.

### What to re-run

- **Any variance, standard deviation, correlation or autocorrelation** reported
  from `theoretical_moments()` of a third-order solution, including tables from
  `stoch_simul(order=3)`.
- **Any skewness or kurtosis** taken from those tables: the values were
  placeholders, not estimates.

The fixed release matches Dynare 8's pruned means and variances to machine
precision on six models. It does not match Dynare's order-3 autocorrelations,
which omit a correlation term; a closed form and Dynare's own long simulations
agree with puremacro (see `docs/dsge_higher_order.md` §2.3).

---

## 2026-09-23 — collocation curvature ignored or mixed, versions 3.3.0 to 4.3.0

**Fixed after 4.3.0** (see the Unreleased section of `CHANGELOG.md`).
`CollocationProblem(method="bellman")` solved the log-utility growth model
whatever `params["sigma"]` or `params["gamma"]` said. `CollocationProblem` with
`params={"gamma": g}` (no `"sigma"` key) solved the log-utility policy, and
4.3.0 also valued that log policy under CRRA(g) in
`value_coefficients`/`value()`. IFT sensitivities computed on such a problem
(`compute_ift_gradients`, `equilibrium_parameter_jacobian`,
`gmm_objective_and_gradient`) were those of the log-utility problem, with a
zero `gamma` column.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `CollocationProblem(method="bellman")` | `sigma` or `gamma` different from 1 | Log utility (`sigma` or `gamma` equal to 1 or absent) | Re-run the solve with the fixed release. |
| `CollocationProblem` policies and auxiliary values | Curvature spelled `params={"gamma": g}` without a `"sigma"` key, `g != 1` | `method="euler"` with the curvature spelled `"sigma"` | Re-run the solve and the derived values. |
| IFT gradients on those problems | Any affected solve, and the `gamma` column in every case | Log utility with respect to parameters other than `gamma` | Re-run the gradients; the `gamma` column was identically zero. |

In the fixed release one CRRA curvature (`sigma`, else the alias `gamma`,
else 1) enters the Euler residual, the Coleman warm start, the Bellman
objective and the auxiliary value coefficients; log utility is bit-identical
to 4.3.0.

---

## 2026-09-23 — flexible trade equilibrium, versions 4.2.0 and 4.3.0

**Fixed after 4.3.0.** `solve_flexible_trade_equilibrium` returned the legacy
Cobb-Douglas/Leontief equilibrium, labelled as the flexible result, for every
nested-CES, Stone-Geary (LES), variable-markup and capacity setting. The
settings were stored in `metadata["config"]` but never entered the
equilibrium equations: the default (Newton) dispatch passed them through
without reading them, and only `method="sparse_lu"` or the `"condensed"` path
used them, to shape the Jacobian sparsity pattern. The solve converged,
emitted no warning and reported the requested configuration.

On a 3-country, 3-sector synthetic calibration with a 25% tariff, the v4.2.0
and v4.3.0 releases return a solution vector bit-identical to the default
configuration (maximum absolute difference 0.0, same iterations and residual)
for `rho_va=0.7, sigma_y=0.5`, `subsistence_ratio=0.2`, `variable_markups=True`
and `capacity_margins={(0, 0): 0.3}`. The executed flexible-trade tutorial
notebook shipped with those releases reported its homothetic, Stone-Geary and
full-flexible solves with the same final residual norm; its welfare and markup
tables differed only through post-processing of one and the same equilibrium.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_flexible_trade_equilibrium` (4.2.0, 4.3.0), default `method` | Any non-default technology setting (`rho_va`, `sigma_va`, `sigma_y`, `sigma_inter`, `capacity_margins`), Stone-Geary subsistence (`subsistence_shares`, `subsistence_ratio`, `mu_s`) or `variable_markups=True` | Every flexible setting is at its default: the flexible model then coincides with the core model and the result is correct | Re-run with a fixed release. |
| The same function with an explicit `method="quasi_condensed"` (4.2.0, 4.3.0) | The same settings | As above | That path evaluated some technology, capacity and markup settings but ignored Stone-Geary subsistence; treat its results as affected and re-run. |
| Welfare, EV and markup figures computed from these results | Any affected run | As above | They were derived from the core equilibrium; re-run. |

From 5.0 the flexible solver is rebuilt on the consistent accounting: every
setting enters a condensed `[log r; log w; T]` system with the same acceptance
audit as `solve_trade_equilibrium`, and at the default configuration it
coincides with that solver (see [the validation status](STRUCTURAL_VALIDATION_STATUS.md)).

### What to re-run

- **Any counterfactual, welfare or markup number** published from
  `solve_flexible_trade_equilibrium` on 4.2.0 or 4.3.0 with a non-default setting.
- **The flexible-trade tutorial notebook as executed in 4.2.0 and 4.3.0**: the
  `rho_va` sweep, the homothetic versus Stone-Geary comparison and the
  competitive versus oligopoly comparison all show the core equilibrium.

---

## 2026-09-23 — trade inputs read as a different schedule or layout, version 4.3.0

**Fixed after 4.3.0.** Four trade functions that first shipped in 4.3.0
computed their result for an input other than the one passed, with no
exception and no warning: a continuation target, a viability schedule, the
labels of a FIGARO file's final uses, and the value-added floor of the MRIO
regularization.

| Surface | Affected condition | Unaffected when | Guidance |
|---|---|---|---|
| `solve_keller_pac` (4.3.0) | `tau_target` passed as a NumPy scalar other than `np.float64` (`np.int64`, for example from `np.arange`; `np.float32`; `np.bool_`) or as a 0-d array: only intermediate imports were tariffed, while a Python number also tariffs final-demand imports | `tau_target` is a Python `int`, `float` or `bool`, an `np.float64`, or an array schedule with at least one dimension | Re-run with the fixed release, or pass `float(tau_target)`. |
| `check_hawkins_simon_viability` (4.3.0) | `tau` passed as a Python list (evaluated as the zero-tariff baseline, whatever its values), as a 0-d array (a multiplier of the whole cost matrix), or as an array of shape `(M, M)`, `(M, ns, nc)` or `(ns, nc, ns, nc)` whose diagonal (same country and sector) entries are not 1, which a heuristic could read as rates where `solve_trade_equilibrium` reads multipliers (`np.ones((M, ns, nc)) * 1.10` became a multiplier of 2.10) | `tau` is `None`, a Python or NumPy scalar number, a NumPy `(nc,)` rate vector, or a multiplier array whose diagonal entries are 1 | Re-run the check with the fixed release; a "viable" verdict for such an input may be wrong. |
| `load_figaro` on a harmonized file (4.3.0) | The file lists each country's final uses in an order other than `P3_S14, P3_S15, P3_S13, P51G, P5M`, for example the Eurostat order `P3_S13, P3_S14, P3_S15, P51G, P5M`: final-use columns were labelled by position, so government and household consumption swapped labels | The file follows puremacro's order, or the data are synthetic (`fallback_to_synthetic=True`) | Re-load with the fixed release, which reads final uses by label. |
| `regularize_mrio_table`, and `package_mrio_to_calibration_result` with the loaders that call it (`load_figaro`, `load_exiobase`, `load_wiod`, `load_eora`, `load_oecd_icio_granular`) with `regularize=True` (4.3.0) | A node whose value added is floored has output below 2 in the table's units (2 M USD for the loaders): the floor `max(1e-3 Y, 1)` set its value added to 1, above output when output is below 1, and debited the difference from its taxes less subsidies | Every floored node has output of at least 2, or `regularize=False` | Re-run the calibration with the fixed release, whose floor is `max(1e-3 Y, min(1, 0.5 Y))` and which records every floored node. |

Measured on the 4.3.0 release tag and on the fixed release:

- `solve_keller_pac` on a 2-country, 2-sector test table: `tau_target=np.int64(1)`
  returned `x_sol[:4]` = [0.0965, -0.0050, 0.1579, 0.1302] with
  `converged=True`; `tau_target=1.0` returns [0.2008, 0.0809, 0.3446, 0.3215],
  which the fixed release also returns for `np.int64(1)`.
- `check_hawkins_simon_viability` on the same table: `[0.5, 0.5]` returned
  rho 0.3379685 (the baseline) instead of 0.3762996; `np.array(0.1)` returned
  0.0337969 instead of 0.3456204; `np.ones((M, ns, nc)) * 1.10` returned
  0.7097339, the radius for a multiplier of 2.10, instead of 0.3717654.
- `load_figaro` on a 2-country, 2-sector file in the Eurostat order: the
  final-use shares (`theta`) differed from those of the same data in
  puremacro's order by up to 0.23, and a 10% tariff equilibrium by up to
  9.7e-4 (largest unknown 12.8). The fixed release gives identical
  calibrations for both orders.
- `load_oecd_icio_granular` on the OECD ICIO 2019 file (`2019_SML.csv`):
  4.3.0 raised 41 value-added entries by 9.84 M USD in total and left 10
  nodes with value added above output (taxes less subsidies down to -467% of
  output); the fixed release raises 36 entries by 2.74 M USD, none above
  output.

### What to re-run

- **Continuation paths** from `solve_keller_pac` whose target came from a
  NumPy array or loop variable (for example `for rate in np.arange(1, 4)`).
- **Viability screens** of list schedules, 0-d arrays or multiplier arrays
  with non-unit diagonal entries.
- **Calibrations of harmonized FIGARO files** whose final-use columns were not
  in puremacro's order, including any category-level result.
- **Calibrations of real tables with small nodes** built by the 4.3.0 loaders,
  and every counterfactual solved on them.

---

## 2026-09-22 — provenance of the bundled ICIO table, all versions to 4.8.1

**Not a code defect; a data-provenance finding. Documented and guarded after
4.3.0; the table is not shipped from 5.0.**

The bundled multi-country table of versions up to 4.8.1 was aggregated from a
copy of the OECD ICIO file `data_2020_SML.csv` that is damaged: tokens with
three or four decimals lost their decimal point and tokens below 0.001 became
zero. Its MD5 `d1b887aaafa54ab3f28fde78fcd21cdf` is registered as
`OECD_KNOWN_CORRUPTED_MD5`. Measured against the clean OECD 2020 release (MD5
`d3e0f4979d85d6c0bb7cf4c43e324287`), about a quarter of the positive native
intermediate cells were set to zero and many others were multiplied by 1e3 or
1e4, so its magnitudes, shares and elasticities are not OECD quantities.

| Surface | Affected condition | Guidance |
|---|---|---|
| `load_icio_data()` without `source=`, or with `source="legacy"`, versions up to 4.8.1, the reference solutions shipped with it, and the trade notebooks that read it | Any economic magnitude, share or elasticity computed from the bundled table | Treat these as software regression values, not OECD-based estimates. From 5.0 the bundled table is rebuilt from the MD5-checked OECD 2019 release. |
| `load_raw_45sector_icio()` without a `path` (4.3.0 and earlier) | The default search could resolve the damaged copy and read it without a checksum | The fixed releases check the MD5 of the resolved file and refuse the damaged copy with `MRIOIntegrityError` (a `ValueError`); from 5.0 that loader is not part of the package: read native files with `load_oecd_icio_granular` or `read_oecd_native`. |
| Native readers (`load_oecd_icio_granular`, `puremacro.trade.mrio.read_oecd_native`) | None: they read the OECD 2023 regular CSV by labels | Use these for new empirical work; they record the source checksum in metadata. See [native MRIO tables](trade_mrio.md). |

---

## 2026-09-20 — structural models, affected APIs in 4.2.0 and earlier

**Fixed or explicitly restricted in 4.3.0.** The review found incorrect numerical
outputs and success flags in VFI, DSGE/Dynare and trade. Earlier introduction versions differ by API; the
findings were reproduced on the 4.2.0 tree.

| Surface | Affected condition | Rerun guidance |
|---|---|---|
| Third-order DSGE decision rules | Nonlinear stochastic models with timing/Hessian/variance contributions to risk slopes | Regenerate third-order rules and derived simulations, moments or likelihoods. First- and second-order rules do not contain these risk slopes. Five live Dynare models provide bounded order-two/three reference checks. |
| Dynare parity | Order-two comparisons omitted cross/shock tensors or accepted missing/malformed references and moments | Re-run comparisons with the full requested tensors and matching labels. A prior 100% score does not establish complete parity. |
| VFI projections and auxiliary values | Optimizer termination at a nonzero Euler residual; auxiliary value recovery with non-unit productivity or non-log utility | Require the final residual to meet the requested tolerance and regenerate affected values. Convergence at fitting nodes still does not certify off-grid accuracy. |
| Deep Macro gradients | A second network evaluation overwrote the current-state activation cache before the detached-target weight update | Re-run training and validate held-out residuals; a small historical training loss is insufficient. |
| Markov-switching DSGE | Failed coupled solves returned finite impacts, stability or moments | Re-solve and require convergence before interpreting these diagnostics; failed states now report unavailable outputs. |
| Trade flows and fiscal accounts | CES solutions postprocessed with Leontief flows, incomplete fiscal schedules or inconsistent producer/purchaser valuation | Re-run affected counterfactuals. 4.3.0 added the derived producer/purchaser model as `accounting="consistent"`; from 5.0 it is the only accounting. |

Tariff policy now selects expenditure-function consumption welfare explicitly
with `metric="hicksian_ev"`. The new metric uses a fixed comparison baseline
and audited solver recovery; it does not certify a global Nash theorem.

See [supported scope and reference evidence](STRUCTURAL_VALIDATION_STATUS.md),
[trade accounting](trade_accounting.md), [consumption welfare](trade_welfare.md)
and [tariff policy](trade_policy.md). Full-size native GE, flexible/GPU welfare
and general higher-order Dynare parity remain outside the validated scope.

---

## 2026-09-16 — three estimators, versions up to and including 4.0.1

**Fixed in 4.0.2.** Found while a course site re-derived puremacro's numbers
independently: an HP filter applied in the time domain, a matrix-form 2SLS, and a
Markov chain solved in 80-digit arithmetic.

| Estimator | What was wrong | Unaffected when | Direction of the error |
|---|---|---|---|
| `theoretical_moments(hp_filter=...)` via `dsge._moments.spectral_moments` (2.9.0–4.0.1) | Weighted the spectral density by the HP cycle filter's transfer function `H(w)` instead of its square | Unfiltered or band-pass theoretical moments, and simulated moments from `stoch_simul(hp_filter=...)`, which filter in the time domain | Filtered variances and autocovariances **overstated**: +22% variance (+10.5% s.d.) for an AR(1) with rho = 0.9 at lambda = 1600; relative volatilities and correlations shifted with them |
| `lp.lp_iv` (0.92.0–4.0.1), `lp.lp_state_dep_iv` (2.0.0–4.0.1), `lp.la_lp_iv` (4.0.0–4.0.1) | The second-stage variance used the residual `y - X_hat beta` (fitted regressor) instead of `y - X beta` | Never for `se`, `lo`, `hi`; point estimates, first-stage F, the Montiel Olea–Pflueger F and the Anderson–Rubin sets were right | **Either way**, by `2 beta cov(u, v) + beta^2 var(v)`: nominal 90% bands covered the truth 100% of the time with `beta = 1`, `cov(u, v) = 0.8`, and 69% with `beta = -1` |
| `vfi.markov_stationary` (0.92.0–4.0.1), `dsge.markov_switching.markov_stationary` (3.1.0–4.0.1) | Took the eigenvector of `P'` for the eigenvalue nearest 1 | States communicate through probabilities well above ~1e-12, as on ordinary Tauchen and Rouwenhorst grids | An arbitrary mixture when several eigenvalues round to 1: **6e-5 off** on a two-state chain with switching probability 1e-13, a **probability of -0.23** on `tauchen(7, 0.995, 0.1, m=5)`; the `dsge` copy fell back to a uniform distribution without a warning |

### What to re-run

- **Any HP-filtered theoretical moment table**, e.g. a Kydland–Prescott
  comparison of a DSGE model with data. Simulated moments were right, so a
  table that mixed the two compared unlike quantities.
- **Any `lp_iv`, `la_lp_iv` or `lp_state_dep_iv` band or t-statistic.** Whether
  it was too wide or too narrow depends on the sign of `beta cov(u, v)`, so it
  cannot be corrected by rescaling; re-run.
- **Stationary distributions of very persistent discretizations** (Tauchen with
  rho at or above about 0.95 and a wide grid) or of Markov-switching models with
  near-absorbing regimes.

---

## 2026-09-03 — twelve more, versions up to and including 1.9.0

**Fixed in 1.10.0.** A follow-up audit asked, of
every estimator fixture in the package, *what condition does this fixture
remove?* — the question all seven defects above turned on. It found twelve more,
each reproduced against a known truth before being touched.

| Estimator | What was wrong | Unaffected when | Direction of the error |
|---|---|---|---|
| `garch.garch11_fit` (< 2.3.1) | L-BFGS-B on the raw series stopped after a handful of iterations on non-unit-scale data (decimal or percent returns) up to 31 log-likelihood units below the maximum, with `converged=True`. | The series has unit variance | Persistence (`beta`) biased, sometimes the starting values returned |
| `inference.weak_iv.cragg_donald_f` (< 2.3.1) | Divided the minimum eigenvalue by the number of endogenous regressors instead of the number of instruments and used a scalar residual variance. | Exactly identified (`l = k = 1`) | Over-identified statistics inflated by a factor `l`: weak instruments read as strong against Stock-Yogo tables |
| `var.identify.proxy` (< 2.3.1) | The wild bootstrap re-signed the residuals but not the instrument, so each draw's impact vector had a random sign. | `n_boot = 0` | 90% bands centred on zero and excluding the point estimate |
| `dsge.build_dynare` / `load_mod` (< 2.3.1) | Leads of state variables were dropped from the Klein system and the control rows of the decision rules were shifted one period; second-order terms inherited both. | Models with no lead on any lagged variable (rare: every RBC Euler equation has one) | Wrong first-order rules, theoretical moments and IRFs; Gertler-Karadi and Smets-Wouters affected |
| `nowcast.nowcast_gdp` (< 2.3.1) | The EM imputation reconstructed missing entries with `sqrt(T) U V'`, dropping the singular values. | No missing entries in the target quarter | Ragged-edge factors shrunk toward zero; nowcast RMSE roughly 2.5x too high |
| `cointegration_modern.dols` | Omitted the contemporaneous `dX_t` term, which is the one that removes the bias. The estimator was OLS with extra regressors. | `dX_t` is uncorrelated with `u_t` — no contemporaneous endogeneity | Bias tracked plain OLS at every sample size: **+0.036 vs OLS's +0.030** at T=100, where correct DOLS is −0.0005 |
| `cointegration_modern.dols` | Kept a row whose missing `dX` lag was **zero-filled**, fabricating a regressor value | `lags = 0` | One extra observation, built from a value that was never measured |
| `cointegration_modern.fm_ols` | Built the Phillips–Hansen correction from `Lambda` alone, dropping the lag-0 `Sigma` block | `Omega` is proportional to `Sigma` — serially uncorrelated innovations | Over-corrected. **RMSE worse than plain OLS** at T=200, 800 and 3200 |
| `var.irf.gfevd` → `connectedness.spillover_index` | Divided by an absolute `1e-12` floor, breaking a scale invariance the estimand has by construction | No residual variance falls near the floor — i.e. the units happen to be large enough | Total connectedness moved **13.43 → 39.48** on one fixed VAR when a single variable was rescaled |
| `dsge.gensys` | `Impact` dropped the `Pi N` term: solved as though expectation errors did not respond to shocks | `Pi N = 0` — no forward-looking behaviour left | On `y_t = a E_t y_{t+1} + eps_t` (truth `y_t = eps_t`) it returned **`[0, -2]`**: the variable did not respond to its own shock |
| `dsge.gensys` | Raised on any model with **no unstable roots** (`Z2` a zero-column slice); uniqueness test was vacuous | The model has at least one unstable root | `x_t = rho x_{t-1} + eps` could not be solved at all |
| `did.sun_abraham` | Event-study `lo`/`hi` averaged the per-cohort interval edges instead of using the aggregated `se` | One cohort per event time | Bands **`sqrt(K)` too wide** — measured 1.73 at K=3, 1.37 at K=2 — and inconsistent with the `se` in the same row |
| `inference.weak_iv.kleibergen_paap_f` | HC0 sandwich divided by `n` twice while the bread inverted the raw `Z'Z`, which already carries both factors | Never — every call was affected | Returned **exactly `n^2` times** the correct statistic: 235,470 against a truth of 5.89 at n=200. Stock-Yogo thresholds are near 10, so it reported "overwhelmingly strong" for every dataset and **could never diagnose a weak instrument** |
| `inference.weak_iv.kleibergen_paap_f` | Influence function used `kron(Z_t, V_t)` where the column-major `vec` and the bread both require `kron(V_t, Z_t)` | `k = 1` (one endogenous regressor) — then the two coincide | Wrong robust variance for two or more endogenous regressors |
| `inference.weak_iv.anderson_rubin_band` | Compared an F statistic against `chi2.ppf(ci, df)`, but it is `df*F` that is `chi2(df)` | `df = 1` — the default, and the only value anything exercised | Cutoff `df` times too large. Nominal 90% band had **100.0% coverage** at df=2 and df=4 |
| `lp.panel_lp_dk` (via `_focal_dk_se`) | Bartlett bandwidth derived from the panel row count `N*T`, but the kernel runs on the length-`T` cross-sectional sum | `N = 1` | Bandwidth inflated by `N^(2/9)`: **7 -> 10 -> 13** at fixed T=100 as N went 10 -> 50 -> 200. Adding countries changed the assumed autocorrelation |
| `lp.mean_group_panel_lp` | Did not sort its input, while `lp_hac` builds lags with positional `.shift()` | The caller already passed a sorted frame | On a panel whose true h=1 response is 0.8: **0.765 sorted, 0.055 with the same rows shuffled**. Silent, and attenuated toward zero |
| 25 p-value sites across 16 modules | `1 - cdf` instead of the survival function | The p-value is above ~1e-16 | Returned **exactly 0.0** in the tail. Two-sided normal at \|z\| = 9 is 2.3e-19; chi-square 200 on 5 df is 2.8e-41 |

One further finding, in a model that has since been removed from puremacro, is no longer listed.

### What to re-run

- **Any `dols` or `fm_ols` estimate.** Both were systematically biased on the
  data they exist for. `fm_ols` was further from the truth than plain OLS.
- **Any Diebold–Yilmaz connectedness index** computed with the default
  `identification="gfevd"` on data whose residual variances are small in the
  units you used.
- **Any `gensys` IRF.** The impact matrix was wrong for every model with
  forward-looking behaviour, which is every model gensys is for.
- **Any Sun–Abraham event-study band** at an event time with more than one
  contributing cohort. The point estimates and `se` stand; the intervals were
  too wide. **Correction (2026-09-30):** the `se` did not stand; it treated
  cohorts that share control units as independent (see the 2026-09-30 entry
  on Sun-Abraham standard errors). The point estimates do.
- **Any p-value reported as exactly 0.0.** It was never zero.

### A note on the tests

Four separate artifacts asserted the `gensys` defect rather than catching it:
three tests in `tests/test_dsge_gensys_coverage.py`, and the validation case
`dsge.gensys_shock_impact_identity`, whose own citation stated the model
**without** its `Pi eta_t` term — correct algebra from a truncated premise. The
`sun_abraham` band contradicted the standard error printed beside it in the same
row, so that one needed no external reference at all.

---

## 2026-09-02 — seven estimators, versions 0.92.0 through 1.8.0

**Fixed in 1.9.0.** Seven public estimators returned wrong numbers in
every release from 0.92.0 to 1.8.0 inclusive. All seven failures share a
shape: the wrong answer was *internally consistent*, so no invariant the
package checked could detect it, and in every case the test fixture
satisfied the exact condition under which the bug disappears.

### Are you affected?

```python
import puremacro
puremacro.__version__          # < "1.9.0" → read the table
```

If you have **published** a number from any of the seven below on a
version before 1.9.0, re-run it. If you have only run the estimator on a
fixture matching its "unaffected when" column, you are fine.

| Estimator | What was wrong | Unaffected when | Direction of the error |
|---|---|---|---|
| `var.identify.proxy_svar` | Impact vector returned in the `Sigma` metric instead of the `Sigma^-1` one — proportional to `Sigma b_1`, not `b_1`. The identified shock was a mixture of all structural shocks. | `Sigma` is proportional to the identity (i.i.d. residuals) — then the error is exactly zero | Grows with the off-diagonal structure of `Sigma`. 31% on one element of a 3-variable DGP, with the wrong relative sign pattern |
| `var.panel` | Imports the same `_proxy_impact_factory` | as above | as above |
| `inference.swamy_test` | Quadratic form centred on the arithmetic mean instead of the precision-weighted `beta_bar_W` | Every unit is estimated with the **same** precision | Over-rejects slope homogeneity, never under-rejects. Size at a nominal 5%: 0.050 equal, 0.078 at a 2× spread, **0.975** at 0.1 vs 3.0 |
| `garch.dcc_fit` | Raw returns standardised by a volatility fitted on the demeaned ones, so `Qbar` estimated `mu_i · mu_j` | `mean="zero"` — **the default**, and bit-identical to before on already-demeaned input. Only `mean="constant"` is affected | Correlations pulled toward `m²/(m²+1)`, `m = mu/sd`. True 0 reported as **+0.94** at mean 5, sd 1 |
| `state_space.simulation_smoother` | Model intercepts left in the second Durbin–Koopman pass, so `b` was added back a second time | `c` and `d` are both zero — every fixture in the suite, and bit-identical there | Every draw offset by the whole intercept. `d = 5` put the draws exactly −5.0 from the posterior mean, against a Monte Carlo SE of 0.012 |
| `var.wild_bootstrap_var` | Failed draws written into the percentile stack as the point estimate, with no counter and no warning | No draw failed | Bands too **narrow**, monotonically in the failure fraction `f`; zero width once `f ≥ 1−2a`. Worst exactly when `proxy_svar`'s `impact_fn` raises on a weak instrument — the band tightened when it should have widened |
| `var.identify.rigobon_svar` | Bootstrap paired reshuffled residual blocks with calendar-order regime labels, destroying the identification in every draw | Point estimate only; the **band** is what was wrong | Bands about **8× too wide** on a DGP with true variance ratio 3.0 (draws averaged 1.14, never exceeded 1.50 in 500) |
| `var.estimate_var` | Non-finite input accepted; returned all-NaN coefficients without raising | Input is finite | Not a wrong number but a silent one: `Sigma`, residuals, and every IRF, FEVD, historical decomposition and band built on the fit were all-NaN and perfectly well-formed. Now a named `LinAlgError` |

Full derivations, the measured magnitudes, and why each fixture could not
reach its bug are in [`CHANGELOG.md`](https://github.com/jalonso1979/puremacro/blob/main/CHANGELOG.md)
under 1.9.0, "Fixed — affects results published in every release from
0.92.0 to 1.8.0".

### What to re-run

- **Any published proxy-SVAR impulse response** from `proxy_svar` or
  `var.panel`. Both the point estimate and the band change.
- **Any Rigobon band.** The point estimate stands; the band does not.
- **Any `swamy_test` rejection on a panel with unequal per-unit
  precision** — short samples mixed with long, small countries with
  large. This is the normal case, not the exotic one.
- **Any `dcc_fit(mean="constant")` correlation.** The default
  `mean="zero"` path needs nothing.
- **Any `simulation_smoother` draw from a model with a non-zero state
  drift or measurement intercept.**
- **Any `wild_bootstrap_var` band whose run reported bootstrap
  failures** — which, before 1.9.0, it did not report. If the estimator
  was `proxy_svar` with a weak instrument, assume the band was too
  narrow.

### How far the fix travelled, as of 1.9.0

Stated here rather than left for a user to discover:

- **`matlab/` — removed in 4.0.0.** The MATLAB companion toolbox was a
  separate implementation, so a Python fix never reached it. Two estimators
  were ported by hand before removal: `+puremacro/+var/proxy.m` carried the
  identical proxy-SVAR metric error and was corrected, and
  `+puremacro/+var/estimate.m` was made to raise on non-finite input. The
  other five estimators in the table above were **never audited there**.
  Because an unaudited parallel implementation of a corrected estimator is a
  standing hazard, and because the toolbox required proprietary software that
  puremacro otherwise does not, it was deleted in 4.0.0 rather than carried
  forward. **If you ever ran that toolbox, treat its output as unverified and
  re-run it with the Python package. Any proxy-SVAR impulse response it
  produced before 2026-09-02 is wrong.** The code remains in git history at
  tag `v3.4.0` if you need to consult it.
- **This repository's own notebooks have been re-executed.**
  `notebooks/14_tax_multiplier_three_ways`, its `_es` twin,
  `notebooks/course/06_lp_narrativa_es` and the `playground/` build all
  display post-fix numbers as of 1.9.0. `notebooks/08_garch_volatility`
  needed no change: it calls `dcc_fit(panel)`, and the default
  `mean="zero"` path is bit-identical.
- **Your notebooks have not.** A committed `.ipynb` stores the outputs
  of the run that made it. Any cell of yours displaying a result from an
  estimator above, executed before 1.9.0, still shows the pre-fix number
  until you re-execute it.

---

## How advisories are decided

An advisory is issued when **all** of the following hold:

1. A released version returned a numerically wrong result from a public
   estimator, or a result whose stated coverage it did not have.
2. The failure was silent — no exception, no warning, no obviously
   malformed output.
3. A user could plausibly have published the number.

A bug that raises, a bug in an unreleased path, and a bug in a private
helper with no public consequence are CHANGELOG entries, not advisories.

The rule this follows is the one in
[`CONTRIBUTING.md`](https://github.com/jalonso1979/puremacro/blob/main/CONTRIBUTING.md):
the package does not substitute a plausible value for a missing one, and
it does not stay quiet about a number it got wrong.
