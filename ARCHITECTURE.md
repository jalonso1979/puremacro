# puremacro — architecture

This document is the design map for `puremacro`. It complements `README.md` (which is user-facing) by recording (a) the module dependency graph, (b) per-module stability tier, and (c) the Pyodide-compatibility contract — i.e. exactly which optional dependencies are allowed and where they live.

If you are revising the package, read this first. If your change makes anything below stale, update it in the same commit.

The module map describes the **7.2.0** source checkout across all domain subpackages, PEP 562 lazy subpackage entry points, and unified diagnostic/result protocols. For changes grouped by release, see the [changelog](CHANGELOG.md).

---

## Module map

### Forecast paths and uncertainty

Two operations use the same economic quantity in different ways. A VAR scenario
can impose a yield spread on the future path and calculate which shocks would
support it. A dynamic yield-curve model can forecast that spread and quantify its
uncertainty. Both calculations take fitted parameters as given.

#### Conditioning a VAR on future observables

In 6.7.0, `var.conditional_forecast` accepts exact values for individual
observables at specified horizons. In the development interface,
`conditional_forecast` and `structural_scenario` also accept a sequence of
`LinearPathCondition(weights, target)` objects through `linear_conditions`. Stack the forecast path $y$ by horizon and then
by variable. A VAR with fixed structural impact matrix $B_0$ gives $y=\mu+M\varepsilon$,
where $\mu$ is the iterated baseline and $M$ has moving-average blocks
$\Phi_{h-s}B_0$ for $s\le h$. One row of $S$ in $Sy=f$ can select a single
observation, assign weights $+1,-1$ to two yields at the same horizon, or
assign $1/4$ to each of four quarterly observations. The target $f$ must use
the units of that weighted sum.

After accounting for any pinned shocks in the baseline $b$, the free driving
shocks have restriction matrix $R_F=SM_F$. Their minimum-norm mean is
$R_F^+(f-Sb)$, with $+$ denoting the SVD pseudoinverse. A redundant, consistent
row leaves the distribution unchanged and yields `rank_deficient`. An
unreachable target yields `infeasible`. If non-driving shocks retain their
unconditional distribution, the free shocks must also be able to offset their
effect on every restriction. With $R_N=SM_N$, this requires
$(I-R_FR_F^+)R_N=0$ to numerical precision. A feasible scenario satisfies both the
mean and variance restrictions below.

$$
S\,\mathbb{E}[y]=f,\qquad S\,\mathrm{Cov}(y)\,S^\top=0.
$$

For a fixed spread, the two constituent yields can each have positive variance.
Their conditional covariance accounts for their joint movement.
[VAR scenarios](docs/var_scenarios.md) · [Scenario tests](tests/test_var/test_scenario.py)

#### Forecasting a weighted path of yields

In 6.7.0, `asset_pricing.forecast_dns` returns factor covariances and
maturity-specific yield standard deviations at each horizon. The development
interface `forecast_dns_contrast` returns a forecast for a single quantity
$L=\sum_{h=1}^K w_h^\top y_{T+h}$. A researcher can compare, for example, the
average ten-year yield over the next four quarters with the average two-year
yield over those quarters. Each row of the input weights is labeled by a
positive forecast horizon and each column by a fitted maturity name. The
observation frequency comes from the fitted data.

With factor transition $f_t=c+A f_{t-1}+\eta_t$ and observation equation
$y_t=Zf_t+e_t$, let $Q$ and $H$ be the factor innovation and measurement
covariances, respectively. Set $g_{K+1}=0$ and recurse backward using
$g_h=Z^\top w_h+A^\top g_{h+1}$. The exposure to uncertainty in the terminal
factor estimate is $g_0=A^\top g_1$. The scalar prediction variance for
observed yields is then

$$
g_0^\top P_{T|T}g_0+
\sum_{h=1}^K g_h^\top Q g_h+
\sum_{h=1}^K w_h^\top H w_h.
$$

The recursion accounts for a common innovation moving several future yields
without allocating a joint covariance matrix for the entire path. For sparse
weights, the implementation composes multi-period transitions across gaps. Two-step
estimation conditions on the last estimated factor vector, so its initial-state
term is zero. Kalman estimation uses the last filtered covariance.
For the latent curve, `observed=False` drops the measurement term. The reported
central Gaussian prediction interval conditions on the fitted parameters and
covers one prespecified contrast. An expanding-window backtest of the ten-year
minus three-month U.S. Treasury spread reports coverage of 69–72% for nominal
90% DNS intervals at one, three and six months over 2020–2024.
[Treasury spread backtest](tools/reference_validation/treasury_spread/README.md) · [Yield-curve fitting and forecasting](docs/yield_curve.md) · [Yield-curve tests](tests/test_asset_pricing/test_yield_curve.py)

#### Inference on structural responses in 6.7.0

| Estimand | Implementation and evidence |
|---|---|
| Structural VAR responses under sign and zero restrictions | `var.identify.sign_zero_arrw` draws reduced-form coefficients and covariance, samples rotations subject to zeros, then checks signs. With importance weighting, posterior summaries use the volume-element correction. The effective sample size reports the concentration of accepted weights. [ARRW guide](docs/var_arrw.md) · [Volume-element and restriction tests](tests/test_var/test_arrw.py) |
| Proxy-SVAR response per unit impact on a normalization variable | `var.identify.proxy_svar_ar_set` inverts an Anderson–Rubin test with a joint HAC covariance for the reduced-form coefficients and instrument moments. Weak instruments can yield unbounded sets. Each horizon carries its own set type and endpoints. [Proxy-SVAR guide](docs/proxy_svar_robust.md) · [Inversion tests](tests/test_var/test_proxy_robust.py) |
| Local-projection response under a VAR-centered prior | `lp.bayesian_lp` centers a conjugate prior on coefficients implied by an auxiliary VAR. It allows horizon-specific marginal-likelihood selection of shrinkage. Its Student-$t$ credible bands summarize the marginal posterior at each horizon. [Bayesian LP guide](docs/bayesian_lp.md) · [Quadrature and limiting-case tests](tests/test_lp/test_bayesian_lp.py) |

### Empirical-to-structural estimation and replication

- `asset_pricing/{backtest,allocation,tail_risk,rebalance,technical,fundamentals,beliefs}.py`:
  experimental investment-research API on NumPy/SciPy/pandas. Backtests account
  for long-only holdings, cash, drift and proportional self-financing costs;
  input recipes use JSON with a checksum and no executable deserialization.
  Allocation uses shrinkage covariance, SLSQP and a separate LP objective-gap
  check. Technical signals preserve causal history and warm-up gaps; max-test
  bootstrap inference covers only the supplied candidate family. Fundamental
  facts retain public availability, reporting intervals, units and revisions;
  DCF reports conditional scenario values. The Brock–Hommes simulator records
  lagged selection, shocks and explicit assumptions. No data subscription,
  broker, taxonomy normalization or optional solver is a hidden dependency.
  Host import-contract checks do not substitute for actual Pyodide execution.
- Scheduled targets and policy decisions share one execution loop in
  `asset_pricing/backtest.py`. Decision snapshots follow returns and external
  cash flows. A recipe stores the targets, including skipped dates. Initial
  weights and flows activate schema v2. Cash settlements activate v3.
  `asset_pricing/corporate_actions.py` derives aligned returns, prior-quote
  eligibility and terminal-event flags from unadjusted closes. Redemption
  proceeds enter cash after returns and before external flows. Re-entry
  after a terminal event raises, including previously queued orders.
  `asset_pricing/execution.py` shares the signed, self-financing trade
  calculation between order evaluation and optimization. Incremental
  buy and sell panels activate v4. To earn the return at t the account
  uses the t−1 quote. A withdrawal following that return uses t. A policy
  sees only decision-date rates. `asset_pricing/spreads.py` estimates full
  effective spreads from trailing OHLC ranges in bounded batches, with
  incomplete windows left missing. Lagging, converting to half-spreads
  and deciding how to handle negative estimates are explicit user choices.
  `asset_pricing/shortfall.py` audits observed orders separately from
  modeled rates. It matches UTC events backward within each asset, defaults
  to strictly earlier quotes and requires a maximum quote age. Signed fill
  cost relative to the decision midpoint splits into midpoint movement,
  execution versus the contemporaneous midpoint and commission. A missing
  mark for unfilled shares propagates through total shortfall. The denominator
  sums gross decision notionals across orders.
  `asset_pricing/rebalance.py` chooses
  pretrade-dollar exposures and post-cost cash bounds in a sparse LP. It
  reconstructs actual fees from the proposed weights and verifies feasibility
  and a dual bound before returning the trade. For buy and sell rates
  `b,s` the fee on trade `v` is `((b+s)*abs(v)+(b-s)*v)/2` summed over
  assets. Retaining the offset from initial holdings in the return floor,
  budget and dual objective keeps the certificate in pretrade wealth units.
- `asset_pricing/shrinkage.py` estimates a convex combination of dated
  candidate portfolios and equal weights from completed outcomes.
  `asset_pricing/macro_exposure.py` filters by joint release time, estimates
  standardized regressions and transforms loadings and HAC errors back to
  the declared units. Scenarios keep residual vectors intact.
  `asset_pricing/releases.py` pairs each known first print with the last
  strictly earlier forecast of the same reference month. Caller-supplied
  units and publication timestamps must agree across sources.
  `asset_pricing/event_returns.py` selects complete intervals strictly
  after disclosure, checking both ends against explicit session boundaries
  and the cutoff. It neither infers sessions nor shifts incomplete windows.
- `_tail_risk.py` supplies the sparse scenario LP and fractional loss
  convention to `asset_pricing` and `portfolio`. The former adds dated
  probabilities, a Wasserstein stress option and paired resampling. The
  legacy scenario allocator uses the same solver with uniform probabilities
  and keeps its position bounds. The historical quantile estimator retains
  its default convention. [Selection guide](docs/investment_research.md)
- `dynamic.py` maps a supported square Dynare file to the dense equilibrium
  interface using its static equations, calibration rules and verified root.
  For one-asset household economies, `dp/_economy_spec.py` checks dated
  references at load time. In `aggregates`, `X=by_type(expr)` binds
  the expression once, then integrates the same function for the population
  and each permanent type. Type masks use exact declaration names. Dividing
  by calibrated shares yields conditional means on the same dates, including
  in the serial, batched and sequence Jacobians. The type-specific names
  participate in the usual collision checks and market matching.
  In a one-asset economy `dp/_economy_calibration.py` handles the optional
  `targets` block. It reuses the checked expression parser and stationary
  household solver. Bounded Newton steps move prices and parameters jointly,
  rebuilding dependent assignments at each parameter trial. A Schur
  complement eliminates market prices from the local moment Jacobian.
  Numerical rank uses a singular value cutoff of `1e-8 * max(1, s_max)`
  after scaling parameters and target levels by their magnitudes floored
  at one. A separate stationary solve verifies the fit. Passing every
  `solve_for` value in `params` instead measures discrepancies at those
  fixed values. Transition paths always hold preferences fixed.
  `dp/_economy_markets.py` matches named equations
  to unknowns after tracing dependencies through prices and household
  decisions. `dp/economy.py` checks numerical rank at stationary prices,
  preconditions the iterations with current slopes and supplies endpoint
  levels during transition and Jacobian evaluation. The reported signed
  residuals and their derivatives keep the original equation units.
- `dp/_economy_sequence.py` reuses the nonlinear household backward step
  and aggregate expressions. Separate news about current decisions and
  next-period mass gives full stationary Jacobians through a diagonal
  recursion. Time shifts use fixed endpoints. `DynamicModel` caches the
  last request per loaded specification after source-hash checks.
  `dp/economy_jacobian.py` supports both serial and batched derivatives
  along an announced reform. `dp/_economy_trials.py` groups price trials
  along a separate axis. It uses baseline policies to locate candidate
  interpolation cells, checks the perturbed brackets and propagates each
  trial's own probability mass. Both methods check partial and joint
  one-sided slopes and optionally compare with full nonlinear solves. Stock
  targets constrain the stationary solves and terminal path, leaving
  inherited balances free to evolve along the transition.
- `trade/compensation.py`, `trade/incidence_transition.py`: explicit fiscal
  ledgers and household-level CES/CRRA welfare over a declared finite price
  path. Survey weights aggregate household welfare after evaluation. They do
  not feed household demand back into equilibrium or identify behavior.
- `trade/adjustment.py`: convex, conditional CES sourcing over a finite horizon
  with quadratic input adjustment resources, direct accounts and reconstructed
  KKT diagnostics. Delivered prices and unit output are exogenous; this is
  separate from the dynamic MRIO equilibrium and has no labor reallocation.
- `study/robust.py`: complete policy-by-state payoff matrices with explicit
  comparability metadata, dominance, worst-case outcomes and minimax regret.
  Failed/missing cells block ranking. Probabilities are optional caller inputs.
- `models/hank_scenario_tree.py`: finite aggregate-shock histories with
  conditional expected household marginal values, separate distributions per
  history and endogenous wages/output/inflation. Reuses the published one-asset
  household equations; specifies risk-neutral nominal firm valuation. Its
  deterministic reduction is benchmarked separately; it is not a stationary
  stochastic equilibrium or a general higher-order aggregate-risk solver.
- `models/hank_moments.py` validates stationary household policies and
  market accounting before extracting monetary responses and consumption
  dispersion. `models/hank_adjoint.py` uses the same steady-state checks
  and a transpose solve of the dense linearized one-asset equilibrium.
  It rebuilds the household Jacobians at the supplied calibration.
- `models/hank_equilibrium.py`, `models/_hank_tangent.py`: reusable matrix-free
  Newton-GMRES backend for the same one-asset finite-history equilibrium.
  Analytic EGM and distribution-transport tangents include binding household
  budgets and moving lottery weights. A sparse local-household preconditioner
  is an approximation only inside Krylov solves; the residual remains fully
  coupled. Owns input copies, checks warm-start identity and retains numerical
  failures. Uses the shared `dsge.stacked_newton.preconditioned_lgmres` adapter.
  No stationary stochastic tail or two-asset claim; the dense reference and
  its frozen evidence remain separate.
- `models/hank_recursive.py`, `models/_hank_one_asset_recursive.py`,
  `models/_hank_stochastic_tree.py`: local rational-expectations policies via
  constrained distribution projection and ordered Schur decomposition; full
  household marginal values remain controls. Market-observable directions
  survive compression. Nonlinear trees solve terminal distribution consistency
  using this first-order policy, with matrix-free finite-difference products.
  Held-out audits transport full distributions and retain approximation errors.
- `models/hank_two_asset_equilibrium.py`: two-asset EGM coupled to nominal
  liquid bonds and a fixed-supply real consol, flexible union hours, Rotemberg
  prices and fiscal debt service. Both asset markets and independent goods
  accounting are checked. Uses cached household finite differences and
  differentiated bilinear transport; no productive-capital replication claim.
- `models/hank_reduction.py`: distribution and marginal-value response bases,
  with household derivatives applied directly to reduced directions before
  ordered Schur decomposition. Full-grid household policies and transport
  remain authoritative. Determinacy, projected equations, omitted household
  equations and nonlinear audits have distinct diagnostics; insufficient
  ranks fail explicitly. No full-grid two-asset derivative cache is built.
- `models/hank_nonlinear_continuation.py`: conditional nonlinear trees and
  nonanticipative receding-horizon simulation from actual distributions,
  inherited rates, capital and quoted asset prices. Adaptive horizon and
  branching comparisons retain failed corrections. A local first-order tail
  remains; finite sensitivity checks do not certify global stochastic accuracy.
- `models/hank_capital.py`: productive-capital closure with investment,
  depreciation, installation costs and endogenous rental/holding returns.
  Nominal bonds and capital markets clear jointly; independent fiscal, capital
  and goods identities expose inherited-market inconsistencies. The production
  and investment block matches pinned author-code references. Direct capital
  ownership, flexible wages and the household portfolio mechanism differ from
  the published equity/intermediary model, so this is not a full replication.
- `study/`: explicit fixed-lag LP/recursive-VAR study specifications and separate
  model-scenario records. Depends on existing estimators, `reports` and the
  `runtime.store` frame codec. ZIP/NPZ/JSON archives retain inputs, checksums and
  provenance without pickle or executable callbacks. Comparisons require matching
  estimands/inputs, with an explicit rationale for empirical/model comparisons.
  Experimental workflow API; identification assumptions are recorded, not proved.
- `structural/bridge.py`: `MomentTargets` owns labeled full estimator covariance,
  unit transformations and metadata; `fit_structural` solves bounded minimum
  distance and separates numerical optimization from local inference validity.
  It depends on `_linalg`, `reports` and NumPy/SciPy/Pandas, with no model-engine
  dependency: callers supply structural moments. Stability: experimental research
  API with analytical GLS/nonlinear tests, not a general identification certificate.
- `structural/candidates.py` inverts point tests on a labeled finite list
  of predictions, retaining failures in the outer set. The HANK experiment
  under `tools/reference_validation/hank_identification/` connects the model
  and inference APIs without introducing a model dependency in `structural`.
- `structural/bounds.py` and `structural/inversion.py` extend the point test
  in `robust.py` with declared numerical error and variation bounds. Only a
  fixed covariance is supported for continuous subdivision. Unresolved cells
  remain in the outer set, even when a calculation or the work budget fails.
- `structural/lp.py`: canonical LP designs with time-aligned coefficient scores
  and joint Bartlett HAC covariance. Depends on `inference/_ols_helpers`,
  `_linalg`, and the target container. No automatic unit guessing or missing-time
  compression. A dense independent kernel checks the covariance construction.
- `replication/romer_romer_2010.py`: original-vintage quarterly inputs and the
  authors' baseline distributed-lag OLS specification, with full covariance
  cumulation. Frozen independent-software evidence and literal published
  rounded targets are compared separately. Source conversion/reference
  software is confined to development tools; runtime is offline.
- `validation/research.py`: independent evidence records and offline reports,
  supplementing existing validation/replication galleries. Model/estimator imports
  occur inside cases. Analytical, numerical-oracle, external-software and official
  data evidence are distinguished from published empirical model replication.
- `validation/audit.py`: scoped audits of already solved stationary EGM household,
  first-order DSGE, perfect-foresight, nonlinear HANK and dynamic-trade results.
  Immutable report records retain
  per-check evidence, tolerances, coordinates and residual maps. Default checks
  evaluate equations and one distribution transition without re-solving or using
  the network; derivatives and grid/horizon experiments require explicit opt-in.
  Solver convergence, equation accuracy, stationarity and refinement are separate
  claims. Missing adapters/evidence remain `unsupported` or `not_checked`.
  Two-asset household declarations use `dp/_two_asset_spec.py` to recognize the
  supported resource/cost identity and bind asset roles and parameter aliases;
  arbitrary functions cannot establish a budget identity through finite probes.
- `dp/_egm.py`: one-asset EGM expands local expressions and decomposes the budget
  into coefficients independent of current/next assets before numerical checks.
  Asset-dependent calls, denominators and nonlinear products are unsupported;
  exogenous income functions remain allowed. Explicit constraints must be a
  zero bound on consumption. Next-asset coefficients are checked against -1
  independently of income scale at every evaluated calibration/age/choice.
- `dp/modfile.py`: bounded numeric-AST declaration reader feeding the existing
  DP compiler, with source lines and original-byte hashes. `load_mod` never
  solves; `solve_mod` applies explicitly declared options. This is a separate DP
  language with Dynare-style syntax, not a Dynare-compatible DSGE grammar.
- `dsge/model.py`: `read_mod` compiles a `NonlinearModel` without a steady-state
  or perturbation solve. Source metadata, timing, residuals and checked steady
  states are shared by local, path and explicitly mapped global workflows.
  `_deterministic_execution.py` replays the supported ordered boundary/shock/
  setup/solver program with snapshots; `_mod_execution.py` retains stochastic
  invocations. Unsupported state changes fail compatibility preflight.
- `dsge/workbench.py`: immutable JSON experiment snapshots and explicit `.mod`
  replay around existing first-order/path engines. Separate accuracy evidence
  reuses `validation.audit_result`; recorded HANK diagnostics retain their scope.
  Cooperative controls use existing Krylov progress/checkpoint hooks. Widget
  freshness is checked before exports; unapplied or failed edits cannot export
  the last successful path as a current result. No new numerical solver or
  background execution service is introduced.
- `dsge/transitions.py`: finite-budget continuation in shocks, terminal values
  and parameters; open economic domains, residual scaling and explicit horizon
  comparisons. Announcements use dated information sets. Compiled model
  derivatives feed the direct and Krylov path backends; MCP mappings,
  fixed steady references, terminal-policy chain rules and exact calibration
  snapshots remain available to independent path audits. Krylov preconditioners
  are reused only when their blocks match, never merely by horizon or shape.
- `dsge/global_solution.py`: explicit equilibrium state/control maps with
  innovation quadrature and optional conditional shock rules. Time iteration
  uses `vfi/collocation` and `vfi/smolyak` plus linear interpolation, with bounded
  refinement. Independent audit points report equilibrium/KKT error, feasibility
  and domain-exit probability. Global approximation means a policy over a stated
  domain, not a theorem about global equilibrium existence or uniqueness.
  `local_accuracy.py` evaluates raw order-1–3 Taylor rules and inspects selected
  transition roots and Jacobian conditioning; it does not replace BK tests or
  the separate state history required by pruned simulation.
- `dsge/_hank_closure.py`: explicit finite-horizon affine aggregate equations
  and household mappings. Linear Jacobians or nonlinear household transitions
  determine responses; outside-horizon deviations are zero. Full-rank checks
  establish finite-system solvability, not Blanchard–Kahn determinacy. Nonlinear
  residuals, budgets and mass conservation are checked separately from convergence.
- `_mcmc_rank.py`: rank/folded split R-hat, pooled multichain ESS and mean MCSE,
  used by NUTS diagnostics through `mcmc`. ArviZ is a development reference only;
  runtime uses NumPy/SciPy. Constant/tail-degenerate inputs return unavailable.
- `narrative/signals/`: document or balanced-cluster measurement draws, labelled
  sensitivity paths, forward holdout calibration and whole-path propagation.
  Failed draws remain visible and block default summaries; no inference engine
  is silently selected or estimator variance added to measurement variance.

`examples/structural_irf_matching.py` exports complete input/assumption/result
manifests and figures for a synthetic parameter-recovery exercise; see
`docs/research_workflows.md`. `examples/romer_romer_2010_replication.py` is the
original-data published replication; its source vintage, inference limits and
evidence claim are documented in `docs/empirical_research.md`.

Portable frames written by `runtime.store` use schema v2, which retains a
tagged allowlist of metadata types in `DataFrame.attrs` without pickle. V1
frames remain readable. `pocket` retains the source frame schema when verifying
older cartridges, so their original checksums still work; metadata in new
frames is covered by the checksum. Unsupported values and cycles raise rather
than losing provenance silently. Readers need puremacro 4.8.1 or later for v2
files; existing v1 files need no conversion. This adds no runtime dependency.

The tree below is grouped by **intent**, not by alphabet. Estimators and inference machinery come first; data pipelines, presentation, and side-channels are at the bottom.

```
puremacro/
├── __init__.py            ← version plus lazily imported load, dynare, climate & financial panel builders
├── dynamic.py             ← unified file-oriented dynamic model entry points (pm.load, pm.dynare)
├── _autodiff.py           ← pure-NumPy DualArray & HyperDualArray forward automatic differentiation
├── _backend.py            ← hardware backend dispatch (numpy, numba, mlx, cupy)
├── _linalg.py             ← internal linalg primitives (inv_xtx, safe_cholesky)
├── _numeric_contracts.py  ← readonly_array, freeze/thaw, real_scalar/vector buffer contracts
├── _optional.py           ← unified optional-extra dependency registry (MissingOptionalDependencyError)
├── _optional_stdlib.py    ← lazy placeholders for unvendored Pyodide stdlib modules (sqlite3, ssl)
├── numerics.py            ← MLE / numerical-differentiation primitives
├── state_space.py         ← Kalman filter / smoother
├── mcmc.py                ← MCMC convergence diagnostics
├── posterior.py           ← posterior-draw utilities (IRF fans)
├── experiment.py          ← top-level dispatcher (lp / panel_lp / var_cholesky)
├── workbench.py           ← empirical-to-structural workbench, panel preflight, scorecards
├── macro_monitor.py       ← offline-first macro & LatAm freshness monitor
├── cli.py                 ← unified command-line interface (puremacro console script)
├── mcp_server.py          ← stdlib JSON-RPC stdio Model Context Protocol server (puremacro-mcp)
├── core/                  ← cross-model DifferentiableModel protocol, TabularResultProtocol / _TabularResultMixin,
│                            EquilibriumSystem linearization, branch continuation
├── solvers/               ← shared nonlinear solver primitives & 4-state SolverDiagnosticRecord
│
│ ── core econometrics & macro-finance ─────────────────────────────
├── var/
│   ├── estimate.py        ← reduced-form OLS VAR
│   ├── irf.py             ← IRF / FEVD / GFEVD primitives
│   ├── bootstrap.py       ← residual bootstrap for IRF bands
│   ├── scenario.py        ← Gaussian conditional forecasts and structural shock scenarios
│   ├── bvar.py            ← Minnesota-prior BVAR (dummy obs + Gibbs)
│   ├── vecm.py            ← Engle-Granger, Johansen, VECM
│   ├── tvp.py             ← time-varying-parameter VAR
│   ├── panel.py           ← panel VAR
│   ├── diagnostics.py     ← Granger, stability, residual tests
│   ├── identify/          ← canonical SVAR identifications (cholesky / sign /
│   │                       sign_zero / arrw / sign_robust / proxy / proxy_robust / hetero /
│   │                       maxshare / non_gaussian / bq); result-object std.
│   │                       `panel.mean_group_svar` (PanelSVARResult) and
│   │                       `maxshare.identify_maxshare` (MaxShareResult)
│   │                       promoted to canonical at 0.43.0.
│   └── regime/            ← regime-switching VARs
│
│
├── lp/
│   ├── _panel_helpers.py  ← two_way_fe_within + panel_lp_horizon_loop
│   ├── jorda.py           ← single-country LP-HAC (pure-numpy)
│   ├── iv.py / iv_helpers.py    ← LP-IV
│   ├── bayesian.py        ← conjugate VAR-centered Bayesian local projections
│   ├── la_lp.py           ← lag-augmented LP (Montiel Olea-Plagborg-Møller 2021)
│   ├── panel.py           ← panel LP, cluster SE (thin wrapper, pure-numpy)
│   ├── panel_dk.py        ← panel LP, Driscoll-Kraay SE (thin wrapper)
│   ├── panel_iv.py        ← panel LP-IV
│   ├── state_dep.py / smooth.py / asymmetric.py / quantile.py
│   ├── garch_state.py / garch_in_mean.py
│   ├── mean_group.py / cce.py
│   └── lp_did.py          ← the one surviving `lp_*` module. The older
│                            absorbed-from-src/ variants (lp_jorda, lp_iv,
│                            lp_panel, lp_panel_dk, lp_state_dep, lp_smooth,
│                            lp_garch_state, lp_garch_in_mean, garch_utils)
│                            were retired at 0.44.0 along with
│                            `inference/legacy/`; see "retired at 0.44.0"
│                            below. This block described them as live
│                            until after 1.8.0.
│
├── inference/
│   ├── _ols_helpers.py    ← ols_hac — central OLS path
│   ├── _results.py        ← shared frozen-dataclass result types
│   ├── hac.py             ← Newey-West SE
│   ├── hac_fixed_b.py     ← Kiefer-Vogelsang fixed-b HAC
│   ├── dk.py              ← Driscoll-Kraay panel HAC
│   ├── bootstrap.py / block_bootstrap.py / moving_block.py / wild_bootstrap.py
│   ├── lp_block_bootstrap.py    ← absorbed
│   ├── weak_iv.py         ← Cragg-Donald, Kleibergen-Paap, AR, MSW
│   ├── over_id.py         ← Hansen-J, Stock-Yogo
│   ├── pesaran.py / swamy.py
│   ├── balanced_panel.py / newey_west.py
│   └── quandt_andrews.py / spec_curve.py    ← structural-break + sensitivity
├── garch/                 ← GARCH(1,1) (scipy-only fit), DCC
├── volatility/            ← SigmaObject (MATLAB-port), BEKK, CCC, HAR-RV,
│                            range-based, ARCH-LM / Ljung-Box
├── sigma/                 ← MINIMAL teaching stub for SigmaObject. The
│                            canonical full port lives in volatility/sigma.py
│                            — keep both; sigma_numpy.py is referenced in
│                            teaching material that deliberately uses the
│                            stripped-down API.
│
├── dsge/                  ← klein.py (QZ solver, BK condition); also a
│                            dynare_results.py that turns a Dynare ``oo_``
│                            mapping into decision rules. Since 4.0.0 the
│                            caller loads it; puremacro reads no MATLAB
│                            files and imports no scipy.io. build.py (1.2.0)
│                            takes equilibrium conditions as a Python
│                            function, differentiates them by complex step
│                            and hands the matrices to klein_solve.
│                            stacked_newton.py: opt-in matrix-free stacked-time
│                            Newton-Krylov for perfect-foresight systems.
│                            stacked_adjoint.py builds a sparse factorization
│                            for smooth solutions with fixed boundaries.
│                            _band_variance.py attributes variance by frequency
│                            and shock using the transfer function in _moments.py.
│                            inspection.py: read-only syntax collection with
│                            bounded macro expansion and source provenance;
│                            it stops before numerical evaluation/compilation.
│                            _mod_execution.py: opt-in ordered fixed-calibration
│                            command subset with complete compatibility preflight
│                            and one retained result per invocation. The legacy
│                            category runner remains the load_mod default.
│                            model.py: nonlinear specification without solving;
│                            read_mod defaults to ordered command execution.
│                            transitions.py: continuation, domains and news.
│                            global_solution.py / local_accuracy.py: explicit
│                            policy mappings and common accuracy diagnostics.
├── connectedness/         ← Diebold-Yilmaz & Baruník-Křehlík frequency spillover connectedness
├── forecast/              ← Forecasting and model comparison
│   ├── vintage.py         ← Matched first, fixed-age and latest evaluations with censoring
│   ├── ranking.py         ← Paired time-block inference for balanced panels of forecast losses
│   ├── quantiles.py       ← Pinball and weighted interval scores, coverage and tail diagnostics
│   └── _crps.py           ← Sorted ensemble kernel shared with nowcast/scoring.py
├── stat_tests/            ← Canonical Bai-Perron structural breaks + unit-root tests (ADF, KPSS, PP, ZA, DF-GLS, Ng-Perron)
├── tests/                 ← Deprecated re-export shims for stat_tests.{breaks,unit_root} (retained until v8.0.0)
├── asset_pricing/         ← Macro-finance: Fama-MacBeth, GRS, HJ bounds, DNS/Svensson yield curves, backtests, allocation, DCF, Brock-Hommes beliefs
├── portfolio/             ← Macro-regime allocation, mean-variance/CVaR optimization, factor attribution
├── expectations/          ← Survey expectations, Coibion-Gorodnichenko regressions, sticky/noisy-information NK forecasts
├── narrative/             ← fiscal-narrative IV (events, dedup, panel,
│                            replication); pypdf used lazily by sources/
├── text/                 ← text as data: RegexTokenizer, paragraph/sentence
│                            segmentation, sparse DocumentTermMatrix; narrative/
│                            builds on it (corpus.dtm(), corpus.segment())
├── nowcast/               ← kalman_dfm, mf_var, forecast combos, CRPS
├── gar/                   ← Growth-at-Risk: QAR, skew-t, FCI
├── did/                   ← Staggered DiD: CS, Sun-Abraham, BJS, SDID
├── causal/                ← Double / Debiased Machine Learning & causal inference
│   ├── dml.py             ← DML PLR (Chernozhukov et al. 2018) + cross-fitting:
│   │                        DoubleMLPLR / dml_plr / DMLResult, lasso + ridge
│   └── synthetic_control.py ← Synthetic control methods & placebo inference
├── dynpanel/              ← Arellano-Bond + Blundell-Bond dynamic-panel GMM
├── hfi/                   ← high-frequency monetary surprises (GK / NS / JK)
│
│ ── dynamic programming, continuous projection & spatial GE (3.3.0) ───
├── vfi/                   ← Discrete & continuous dynamic programming
│   ├── problem.py / solve.py / kernels.py / kernels_numba.py
│   ├── discretize.py / returnfn.py / distribution.py / aggregate.py
│   ├── equilibrium.py / finite_horizon.py / transition.py / olg.py
│   ├── egm.py / epstein_zin.py / firm_dynamics.py / krusell_smith.py
│   ├── collocation.py     ← Chebyshev orthogonal polynomial collocation
│   ├── fem.py             ← Finite Element Galerkin + Fischer-Burmeister
│   ├── splines.py         ← Shape-preserving cubic B-splines & Schumaker
│   ├── smolyak.py         ← Smolyak sparse grids for d in [2, 6]
│   ├── dcegm.py           ← Discrete Choice EGM + fast Upper Envelope filter
│   ├── continuous_distribution.py ← Young (2010) continuous density & Aiyagari GE
│   ├── continuous_transition.py   ← Non-linear MIT transitions + sequence Broyden
│   ├── analytic_gradients.py      ← Semi-analytic IFT parameter Jacobians
│   ├── deep_macro.py      ← Deep Macro PINNs in pure NumPy + ergodic sampling
│   └── hjb_achdou.py      ← Implicit upwind M-matrix solver, adjoint KFE, continuous Aiyagari GE
├── dp/                    ← Declarative front end compiling symbolic models to vfi/
│   ├── model.py           ← Model builder + compiler (VFIProblem, FiniteHorizonProblem,
│   │                        stationary_equilibrium); equations parsed by dsge/_parser
│   ├── _expr.py           ← parse to dsge/_ast, emit xp-generic return functions
│   ├── processes.py       ← AR1 / Markov shocks over vfi/discretize, Jump generators
│   ├── _felicity.py       ← u, u' (symbolic) and u'^-1 from the reward, for EGM and HJB
│   ├── _egm.py            ← EGM via vfi.solve_egm; life-cycle EGM, DC-EGM, taste shocks
│   ├── _hjb.py            ← continuous-time models via vfi.solve_hjb_achdou
│   ├── _ks.py             ← Krusell-Smith forecast-rule loop (VFI or EGM households)
│   └── _results.py        ← DPSolution (policy(expr), mean(expr), summary)
├── trade/                 ← Multi-country, multi-sector trade general equilibrium
│   ├── _accounting.py     ← consistent producer/purchaser accounting (the only one)
│   ├── calibration.py / equilibrium.py / solver.py / postprocessing.py / scenarios.py
│   ├── welfare.py / policy_solver.py / _hicksian_policy.py
│   │                      ← Hicksian EV/CV, audited policy recovery, fixed-baseline searches
│   ├── optimal_tariffs.py / game.py / geary_khamis.py / caliendo_parro.py
│   ├── policy_analytics.py / plot.py
│   ├── data.py / _oecd_icio.py / regularize.py
│   │                      ← table loaders (bundled OECD table, synthetic tables, FIGARO,
│   │                        EXIOBASE, WIOD, Eora), native OECD reader, regularization
│   ├── _datafiles/        ← icio_oecd2023_2019_isic_g20.npz + SOURCES.md (OECD terms)
│   ├── flexible.py        ← nested CES / Stone-Geary / Armington / markups / capacity
│   ├── ces_newton.py      ← exact nested-CES block Newton on consistent accounting
│   ├── household.py / distributional.py
│   │                      ← household demand systems, exact EV/CV, group incidence
│   ├── continuation.py    ← audited parameter continuation, exact-target multistart
│   ├── stability.py       ← reduced local-stability diagnostic (experimental)
│   ├── mrio.py            ← native MRIO tables with provenance, readers, aggregation
│   ├── condensed/         ← one-factor Leontief tariff model, exact 2N elimination,
│   │                        ten-block raw-flow certificate, numeraire-free measures
│   ├── dynamic/           ← perfect-foresight dynamic MRIO with sector capital
│   │                        (experimental)
│   └── gpu/               ← optional torch / MLX solvers, imported on first use;
│                            falls back to NumPy
├── spatial/               ← Quantitative spatial economics & spatial econometrics
│   ├── allen_arkolakis.py ← Allen-Arkolakis (2014) spatial gravity GE
│   ├── dynamic_hat.py     ← Dynamic spatial migration hat-algebra
│   └── weights.py / models.py / hac.py / panel.py / lp.py / diagnostics.py
├── models/                ← Sequence-Space HANK (1-asset, 2-asset, productive capital), DMP search,
│                            coupled matrix-free Newton-GMRES equilibrium, reduced order-2 aggregate risk,
│                            distributional LP-HANK incidence bridge, policy simulators
├── sovereign/             ← Quantitative sovereign default (Arellano, Chatterjee-Eyigungor long-term debt),
│                            Mendoza collateral sudden stops, fiscal rules, restructuring, simulation-aware SMM
├── climate/               ← Climate macroeconomics: Nordhaus DICE IAM, spatial climate IAM & CBAM,
│                            CDD/HDD degree-day aggregation, climate annual/mediation LPs
├── structural/            ← Empirical-to-structural minimum-distance bridge (MomentTargets, fit_structural),
│                            identification-robust confidence sets, bounded numerical-error moment inversion
├── study/                 ← Reproducible declarative StudySpec workflows, .pmstudy archives, robust payoff matrices, PolicyStudio
├── validation/            ← Validation runner & frozen goldens, independent research benchmarks, result/path audit_result
├── datasets/              ← Bundled offline benchmark datasets (puremacro.datasets)
├── replication/           ← Packaged published empirical & structural replication data/runners (Romer-Romer 2010, SW07)
├── llm/                   ← Local & cached LLM completion facade (MLX, llama.cpp, Ollama/OpenAI HTTP, SQLite cache)
│
│ ── estimators absorbed by Phase 5 ────────────────────────────────
├── timeseries/            ← PEP 562 lazy time-series & frequency-domain namespace
│                            (cointegration_modern, cycles, spectral, midas, factor, realized_vol)
├── cycles.py              ← Hamilton 2018 trend-cycle filter
├── cointegration_modern.py← Phillips-Hansen FM-OLS, Stock-Watson DOLS,
│                            Phillips-Ouliaris (frozen-dataclass results)
├── factor.py              ← PCA factors + Bai-Ng (2002) IC for k*
├── korv_gmm.py            ← KORV (2000) system-GMM two-elasticity CES
├── midas.py               ← unrestricted + beta-poly MIDAS
├── spectral.py            ← Welch PSD, cross-spectrum, coherence (numpy.fft)
├── synthetic_control.py   ← Abadie-Diamond-Hainmueller + placebo inference
├── wavelet/               ← DWT / MODWT Haar variance decomposition
│   └── coherence.py       ← boundary-safe pairwise wavelet coherence
├── realized_vol.py        ← realized variance, bipower, Corsi HAR-RV
├── labor_share.py         ← Gollin (2002) self-employed-adjusted share
├── scale.py               ← IRF scaling / peak finder utilities
│
│ ── new sub-packages absorbed by Phase 5 ──────────────────────────
├── uncertainty/           ← T15 long-history cross-country uncertainty
│                            study: between/within decomposition, regime
│                            helpers, LP-per-country, composite/innovation
│                            builders (DEFAULT_PROXIES, build_backbone, …).
├── instruments/           ← Instrument registry / composition / external
│                            loaders + an SDMX→Instrument adapter.
├── regress/               ← Cross-sectional & discrete/quantile regression (`ols.py`, `discrete.py`,
│                            `quantile.py`, plus soft-legacy `lp.py`).
├── sa/                    ← Seasonal adjustment: STL (default, pure-numpy
│                            fallback) + X-13ARIMA-SEATS (requires the
│                            x13as binary on PATH). Lazy imports.
├── plotting/              ← Library-API plotting (irf_plot.py + bw_style.py
│                            + helpers). Distinct from plot.py — see below.
├── plot.py                ← Pyodide-friendly grayscale IRF/FEVD plots,
│                            zero styling deps. Used by notebooks that
│                            run on juno.sh / iPad.
├── reports.py             ← table / report builders
│
│ ── data pipelines (entire new category vs the 0.4.0 doc) ─────────
├── fetch/                 ← Public-data fetchers. Most route through
│   │                        ._http (UA override, SSL fallback, 60s
│   │                        timeout); the four Latin American real-time
│   │                        connectors (banxico, inegi, bcb, bcch) call
│   │                        urllib directly, so they get no HTTP cache
│   │                        and no SSL fallback.
│   │                        Modules for FRED / ALFRED / SDMX
│   │                        (OECD / Eurostat / ECB / IMF SDMX-Central),
│   │                        FRED-states, EPU / GPR / WUI / JLN /
│   │                        Fernald, OECD-MEI / OECD-QNA / OECD-energy
│   │                        / OECD-FX / OECD-QNA-labor, WB pink-sheet,
│   │                        emissions, energy_transition, commodities,
│   │                        financial, ILOSTAT, Yahoo, plus a STL/X-13 seasonal
│   │                        helper (_seasonal.py — statsmodels lazy).
│   └── realtime/          ← Real-time central bank vintage connectors:
│                            Banxico, INEGI, Banco Central do Brasil (SGS),
│                            Banco Central de Chile, ALFRED, Bundesbank,
│                            ECB RTD, ONS, StatCan, OECD STES; offline
│                            .pmz cartridges and schema canaries.
├── panels/                ← PEP 562 lazy cross-country, subnational, climate & financial panel namespace
│                            (bis_neer, klems, long_panel, build_panel, build_subnational_panel,
│                            climate_panel, financial_panel)
├── build_panel.py         ← Orchestrates panel_Q + panel_M from fetch/*.
│                            Public entry: build_all(countries, fast,
│                            refresh). Imports arch lazily for GARCH-σ.
├── build_subnational_panel.py
│                          ← US state/county panel (QCEW / LAUS / CES);
│                            ships a build_all entrypoint of its own.
├── climate_panel.py       ← High-level multi-country climate panel builder
│                            merging emissions, energy balances, transition shares,
│                            and macro aggregates (public: build_climate_panel).
├── financial_panel.py     ← Macroprudential & international financial stability
│                            panel builder (yields, credit gap, property prices,
│                            financial conditions, commodities; build_financial_panel).
├── bartik/                ← Shift-share construction + sensitivity
│                            (statsmodels lazy in sensitivity.py).
├── klems.py               ← EU-KLEMS 2023 loader (labor/capital, skills).
├── bis_neer.py            ← BIS NEER quarterly aggregator.
├── long_panel.py          ← G9 homogeneous-vintage splicing (PWT10 +
│                            OECD-STAN 1975–2024).
├── vintages.py            ← Real-time vintage snapshots + revision tracking.
├── _http.py               ← Shared HTTP primitives (lazy urllib).
├── _codes.py              ← Country-code canonicalisation; aggregate drop.
├── cache.py               ← Disk-cache abstraction (~/.cache/puremacro/).
├── regime_dates.py        ← Hard-coded regime date dictionaries.
├── regimes.py             ← Regime utility helpers (breaks_to_regimes,
│                            dates_to_regimes); distinct from regime_dates.
│
│ ── runtime adaptation (added 1.2.0) ──────────────────────────────
├── runtime/               ← What this machine can do, and how much to ask
│   │                        of it. The only place that knows the package
│   │                        might not be on a workstation.
│   ├── _capabilities.py   ← host (cpython/pyodide) + device class
│   │                        (workstation/tablet/browser) + the four
│   │                        capabilities that break on a tablet: sockets,
│   │                        parquet, threads, writable fs. Private module
│   │                        so `runtime.capabilities` names the function.
│   ├── budget.py          ← device-sized ceilings on n_boot / n_draws /
│   │                        n_grid / n_sim. Opt-in per call; no estimator
│   │                        consults it, so defaults are unchanged.
│   ├── transport.py       ← HTTP where there are no sockets. Patches
│   │                        `_http._request` + `fetch._http.requests` to
│   │                        run over the browser's XMLHttpRequest.
│   └── store.py           ← DataFrame ⇄ npz codec. The pyarrow-free data
│                            path; also the substrate for pocket/longrun.
├── pocket/                ← `.pmz` data cartridges: zip(manifest.json +
│                            one npz per frame) with sha256 + provenance.
│                            Pack where there is network, open where there
│                            is not. Reads with numpy + stdlib alone.
├── longrun/               ← Chunked, checkpointed jobs that survive an
│                            iPadOS app suspend. Per-item RNG seeding
│                            (`default_rng([seed, i])`) makes results
│                            invariant to chunking and to resumption.
│
│ ── research side-channels (NOT in the Pyodide promise) ───────────
├── teaching/              ← MATLAB-parity teaching prototypes that
│                            deliberately wrap statsmodels / linearmodels /
│                            arch (lp_sm, panel_lm, var_sm, garch_arch, …)
│                            so notebooks can compare puremacro's pure-
│                            numpy estimators against canonical packages.
│                            Excluded from the Pyodide compat sweep.
└── examples/              ← ~60 end-to-end replication scripts
                             (Bloom 2009, Mertens-Ravn, …). Out-of-scope
                             for the Pyodide promise; excluded from the
                             compat sweep.
```

### Key dependency edges

These are the load-bearing imports. If you change one of these arrows, double-check the consumers in the same commit.

| Direction | Reason |
|---|---|
| `_linalg`  ← (everywhere OLS happens) | All `(X'X)^{-1}` and Cholesky factorisations route here. |
| `inference/_ols_helpers.ols_hac` ← `lp/jorda`, `lp/iv`, `lp/asymmetric` | Single source of truth for the LP-HAC point estimate + Newey-West SE. |
| `lp/_panel_helpers.panel_lp_horizon_loop` ← `lp/panel`, `lp/panel_dk` | Shared engine; cluster vs. DK SE selected by callback. |
| `var/estimate` + `var/irf` ← `var/identify/*`, `inference/moving_block`, `connectedness/*` | Reduced-form VAR is the spine of every SVAR identification scheme and the spillover-index machinery. |
| `lp/garch_utils` (6.0.0 tombstone) | Replaced by `puremacro.garch` (`fit_garch`); raises `ImportError` naming the migration path until retired in `v8.0.0`. |
| `var/identify/panel.mean_group_svar` uses `safe_cholesky` + `inference/bootstrap` | No `inference.legacy` dependency; canonical path throughout. |
| `var/identify/maxshare.identify_maxshare` uses `var/estimate.estimate_var` + `safe_cholesky` | No statsmodels dependency on the bootstrap path; inline residual resampling. |
| `narrative/types` ← `narrative/{aggregate,dedup,validate,panel,scoring/*,replication/*}` | `NarrativeEvent` / `NarrativeInstrument` are the canonical schema. |
| `narrative/replication/__init__.py` re-exports both `load_*` and `*_csv_to_events` | Examples import the public CSV-to-events helpers from `puremacro.narrative`; do not reach into `replication.<dataset>` directly. |
| `fetch/*` ← `build_panel`, `build_subnational_panel` | All quarterly/monthly panel construction goes through the fetcher layer; no direct HTTP at the build_panel level. |
| `_codes.drop_aggregates` ← `build_panel`, downstream notebooks | Single source of truth for the EA20/EU27/OECD/WLD aggregate filter. |
| `fetch/realtime/{banxico,inegi,bcb,bcch}` → `credentials`, `_cache_db`, `realtime/{_base,_snapshot,canary,catalog}` | One direction only: a connector resolves credentials, validates the payload with the canary, normalises through `_base`, and stores or reads snapshots through `_snapshot` on the shared SQLite connection. `_register_all()` imports each connector and calls its `_register()` to add its catalogue entries; a provider that fails to register warns instead of breaking the registry. |
| `trade/gpu/*` → `trade/_accounting`, `trade/solver._resolve_tariffs`, `trade/postprocessing`, `trade/_results` | The accelerated solvers evaluate the same consistent-accounting residuals, resolve tariffs with the NumPy solver's conventions and return the same `TradeEquilibriumResult`. The arrow never reverses: nothing in `trade/` outside `trade/gpu/` touches torch or mlx, and `trade/gpu/` imports them only on first use. |
| `trade/flexible`, `trade/ces_newton`, `trade/stability` → `trade/_accounting` (`_parameters`, `evaluate`, `postprocess`), `trade/solver._resolve_tariffs`/`build_initial_guess` | All three solve or differentiate exactly the consistent-accounting equations; at default settings the flexible blocks equal `_accounting.evaluate`. A change to the `_accounting` parameter layout or to the solver's tariff resolution changes their residuals; rerun `tests/test_trade_flexible_core.py`, `tests/test_trade_ces_newton.py` and `tests/test_trade_stability.py`. |
| `trade/household`, `trade/continuation` → `trade/welfare._checked_state`, `trade/solver._resolve_tariffs`; `trade/continuation` → `trade/policy_solver` | Results are re-audited exactly as `compute_hicksian_welfare` does, so an accepted continuation stage is what `solve_policy_equilibrium` would accept. The household bridges import lazily. `trade/distributional` → `trade/household`. |
| `trade/condensed/calibration`, `trade/mrio` → `trade/regularize.compute_spectral_radius`; `trade/mrio`, `trade/condensed/table` → `trade/dynamic/accounts._calibration_cx_category` | The condensed existence gate reuses the regularizer's Collatz-Wielandt bounds. The `from_trade_calibration` bridges share one lazily imported rule for the meaning of the calibration's Cx column. |
| `reports.{df_to_markdown, df_to_latex, df_to_typst, latex_escape, typst_escape}` ← every result object's exporters | The single escaping/formatting layer for LaTeX and Typst output — never hand-roll a table. `puremacro.reports` imports only numpy, pandas and scipy, so result modules may import it at top level (`trade/_results`, `vfi/problem`, `vfi/hjb_achdou`, `var/bvar_sv`) or inside the exporter (`causal/dml`). |

---

DSGE trajectory and numerical derivative callers share the private
`dsge/_equations._steady_state_adapter`: only an explicitly declared
`steady_state` callback parameter receives the fixed reference namespace.
The adapter inspects the signature once and does not retry residual-body
errors with another signature. Parsed equations use the contemporaneous
vector only during static evaluation; perfect foresight, extended path,
and OccBin freeze the reference while the trajectory or derivative probe
changes. Perfect foresight distinguishes literal `endval` boundaries from
an `endval` followed by `steady` or `endval_steady`, validated against native
Dynare fixtures under `tests/fixtures/dynare_issue_177/`.

## Stability tiers

| Module | Tier | Notes |
|---|---|---|
| `var/estimate`, `var/irf`, `var/bootstrap` | **Mature** | Stable API; replication-tested (Bloom 2009, Mertens-Ravn). |
| `lp/jorda`, `lp/iv`, `lp/panel`, `lp/panel_dk` | **Mature** | LP-HAC + cluster + DK; parity-tested against `linearmodels.PanelOLS`. |
| `inference/_ols_helpers`, `inference/hac`, `inference/dk`, `inference/weak_iv` | **Mature** | Central inference machinery. Cragg-Donald / Kleibergen-Paap / MSW bands are replication-tested. |
| `garch/fit` (GARCH(1,1)) | **Mature** | scipy-only; bounded L-BFGS-B with variance floor at 1e-10. |
| `dsge/klein` | **Mature** | QZ-based; BK condition enforced. `F` and the shock loadings `N`/`L` were corrected at 1.2.0 (see CHANGELOG) and are now pinned against closed-form solutions in `tests/test_dsge/test_klein_analytic.py`. |
| `dsge/build` | **Stable** | Model DSL + complex-step Jacobians -> `klein_solve`. Validated against the closed-form neoclassical growth model (full depreciation, log utility) to 1e-9 on every matrix. Complex-step needs an analytic residual function; the build cross-checks against finite differences and raises when it is not. |
| `dsge/model`, `dsge/transitions`, `dsge/global_solution`, `dsge/local_accuracy` | **Experimental** | 5.7.0 nonlinear specification and shared solution workflows. Tests include frozen deterministic Dynare references, direct/Krylov agreement, continuation failures and constrained path oracles, Brock–Mirman global policies, independent off-grid errors and finite refinement budgets. Domain and information assumptions are explicit; no general convergence or uniqueness guarantee. |
| `dsge/stacked_newton` | **Stable** | Matrix-free stacked-time Newton-Krylov for perfect-foresight systems (`StackedProblem`, `solve_stacked_newton_krylov`, `preconditioned_lgmres` with true-residual reporting, exact block-Thomas/SuperLU inverse of the steady-state stacked Jacobian with optional time-block Jacobi and a SuperLU fallback on singular or ill-conditioned block pivots, structured-preconditioner protocol, horizon-doubling comparison). Ported from an earlier implementation; validated against the direct `solve_perfect_foresight` backend (1e-8, observed <= 7e-11). Pure numpy/scipy/pandas; `dsge/stacked_newton -> reports` only. Available through `solve_perfect_foresight` and `extended_path` with `linear_solver="krylov"` since 5.6.0; numerical failures retain diagnostics with no silent direct fallback. MCP bounds are unsupported with Krylov. |
| `runtime/*` | **Stable** | Detection is heuristic by necessity (no API reports "you are in Juno") and every field is overridable by environment variable. `budget` is opt-in: it changes no estimator default. |
| `pocket/*` | **Stable** | Format is versioned (`FORMAT_VERSION`) and self-describing. A transport format, not a trust boundary — checksums catch corruption, not tampering. |
| `longrun/*` | **Stable** | The invariance property (chunking and resumption do not change results) is the contract; `tests/test_longrun.py` pins it. |
| `state_space`, `mcmc` | **Mature** | Kalman filter w/ NaN handling; standard MCMC diagnostics. |
| `var/identify/*` | **Stable, but watch the bootstrap** | Cholesky bootstrap drops non-PD draws and warns above 5% failure rate. All public estimators return frozen-dataclass result-objects 0.42.0+. |
| `var/identify/panel` (`mean_group_svar` + `PanelSVARResult`) | **Stable** | Canova-Ciccarelli 2013 mean-group panel SVAR. Supports `cholesky` and `bq` natively; uses `safe_cholesky` + canonical `inference/bootstrap` — no `inference.legacy` dependency. |
| `var/identify/maxshare` (`identify_maxshare` + `MaxShareResult`) | **Stable** | Faust-Uhlig full pipeline: identification + FEVD + residual bootstrap. `ci` kwarg replaces legacy `q_lo`/`q_hi`. Low-level `maxshare(...)` / `news_maxshare(...)` unchanged. |
| `lp/panel` (`lp_panel_regime_interaction`) | **Stable** | Returns long-form `pd.DataFrame` keyed by `(h, regime)`. Ported from legacy at 0.43.0. |
| `lp/state_dep` (`lp_smooth_transition_irf`) | **Stable** | HAC analytic CIs (replaces legacy block-bootstrap CIs). Ported from legacy at 0.43.0. |
| `var/bvar`, `var/vecm`, `var/tvp` | **Stable** | All `(X'X)^{-1}` calls route through `_linalg.inv_xtx`. |
| `lp/state_dep`, `lp/smooth`, `lp/asymmetric`, `lp/quantile` | **Stable** | Replication-light; exercise these via the example scripts. |
| `inference/{lp_block_bootstrap, balanced_panel, moving_block, swamy, pesaran, ...}` | **Stable** | Phase-5 absorbs. `lp_block_bootstrap` lazy-imports `puremacro.teaching.panel_lm` (Phase 0). The duplicate `moving_block_bootstrap`, `swamy_test` and `pesaran_cce` modules were removed after 1.8.0 — each was a second copy of the module beside it, and the `moving_block_bootstrap` copy's default IRF imported `statsmodels`, a dev-only extra. |
| `inference/quandt_andrews`, `inference/spec_curve` | **Stable** | Structural-break testing + sensitivity-curve helpers. |
| `narrative/{types,aggregate,dedup,validate}` | **Stable** | Offline-deterministic core. |
| `narrative/scoring/{keyword,manual}` | **Stable** | Pure logic. |
| `text/*` | **Experimental** | Tokenizer, segmentation and sparse document-term matrix (numpy/scipy/pandas only). New in Unreleased; API may still change. |
| `narrative/replication/*` (live loaders) | **Best-effort** | Network-dependent. Each ships an offline-tested CSV-to-events helper; `load(...)` mirrors are smoke-tested when reachable, skipped otherwise. |
| `narrative/scoring/llm`, `narrative/sources/*` | **Experimental** | LLM and HTTP backends. **Not** in the Pyodide promise. `narrative/sources/_extractors.py` uses `pypdf` lazily; install via `pip install puremacro[narrative]`. |
| `var/regime/*`, `connectedness/diebold_yilmaz`, `forecast/*` | **Stable** | Smaller surface; smoke-tested. |
| `volatility/sigma` (canonical SigmaObject) | **Stable** | 1:1 port of MAV/SigmaObject.m. 13 unit tests pin the MATLAB API. |
| `sigma/sigma_numpy` (teaching stub) | **Stable** | Minimal variance-decomposition SigmaObject (64 LOC). Tested separately; used by teaching material. Not a duplicate of `volatility/sigma` — different scope. |
| `volatility/{multivariate, har, range, diagnostics}` | **Stable** | BEKK / CCC, HAR-RV, range-based, ARCH-LM / Ljung-Box. |
| `nowcast/{dfm, mfvar, combine, scoring}` | **Stable** | Kalman-DFM with ragged edges; MF-VAR; combos + scoring rules. |
| `gar/{qar, skewt, fci}` | **Stable** | Quantile AR; ABG 2019 skew-t; NFCI-style FCI. |
| `did/{callaway_santanna, sun_abraham, borusyak_jaravel_spiess, synthetic_did}` | **Stable** | Modern staggered-DiD set. Callaway-Sant'Anna aggregates with the paper's cohort-size weights (CS 2021 eqs. 3.4-3.12, `aggregation=`); Callaway-Sant'Anna, Sun-Abraham and BJS use panel-bootstrap SEs (Sun-Abraham's from joint unit-level draws with the cohort shares re-estimated); `synthetic_did` has placebo/bootstrap/jackknife SEs (Arkhangelsky et al. 2021, Section 5). |
| `hfi/{gk2015, ns2018, jk2020}` | **Stable** | HFI of monetary policy shocks. |
| `cycles` | **Stable** | Hamilton 2018 regression filter; returns `(cycle, trend)` tuple per the two-value carve-out. |
| `cointegration_modern` | **Stable** | FM-OLS / DOLS / Phillips-Ouliaris with frozen-dataclass results (`FMOLSResult`, `DOLSResult`, `PhillipsOuliarisResult`). Distinct from `var/vecm`. |
| `factor` | **Stable** | PCA + Bai-Ng IC; frozen-dataclass result. |
| `korv_gmm` | **Stable** | Two-elasticity system GMM. |
| `midas` | **Stable** | UMidas + beta-poly Midas with frozen-dataclass results. |
| `synthetic_control` | **Stable** | ADH 2010 + placebo. Returns a `dict` today — Phase 3 candidate for wrapping in `SyntheticControlResult`. |
| `spectral` | **Stable** | Welch / cross-spectrum / coherence / gain / phase. Returns `dict`; Phase 3 candidate. |
| `wavelet` | **Stable** | DWT / MODWT Haar variance decomposition. Returns `dict`; Phase 3 candidate. |
| `realized_vol` | **Stable** | Realized variance, bipower, Corsi HAR-RV. |
| `labor_share` | **Stable** | Gollin (2002) labor-share construction. |
| `dynpanel/{ab_gmm, bb_gmm, instruments, diagnostics}` | **Stable** | Two-step Windmeijer (analytic, with the weight-matrix derivative evaluated at the one-step estimate; `ab_gmm` reproduces Stata `xtabond` Examples 1, 2 and 4 to every printed digit, including Example 4's WC-robust SEs) + Hansen J + AR(1)/AR(2) + Roodman collapse. Uncollapsed layouts prune all-zero instrument columns, as Stata does. `bb_gmm` is not checked against Stata `xtdpdsys`. `GMMResult` frozen dataclass. |
| `uncertainty/*` | **Stable** | T15 cross-country uncertainty study: decomposition, regime helpers, LP-per-country, composite/innovation builders. |
| `instruments/*` | **Stable** | Instrument registry + composition; backbone for the LP-IV pipeline. |
| `bartik/*` | **Stable** | Shift-share construction + sensitivity. `sensitivity.py` lazy-imports statsmodels (Phase 0). |
| `klems`, `bis_neer`, `long_panel`, `vintages`, `realized_vol`, `labor_share` | **Stable** | Single-file data utilities. |
| `fetch/*` | **Best-effort** | Network-dependent. Each fetcher has an offline path / cache layer; live calls smoke-tested where reachable. `fetch/_seasonal.py` and `fetch/fred_states.py` lazy-import statsmodels / arch (Phase 0). |
| `build_panel`, `build_subnational_panel`, `climate_panel`, `financial_panel` | **Stable** | Orchestrators on top of `fetch/*`; idempotent against the disk cache. `build_panel` lazy-imports arch for the GARCH-σ derivation. `climate_panel` and `financial_panel` provide modular multi-country panels for decarbonization, energy transition, and macroprudential stability. |
| `sa/{stl, x13}` | **Stable** | STL fallback when X-13 is unavailable. Both lazy-import statsmodels (Phase 0). |
| `plotting/*` vs `plot.py` | **Stable / Stable** | Two co-existing presentation paths — see "Legitimate distinctions" below. |
| `cache`, `_http`, `_codes`, `regime_dates`, `regimes`, `scale` | **Stable** | Cross-cutting utilities. |
| `vfi/collocation`, `vfi/fem` | **Stable** | Chebyshev polynomial collocation (Gauss & Lobatto nodes) and Finite Element Galerkin projection with Fischer-Burmeister complementarity for borrowing constraints. |
| `vfi/splines`, `vfi/smolyak` | **Stable** | Shape-preserving cubic B-splines, Schumaker shape-preserving quadratic splines, and Smolyak multi-dimensional sparse grids ($d \in [2, 6]$). |
| `vfi/dcegm` | **Stable** | Iskhakov-Jørgensen-Rust-Schjerning (2017) DC-EGM with fast Upper Envelope sub-optimal branch pruning and extreme value taste shocks. |
| `vfi/continuous_distribution` | **Stable** | Young (2010) non-stochastic continuous density simulation preserving mass conservation ($\sum \mu = 1.0 \pm 10^{-15}$) and Aiyagari continuous GE. |
| `vfi/continuous_transition` | **Stable** | Non-linear transition paths under unexpected MIT shocks combining backward EGM with forward Young operators via sequence-space Broyden. |
| `models/hank_sequence_space` two-asset block (`solve_two_asset_hank_sequence_space`; `dsge.hank` bridge on `hank_two_asset.mod`) | **Experimental** | Stylised two-asset sequence-space HANK, rewritten after 4.3.0 (see `docs/ADVISORY.md`). Conventions: EGM on the marginal values (V_a, V_b), supported for adjustment-cost curvature chi_1 >= 1; Fake-News Jacobians dated ex ante (the one-period shift for r_b and r_a); asset returns paid out of output on the holdings households carry into the period, z_t N = Y_t - r^b_t B_{t-1} - r^a_t A_{t-1}; adjustment costs are a resource cost, Y = C + CHI; total wealth A + B is pinned by Walras's law while its composition moves. Checked against brute-force Jacobians of the non-linear household block, budget identities and horizon invariance, not against published two-asset results; the default 25x25 grid is coarse (impact consumption moves 1.7% on a 50x50 grid). The one-asset solver is a separate code path and was not changed. |
| `vfi/analytic_gradients` | **Stable** | Semi-analytic parameter Jacobians $\nabla_\theta c^*$ via the Implicit Function Theorem with central-difference residual Jacobians for GMM/SMM. Supports representative-agent continuous projections and a specialized continuous Aiyagari EGM equilibrium through coupled household, stationary-distribution and market-clearing derivatives. The HA regression checks distribution-mass derivatives and beta sensitivities of capital and the interest rate against re-solves at one calibration; it does not establish support for arbitrary heterogeneous-agent models. |
| `vfi/deep_macro` | **Stable** | Physics-Informed Neural Networks (PINNs) in pure NumPy for ultra-high-dimensional dynamic models (10+ states) with ergodic sampling. |
| `vfi/hjb_achdou` | **Stable** | Canonical implicit upwind finite-difference scheme (sparse M-matrix system $(\rho I - A^n) v^{n+1} = u(c^n)$), adjoint continuous-time KFE stationary distribution $g(a, z)$, and continuous Aiyagari GE. Rewritten at 3.4.0 and unit-tested, not replication-tested, so **Stable** rather than **Mature**. Its income process differs from the 3.3.0 explicit solver — see the 3.4.0 CHANGELOG. |
| `dp` | **Stable** | Declarative dynamic-programming front end: symbolic equations in Dynare syntax compiled to discrete VFI (infinite and finite horizon), EGM (with life cycles, one discrete choice by DC-EGM and EV1 taste shocks), the continuous-time HJB upwind scheme, scalar-price stationary GE and the Krusell-Smith loop. Parity-tested against `vfi.examples` (Aiyagari, Huggett, life cycle, two-asset), `vfi.solve_egm`, `vfi.solve_hjb_achdou` and `vfi.krusell_smith` (the last three are the solvers dp calls, so those parities check the compiler, not the method); closed-form and brute-force tests check each method. `DPSolution.simulate` returns a `dp.Panel` of individual histories (one seeded PCG64 generator, so a seed gives a bit-identical panel), including HJB and Krusell-Smith solutions; two-asset EGM panels remain unsupported. `gini`, `top_share`, `quantile` and `lorenz` are exact on the solved stationary or life-cycle distribution, and `population_shares()` weights life-cycle cohorts by survival. Krusell-Smith has no stationary distribution: use its simulated panels for cross-sectional statistics. |
| `vfi/model` (`vfi.Model`) | **Deprecated** | The callable-based Dynare-like class. Its constructor issues a `DeprecationWarning`; it will be removed in a future major release (`v8.0.0`). Declare the model with `dp` instead (`docs/dp.md`, "Porting from vfi.Model"). |
| `stat_tests/{breaks,unit_root}` | **Stable** | Canonical home for Bai–Perron structural breaks and unit-root tests (ADF, KPSS, PP, Zivot–Andrews, DF-GLS, Ng–Perron); `puremacro.tests.{breaks,unit_root}` remain as `DeprecationWarning` shims until `v8.0.0`. |
| `timeseries/*` (`cointegration_modern`, `cycles`, `spectral`, `midas`, `factor`, `realized_vol`) | **Stable** | PEP 562 lazy domain namespace grouping standalone time-series, cointegration, cycle-filter, spectral, factor, MIDAS, and realized-volatility estimators (`<= 25` cold-import modules). |
| `panels/*` (`bis_neer`, `klems`, `long_panel`, `build_panel`, `build_subnational_panel`, `climate_panel`, `financial_panel`) | **Stable** | PEP 562 lazy domain namespace grouping BIS NEER, EU-KLEMS, long G9, cross-country, subnational, climate, and financial panel builders (`<= 25` cold-import modules). |
| `core/*`, `solvers/*`, `structural/*`, `study/*`, `validation/*` | **Stable / Experimental** | Shared `DifferentiableModel` & `TabularResultProtocol`, `SolverDiagnosticRecord`, empirical-to-structural minimum-distance bridge, `.pmstudy` archives, and `audit_result` verification. |
| `sovereign/*`, `climate/*`, `asset_pricing/*`, `portfolio/*`, `expectations/*`, `datasets/*`, `replication/*`, `llm/*` | **Stable / Experimental** | Domain suites for sovereign default, climate IAM & panel LPs, asset pricing & yield curves, macro portfolio allocation, heterogeneous expectations, bundled datasets/replications, and local LLM scoring. |
| `causal/dml` | **Stable** | Double / Debiased Machine Learning (Chernozhukov et al. 2018) for partially linear regression: the class `DoubleMLPLR`, the one-call `dml_plr`, and `DMLResult`. $K$-fold cross-fitting with pure-NumPy regularized learners — `LassoCoordinateDescent` (`'lasso'`) and `RidgeGCV` (`'ridge'`) only, plus any object with `fit` / `predict`. No elastic net. |
| `fetch/registry`, `fetch/micro` | **Experimental** | Registry metadata is hand-audited; microdata providers are offline-tested against synthetic payloads, and live checks (`pytest -m network`: SCF 2022 published median and mean net worth, ENIGH 2022 published mean household income) are opt-in. |
| `fetch/realtime/{banxico, inegi, bcb, bcch}` | **Best-effort** | Latin America real-time central bank and statistical agency data connectors with offline `.pmz` cartridges and schema canaries. Network-dependent, so the same tier as the rest of `fetch/*` (and outside the 1.0 promise, per `docs/1.0_path.md`). Their vintages are local snapshot dates, not publication dates. |
| `trade` core (`_accounting`, `calibration`, `equilibrium`, `solver`, `scenarios`, `welfare`, `policy_solver`, `_hicksian_policy`, `optimal_tariffs`, `game`, `geary_khamis`, `postprocessing`) | **Stable** | Consistent producer/purchaser accounting (the only accounting since 5.2.0): homogeneous factor costs, duties valued at exporter prices and rebated once, output-revenue production taxes, fixed foreign saving and an explicit numeraire. Explicit `TariffScenario`s, Hicksian consumption EV/CV with endpoint attribution, audited Newton -> hybrid -> continuation policy recovery with a Hawkins-Simon pre-screen, optimal tariffs and Nash games. Dimensions come from the table; fiscal-recycling and capacity branches need their country and sector named. Requires nonnegative final-use coefficients. |
| `trade/caliendo_parro`, `models/trade_policy` | **Stable** | Caliendo-Parro (2015) exact hat algebra (`CaliendoParroModel`); countries and sectors are found by their own codes. `TradePolicySimulator.from_icio(year)` calibrates to the table of that year. |
| `trade/data`, `trade/_oecd_icio`, `trade/regularize` | **Stable** | The bundled OECD ICIO 2019 table (G20 countries plus rest of the world, ISIC Rev.4 sections; `load_icio_data()`), seeded synthetic tables of any size (`synthetic_icio_table`), FIGARO/EXIOBASE/WIOD/Eora loaders condensed to C/I/Cx, the strict label-driven OECD 2023 reader and the archive download used by `tools/build_icio_isic.py --download`, and MRIO regularization with RAS/GRAS balancing and Collatz-Wielandt productivity bounds. |
| `trade/flexible` | **Experimental** | Nested CES technology, Stone-Geary demand, Armington sourcing, Atkeson-Burstein markups and capacity margins on the consistent accounting, solved on a condensed system in factor prices and fiscal transfers. An active setting takes the quasi-condensed route automatically up to 100 country-sector cells, at any size with `method="quasi_condensed"` (dense Newton), and raises `ValueError` otherwise. At default settings the model is the core model. |
| `trade/policy_analytics`, `trade/plot` | **Stable** | Effective protection, welfare decomposition, supply-chain exposure and tariff incidence on explicit scenarios; matplotlib only inside the plot functions. |
| `trade/ces_newton` | **Stable** | Exact block Newton for nested CES technology on the consistent accounting: `CESBlockJacobian`, damped `solve_ces_block_newton` accepting only after an independent flow certificate, and `continue_tariff_homotopy` with a certified stage ledger. The dense operator is guarded by `max_cells`. |
| `trade/household`, `trade/distributional` | **Stable** | Solver-independent household demand systems (fixed baskets, Cobb-Douglas, Stone-Geary LES, CES) with an exact expenditure function, Hicksian demand, analytic Slutsky matrices, LES calibration from Engel targets and exact EV/CV; group incidence at supplied prices and incomes (partial equilibrium by design). Bridges accept consistent-accounting results only. |
| `trade/compensation`, `trade/adjustment`, `trade/incidence_transition`, `study/robust` | **Experimental** | Explicitly financed conditional household studies, convex supplier adjustment, finite-path CEV and complete-state policy comparisons. Independent equations, accounting and a discrete sourcing oracle establish numerical behavior; no empirical elasticities, causal effects or national GE closure are inferred. |
| `models/hank_scenario_tree` | **Experimental** | Finite aggregate histories with conditional household expectations and distributions. Deterministic reduction, alternative optimizers, node accounting and retained grid/horizon studies bound the evidence. Firm valuation and terminal marginal values are explicit assumptions; no stationary stochastic or two-asset claim. |
| `models/hank_equilibrium` | **Experimental** | Analytic current-branch household and distribution JVPs, sparse preconditioning and damped Newton-GMRES for the same finite-history equations. Same-grid comparisons and directional derivatives check the numerical backend; speed is hardware/case dependent and does not establish grid or stationary stochastic accuracy. |
| `trade/continuation` | **Experimental** | Audited parameter continuation (`continue_parameter`, `sigma_path`), exact-target multistart (`try_starts`) and the fold helpers (`solve_fold_continuation`, `solve_fold_continuation_step`). A path tool with recorded stages and failures, not a uniqueness, branch or existence result. |
| `trade/stability` | **Experimental** | Reduced local-stability diagnostic (`reduced_stability`): Schur-complement Jacobian of a relative-factor-price tatonnement on a converged equilibrium, by central finite differences of the residual evaluator. Evidence about one adjustment process, never a uniqueness certificate. |
| `trade/mrio` | **Stable** | Native MRIO tables with provenance (`MRIOTable`, checksummed `SourceRecord`s), label-driven readers for OECD ICIO 2023, Eurostat FIGARO and EXIOBASE 3.8.2, the balanced-table contract (`regularize_table`) and exact `P M P^T` sector/region aggregation with the ISIC-section concordance. No GTAP reader. |
| `trade/condensed/*` | **Stable** | Condensed one-factor Leontief tariff model with exact 2N elimination, damped Newton / continuation / pseudo-arclength / multistart solvers, a fail-closed Collatz-Wielandt existence gate, an independent ten-block raw-flow certificate and numeraire-free measures. Not the two-factor `solve_trade_equilibrium` model. |
| `trade/dynamic/*` | **Experimental** | Perfect-foresight dynamic MRIO with sector-specific capital and adjustment costs: stationary recalibration, condensed steady state, matrix-free stacked Newton-Krylov transitions with horizon acceptance, consumption-equivalent welfare and a Blanchard-Kahn determinacy report that gates transitions (`require_determinacy`). Only the package-level names are public. |
| `trade/gpu/*` | **Experimental** | Optional torch / MLX solvers for the consistent-accounting model. **Outside the four-package Pyodide contract**: torch and mlx are probed with `importlib.util.find_spec`, imported on first use and never required, and `import puremacro.trade` leaves both out of `sys.modules`. |
| `spatial/allen_arkolakis` | **Stable** | Continuous geographic general equilibrium with bilateral iceberg trade costs, labor mobility, agglomeration, and congestion (`AllenArkolakisModel`). |
| `regress/*` | **Soft-legacy** | `regress/lp.py` is an independent pure-numpy LP implementation (not a thin re-export of `lp.panel` — different signature). 3 callers in `tools/run_*.py`; its own follow-up release. |
| `teaching/*` | **Out of Pyodide scope** | Excluded from the Pyodide test sweep. Statsmodels / linearmodels / arch are hard runtime deps here by design. |

---

## Pyodide-compatibility contract

The package's numerical core is **pure numpy + scipy + pandas + matplotlib** — no statsmodels / linearmodels / arch anywhere in the estimator path. That is **load-bearing**: if you add an `import` that breaks it, you are deleting the whole point of the package, and the estimator core stops being importable under Pyodide.

### Allowed runtime dependencies

Declared in `pyproject.toml [project.dependencies]`. This block is parsed and asserted verbatim by `tests/test_pyodide_compat.py::test_pyproject_runtime_deps_match_documentation`, so the two must be edited in the same commit:

```
numpy   >= 1.26
scipy   >= 1.10
pandas  >= 2.0
matplotlib >= 3.7
requests >= 2.31
```

The first four are the **Pyodide import core**: the only third-party modules a shippable estimator module may import at top level. The fifth widens the *install* contract, not the import contract:

- `requests` — retained for existing fetchers and narrative sources that import it at module level. The cross-country panel builders added in 4.7.0 use the shared urllib transport and do not require it. It is pure Python and part of the Pyodide distribution; browser network availability remains provider- and runtime-dependent.

Every base dependency must also **ship with the Pyodide distribution itself**. The JupyterLite playground installs with `%pip install puremacro` and PyPI fallback disabled, so a base dependency that Pyodide lacks breaks the first cell of every notebook. `tests/test_pyodide_compat.py::test_runtime_deps_ship_with_pyodide` enforces it.

### Optional file-format engines: the `io` extra

`pip install "puremacro[io]"` adds the two engines pandas needs to read files; `data` and `dev` include them as well.

- `pyarrow` — the parquet engine behind `pandas.read_parquet` / `to_parquet`: `cache.py` (which falls back to the pyarrow-free `.pmz` store without it), the `fetch/labor*.py` caches, `shock_atlas.py`, `build_panel` / `build_subnational_panel`, `climate_panel`, and the ENOE datasets read by course lessons 08 and 24. Pyodide 314.x distributes it; 0.28 does not.
- `openpyxl` — the `.xlsx` engine behind `pandas.read_excel`, needed by **eighteen** shipped modules: `fetch/epu.py`, `epu_states.py`, `epu_news_historical.py`, `wui.py`, `wui_extras.py`, `jln.py`, `lmn.py`, `fernald.py`, `gpr.py`, `wb_pink_sheet.py`, `labor.py`, `oecd_qna_local.py`, `longpanel/ine_es.py`, `realtime/ons.py`, plus `shock_atlas.py`, `long_panel.py`, `narrative/sources/us_warn.py` and `narrative/validation/external_benchmarks.py`. Pure Python, but in no Pyodide distribution.

Both were base dependencies until 3.3.0: `openpyxl` because a bare install once returned silently incomplete panels, `pyarrow` because the documented student install was a bare `pip install puremacro`. They moved because, as base dependencies, they made the playground's install unresolvable (it failed on the live site through 3.2.1). The failure modes that justified promoting them are handled directly instead:

- **Silent partial panels.** Inside `build_all` each producer is wrapped in `try/except Exception: print(...)`, so a missing `openpyxl` once produced a panel silently missing `epu_m`, `epu_q`, `wui_q`, `wui_m`, `jln_macro_*`, `lmn_real`, `lmn_fin`, `tfp_fernald` and every Pink Sheet series. `build_all`, `shock_atlas.load_all_shocks` and `build_climate_panel` now check for the engines they need before doing any work and raise `MissingEngineError` (an `ImportError`) that names the extra. Direct `read_parquet` / `read_excel` calls in fetchers and loaders already fail loudly with pandas' own `ImportError`.
- **The course install.** The course's install instruction is now `pip install "puremacro[io]"` (syllabus, lessons 08 and 24).

**The opt-in Pyodide gate** (`python tools/release_check.py --pyodide`, gate 6) installs the built wheel the way the playground does: `tools/pyodide/runner.js` preloads only `pytest` and `micropip`, runs a dependency-resolving `micropip.install("emfs:/tmp/<wheel>")`, and fails if any dependency resolved from PyPI rather than the Pyodide distribution. It then runs the `pyodide_smoke`-marked tests (31 green under Pyodide 0.28.3 as of 3.3.0), covering the estimator core plus the runtime / pocket / longrun / dsge.build additions. Through 3.2.1 the runner had to install with `deps=False`, because `pyarrow` made a dependency-resolving install impossible, and that is how the playground's broken install went unnoticed.

The in-process guarantee is separate: the two sweeps in `tests/test_pyodide_compat.py` check the import contract, and the subprocess sweep also blocks `pyarrow` and `openpyxl`, so every shippable module must import without the `io` extra.

Anything else is **dev-only or extra-only** (pytest, statsmodels, linearmodels, arch, pypdf, beautifulsoup4, pdfplumber, numba, mlx, cupy, and the `io` engines pyarrow and openpyxl). These are declared in `[project.optional-dependencies]`:

- `io = ["pyarrow", "openpyxl"]` — file-format engines (see above); also part of `data` and `dev`.
- `dev = ["pytest", "statsmodels", "linearmodels", "arch", ...]` — parity tests, plus the `io` engines so the suite runs with them.
- `narrative = ["pypdf", "beautifulsoup4", "pdfplumber"]` — body-extraction backend for `narrative/sources/_extractors.py`; HTML parsing for connectors (Beige Book, EUR-Lex, EU Parliament, SOTU); PDF text extraction for connectors (ERP, CBO, WARN).
- `accel = ["numba>=0.59", "mlx>=0.9; sys_platform == 'darwin'"]` (primary extra; `backend` is kept synchronized as a backward-compatible alias), `torch = ["torch>=2.2"]` (batched PyTorch backend for `puremacro.trade.gpu`), `cuda = ["cupy-cuda12x>=13"]`, and `workstation = ["puremacro[io,data,narrative,accel,notebooks]"]` (convenience researcher meta-extra) — **optional extras, never required.** Hardware accelerators serve the xp-generic dispatch in `puremacro/_backend.py` and `puremacro.trade.gpu`, probing engines with `importlib.util.find_spec` and importing them on first use. Every estimator has a NumPy path and takes it when an accelerator is absent, so the Pyodide import contract is unchanged.

Dev / extra deps **must not** be imported at runtime by code that ships in the wheel without going through a lazy-import guard. The one architecturally-sanctioned exception is `puremacro.narrative.sources.*`, which is the HTTP/scraping side-channel — modules under that path may import `beautifulsoup4` / `pdfplumber` at top level since the Pyodide-compat walker (see "Excluded from the Pyodide sweep" below) explicitly skips them.

### Lazy-import pattern

```python
# Module top: no forbidden top-level import.
def my_estimator(...):
    import statsmodels.api as sm  # lazy: Pyodide contract
    ...
```

For module-attribute access (tests monkeypatching the dependency), define a module-level shim wrapper that does the lazy import inside its body and delegates — see `puremacro/fetch/_seasonal.py:_x13_arima_analysis` for the canonical example.

### Lazy-loaded leaks (Phase 0 — `2026-05-14`)

The Phase 0 sweep converted the following hard top-level imports to lazy form. The Pyodide-compat regression test (`tests/test_pyodide_compat.py`) is green as of this revision.

| File | Optional dep | Pattern |
|---|---|---|
| `bartik/sensitivity.py` | statsmodels | function-scope lazy import |
| `build_panel.py` | arch | function-scope lazy import |
| `fetch/_seasonal.py` | statsmodels (x13) | module-level shim wrapper (preserves monkeypatch contract in `tests/test_fetch_seasonal.py`) |
| `fetch/fred_states.py` | arch | function-scope lazy import |
| `sa/stl.py` | statsmodels (STL) | function-scope lazy import |
| `lp/garch_utils.py` | arch (type hint guarded by `from __future__ import annotations`) | function-scope lazy import |
| `inference/lp_block_bootstrap.py` | transitive via `puremacro.teaching.panel_lm` | function-scope lazy import |

If you add a new optional import, follow the same pattern: lazy import + caller-side gate. **Never** put a guarded import at module top level.

### Excluded from the Pyodide sweep

`tests/test_pyodide_compat.py` walks every shippable submodule and asserts that none of `statsmodels` / `linearmodels` / `arch` show up in `sys.modules` after the import sweep. The walker intentionally skips:

- `puremacro.examples.*` — replication scripts.
- `puremacro.teaching.*` — MATLAB-parity prototypes (intentional statsmodels/linearmodels/arch use).
- `puremacro.narrative.sources.*` — HTTP/scraping side-channel.
- `puremacro.narrative.scoring.llm` — LLM SDK side-channel.
- `puremacro.tests.*` — break / unit-root tests (in-package test submodule, not the project-level `tests/`).

If you put a new module under one of these prefixes, you opt out of the Pyodide promise. Do this deliberately.

---

## Result-Object Presentation Standard (2.0+)

All public estimators that return three or more fields (or any non-trivial diagnostic) MUST return a frozen dataclass result object adhering to the unified presentation interface:

1. **`@dataclass(frozen=True)`** for any return with 3+ fields or non-trivial diagnostics.
2. **Naming:** `<MethodName>Result` (or `<Problem>Solution`) in PascalCase (e.g., `GMMResult`, `IRFResult`, `JKResult`, `ProxySVARResult`, `VFISolution`, `HJBSolution`). Defined in `<subpackage>/_results.py` (or module); re-exported via `<subpackage>/__init__.py`.
3. **Tuple returns** still allowed for genuinely simple two-value returns (`cycle, trend = hamilton_filter(y)`).
4. **Common field vocabulary**: `coefs`, `se`, `cov`, `names: tuple[str, ...]`, `n_obs`, `converged`.
5. **`.summary() -> pd.DataFrame | str`**: Tabular analytical and diagnostic summary of the model or estimation.
6. **Unified `.plot()` Contract (Headless & WASM-Safe)**:
   Estimators/solvers with dynamic trajectories, distributions, policy functions, or impulse responses implement `.plot()` conforming to strict headless constraints:
   - **Lazy Matplotlib Import**: `import matplotlib.pyplot as plt` inside `.plot()`, never at module level. As of 3.4.0 this holds package-wide: importing `puremacro` or any of `.dsge`, `.did`, `.models`, `.trade`, `.spatial`, `.vfi`, `.causal`, `.fetch.realtime`, `.lp`, `.var` and `.inference` leaves `matplotlib` out of `sys.modules`. The rule binds every estimator, solver and result module. Module-level `import matplotlib` survives only where the module *is* the plotting layer and nothing on an import path reaches it: `plot.py`, `plotting/{bw_style,irf_plot}.py`, `teaching/plot.py`, `dsge/widgets.py` and the `examples/` scripts. None of them is imported by a package `__init__`; `dsge/widgets.py` is served through the `puremacro.dsge` module `__getattr__` (`interactive_irf`, `InteractiveIRFResult`, `widgets`), so it too loads only when a caller asks for a widget.
   - **No Unsolicited Displays**: Never call `plt.show()` unless explicitly passed `show=True` (default: `False`).
   - **Caller Axes Injection**: Accept `ax=...` (single axis or sequence of axes). If provided, plot into caller's axis and return `ax`.
   - **Standalone Figure Creation**: If `ax is None`, create subplots via `plt.subplots(...)` and return the `fig`.
   - **Headless / Pyodide / WASM Safety**: Operates seamlessly with the `Agg` backend without relying on windowing systems, desktop displays, or interactive loop hooks.
7. **Export Parity Quintet**:
   Result objects expose `.to_dataframe() / .to_frame()`, `.to_markdown()`, `.to_latex()`, and `.to_typst()`. All tabular formatters route through `puremacro.reports` (`df_to_markdown`, `df_to_latex`, `df_to_typst`) to guarantee escaping of LaTeX and Typst special characters and numeric stability. This is the standard **new** result objects must meet; it is not a package-wide invariant yet. 3.4.0 added `.to_typst()` to seventeen classes (the eleven `trade/_results` classes, `BVAR_SVForecast`, `ScoreDiagnosticsResult`, `VFISolution`, `HJBSolution`, `AiyagariContinuousHJBResult`, `DMLResult`), and many older result classes still lack one or more of the five — check the class, not the promise. `tests/test_result_parity.py` pins the classes that do claim it.
8. **Immutable Buffer Freezing in `__post_init__`.** Newer result and equilibrium records (`core`, `solvers`, `structural`, `sovereign`, `expectations`, `trade`, `dynamic`) validate finiteness/shapes and detach immutable array views in `__post_init__` via `puremacro._numeric_contracts` (`readonly_array`, `freeze`), preventing accidental post-solve in-place mutation.
9. **DataFrame carve-out.** Functions returning a single `pandas.DataFrame` with named columns (e.g. every `lp/` estimator) do NOT need to wrap. The DataFrame is already self-documenting.

The public-API freeze test (`tests/test_public_api.py`) snapshots both `__all__` per subpackage and result-class field names per dataclass.

### Phase 3 wrapping (done 2026-05-14)

| Function | Was | Is now |
|---|---|---|
| `spectral.welch_cross` | 7-key `dict` | `WelchCrossResult` |
| `wavelet.wavelet_variance` | 4-key `dict` | `WaveletVarianceResult` |
| `wavelet.wavelet_coherence` | 2-key `dict` | `WaveletCoherenceResult` |
| `synthetic_control.synthetic_control` | 5–6-key `dict` | `SyntheticControlResult` (optional `placebo_gaps`) |

`spectral.welch_psd` returns `(f, Pxx)` and `business_cycle_band_power` returns a float — both covered by the 2-value / scalar carve-outs, no wrapping needed.

### Phase-2 shim status (resolved and retired at 0.43.0)

Phase 2 shipped shims at 0.42.0; the entire `svar/` package (shims + Phase-2.5
banner files) was deleted at 0.43.0. The two functions below are now canonical:

| Function | Returns | Status |
|---|---|---|
| `var.estimate.estimate_var` | `VarEstimateResult` (iterable; `len==5`) | Canonical. `svar/estimate_var` shim deleted at 0.43.0. |
| `var.identify.bq.bq_svar` | frozen dataclass | Canonical. `svar/identify_bq` shim deleted at 0.43.0. |

### Signal contract (0.65.0+)

`puremacro.narrative.RiskIndex` carries two optional companion fields —
`quality: SignalQualityReport | None` and `draws: pd.DataFrame | None` —
that let downstream estimators see how reliable the index reading is
and (in 0.66.0+) propagate measurement uncertainty into IRF bands.
Both default to `None`; every pre-0.65.0 caller is unaffected. Opt in
via `with_quality=True` (Slice 1) or `with_draws='basic'|'full'`
(Slice 2). The single-page reference is `docs/SIGNAL_CONTRACT.md`.

### Data infrastructure (0.66.0+)

`puremacro.credentials` is the single resolver every API-keyed fetcher
uses (env vars + `~/.puremacro/credentials.toml`; raises
`MissingCredentialError` with a researcher-actionable message).
`puremacro._cache_db` hosts the shared SQLite connection (WAL mode)
that backs both the HTTP cache (`puremacro._http_cache`, public API
preserved from 0.65.0) and the ALFRED vintage store
(`puremacro.vintages.AlfredVintageStore`). Narrative connectors
declare `PARSER_SCHEMA_VERSION` and call
`puremacro.narrative.sources._schema_check.assert_landmarks(...)` to
fail loudly on upstream layout drift. References:
`docs/CREDENTIALS.md`, `docs/CACHE_DB.md`.

### Real-time / vintage layer (1.7.0+, 3.4.0+)

`puremacro.fetch.realtime` is a provider registry, not a single
fetcher. Central bank and statistical agency repositories publish previously-released
values in different shapes; each gets a module exposing a **pure parser**
(bytes → `[date, vintage, value]`, no I/O, offline-testable) plus a
network wrapper, and every result is funnelled through
`_base.normalize_vintage_frame` into one tidy schema
(`country, variable, date, vintage, value, provider, series_id, units`).
`vintage_panel` is the single entry point; `VintagePanel` carries the
revision helpers, which delegate to `puremacro.vintages`.

At 3.4.0, four Latin American providers join the registry. Each covers a small,
explicit set of canonical variables — what is not in the catalogue is not fetched:
- `banxico`: Banco de México (SIE API) — `policy_rate` (SF61745), `cpi` (SP1), `activity` (IGAE, SR17631).
- `inegi`: INEGI (Mexico, BIE API) — `gdp_real` (735848), `cpi` (628197), `activity` (736184).
- `bcb`: Banco Central do Brasil (SGS API) — `gdp_real` (22099), `cpi` (IPCA 433), `policy_rate` (Selic 432), `activity` (IBC-Br 24363).
- `bcch`: Banco Central de Chile (SIETE API) — `gdp_real`, `cpi` (IPC), `policy_rate` (TPM), `activity` (IMACEC).

**These four keep no editions upstream.** Each publishes only the current
edition and overwrites series in place, so a vintage here is the *local
snapshot date*: the day this machine fetched the series and stored it in
`realtime_vintages`. Revision history accumulates only across repeated
captures on different days — a first call yields one vintage per series, and
`revisions()` / `news_or_noise()` need several. The OECD STES archive remains
the historical vintage source for MEX / BRA / CHL and is what
`DEFAULT_PROVIDER_ORDER` reaches first.

All providers support offline SQLite caching in `_cache_db` (`realtime_vintages` table)
and `.pmz` offline package cartridges (`cartridge.py`). The schema canaries
(`canary.py`) are **payload-shape validators, not endpoint probes**: they run on
a response that has already been downloaded and check its key names, envelope
and date formats before it is parsed. On drift the caller's `on_drift` policy
decides — `"raise"` (default) raises `SchemaDriftError`, which the fetch layer
turns into a fallback to stored snapshots where it has any; `"warn"` emits
`SchemaDriftWarning` and lets the parser's own date fallbacks try; `"ignore"`
parses silently — and a `schema_drift` event is recorded in `connector_events`
in every mode, so `connector_health` sees drift a fallback hid from the caller.

Three invariants are load-bearing and easy to break:

1. **Transforms apply within a vintage column, never across.** The
   growth rate a forecaster saw in edition *v* is built from *v*'s own
   levels. This is also what makes the tests immune to rebasing: a
   whole-edition rescaling cancels out of that edition's growth rates.
2. **Units live in the catalogue.** FRED carries both level and
   growth-rate series for the same concept and the identifier does not
   say which; `SeriesSpec.units` decides the default transform so a
   growth rate is not differenced twice.
3. **Vintage-date semantics differ by provider** and are recorded in
   `_base.VINTAGE_SEMANTICS` (surfaced by `VintagePanel.vintage_semantics()`).
   Some are genuine national release dates (Bundesbank, StatCan), some are
   snapshot months (OECD), one is a month-plus-stage label with no day (ONS),
   and four — `banxico`, `inegi`, `bcb`, `bcch` — are **local snapshot-capture
   dates**, safe to order only across your own captures. Ordering is safe
   everywhere; event-dating is not, and against the snapshot providers it is
   simply wrong.

The catalogue is self-auditing via
`tests/test_realtime_providers/test_catalog_live.py` (`-m network`),
because identifiers rot: every non-US country previously resolved to
FRED's OECD-MEI family, which stopped updating in January 2024, and no
offline test could notice. `openpyxl` is needed only by the ONS
workbook reader and is lazy-imported there, so the Pyodide import
contract is unchanged. Reference: `docs/real_time_data.md`.

### Source registry and survey microdata

`puremacro.fetch.registry` is one table of every reachable source
(`SourceInfo`: id, kind, provider, lazy `module:attribute` loader,
credential, auth level, terms URL, `redistributable`). It describes the
existing fetchers without changing their signatures, and reads the
`narrative.sources` connector map on first use so text connectors appear
as `kind="text"`. `registry.sources(kind)` replaces docstring discovery;
`registry.load(id)` imports the callable.

`puremacro.fetch.micro` returns survey records as a `MicroFrame`: data
plus a `SurveyDesign` (weight, replicate weights, method, scale,
implicate column). Estimators (`mean`, `total`, `quantile`, `share`)
return estimate, replicate standard error and unweighted n; implicates
combine by Rubin's rules. Providers: Census Microdata API (ACS PUMS with
80 SDR replicates; CPS basic monthly, weights only, so `se` is NaN) and
the Fed SCF summary extract (five implicates, 999 bootstrap replicates)
and INEGI's ENIGH (strata `est_dis`, PSUs `upm`, no replicates).
Designs with strata and PSUs use `method="taylor"`: linearised
ultimate-cluster variance, subgroups as domains over the full design,
Woodruff intervals for quantiles, single-PSU strata centred on the grand
mean; means, totals and quantile intervals are checked against the
formulas written out longhand in `tests/test_fetch_micro/test_design.py`
(no external survey package is compared in the suite). The design and estimators are NumPy/pandas only; provider modules load
lazily. Keyed requests go through `fetch._http.cached_get(...,
secret_params=...)`, which keeps the key out of the cache path, the
manifest and error text.

### F2 closure (0.67.0+)

Slice B closes the F2 sub-project. `puremacro.narrative.sources._fallback`
centralises the live → wayback → playwright fallback chain that 7
connectors previously hand-rolled; each connector declares
`FALLBACK_POLICY` as a module-constant tuple of
`SUPPORTED_STAGES = {"live", "wayback", "playwright"}` and calls
`fetch_with_fallback(url, policy=FALLBACK_POLICY, source="<name>")`.
`puremacro.narrative.sources._telemetry.log_event` records one row per
fetch attempt to the new `connector_events` SQLite table; the 8
Slice-A schema-checked connectors also emit `parser_schema_mismatch`
events. `connector_health(window=, sources=)` aggregates into a
per-source DataFrame. Kill-switch: `PUREMACRO_NARRATIVE_TELEMETRY=0`.
Reference: `docs/CONNECTOR_HEALTH.md`.

### F1 Slice A — SE Asia + Africa CBs (0.68.0+)

First slice of F1 source-coverage expansion. Six new central-bank
connectors: `bi` (Indonesia), `bnm` (Malaysia), `bsp` (Philippines),
`cbn` (Nigeria), `cbe` (Egypt), `cbk` (Kenya). Each adopts the Slice
A schema-versioning contract + the Slice B fallback + telemetry
contracts from inception. Five of six use REST APIs (BNM Open API,
SharePoint OData, Kendo Grid, Sitecore, WordPress) discovered behind
their SPA frontends; only `bi` uses HTML scraping.
Subsequent F1 slices queued: B (business surveys), C (forecaster
surveys), D (alt-data).

#### Local LLM engines (`puremacro/llm/`)

`puremacro.llm` lets the two LLM call sites, and any other code, run on a local
model at $0. `engines.py` holds `MLXEngine` (Apple GPU; chosen whenever `mlx` and
`mlx_lm` import, which includes the iPad under Juno), `LlamaCppEngine` (GGUF) and
`HTTPEngine` (Ollama / OpenAI-compatible, urllib); `resolve_engine("auto")` tries
them in that order. `models.py` is the registry (`MODELS`, the Qwen3 ladder plus
the 4.8.1 models) with the memory-based `pick_model`; `cache.py` is the SQLite
completion cache keyed by canonical model and prompt, never by engine; the facade
(`complete`, `chat`, modes `auto` / `cache` / `off`, `report`) is `__init__.py`.
`LocalBackend` (scoring) and `LocalProvider` (indices) call `complete`.
`narrative/_local_engines.py` is a compatibility re-export of these names (plus
`MODEL_ALIASES` and the 4.8.1 `chat` signature). Heavy engine imports stay inside
functions so `import puremacro.llm` remains Pyodide-clean; the `[local-llm]` extra
carries the optional packages. User guide: `docs/local_llm.md`.

### `puremacro.vfi` — heterogeneous-agent dynamic programming

A reusable, multi-backend toolkit (a Python port of the MATLAB VFIToolkit),
built as a composable pipeline:

1. **Discretize** an AR(1) shock: `tauchen` / `rouwenhorst` / `farmer_toda`;
   `combine_markov_chains` Kronecker-products independent chains for multi-shock
   models (e.g. persistent + transitory income); `markov_stationary` is the
   chain's ergodic distribution (`discretize.py`). `z_grid` may itself be a LIST
   of grids (multiple exogenous shocks entering the return fn separately), the
   symmetric pair to a list `a_grid`.
2. **Solve** the household problem: `VFIProblem(a_grid, z_grid, P_z, return_fn,
   beta, d_grid, options).solve(backend) -> VFISolution(V, policy_aprime,
   policy_d)`. `a_grid` may be a LIST of 1-D grids for K endogenous states
   (multi-asset): the engine flattens to the C-order product and the kernels run
   unchanged on the flat index; `VFISolution.policy_components()` decodes it.
   Because the policy is a flat index, the distribution, aggregate, GE, and
   permanent-types layers handle multi-asset unchanged (composability tested).
   The return tensor `R(d,a',a,z)` is broadcast on the active
   backend (`returnfn.py`); the driver runs pure Bellman iteration + Howard
   improvement (`kernels.py` + `solve.py`, xp-generic for numpy/mlx/cupy;
   `kernels_numba.py` is the compiled twin). Backend dispatch is the shared
   `puremacro/_backend.py`.
3. **Distribution**: `stationary_distribution(policy, P_z)` — the stationary
   agent measure via the Tan (2020) two-step (`distribution.py`). For CONTINUOUS
   policies (e.g. `solve_egm(...).aprime`), `lottery_distribution` does the same
   with fractional ("lottery") weights splitting each `a'` between its two
   bracketing grid nodes — the bridge from EGM into this layer.
4. **Aggregates / inequality**: `aggregate(fn, mu, ...)`, `lorenz_and_gini`,
   `weighted_quantile` (`aggregate.py`).
5. **General equilibrium**: `stationary_equilibrium(build_problem,
   market_residual, bracket)` — a market-clearing root-find over the above;
   `stationary_equilibrium_types` is the permanent-types variant (solves all
   types per price, clears on the type-weighted aggregate) (`equilibrium.py`).
6. **Finite horizon**: `FiniteHorizonProblem(...).solve()` — life-cycle backward
   induction, also K-asset (`a_grid` as a list) and with optional age-dependent
   `survival` probabilities (mortality: discount `beta*s_j`) (`finite_horizon.py`).
7. **Transition paths**: `transition_path(build_problem, implied_price_path,
   ...)` — deterministic perfect-foresight dynamics between steady states
   (`transition.py`); `push_distribution` is the shared one-step operator.
8. **Distributions over the solved model**: `life_cycle_distribution` /
   `cross_section` / `age_profile` (life-cycle), and `simulate_panel` /
   `empirical_distribution` (Monte Carlo agent panels).

Also: `Case2Problem` (exogenous a'-rule), `value_fn_iter_case1` (VFIToolkit-
signature shim), `estimate_method_of_moments` ((S)MM parameter estimation), and
`solve_permanent_types` (PType -- fixed ex-ante heterogeneity: solve a problem
per type via the `build_problem` seam, then type-weighted aggregates). These
four — endogenous state, exogenous shock, decision, permanent type — are the
VFIToolkit model dimensions. `olg_stationary_equilibrium` (+ `stationary_age_weights`,
`olg_aggregate`) is the overlapping-generations GE: it clears factor markets over
the cohort cross-section of a finite-horizon household, with endogenous labor
(extensive + intensive margins via the `d`=hours decision incl. 0) (`olg.py`).
And `solve_egm` -- the Endogenous Grid Method (Carroll 2006), a second solver
paradigm that inverts the Euler equation for fast, accurate continuous policies
on the one-asset CRRA income-fluctuation problem; `lottery_distribution` then
builds the stationary measure of such a continuous policy. The numba backend
also offers `options={"divide_and_conquer": True}` -- a monotone-policy
divide-and-conquer greedy step (O(n_a' log n_a), exact for supermodular
problems), the signature VFIToolkit accelerator. `EpsteinZinProblem`
(`epstein_zin.py`) is the engine's first NON-time-separable recursion: recursive
preferences that split risk aversion from the EIS (it reduces exactly to
time-separable CRRA when risk aversion = 1/EIS). `firm_dynamics.py` is a distinct
model class -- Hopenhayn (1992) industry dynamics: an optimal-stopping exit
option (`firm_value_with_exit`), a non-mass-conserving entry/exit stationary
measure (`firm_stationary_distribution`), and a free-entry price
(`free_entry_price`); there is no endogenous asset (the state is productivity).
`krusell_smith.py` is heterogeneous agents with AGGREGATE shocks: it folds mean
capital `K` into the exogenous state (so the household is a `VFIProblem`),
simulates the wealth distribution along an aggregate path, and iterates a
log-linear forecast rule `log K'=b0[Z]+b1[Z]log K` to a fixed point (R^2>0.99
approximate aggregation).

`examples.aiyagari_steady_state(...)` runs the whole pipeline in one call;
`examples.huggett_steady_state(...)` is a second worked GE (a pure-exchange bond
economy in zero net supply, clearing on aggregate net assets = 0);
`examples.life_cycle_profile(...)` is a third, finite-horizon, worked example
(hump-shaped earnings, no bequest, the canonical life-cycle asset hump);
`examples.two_asset_profile(...)` is a fourth (liquid + illiquid with an
adjustment cost) showcasing the multiple-endogenous-state API;
`examples.neoclassical_growth(...)` is a fifth (a faithful port of VFIToolkit's
stochastic neoclassical growth model, validated against its analytical steady
state) -- the first representative-agent model; `examples.hopenhayn_equilibrium(...)`
is a sixth (Hopenhayn 1992 firm entry/exit with free entry and selection).
Correctness is pinned by a cross-backend oracle, closed-form economics
(cake-eating, Brock-Mirman, 2-period life-cycle), and a full Aiyagari GE with a
Walras (goods-market) consistency check. Multiple endogenous states (K assets)
are supported in the infinite-horizon `VFIProblem` (flat C-order product).
Deferred (each its own spec): Case-2 / GE multi-asset, low-memory / refinement
accelerators, and exotic asset/type variants (riskyasset / experienceasset).

### Continuous Dynamic Programming and Spatial Architecture (3.3.0)

Milestone 3.3.0 introduces eight high-performance engines spanning continuous state-space dynamic programming, deep macro physics-informed machine learning, and quantitative spatial general equilibrium, all implemented under the strict Pyodide 4-package contract (pure NumPy/SciPy/Pandas/Matplotlib):

#### 1. Continuous Projection Engines: Chebyshev Collocation & Finite Element Galerkin (`vfi/collocation.py`, `vfi/fem.py`)
- **Chebyshev Polynomial Collocation** (`CollocationProblem`): Approximates continuous value functions $V(k)$ or policy rules $c(k)$ via orthogonal Chebyshev polynomials of the first kind $T_n(x) = \cos(n \arccos x)$ defined on the canonical domain $[-1, 1]$. Linearly maps asset domains $[k_{\min}, k_{\max}] \leftrightarrow [-1, 1]$. Collocation nodes are chosen at Gauss-Chebyshev roots $x_k = \cos\left(\frac{2k-1}{2n}\pi\right)$ or Gauss-Chebyshev-Lobatto extrema $x_k = \cos\left(\frac{k\pi}{n}\right)$. Evaluates multidimensional tensor products with fast DCT-based projections. Solves Euler residual conditions $\mathcal{R}(k; \theta) = u'(c(k)) - \beta \mathbb{E}[u'(c(k'))(f'(k') + 1 - \delta)] = 0$ via Powell or Newton-Krylov root-finding.
- **Finite Element Galerkin Projection** (`FEMProblem`): Partitions the continuous state space into localized piecewise-polynomial elements using tent/hat basis functions $\phi_i(k)$ with compact support $\text{supp}(\phi_i) = [k_{i-1}, k_{i+1}]$. Enforces Galerkin orthogonality $\int_{k_{\min}}^{k_{\max}} \mathcal{R}(k; \mathbf{c}) \phi_i(k) \, dk = 0$ via Gauss-Legendre quadrature.
- **Fischer-Burmeister Non-Smooth Complementarity**: Handles borrowing constraints and inequality kinks ($k' \ge \bar{k}$ with multiplier $\lambda \ge 0$ and $\lambda(k' - \bar{k}) = 0$) using the smoothed Fischer-Burmeister NCP operator:
  $$\Psi_{\text{FB}}^\epsilon(a, b) = a + b - \sqrt{a^2 + b^2 + 2\epsilon} = 0$$
  where $a = k' - \bar{k}$ and $b = u'(c) - \beta \mathbb{E}[u'(c') R']$. This reformulation avoids enumerating Kuhn-Tucker regimes. Positive smoothing changes the exact complementarity condition; neither smoothing nor Newton iteration guarantees global convergence. Feasibility and complementarity residuals require separate checks.

#### 2. Shape-Preserving Splines & Smolyak Sparse Grids (`vfi/splines.py`, `vfi/smolyak.py`)
- **Shape-Preserving Splines** (`CubicBSpline`, `SchumakerSpline`): Standard cubic splines often suffer from Runge phenomena and spurious oscillations near policy kinks. puremacro implements:
  1. *Cox-De Boor B-splines* with stable recurrence and tridiagonal linear solves for $C^2$ smooth regions.
  2. *Schumaker (1983) quadratic splines* with adaptive knot insertion that strictly preserve monotonicity ($\partial g / \partial k \ge 0$) and concavity ($\partial^2 g / \partial k^2 \le 0$) over the entire domain, ensuring economically coherent consumption and savings functions.
- **Smolyak Sparse Grid Collocation** (`SmolyakGrid`): Resolves the curse of dimensionality for dynamic models with $d \in [2, 6]$ continuous state variables. Instead of full tensor grids of size $\mathcal{O}(N^d)$, Smolyak sparse grids select multidimensional polynomial combinations based on the index set:
  $$\mathcal{I}(d, \mu) = \left\{ \mathbf{i} \in \mathbb{N}^d : d \le \sum_{j=1}^d i_j \le d + \mu \right\}$$
  where $\mu$ is the approximation level. Combined with nested Clenshaw-Curtis extrema nodes $m(1)=1, m(i)=2^{i-1}+1$, points are reused across levels, reducing grid size to $\mathcal{O}(N (\log N)^{d-1})$ while preserving high polynomial precision.

#### 3. Discrete Choice EGM & Fast Upper Envelope Filtering (`vfi/dcegm.py`)
- **DC-EGM Architecture**: Extends the Endogenous Grid Method (Carroll 2006) to non-convex dynamic programming problems with discrete choices (e.g. labor force participation, retirement) and continuous savings (Iskhakov, Jørgensen, Rust & Schjerning 2017).
- **Upper Envelope Algorithm**: Discrete switches induce non-concave value functions, causing the Euler equation inversion to produce non-monotonic, multi-valued endogenous asset correspondences where multiple candidate savings decisions satisfy the first-order condition. The Upper Envelope filter:
  1. Traverses the endogenous grid in order of post-decision assets $a'$.
  2. Detects backward-bending branches ($M_{t, i+1} < M_{t, i}$).
  3. Computes the candidate value $v_t(M, d) = u(c) + \beta \mathbb{E}[V_{t+1}(M')]$ along each branch.
  4. Discards dominated, sub-optimal branches to extract the global upper envelope $V_t(M) = \max_d \{ v_t(M, d) \}$.
- **Taste Shock Integration**: Extreme value type-I (Gumbel) taste shocks yield closed-form smooth choice probabilities via log-sum-exp softmax aggregations:
  $$P(d | M) = \frac{\exp(v_t(M, d)/\sigma_\epsilon)}{\sum_{d'} \exp(v_t(M, d')/\sigma_\epsilon)}, \quad V_t(M) = \sigma_\epsilon \ln \left( \sum_d \exp(v_t(M, d)/\sigma_\epsilon) \right)$$

#### 4. Young (2010) Continuous Stationary Distributions & General Equilibrium (`vfi/continuous_distribution.py`)
- **Non-Stochastic Density Simulation**: Replaces slow Monte Carlo simulations with Young's (2010) non-stochastic distribution operator on fine continuous grids. Given continuous policy function $g(k, z)$, each point mass at $(k_i, z_j)$ is mapped to $k' = g(k_i, z_j)$.
- **Exact Machine-Precision Mass Conservation**: The policy $k'$ is bracketed by adjacent grid nodes $k_l \le k' \le k_{l+1}$ and partitioned using linear interpolation lottery weights:
  $$\omega_l = \frac{k_{l+1} - k'}{k_{l+1} - k_l}, \quad \omega_{l+1} = \frac{k' - k_l}{k_{l+1} - k_l}$$
  This forward transition matrix $T^*$ is strictly column-stochastic. The stationary distribution $\mu^*$ satisfies $(I - T^*) \mu^* = 0$ subject to $\sum \mu^* = 1$, preserving aggregate mass to floating-point precision ($\sum \mu^* = 1.0 \pm 10^{-15}$). Solved via sparse iterative power iteration or direct sparse linear systems.
- **Aiyagari Continuous General Equilibrium**: Outer root-finding loop solves for the equilibrium rental rate $r^*$ such that continuous capital supply $K^s(r) = \sum_{i,j} k_i \mu^*(k_i, z_j; r)$ clears aggregate Cobb-Douglas capital demand $K^d(r) = \left(\frac{r + \delta}{\alpha}\right)^{\frac{1}{\alpha-1}} L$.

#### 5. Continuous Transition Dynamics Under MIT Shocks (`vfi/continuous_transition.py`)
- **Non-Linear Sequence-Space Formulation**: Solves deterministic transition paths over horizon $t \in [0, T]$ following unexpected aggregate shocks (e.g. TFP shocks, fiscal innovations).
- **Coupled Backward-Forward Iteration**:
  - *Backward Step*: Given an anticipated price sequence $\{r_t, w_t\}_{t=0}^{T-1}$, solves time-varying continuous Euler equations backwards from terminal steady state $g_T = g_{SS}$ to obtain time-dependent policy rules $g_t(k, z)$ for each $t$.
  - *Forward Step*: Propagates the initial continuous wealth distribution $\mu_0 = \mu_{SS}$ forward in time using time-varying Young operators: $\mu_{t+1} = T_t^*(g_t) \mu_t$.
  - *Aggregation*: Integrates capital supply $K_t^s = \int k \, d\mu_t$ at every period.
- **Broyden Quasi-Newton Solver**: Updates the aggregate path $\{K_t\}_{t=1}^T$ to clear goods and factor markets $\mathcal{H}_t(\{K_s\}) = K_t^s - K_t^d = 0$ via sequence-space Broyden updates, bypassing expensive $T \times T$ numerical Jacobian re-evaluations.

#### 6. Semi-analytic IFT Jacobians & Structural Estimation (`vfi/analytic_gradients.py`)
- **Implicit Function Theorem Formulation**: For continuous dynamic models parameterized by structural vector $\theta = (\beta, \gamma, \alpha, \delta, \rho, \sigma)$, the optimal continuous policy $c^*$ satisfies the continuous Euler residual system $\mathcal{R}(c^*; \theta) = \mathbf{0}$. By the Implicit Function Theorem:
  $$\nabla_\theta c^* = - \left[ \frac{\partial \mathcal{R}}{\partial c^*} \right]^{-1} \frac{\partial \mathcal{R}}{\partial \theta}$$
- **Derivative accuracy**: Residual Jacobians are computed by central differences. Their accuracy depends on step size, conditioning, and the accuracy of the policy solve. The specialized continuous Aiyagari EGM path couples household derivatives, a normalized tangent stationary-distribution equation, and capital-market clearing; arbitrary heterogeneous-agent models are outside the documented scope.
- **Factorization reuse**: The projection path builds a dense residual Jacobian and reuses its factorization across parameter columns. The Aiyagari path additionally factors the sparse stationary-distribution operator. Both avoid a full nonlinear equilibrium re-solve for each derivative column; speed depends on system size, conditioning and Jacobian construction.
- **Structural GMM & SMM Estimation**: Propagates semi-analytic policy derivatives into moment Jacobians $\nabla_\theta m(\theta)$, enabling fast and robust gradient-based optimization (L-BFGS-B, Gauss-Newton) for structural macroeconometric estimation.

#### 7. Deep Macro & Physics-Informed Neural Networks (`vfi/deep_macro.py`)
- **Pure NumPy MLP Architecture**: Implements neural network approximations of high-dimensional macroeconomic decision rules $c = g_\phi(\mathbf{s})$ entirely in pure NumPy without TensorFlow or PyTorch dependencies, running natively under Pyodide and WebAssembly.
- **Feasibility-Constrained Output Activations**: Hard-codes physical resource constraints directly into network architectures:
  $$c = \text{softplus}(z_c) \cdot W, \quad k' = \text{sigmoid}(z_k) \cdot W$$
  ensuring that consumption is strictly positive, capital is non-negative, and the budget constraint $c + k' \le W$ is satisfied by construction everywhere in state space.
- **Detached-target Euler time iteration**: Network updates minimize squared consumption-share deviations from a target constructed from the previous policy evaluation. The target is held fixed during backpropagation; this is not differentiation of the full Euler-residual objective. Held-out Euler errors determine the reported convergence flag, and training can fail.
- **Ergodic Trajectory Sampling**: Avoids the exponential curse of grid-based discretization by sampling training points $\mathbf{s}_b$ along simulated ergodic paths of the economic system (Maliar, Maliar & Winant 2021), enabling accurate solutions for models with 10+ continuous state variables (e.g. multi-country neoclassical growth).

#### 8. Quantitative Spatial Economics: Allen-Arkolakis (2014) (`spatial/allen_arkolakis.py`)
- **Economic Geography Gravity GE**: Formulates general equilibrium across discrete spatial locations $i \in \{1, \dots, N\}$ on a continuous geographic plane with bilateral iceberg transport costs $\tau_{i,j} \ge 1$, labor mobility, Marshallian agglomeration spillovers ($\alpha$), and amenity congestion ($\beta$).
- **Equilibrium System**:
  1. *Gravity Trade Flows*: $X_{i,j} = \frac{(w_i \tau_{i,j})^{-\theta}}{\sum_k (w_k \tau_{k,j})^{-\theta}} E_j$
  2. *Spatial Wage Equation*: $w_i^{1 + \theta \sigma} L_i^{\theta \alpha} = \sum_{j=1}^N \frac{\tau_{i,j}^{-\theta} w_j L_j}{\sum_k (w_k \tau_{k,j})^{-\theta}}$
  3. *Labor Indifference & Utility Equalization*: $U_i = \frac{w_i A_i L_i^\beta}{P_i} = \bar{U}$
- **Counterfactual Simulations**: Evaluates infrastructure investments (reductions in $\tau_{i,j}$), regional productivity shocks, and amenity policies, computing counterfactual population reallocations $\hat{L}_i$, wage changes $\hat{w}_i$, and aggregate welfare effects $\Delta \ln W$.

---

## Legitimate distinctions (don't accidentally merge these)

Some modules look like duplicates at first glance but serve different audiences. Document the distinction here when you keep both.

| Pair | Distinction | Where it lives |
|---|---|---|
| `plot.py` vs `plotting/` | `plot.py` is the Pyodide-pure, zero-styling grayscale plot path used by juno.sh / iPad notebooks. `plotting/` is the library API with `bw_style.py` and richer composition (publication figures). | both top-level |
| `regime_dates.py` vs `regimes.py` | `regime_dates.py` ships the hard-coded date dictionaries (`REGIMES_GLOBAL`, `REGIMES_US`, …) — pure constants. `regimes.py` ships the helpers (`breaks_to_regimes`, `dates_to_regimes`) that take such a dict and an index and return a categorical series. | both top-level |
| `volatility/sigma.py` vs `sigma/sigma_numpy.py` | `volatility/sigma.py` is the canonical 262-line port of MAV/SigmaObject.m (extended API: summary tables, PC1 share, Shapley decomposition, variance-premium accounting). `sigma/sigma_numpy.py` is a 64-line teaching stub — quadratic-form variance only, no decompositions. | two subpackages |

### `inference/legacy/` — retired at 0.44.0

The directory was deleted at 0.44.0 alongside `lp/lp_*.py`. For the record:
six of the eleven files were byte-identical shims re-exporting from non-legacy
siblings; four (`bootstrap.py`, `wild_bootstrap.py`, `block_bootstrap.py`,
`weak_iv.py`) were the canonical home for older bootstrap helpers consumed by
`lp/lp_state_dep.py` and `lp/lp_smooth.py`. All callers migrated at 0.44.0
before deletion. The outer tests (`tests/test_inference.py`, `test_block_bootstrap.py`,
`test_weak_iv.py`, `test_wild_bootstrap.py`) were updated simultaneously.

---

## Known consolidation candidates

These are tracked, not bugs: they sit in the design map as TODOs rather than smells.

The 0.43.0 + 0.44.0 releases retired the `svar/*`, `lp/lp_*.py`, and
`inference/legacy/*` shim layers. The remaining low-priority candidates:

- **`regress/lp.py`** — soft-deprecated (`FutureWarning`) flat-DataFrame panel-LP interface; canonical panel local projections live in `puremacro.lp` (`panel_lp`, `panel_lp_dk`, `panel_lp_iv`).
- **`lp/garch_utils.py`** — converted to an `ImportError` tombstone in `6.0.0` pointing callers to `puremacro.garch.fit_garch`; scheduled for file removal in `v8.0.0`.
- **`puremacro.tests.{breaks,unit_root}`** — promoted to `puremacro.stat_tests.{breaks,unit_root}`; legacy import paths emit `DeprecationWarning` until `v8.0.0`.
- **`ProxySVARResult` axis** — resolved (standardized to `(H+1, n, n)`
  matching all other SVAR identification result classes).

---

## Conventions you should preserve

- **Public API is curated in `__init__.py`.** The top-level package only exports `__version__`; subpackages re-export their stable names. Don't add a re-export to `puremacro/__init__.py` without a reason.
- **Examples and notebooks import via the public API.** If an example or notebook needs a helper that lives in a private module, promote the helper instead of having the caller reach in. (See `narrative/replication/__init__.py` for the pattern.)
- **Test schemas, not exact values, for stochastic functions.** Most LP / SVAR tests check that the point estimate falls within a tolerance window of the truth, not exact equality. Replication-validation tests tighten this where the original paper reports the number.
- **Diagnostic errors over silent garbage.** When a numerical operation fails (singular `X'X`, non-PD Σ, BK violation), raise a `LinAlgError` / `BlanchardKahnError` whose message names the calling function and the likely cause.
- **Match `__version__` across `puremacro/__init__.py` and `pyproject.toml`.** A mismatch slipped through Phase 5 (the `__init__.py` was on 0.40.0 while `pyproject.toml` lingered at 0.12.1); both now read `0.40.0`. If you cut a release, update both.

---

## Release, CI & Documentation Infrastructure

- **Build pipeline / CI.** `.github/workflows/ci.yml` runs the suite across `{ubuntu, macos, windows}` × Python `{3.11, 3.12, 3.13, 3.14}`, `mypy` (native + `--platform win32`), `tools/release_check.py --no-tests`, `min-dependency-floor`, `installed-examples`, and `mkdocs build --strict`. `opt-in-tests.yml` runs `slow`, `reference`, and `replication` markers weekly, on demand, and as a release gate. `release.yml` runs CI, opt-in tests, `research_guard.py`, wheel footprint/hygiene assertions, `check_installed_examples.py`, and headless Node Pyodide (`Gate 6` + `pyodide_gallery.py`) before publishing via PyPI Trusted Publishing (OIDC), and `pages.yml` deploys the bilingual documentation and JupyterLite playground. Use `tools/release_bump.py` (`--prepare` / `--post-publish`) to keep all version-bearing files and citation banners synchronized.
- **Bilingual MkDocs documentation.** Full parallel English (`docs/*.md`) and Spanish (`docs/es/*.md`) user guides are navigated via `mkdocs.yml` and guarded bijectively by `tests/test_bilingual_docs.py` and `tests/test_docs_nav.py`.
- **Backwards-compatibility shims.** Every public symbol and dataclass field in `tests/fixtures/public_api_snapshot.json` is covered by Release Gate 3, and `docs/1.0_path.md` requires a `DeprecationWarning` naming the replacement across at least one minor release cycle before major-version removal (`v8.0.0`).
