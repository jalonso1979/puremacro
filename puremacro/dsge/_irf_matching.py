"""First-order minimum distance with declared empirical impulse responses."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

from ._estimated_params import parse_estimated_params
from ._irf_inputs import _Cell, expand, load_tables, read_transform, read_value, resolve


def read_targets(parser: Any) -> tuple[list, bool]:
    """Read a matched_irfs block. Period one denotes the impact response."""
    from ._parser import _StrictParseError

    def fail(message: str):
        token = parser._curr()
        raise _StrictParseError("matched_irfs: " + message, token.line, token.col)

    def keyword(name):
        if parser._curr().type not in ("IDENT", "KEYWORD") or parser._curr().value != name:
            fail(f"expected {name}")
        parser._advance()

    def series(name, spans):
        keyword(name)
        out = []
        while parser._curr().type != "SEMI":
            out.append(read_value(parser))
            if parser._match("COMMA") and parser._curr().type == "SEMI":
                fail(f"trailing comma in {name}")
        parser._advance()
        if len(out) == 1 and len(spans) > 1:
            out *= len(spans)
        if len(out) != len(spans):
            fail(f"{name} requires one entry or one per period range")
        return [v for entry, count in zip(out, spans) for v in expand(entry, count, parser)]

    keyword("matched_irfs")
    overwrite = parser._match("LPAREN")
    if overwrite:
        keyword("overwrite")
        parser._expect("RPAREN")
    parser._expect("SEMI")
    rows: list[tuple[str, str, int, float | _Cell, float | _Cell]] = []
    seen = set()
    while parser._curr().value != "end":
        pair = {}
        for _ in range(2):
            key = parser._curr().value
            if parser._curr().type != "KEYWORD" or key not in ("var", "varexo") or key in pair:
                fail("each target needs var and varexo")
            parser._advance()
            pair[key] = parser._expect("IDENT").value
            parser._expect("SEMI")
        keyword("periods")
        spans = []
        dates: list[int] = []
        while parser._curr().type != "SEMI":
            first = parser._expect("NUMBER").value
            last = parser._expect("NUMBER").value if parser._match("COLON") else first
            if not 1 <= first <= last <= 10_000 or int(first) != first or int(last) != last:
                fail("use increasing positive integer periods up to 10000")
            parser.irf_target_budget -= int(last - first + 1)
            if parser.irf_target_budget < 0:
                fail("more than 100000 targets")
            spans.append(int(last - first + 1))
            dates.extend(range(int(first), int(last) + 1))
            if parser._match("COMMA") and parser._curr().type == "SEMI":
                fail("trailing comma in periods")
        parser._advance()
        if not dates:
            fail("missing response periods")
        # A range accepts either one scalar or an equally long vector.
        values = series("values", spans)
        weights = series("weights", spans) if parser._curr().value == "weights" else [1.] * len(dates)
        for date, value, weight in zip(dates, values, weights):
            label = (pair["var"], pair["varexo"], date)
            if label in seen or not isinstance(weight, _Cell) and weight <= 0:
                fail(f"duplicate target or nonpositive weight at {label}")
            seen.add(label)
            rows.append((*label, value, weight))
    keyword("end")
    parser._expect("SEMI")
    if not rows:
        fail("no targets")
    return rows, overwrite


@dataclass(frozen=True)
class _Study:
    specs: Any
    rows: list
    factors: dict[tuple[str, str], float]


@dataclass(frozen=True)
class _Program:
    files: tuple[str, ...]
    studies: tuple[_Study, ...]

    def bind(self, root, base):
        """Resolve every CSV slice before the first numerical invocation."""
        tables, hashes = load_tables(self.files, root, base)
        studies = []
        for study in self.studies:
            rows = []
            for y, e, t, value, weight in study.rows:
                weight = resolve(weight, tables)
                if weight <= 0:
                    raise ValueError(f"nonpositive weight for {y}, {e}, period {t}")
                rows.append((y, e, t, resolve(value, tables), weight))
            studies.append(replace(study, rows=rows))
        return _Program((), tuple(studies)), hashes


def _validate_options(opts, bayesian):
    from .inspection import _ORDERED_OPTIONS

    if set(opts) - set(_ORDERED_OPTIONS["method_of_moments"]):
        raise ValueError("unrecognized IRF matching option")
    if (str(opts.get("mom_method", "")).lower() != "irf_matching"
            or isinstance(opts.get("order"), bool) or opts.get("order", 1) != 1):
        raise ValueError("only mom_method=irf_matching and order=1 are implemented")
    if opts.get("plot_priors", 0) not in (0, 1) or (opts.get("plot_priors") and not bayesian):
        raise ValueError("plot_priors=1 requires a prior on every parameter")
    n = opts.get("mh_replic", 0)
    blocks = opts.get("mh_nblocks", 2)
    if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            or int(v) != v for v in (n, blocks))
            or n < 0 or not 1 <= blocks <= 32 or n * blocks > 100_000):
        raise ValueError("use up to 32 chains and 100000 draws in total")
    if n:
        if opts.get("mode_compute", 0) != 0 or "additional_optimizer_steps" in opts:
            raise ValueError("omit optimizer steps when requesting a slice sampler")
        if not bayesian or opts.get("posterior_sampling_method") != "slice":
            raise ValueError("positive mh_replic requires priors and posterior_sampling_method='slice'")
        drop = opts.get("mh_drop", .5)
        if (isinstance(drop, bool) or not isinstance(drop, (int, float))
                or not 0 <= drop < 1 or n - math.floor(drop * n) < 4):
            raise ValueError("use 0 <= mh_drop < 1 with at least four retained draws per chain")
    elif any(key in opts for key in ("mh_nblocks", "posterior_sampling_method", "mh_drop")):
        raise ValueError("sampling options require positive mh_replic")
    elif opts.get("mode_compute", 5) != 5 or opts.get("additional_optimizer_steps", [4]) != [4]:
        raise ValueError("use mode_compute=5 with optional additional_optimizer_steps=[4]")


def _parameters(text, parser):
    from .priors import _beta_ab

    specs = parse_estimated_params(text, shocks=parser.shocks, varobs=parser.varobs,
                                   params=parser.parameters, variables=parser.variables)
    if not specs or len(set(specs.names())) != len(specs):
        raise ValueError("use distinct estimated parameters")
    for spec in specs:
        if (spec.kind != "param" or spec.name not in parser.parameters or spec.init is None
                or not math.isfinite(spec.lb) or not math.isfinite(spec.ub)
                or not spec.lb < spec.init < spec.ub or spec.name in parser.steady_state_defs):
            raise ValueError("estimate independent parameters with interior starts and finite bounds")
        if spec.prior is not None:
            prior = spec.prior
            if (prior.dist != "beta" or prior.shift != 0 or prior.scale != 1
                    or (spec.lb, spec.ub) != (0., 1.) or spec.jscale != 1
                    or min(_beta_ab(prior.mean, prior.std)) <= 1):
                raise ValueError("use beta_pdf with bounds 0,1 and both beta shapes above one")
    if len(specs.priors()) not in (0, len(specs)):
        raise ValueError("provide independent priors on all estimated parameters or none")
    return specs


def validate(text, parser, records):
    """Freeze the active specs and targets separately for each command."""
    from .inspection import _line_offsets

    offsets = _line_offsets(text)
    scales = set(parser.shocks_config.get("stderrs", {})) | set(parser.shocks_config.get("variances", {}))
    specs, rows = None, None
    files, studies = {}, []
    started = False
    total = 0
    for record in records:
        kind, name = record["category"], record["name"]
        if kind == "comment":
            continue
        if name in {"histval", "endval"}:
            raise ValueError("IRF fitting requires a single stationary calibration")
        if kind == "IRF input":
            if isinstance(record["irf_input"], str):
                files[record["irf_input"]] = None
            continue
        if kind == "declaration" and name == "estimated_params":
            if (specs is not None) != record.get("overwrite", False):
                raise ValueError("use estimated_params(overwrite) to replace an existing block")
            start = offsets[record["line"] - 1] + record["col"] - 1
            stop = offsets[record["end_line"] - 1] + record["end_col"] - 1
            specs = _parameters(text[start:stop], parser)
        elif "irf_targets" in record:
            if (rows is not None) != record["overwrite"]:
                raise ValueError("use matched_irfs(overwrite) to replace an existing block")
            rows = record["irf_targets"]
            if any(e not in scales for _, e, *_ in rows):
                raise ValueError("declare a shock scale for every matched innovation")
            if any(y not in (parser.varobs or ()) or e not in parser.shocks for y, e, *_ in rows):
                raise ValueError("each response must use a declared varobs and a declared varexo")
        elif kind == "command":
            started = True
            if name != "method_of_moments":
                if studies or name not in {"steady", "check", "resid", "model_info", "model_diagnostics"}:
                    raise ValueError("only steady-state checks may precede IRF matching")
                continue
            if not specs or not rows or len(rows) < len(specs) or record.get("variables"):
                raise ValueError("declare parameters and at least one IRF per parameter before fitting, without output lists")
            total += len(rows)
            if total > 100_000 or len(studies) >= 100:
                raise ValueError("limit a program to 100 studies and 100000 targets")
            opts = record["options"]
            _validate_options(opts, bool(specs.priors()))
            factors = read_transform(parser, opts["irf_matching_file"]) if "irf_matching_file" in opts else {}
            studies.append(_Study(specs, rows, factors))
        elif studies or started and kind == "calibration assignment":
            raise ValueError("set the entire calibration before the first command")
    last = next((r for r in reversed(records) if r["category"] != "comment"), {})
    if not studies or last.get("name") != "method_of_moments":
        raise ValueError("method_of_moments must be the last statement")
    return _Program(tuple(files), tuple(studies))


@dataclass(frozen=True)
class IRFMatchingResult(_TabularResultMixin):
    """A first-order fit, with the weighted SSE at the reported parameters.

    Parameters are the minimum-distance estimate, the posterior mode, or
    the mean of retained slice draws. log_posterior includes the Gaussian
    normalization and prior, without subtracting the log evidence.

    For a detected permutation symmetry, invariant_draws and
    invariant_summary describe the ordered pair, sum and negative product.
    The original labeled draws and their mean are unchanged. Compare
    convergence and invariant_convergence before interpreting estimates.
    """

    parameters: pd.Series
    initial_parameters: pd.Series
    targets: pd.DataFrame
    objective: float
    initial_objective: float
    jacobian_rank: int
    evaluations: int
    active_bounds: tuple[str, ...]
    source_hashes: dict[str, str]
    estimate_type: str = "minimum distance"
    optimizers: tuple[str, ...] = ()
    log_prior: float | None = None
    log_posterior: float | None = None
    prior_densities: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    posterior_draws: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    chain_diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)
    posterior_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    identification: dict[str, Any] = field(default_factory=dict)
    convergence: dict[str, Any] = field(default_factory=dict)
    invariant_draws: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    invariant_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    invariant_convergence: dict[str, Any] = field(default_factory=dict)

    def plot_priors(self):
        """Render the density curves requested with plot_priors=1."""
        if self.prior_densities.empty:
            raise ValueError("request plot_priors=1 to prepare prior density curves")
        return self.prior_densities.plot(xlabel="Parameter", ylabel="Prior density").figure

    def summary(self) -> str:
        posterior = "" if self.log_posterior is None else f", log posterior {self.log_posterior:.8g}"
        from ._ordered_sampling import _mixing_message

        if self.identification.get("exchangeable_pairs"):
            posterior += ". Exchangeable model parameters. The data cannot distinguish labels."
        if self.identification.get("sensitivity", {}).get("status") == "weak":
            posterior += ". Weak local identification. Response sensitivities nearly collinear."
        if not self.posterior_draws.empty:
            posterior += f" {len(self.posterior_draws)} retained slice draws. "
            posterior += _mixing_message(self.convergence)
            if self.invariant_convergence:
                posterior += " Label-invariant quantities. " + _mixing_message(self.invariant_convergence)
        return (f"First-order IRF matching, {self.estimate_type}, {len(self.targets)} targets, "
                f"weighted SSE {self.initial_objective:.8g} to {self.objective:.8g}, "
                f"Jacobian rank {self.jacobian_rank}/{len(self.parameters)}{posterior}")


def _slice_chains(log_joint, start, names, options):
    """Coordinate slice sampling with shrinkage from the full beta support."""
    from ._ordered_sampling import _chain_tables
    from .klein import BlanchardKahnError

    n = int(options["mh_replic"])
    count = int(options["mh_nblocks"])
    skipped = math.floor(n * options["mh_drop"])
    seeds = np.random.SeedSequence(options.get("seed", 0)).spawn(count)
    chains = np.empty((count, n - skipped, len(names)))
    diagnostics = []
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        point = start.copy()
        score = log_joint(point)
        calls = 0
        infeasible = 0
        for k in range(n):
            for j in rng.permutation(len(names)):
                level = score - rng.exponential()
                center = point[j]
                lo, hi = 0., 1.
                for _ in range(256):
                    point[j] = rng.uniform(lo, hi)
                    calls += 1
                    try:
                        trial = log_joint(point)
                    except (BlanchardKahnError, np.linalg.LinAlgError, ArithmeticError):
                        trial = -math.inf
                    if not np.isfinite(trial):
                        infeasible += 1
                    elif trial >= level:
                        score = trial
                        break
                    if point[j] < center:
                        lo = point[j]
                    else:
                        hi = point[j]
                else:
                    raise RuntimeError(f"slice failed to shrink for {names[j]} in chain {i + 1}")
            if k >= skipped:
                chains[i, k - skipped] = point
        diagnostics.append(dict(chain=i + 1, transitions=n, discarded=skipped, retained=n - skipped,
                                proposals=calls, infeasible=infeasible))
    return _chain_tables(chains, diagnostics, names, skipped)


def fit_irfs(base, study, hashes, options):
    from .priors import _beta_ab
    from scipy.special import betaln, kl_div

    specs, rows = study.specs, study.rows
    names = list(specs.names())
    start = np.array([p.init for p in specs], dtype=float)
    bounds = ([p.lb for p in specs], [p.ub for p in specs])
    targets = pd.DataFrame(rows, columns=["variable", "shock", "period", "empirical", "weight"])
    obs = targets.empirical.to_numpy(dtype=float)
    scale = np.sqrt(targets.weight.to_numpy(dtype=float))
    # The same normalization applies to the data AND prior residuals.
    normalizer = scale.max()
    normalized = scale / normalizer
    factors = np.array([study.factors.get((v, e), 1.) for v, e, *_ in rows])
    targets["model_scale"] = factors
    bayesian = bool(specs.priors())
    if bayesian:
        a, b = np.array([_beta_ab(p.prior.mean, p.prior.std) for p in specs]).T
        mode = (a - 1.) / (a + b - 2.)
        constant = np.log(scale).sum() - .5 * len(rows) * np.log(2. * np.pi)

        def log_prior(x):
            return float(np.sum((a - 1.) * np.log(x) + (b - 1.) * np.log1p(-x) - betaln(a, b)))

        def log_joint(x):
            if not np.all((0 < x) & (x < 1)):
                return -math.inf
            error = scale * (responses(x) - obs)
            return float(constant - .5 * (error @ error) + log_prior(x))

    horizons: dict[str, int] = {}
    positions = {}
    for i, (variable, shock, t, *_) in enumerate(rows):
        horizons[shock] = max(t, horizons.get(shock, 0))
        positions.setdefault(shock, []).append((i, t - 1, base.variables.index(variable)))
    if sum(horizons.values()) * len(base.variables) > 5_000_000:
        raise ValueError("response paths exceed five million entries")

    selectors = {shock: np.asarray(idx).T for shock, idx in positions.items()}

    def responses(x):
        # Only structural parameters move. The shocks block was evaluated
        # when it was encountered, before the optimization began.
        solved = base.solve(order=1, params=dict(zip(names, x)), shock_cov=base.shock_cov)
        impulses = solved._ordered_impulses(None)
        fitted = np.empty(len(rows))
        for shock, horizon in horizons.items():
            path = solved._impulse_frame(horizon - 1, impulses[:, solved.shocks.index(shock)])
            index, dates, variables = selectors[shock]
            fitted[index] = path.to_numpy()[dates, variables]
        return factors * fitted

    def residual(x):
        data = normalized * (responses(x) - obs)
        if not bayesian:
            return data
        # For a beta with shapes > 1 the log-density drop from its mode
        # equals (a+b-2) times the Bernoulli KL divergence D(mode || x).
        # Signed roots give a smooth residual without moving the mode.
        deviance = 2 * (a + b - 2.) * (kl_div(mode, x) + kl_div(1. - mode, 1. - x))
        penalty = np.sign(x - mode) * np.sqrt(np.maximum(0., deviance))
        return np.concatenate((data, penalty / normalizer))

    def squared_errors(error):
        with np.errstate(over="ignore", invalid="ignore"):
            squares = np.square(scale * error)
            total = float(squares.sum())
        if not math.isfinite(total):
            raise ValueError("nonfinite weighted IRF criterion")
        return squares, total

    _, initial = squared_errors(responses(start) - obs)
    posterior = {}
    if options["mh_replic"]:
        posterior.update(_slice_chains(log_joint, start, names, options))
        estimate = posterior["posterior_draws"].mean().to_numpy()
        estimate_type = "posterior mean"
        optimizers = []
        evaluations = int(posterior["chain_diagnostics"].proposals.sum())
        # Evaluate a fresh response Jacobian at the mean, without taking
        # an optimization step. Dynare also reports final IRFs at the mean.
        result = least_squares(residual, estimate, bounds=bounds, max_nfev=1, jac="3-point")
    else:
        result = least_squares(residual, start, bounds=bounds, max_nfev=300, jac="3-point",
                               xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if not result.success or not np.all(np.isfinite(result.fun)):
            raise RuntimeError(f"IRF minimization failed: {result.message}")
        estimate_type = "posterior mode" if bayesian else "minimum distance"
        optimizers = ["trust-region reflective Gauss-Newton"]
        evaluations = int(result.nfev)
    if options["additional_optimizer_steps"]:
        def criterion(x):
            values = residual(x)
            return float(values @ values) / 2

        extra = minimize(criterion, result.x, method="L-BFGS-B", jac="3-point",
                         bounds=list(zip(*bounds)), options={"gtol": 1e-8, "ftol": 1e-13})
        if not extra.success or not math.isfinite(extra.fun) or extra.fun > result.cost + 1e-12:
            raise RuntimeError(f"IRF refinement failed: {extra.message}")
        evaluations += int(extra.nfev)
        optimizers.append("L-BFGS-B")
        result = least_squares(residual, extra.x, bounds=bounds, max_nfev=1, jac="3-point")
    targets["model"] = responses(result.x)
    targets["error"] = targets["model"] - obs
    squares, objective = squared_errors(targets.error.to_numpy(dtype=float))
    targets["weighted_squared_error"] = squares
    # Derivatives are numerical. Machine precision alone lets rounding
    # noise masquerade as a second direction for parameters entering as a*b.
    # Priors must never count as identifying information in this rank test.
    jac = result.jac[:len(rows)]
    from ._irf_identification import _exchange_diagnostics
    from ._ordered_sampling import _sensitivity_screen
    sensitivity = _sensitivity_screen(jac, 1e-7)
    rank = sensitivity["rank"]
    if rank < len(names):
        raise ValueError(f"rank-deficient IRF Jacobian ({rank}/{len(names)}), check identification")
    if bayesian:
        posterior.update(log_prior=log_prior(result.x), log_posterior=log_joint(result.x))
        if options["plot_priors"]:
            grid = np.linspace(0., 1., 401)
            posterior["prior_densities"] = pd.DataFrame(
                {spec.name: spec.prior.pdf(grid) for spec in specs}, index=grid)
    _exchange_diagnostics(base, specs, result.x, responses, targets, posterior, sensitivity)
    return IRFMatchingResult(
        pd.Series(result.x, index=names, name="estimate"),
        pd.Series(start, index=names, name="start"), targets,
        objective, initial, rank, evaluations,
        tuple(k for k, active in zip(names, result.active_mask) if active), dict(hashes),
        estimate_type, tuple(optimizers), **posterior)
