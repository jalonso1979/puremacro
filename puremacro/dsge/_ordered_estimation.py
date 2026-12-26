"""Terminal likelihood, posterior modes and posterior draws on observed data."""

from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import re
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ._ordered_forecast import (
    OrderedForecastResult, _FilterState, _ForecastDiagnostics,
    _covariance_table, _filter, _sample, _score_holdout,
)
from ._estimated_params import (
    _block_body,
    _has_use_calibration,
    _merge_estimated_params_overrides,
    parse_estimated_params,
    parse_estimated_params_bounds,
    parse_estimated_params_init,
)


@dataclass(frozen=True)
class OrderedLikelihoodResult(_ForecastDiagnostics, _TabularResultMixin):
    """Observed-data likelihood from a first-order ordered Dynare command.

    The observations and one-step forecasts include any conditioning rows.
    forecast_covariance.loc[date] is the full predictive covariance.
    log_scores contains only scored dates. Parameters have columns initial,
    lower, upper, estimate and at_bound. SE_ labels shock standard deviations
    and ME_ labels independent measurement-error standard deviations.

    Optional filtered_variables predicts the next period at each origin,
    updated_variables uses the current observation, and smoothed_variables
    and smoothed_shocks use the full sample. forecast_mean and forecast_std
    condition on the fitted terminal state. forecast_std_me additionally
    includes measurement error, if any. With MH these requested paths average
    over retained parameters, while forecasts and log_scores use the mode.
    Under loglinear, endogenous paths and data are in natural logs.
    mode_check contains one-dimensional sections in original parameter
    units with log likelihood, log prior, log joint and solver status.
    """

    parameters: pd.DataFrame
    observations: pd.DataFrame
    forecasts: pd.DataFrame
    log_scores: pd.Series
    initial_log_likelihood: float
    optimized: bool
    evaluations: int
    metadata: dict[str, Any]
    forecast_covariance: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    filtered_variables: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    updated_variables: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    smoothed_variables: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    smoothed_shocks: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    smoothed_measurement_errors: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    forecast_mean: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    forecast_std: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    forecast_std_me: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    mode_check: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    step_results: tuple[Any, ...] = field(default=(), kw_only=True, repr=False)
    _filter_state: _FilterState | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def score_holdout(self, data: pd.DataFrame) -> OrderedForecastResult:
        """Score subsequent observations without re-estimating parameters.

        Pass only new rows, starting immediately after the estimation
        sample, with the same date convention and all declared observables.
        Each one-step prediction uses the saved terminal Kalman distribution
        and previous holdout rows. Repeated calls restart at the same training
        endpoint. With loglinear, pass positive levels or prelogged data
        according to the training logdata flag. Posterior fits use the mode, without integration over
        parameter uncertainty.
        """
        return _score_holdout(self._filter_state, data)

    @property
    def log_likelihood(self) -> float:
        """Sum of conditional Gaussian log densities over scored dates."""
        return float(self.log_scores.sum())

    @property
    def estimates(self) -> pd.Series:
        """Parameter levels at which the reported likelihood was evaluated."""
        return self.parameters["estimate"]

    def summary(self) -> str:
        action = "Bounded maximum likelihood" if self.optimized else "Likelihood at initial values"
        return (
            f"{action} | {self.log_scores.index[0]} to {self.log_scores.index[-1]}\n"
            f"{len(self.log_scores)} scored observations, "
            f"log likelihood {self.log_likelihood:.8f}, evaluations={self.evaluations}\n"
            f"Identification untested. Optimizer convergence cannot establish uniqueness.\n"
            f"{self.parameters.to_string()}"
        )


@dataclass(frozen=True)
class OrderedPosteriorResult(OrderedLikelihoodResult):
    """Interior mode of a posterior with independent, normalized priors.

    All densities and derivatives use original parameter units. Curvature
    is the Hessian of minus the log joint density. Its inverse supplies the
    local Gaussian covariance. Log scores
    remain conditional likelihood contributions. The Laplace approximation
    integrates the scored likelihood against the declared prior exactly
    once, conditioning on any unscored observations as fixed history.
    With MH sampling, posterior_draws retains original levels indexed by
    one-based chain and iteration. Posterior summaries pool retained draws.
    The likelihood, forecasts and estimates continue to refer to the mode.
    Laplace evidence is withheld near a prior support boundary, for
    unbounded beta priors or an unreliable date-score rank screen.
    convergence separates the empirical mixing screen from restrictions
    on inference. Its status never certifies posterior convergence.
    """

    initial_log_prior: float
    log_prior: float
    curvature: pd.DataFrame
    local_covariance: pd.DataFrame
    laplace_log_marginal_likelihood: float | None
    posterior_draws: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True, repr=False)
    chain_diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True)
    posterior_summary: pd.DataFrame = field(default_factory=pd.DataFrame, kw_only=True)

    @property
    def convergence(self) -> dict[str, Any]:
        """Mixing checks and reasons for withholding a convergence claim."""
        return self.metadata.get("convergence", {})

    @property
    def log_joint(self) -> float:
        """Log likelihood plus normalized log prior at the mode."""
        return self.log_likelihood + self.log_prior

    def summary(self) -> str:
        from ._ordered_sampling import _mixing_message

        evidence = self.laplace_log_marginal_likelihood
        approximation = (f"Laplace log marginal likelihood {evidence:.8f}" if evidence is not None
                         else "Laplace evidence withheld. " + self.metadata["approximation"])
        sampling = ""
        if not self.posterior_draws.empty:
            sampling = (f"\n{len(self.chain_diagnostics)} independent chains, "
                        f"{len(self.posterior_draws)} retained draws. "
                        f"{_mixing_message(self.convergence)}")
            if not self.metadata["options"]["nodiagnostic"]:
                sampling += f"\n{self.chain_diagnostics}\n{self.posterior_summary}"
        heading = "Local posterior mode" if self.metadata.get("boundary_pole") else "Posterior mode"
        return (
            f"{heading} | {self.log_scores.index[0]} to {self.log_scores.index[-1]}\n"
            f"{len(self.log_scores)} scored observations, evaluations={self.evaluations}\n"
            f"log likelihood {self.log_likelihood:.8f}, log prior {self.log_prior:.8f}, "
            f"log joint {self.log_joint:.8f}\n"
            f"{approximation}\n"
            f"Identification untested. The covariance is a local Gaussian approximation.\n"
            f"{self.parameters.to_string()}{sampling}"
        )


def _check_estimation_model(parser, records, estimated_structural: set[str] | None = None):
    """Check symbol scope and prove affine dependence for model(linear)."""
    from ._ast import BinOp, Call, Const, Param, UnaryOp, Var
    from ._parser import _LocalRef

    declared = parser.variables + parser.shocks + parser.parameters
    local = parser.local_var_defs
    if (len(set(declared)) != len(declared) or set(local).intersection(declared)
            or len(local) != sum(r["category"] == "model-local" for r in records)):
        raise ValueError("model-local and declared names must be distinct and cannot shadow parameters")
    est_set = set(estimated_structural or ())
    for record in records:
        if record["name"] == "initval":
            overwritten = set(record.get("defs", {})).intersection(parser.parameters)
            if overwritten:
                raise ValueError(f"initval cannot assign parameters {sorted(overwritten)}")
        elif record["name"] == "steady_state_model":
            overwritten = set(record.get("defs", {})).intersection(parser.parameters)
            conflicts = overwritten & est_set if est_set else set()
            if conflicts:
                raise ValueError(f"steady_state_model cannot assign parameters {sorted(conflicts)}")

    if not parser.is_linear:
        # Level and log-linear approximations use the verified steady state and
        # first-order derivatives at each parameter vector.
        return
    # A coefficient can depend nonlinearly on parameters. Only dependence
    # on endogenous or exogenous variables contributes to the affine degree.
    cache = {}
    visiting = set()

    def depends(node):
        if isinstance(node, Const):
            if not math.isfinite(node.value):
                raise ValueError("nonfinite constant in estimation model")
            return False
        if isinstance(node, Param):
            if node.name not in parser.parameters or node.name not in parser.param_assignments:
                raise ValueError(f"undeclared or uncalibrated model parameter {node.name}")
            return False
        if isinstance(node, Var):
            return True
        if isinstance(node, _LocalRef):
            name = node.name
            if name in visiting or name not in local:
                raise ValueError(f"unresolved model-local definition {name}")
            if name not in cache:
                visiting.add(name)
                cache[name] = depends(local[name])
                visiting.remove(name)
            return cache[name]
        if isinstance(node, UnaryOp) and node.op in ("+", "-"):
            return depends(node.expr)
        if isinstance(node, BinOp):
            left, right = depends(node.left), depends(node.right)
            if node.op in ("+", "-") or (node.op == "*" and not (left and right)):
                return left or right
            if node.op == "/" and not right:
                return left
            if node.op == "^" and not (left or right):
                return False
        if isinstance(node, Call) and not any(depends(arg) for arg in node.args):
            return False
        raise ValueError("estimation requires equations affine in all dated variables and shocks")

    try:
        for equation in parser.equations:
            depends(equation)
    except RecursionError as exc:
        raise ValueError("model-local expansion too deep to establish affine equations") from exc


def _check_scale_expression(expr, parser, name):
    """Inspect the unsquared declaration without running calibration code."""
    from ._ast import Const, Param, UnaryOp

    unknown = expr.parameters() - (set(parser.parameters) & set(parser.param_assignments))
    if unknown or expr.variables():
        raise ValueError(f"{name} requires calibrated shock scales. Unknown symbols {sorted(unknown)}")
    # Simple numeric declarations (including parameter aliases) can be
    # checked at inspection. Evaluate general expressions only at execution.
    sign = 1
    visited = set()
    while isinstance(expr, (Param, UnaryOp)):
        if isinstance(expr, Param):
            if expr.name in visited:
                raise ValueError(f"cyclic shock calibration for {name}")
            visited.add(expr.name)
            if expr.name not in parser.param_assignments or expr.name not in parser.parameters:
                raise ValueError(f"undeclared shock-scale parameter {expr.name}")
            expr = parser.param_assignments[expr.name]
        else:
            if expr.op == "-":
                sign *= -1
            expr = expr.expr
    if isinstance(expr, Const) and (not math.isfinite(expr.value) or sign * expr.value <= 0):
        raise ValueError(f"shock {name} requires a strictly positive finite scale")


def _fixed_covariance(model, params: Mapping[str, float] | None = None):
    """Evaluate declared shock covariance (supporting fixed correlations and covariances)."""
    from .model import _evaluate_covariance

    eff_params = dict(getattr(model, "_params", None) or {})
    if params:
        eff_params.update(params)
    dag = getattr(model, "_dag", None)
    if dag is None:
        base = (
            np.asarray(model._shock_cov, dtype=float)
            if getattr(model, "_shock_cov", None) is not None
            else np.eye(len(model.shocks))
        )
        return base.copy()

    config = dag.shocks_config
    for kind in ("stderrs", "variances"):
        for name, expr in config.get(kind, {}).items():
            value = float(expr.eval({}, eff_params))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"shock {name} requires a strictly positive finite scale")

    base = _evaluate_covariance(
        config,
        model.shocks,
        eff_params,
        default=getattr(model, "_shock_cov", None),
    )
    if not np.isfinite(base).all() or np.any(np.diag(base) < 0):
        raise ValueError("estimation requires a finite shock covariance with nonnegative variances")
    base = 0.5 * (base + base.T)
    eigs = np.linalg.eigvalsh(base)
    if base.size and np.min(eigs) < -1e-12 * max(1.0, float(np.max(np.abs(eigs)))):
        raise ValueError("declared shock covariance is not positive semidefinite")
    return base


def _build_covariance_with_overrides(
    base_cov: np.ndarray,
    item_names: Sequence[str],
    se_overrides: Mapping[str, float],
    corr_overrides: Mapping[tuple[str, str], float],
) -> np.ndarray:
    """Update diagonal scales and off-diagonal correlations via `D @ C @ D` and check PSD/PD."""
    n = len(item_names)
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    cov = np.array(base_cov, dtype=float, copy=True)
    if not se_overrides and not corr_overrides:
        return cov
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(all="ignore"):
        denom = np.outer(sd, sd)
        C = np.where(denom > 0.0, cov / denom, np.eye(n))
    np.fill_diagonal(C, 1.0)
    for nm, val in se_overrides.items():
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"negative or nonfinite standard deviation for {nm}")
        sd[item_names.index(nm)] = float(val)
    for (a, b), rho in corr_overrides.items():
        if not (-1.0 < rho < 1.0) or not math.isfinite(rho):
            raise ValueError(f"correlation ({a}, {b})={rho} must lie strictly inside (-1, 1)")
        i, j = item_names.index(a), item_names.index(b)
        C[i, j] = C[j, i] = float(rho)
    if corr_overrides or np.count_nonzero(C - np.diag(np.diag(C))):
        active = sd > 0.0
        if int(np.sum(active)) > 1:
            C_act = C[np.ix_(active, active)]
            C_act = 0.5 * (C_act + C_act.T)
            np.linalg.cholesky(C_act)
    out = np.outer(sd, sd) * C
    return 0.5 * (out + out.T)


def _validate_single_program(text, parser, records, options, variables) -> None:
    """Inspect literals and declarations for one ordered `estimation(...)` command."""
    if variables and not (options.get("smoother") or options.get("filtered_vars") or options.get("forecast")):
        raise ValueError("estimation output lists require smoother, filtered_vars or forecast")
    horizon = options.get("forecast", 0)
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, float))
            or not math.isfinite(horizon) or int(horizon) != horizon or not 0 <= horizon <= 100_000
            or horizon * len(parser.variables) > 4_000_000):
        raise ValueError("forecast requires an integer from 0 to 100000 and at most four million values")
    declarations = [r["name"] for r in records if r["category"] == "declaration"]
    if not parser.varobs or declarations.count("varobs") != 1:
        raise ValueError("estimation requires exactly one varobs declaration")
    if any(declarations.count(name) > 1 for name in ("shocks", "model", "steady_state_model")):
        raise ValueError("estimation does not support repeated model, steady-state or shocks blocks")
    if declarations.count("estimated_params_init") > 1 or declarations.count("estimated_params_bounds") > 1:
        raise ValueError("estimation allows at most one estimated_params_init and one estimated_params_bounds block")
    if options.get("logdata") and not options.get("loglinear"):
        raise ValueError("logdata requires loglinear")
    if options.get("mode_compute") is None:
        raise ValueError("set mode_compute explicitly or specify mh_replic=0 for the default mode 5")
    if options.get("mode_check") and options["mode_compute"] == 0 and not options.get("mode_file"):
        raise ValueError("mode_check with mode_compute=0 requires mode_file")

    for name, values in {
        "mode_compute": (0, 1, 3, 4, 5, 6, 8),
        "order": (1,),
        "lik_init": (1, 2, 3),
        "cova_compute": (0, 1),
        "prefilter": (0, 1, False, True),
    }.items():
        value = options.get(name)
        if (isinstance(value, bool) and name != "prefilter") or value not in values:
            raise ValueError(f"ordered estimation requires {name} in {values}")

    sampler_opt = options.get("posterior_sampling_method") or options.get("sampler")
    if sampler_opt is not None:
        if (not isinstance(sampler_opt, str)
                or sampler_opt.strip().lower() not in {
                    "random_walk_metropolis_hastings", "rwmh", "nuts", "hmc", "smc",
                }):
            raise ValueError(
                f"Unsupported posterior_sampling_method={sampler_opt!r}; "
                "expected 'random_walk_metropolis_hastings', 'rwmh', 'nuts', or 'smc'"
            )

    if options.get("datafile") is not None:
        from ._ordered_datafile import _datafile_name
        _datafile_name(options["datafile"])

    if options.get("mode_file") is not None:
        mf = options["mode_file"]
        if not isinstance(mf, str) or not mf.strip():
            raise ValueError("mode_file must be a non-empty filename string")

    est_records = [r for r in records if r["category"] == "command" and r["name"] == "estimation"]
    for est_rec in est_records:
        explicit = est_rec.get("options", {})
        for key in ("nodisplay", "nodiagnostic", "smoother", "filtered_vars",
                    "loglinear", "logdata", "mode_check", "silent_optimizer", "diffuse_filter"):
            if key in explicit and explicit[key] is not True:
                raise ValueError(f"{key} must be a bare flag")

    for key, minimum in (("mh_replic", 0), ("mh_nblocks", 1)):
        value = options[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or int(value) != value or value < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    drop = options["mh_drop"]
    if isinstance(drop, bool) or not isinstance(drop, (int, float)) or not 0 <= drop < 1:
        raise ValueError("mh_drop must lie in [0, 1)")
    scale = options["mh_jscale"]
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or not math.isfinite(scale) or scale <= 0):
        raise ValueError("mh_jscale must be finite and positive")

    # Only reject sampling options with mh_replic==0 if ALL estimation commands in the file have mh_replic==0
    any_sampling = bool(options["mh_replic"]) or any(
        bool(r.get("options", {}).get("mh_replic")) for r in est_records
    )
    curr_explicit = options.get("_explicit_options")
    if curr_explicit is None and len(est_records) == 1:
        curr_explicit = est_records[0].get("options", {})
    curr_explicit = curr_explicit or {}
    if not options["mh_replic"] and (
        (not any_sampling and "seed" in options)
        or (set(curr_explicit) & {"mh_nblocks", "mh_jscale", "mh_drop", "nodiagnostic"})
    ):
        raise ValueError("posterior sampling options and set_dynare_seed require positive mh_replic")

    presample, nobs = options["presample"], options["nobs"]
    if (isinstance(presample, bool) or not isinstance(presample, (float, int))
            or not math.isfinite(presample) or int(presample) != presample or presample < 0
            or (isinstance(nobs, (float, int)) and presample >= nobs)):
        raise ValueError("presample must be a nonnegative integer smaller than nobs")

    if declarations and declarations.count("estimated_params") != 1:
        raise ValueError("estimation requires exactly one estimated_params block")
    body = _block_body(text, "estimated_params") if text else None
    from ._ordered_posterior import _posterior_declarations, _posterior_inputs

    if body is not None or getattr(parser, "estimated_params", None) is None:
        if not body or not body.rstrip().endswith(";"):
            raise ValueError("estimated_params needs semicolon-terminated declarations")
        try:
            posterior = _posterior_declarations(body, options)
            raw_specs = parse_estimated_params(
                text, shocks=parser.shocks, params=parser.parameters, varobs=parser.varobs
            )
            init_map = parse_estimated_params_init(text, shocks=parser.shocks, varobs=parser.varobs)
            bounds_map = parse_estimated_params_bounds(text, shocks=parser.shocks, varobs=parser.varobs)
            use_cal = _has_use_calibration(text)
            cal_vals = {
                k: float(expr.eval({}, parser.param_values))
                for k, expr in parser.param_assignments.items()
                if not expr.variables() and set(expr.parameters()).issubset(parser.param_values)
            } if use_cal else dict(parser.param_values)
            specs = _merge_estimated_params_overrides(
                raw_specs,
                init_map,
                bounds_map,
                use_calibration=use_cal,
                calibration={**parser.param_values, **cal_vals},
                shocks=parser.shocks,
            )
        except (ArithmeticError, TypeError, RuntimeError) as exc:
            raise ValueError(f"invalid estimated_params declaration: {exc}") from exc
    else:
        raw_specs = parser.estimated_params
        posterior = any(s.prior is not None for s in raw_specs)
        if posterior and not all(s.prior is not None for s in raw_specs):
            raise ValueError("ordered posterior estimation requires a prior on every estimated parameter")
        init_map = dict(getattr(parser, "estimated_params_init", None) or {})
        bounds_map = dict(getattr(parser, "estimated_params_bounds", None) or {})
        use_cal = bool(getattr(parser, "estimated_params_init_use_calibration", False))
        specs = _merge_estimated_params_overrides(
            raw_specs,
            init_map,
            bounds_map,
            use_calibration=use_cal,
            calibration=dict(parser.param_values),
            shocks=parser.shocks,
        )

    if not specs or len(set(specs.names())) != len(specs):
        raise ValueError("estimated_params requires distinct, nonempty targets")

    structural = {s.name for s in specs.by_kind("param")}
    _check_estimation_model(parser, records, estimated_structural=structural)

    optimizing = options["mode_compute"] in (1, 3, 4, 5, 6, 8)
    if not posterior and (options["mh_replic"] or options["mode_compute"] in (4, 6)):
        raise ValueError("posterior sampling and mode_compute=4 or 6 require priors")
    if posterior:
        _posterior_inputs(specs)
        if options["mh_replic"]:
            if options["mh_replic"] * options["mh_nblocks"] * len(specs) > 32_000_000:
                raise ValueError("posterior draw storage exceeds 32 million parameter values")
            if options["mh_jscale"] is None:
                options["mh_jscale"] = 2.38 / math.sqrt(len(specs))
    for spec in specs:
        if spec.kind not in {"param", "stderr_shock", "stderr_obs", "corr_shock", "corr_obs"}:
            raise ValueError("estimation supports structural parameters, standard deviations, and correlations only")
        if spec.kind == "param" and spec.name not in parser.parameters:
            raise ValueError(f"{spec.name} is not a structural parameter")
        if spec.kind != "param" and spec.name in parser.parameters:
            raise ValueError(f"ambiguous estimated parameter name {spec.name}")
        if posterior:
            continue
        if (spec.init is None or not math.isfinite(spec.init) or not spec.lb < spec.ub
                or not spec.lb <= spec.init <= spec.ub):
            raise ValueError(f"{spec.name} needs a finite initial value within ordered bounds")
        if optimizing and not math.isfinite(spec.ub - spec.lb):
            raise ValueError(f"{spec.name} needs finite lower and upper bounds for mode_compute={options['mode_compute']}")
        if spec.kind in {"stderr_shock", "stderr_obs"} and (spec.init <= 0 or (optimizing and spec.lb <= 0)):
            raise ValueError(f"{spec.name} needs a positive scale and a positive optimization lower bound")
        if spec.kind in {"corr_shock", "corr_obs"} and (not (-1 < spec.init < 1) or spec.lb <= -1 or spec.ub >= 1):
            raise ValueError(f"{spec.name} correlation bounds must lie strictly inside (-1, 1)")

    config = parser.shocks_config
    fixed = {**config["variances"], **config["stderrs"]}
    for name, expression in fixed.items():
        _check_scale_expression(expression, parser, name)
    if any(structural.intersection(expr.parameters()) for expr in fixed.values()):
        raise ValueError("use stderr in estimated_params to estimate a shock scale")
    if set(fixed) - set(parser.shocks):
        raise ValueError("declare measurement error via stderr in estimated_params")
    scales = {s.target[0] for s in specs.by_kind("stderr_shock")}
    if set(parser.shocks) - set(fixed) - scales:
        raise ValueError("each innovation requires an explicit variance or estimated stderr")
    if len(parser.varobs) > len(parser.shocks) + len(specs.by_kind("stderr_obs")):
        raise ValueError("more observables than independent innovations and measurement errors")


def _validate_program(
    dag: Any,
    statements: Any = None,
    records: Any = None,
    options: dict | None = None,
    variables: tuple = (),
    *,
    path: Path | None = None,
    data: Any = None,
    option_state: dict[str, Any] | None = None,
):
    """Validate ordered estimation program(s).

    Supports both:
    1. Legacy 5-arg call:
       ``_validate_program(text, parser, records, options, variables) -> None``
    2. Stage-2 Contract C2 call:
       ``_validate_program(dag, statements, *, path=None, data=None, option_state=None) -> list[ModIssue]``
    """
    if isinstance(dag, str) and records is not None and options is not None:
        _validate_single_program(dag, statements, records, options, variables)
        return None

    # Contract C2 mode: (dag, statements, *, path=None, data=None, option_state=None) -> list[ModIssue]
    import inspect as _inspect
    from types import SimpleNamespace
    from ._ast import Const
    from ._ordered_datafile import DataSchemaError, _read_estimation_data
    from .inspection import ModIssue, _ORDERED_OPTIONS

    stmt_list = list(statements or ())
    issues: list[ModIssue] = []

    _cf = _inspect.currentframe()
    caller_frame = _cf.f_back if _cf is not None else None
    caller_locs = caller_frame.f_locals if (caller_frame is not None and caller_frame.f_code.co_name == "inspect_mod") else {}
    live_parser = caller_locs.get("parser")
    live_expanded = caller_locs.get("expanded")
    live_records = caller_locs.get("records")

    source_text = live_expanded or getattr(dag, "_mod_source_text", "") or ""
    if not source_text:
        source_text = "\n".join(
            s.excerpt
            for s in stmt_list
            if getattr(s, "excerpt", None) and getattr(s, "category", "") != "equation"
        )

    if live_parser is not None:
        fake_parser = live_parser
        rec_list = list(live_records if live_records is not None else (getattr(dag, "source_statements", ()) or ()))
    else:
        merged_param_assignments = {
            **{k: Const(float(v)) for k, v in dict(dag.parameter_values or {}).items()},
            **dict(dag.param_assignments or {}),
        }
        if not merged_param_assignments and source_text:
            try:
                from ._inspection_scripts import InspectionParser
                from ._parser import Tokenizer

                _p = InspectionParser(Tokenizer(source_text, strict=False, host_transpose=True).tokenize(), source_text)
                setattr(_p, "ordered_inspection", True)
                _p.parse()
                merged_param_assignments.update(_p.param_assignments)
            except Exception:
                pass
        fake_parser = SimpleNamespace(
            variables=list(dag.variables),
            shocks=list(dag.shocks),
            parameters=list(dag.parameters),
            varobs=list(dag.varobs),
            local_var_defs=dict(dag.local_variables),
            is_linear=bool(dag.is_linear),
            equations=list(dag.equations),
            param_assignments=merged_param_assignments,
            param_values=dict(dag.parameter_values),
            shocks_config=dict(dag.shocks_config),
            estimated_params=getattr(dag, "estimated_params", None),
            estimated_params_init=getattr(dag, "estimated_params_init", None),
            estimated_params_bounds=getattr(dag, "estimated_params_bounds", None),
            estimated_params_init_use_calibration=bool(
                getattr(dag, "estimated_params_init_use_calibration", False)
            ),
        )
        rec_list = list(getattr(dag, "source_statements", ()) or ())
    base_defaults = dict(_ORDERED_OPTIONS["estimation"])

    est_stmts = [
        s for s in stmt_list
        if getattr(s, "category", "") == "command" and getattr(s, "name", "") == "estimation"
    ]
    incremental = (
        option_state is not None
        and any(getattr(s, "effective_options", None) is option_state for s in est_stmts)
    )
    if option_state and not incremental:
        base_defaults.update({k: v for k, v in option_state.items() if k in base_defaults})

    targets = (
        [s for s in est_stmts if getattr(s, "effective_options", None) is option_state]
        if incremental
        else est_stmts
    )
    has_priors_hint = bool(
        (getattr(dag, "estimated_params", None) and any(s.prior is not None for s in dag.estimated_params))
        or re.search(r"\b\w+_pdf\b", _block_body(source_text, "estimated_params") or "", flags=re.I)
    )

    for stmt in targets:
        stmt_eff = getattr(stmt, "effective_options", None)
        stmt_exp = dict(getattr(stmt, "options", None) or {})
        eff_opts = {
            **base_defaults,
            **(dict(stmt_eff) if isinstance(stmt_eff, Mapping) else stmt_exp),
        }
        if (
            eff_opts.get("mode_compute") is None
            and "mode_compute" not in stmt_exp
            and stmt_exp.get("mh_replic") == 0
        ):
            eff_opts["mode_compute"] = 5
        if eff_opts.get("mode_compute") in (1, 3, 4, 5, 6) and "cova_compute" not in stmt_exp:
            if has_priors_hint:
                eff_opts["cova_compute"] = 1
        eff_opts["_explicit_options"] = stmt_exp
        try:
            _validate_single_program(
                source_text,
                fake_parser,
                rec_list,
                eff_opts,
                tuple(getattr(stmt, "variables", ()) or ()),
            )
            eff_opts.pop("_explicit_options", None)
            if isinstance(stmt_eff, dict):
                stmt_eff.update(eff_opts)
            if incremental and isinstance(option_state, dict):
                option_state.update(eff_opts)
        except ValueError as exc:
            eff_opts.pop("_explicit_options", None)
            issues.append(
                ModIssue(
                    "ESTIMATION_UNSUPPORTED",
                    "unsupported",
                    str(exc),
                    "Check estimation options, priors, and declared parameters.",
                    getattr(stmt, "location", None),
                    getattr(stmt, "index", None),
                )
            )
            continue

        if not incremental and data is not None:
            try:
                loaded_df, _ = _read_estimation_data(
                    eff_opts, mod_path=path, data=data, varobs=dag.varobs,
                )
                _sample(loaded_df, dag.varobs, eff_opts)
            except (DataSchemaError, ValueError) as exc:
                issues.append(
                    ModIssue(
                        "DATA_SCHEMA",
                        "requires caller input",
                        str(exc),
                        "Check estimation data schema, varobs columns, and sample range.",
                        getattr(stmt, "location", None),
                        getattr(stmt, "index", None),
                    )
                )
    return issues


def _mode_sections(likelihood, point, lower, upper, priors, names):
    """Evaluate one coordinate at a time, holding every other estimate fixed.

    Use 21 points in original parameter units. Clip symmetric neighborhoods
    to support, allowing a one-sided section at a constrained ML optimum.
    Record invalid solves instead of displaying a misleading finite density.
    """
    from ._ordered_posterior import _log_prior
    from .klein import BlanchardKahnError, KleinResidualError

    rows = []
    for j, name in enumerate(names):
        center = point[j]
        radius = abs(center) * .5
        if radius == 0.:
            radius = (priors[j]["std"] if priors else (upper[j] - lower[j]) / 4.)
        left = min(radius, center - lower[j])
        right = min(radius, upper[j] - center)
        if min(left, right) > 0.:
            left = right = min(left, right)
        grid = np.unique(np.r_[np.linspace(center-left, center, 11),
                               np.linspace(center, center+right, 11)])
        for value in grid:
            trial = point.copy()
            trial[j] = value
            ll = lp = math.nan
            status = "ok"
            if priors and not lower[j] < value < upper[j]:
                status = "support boundary"
            elif not lower[j] <= value <= upper[j]:
                status = "outside bounds"
            if status == "ok":
                try:
                    with np.errstate(divide="raise", invalid="raise", over="raise"):
                        lp = _log_prior(priors, trial) if priors else 0.
                        ll = float(likelihood(trial)[0].sum())
                except (BlanchardKahnError, KleinResidualError, ValueError,
                        np.linalg.LinAlgError, ArithmeticError) as exc:
                    status = type(exc).__name__
            rows.append((name, float(value), value == center, ll, lp, ll + lp, status))
    return pd.DataFrame(rows, columns=[
        "parameter", "value", "at_estimate", "log_likelihood",
        "log_prior", "log_joint", "status",
    ]).set_index(["parameter", "value"])


def _apply_estimation_to_model(model: Any, est_result: OrderedLikelihoodResult) -> Any:
    """Return an updated solved `LinearModel` carrying fitted parameters, shock_cov, and metadata."""
    fitted = getattr(est_result, "_fitted_model", None)
    if fitted is None:
        return model
    updated = replace(
        fitted,
        _varobs=getattr(model, "_varobs", None),
        _estimated_params=getattr(model, "_estimated_params", None),
        _mod_options=getattr(model, "_mod_options", None),
    )
    for attr in (
        "_dag",
        "_compiled",
        "_steady_state_model_fn",
        "_mod_source_text",
        "_mod_base_dir",
        "_ordered_inspection",
        "_resolve_states_cache",
        "_allow_singular",
        "_qz_criterium",
    ):
        val = getattr(fitted, attr, None)
        if val is None:
            val = getattr(model, attr, None)
        if val is not None:
            try:
                object.__setattr__(updated, attr, val)
            except Exception:
                pass
    return updated


def _resolved_specs_for_model(model: Any) -> Any:
    """Merge `estimated_params` with `estimated_params_init` (incl. `use_calibration`) & `bounds`."""
    specs = model._estimated_params
    dag = getattr(model, "_dag", None)
    src = getattr(model, "_mod_source_text", None) or (getattr(dag, "_mod_source_text", None) if dag is not None else None)
    init_map: dict = {}
    bounds_map: dict = {}
    use_cal = False
    if src:
        init_map = parse_estimated_params_init(
            src, shocks=model.shocks, varobs=getattr(model, "_varobs", None) or (dag.varobs if dag is not None else None),
        )
        bounds_map = parse_estimated_params_bounds(
            src, shocks=model.shocks, varobs=getattr(model, "_varobs", None) or (dag.varobs if dag is not None else None),
        )
        use_cal = _has_use_calibration(src)
    elif dag is not None:
        init_map = dict(getattr(dag, "estimated_params_init", None) or {})
        bounds_map = dict(getattr(dag, "estimated_params_bounds", None) or {})

    if not init_map and not bounds_map and not use_cal:
        return specs

    return _merge_estimated_params_overrides(
        specs,
        init_map,
        bounds_map,
        use_calibration=use_cal,
        calibration=dict(getattr(model, "_params", None) or {}),
        shock_cov=getattr(model, "_shock_cov", None),
        shocks=model.shocks,
    )


def _estimate_single(model, frame, options, sources, fingerprint):
    """Solve and filter the declared equations at every structural trial for one estimation command."""
    import scipy
    from scipy.optimize import minimize

    from ._gradients import _propagate_dependent_params, log_posterior_and_gradient
    from ._ordered_inference import _observation_system
    from ._ordered_mode import (
        _load_mode_file,
        _optimize_mode_1,
        _optimize_mode_3,
        _optimize_mode_6,
        _parse_optim_options,
        _score_slices,
    )
    from ._ordered_posterior import (
        _curvature,
        _fallback_proposal_curvature,
        _log_prior,
        _posterior_inputs,
    )
    from ._ordered_unit_roots import _build_diffuse_dsge_ssm
    from .build import SteadyStateError
    from .dynare import _residual_at, _resolve_dynare_model, _resolve_states
    from .estimate import _stationary_init
    from .klein import BlanchardKahnError, KleinResidualError

    specs = _resolved_specs_for_model(model)
    names = list(specs.names())
    initial = np.array([s.start for s in specs], dtype=float)

    loaded_hh: np.ndarray | None = None
    if options.get("mode_file"):
        base_dir = getattr(model, "_mod_base_dir", None)
        xp_loaded, hh_loaded, mf_path = _load_mode_file(
            options["mode_file"],
            names,
            base_dir=base_dir,
            data_root=options.get("_data_root"),
        )
        initial = xp_loaded
        loaded_hh = hh_loaded
        sources = {**dict(sources), str(mf_path): sha256(mf_path.read_bytes()).hexdigest()}

    has_priors = all(s.prior is not None for s in specs)
    use_posterior = bool(options["cova_compute"] == 1 or (has_priors and (options.get("mh_replic") or options["mode_compute"] in (4, 6))))
    if use_posterior and has_priors:
        specs_with_init = replace(
            specs,
            specs=tuple(
                replace(s, init=float(initial[i])) for i, s in enumerate(specs)
            ),
        )
        priors = _posterior_inputs(specs_with_init)
    else:
        priors = []

    if priors:
        lower = np.array([p["lb"] for p in priors])
        upper = np.array([p["ub"] for p in priors])
        prior_std = np.array([
            p["std"] if math.isfinite(p["std"]) and p["std"] > 0 else (abs(p["mean"]) if p["mean"] != 0 else 0.2)
            for p in priors
        ])
    else:
        lower = np.array([s.lb for s in specs])
        upper = np.array([s.ub for s in specs])
        prior_std = np.where(np.isfinite(upper - lower), (upper - lower) * 0.1, 0.2)

    burn = int(options["presample"])
    prefilter = bool(options.get("prefilter", False))
    y_raw = frame.to_numpy(dtype=float)
    sample_means = y_raw.mean(axis=0) if prefilter else None
    y = (y_raw - sample_means[None, :]) if sample_means is not None else y_raw

    obs_names = list(frame.columns)
    shock_names = list(model.shocks)
    dag = getattr(model, "_dag", None)
    base_params = dict(getattr(model, "_params", None) or {})
    param_assignments = getattr(dag, "param_assignments", None) if dag is not None else None
    base_cov = _fixed_covariance(model)

    eff_lik_init = 3 if options.get("diffuse_filter") else int(options.get("lik_init", 1))
    harvey_kappa = float(options.get("harvey_scale_factor", 1e7))
    allow_unit_root = eff_lik_init in (2, 3)

    score_rank = None
    sensitivity = None
    calls = 0
    is_linear_dag = bool(dag.is_linear) if dag is not None else False
    nonlinear_levels = not options.get("loglinear") and not is_linear_dag
    # Tight steady-state residual tolerance ensures small parameter steps in
    # finite-difference Hessians and Nelder-Mead never reuse a stale steady state.
    solve_tol = 1e-13

    initial_ss = (
        {str(k): float(v) for k, v in model.steady_state.items()}
        if getattr(model, "steady_state", None) is not None
        else None
    )
    last_valid_ss: list[dict[str, float] | None] = [
        dict(initial_ss) if (initial_ss is not None and not is_linear_dag) else None
    ]
    freeze_warm_ss = [False]
    state_set = _resolve_states(model)

    def system(point):
        params: dict[str, float] = {}
        se_shocks: dict[str, float] = {}
        corr_shocks: dict[tuple[str, str], float] = {}
        me_obs: dict[str, float] = {}
        corr_obs: dict[tuple[str, str], float] = {}

        for spec, value in zip(specs, point):
            fv = float(value)
            if spec.kind == "param":
                params[spec.target[0]] = fv
            elif spec.kind == "stderr_shock":
                se_shocks[spec.target[0]] = fv
            elif spec.kind == "corr_shock":
                corr_shocks[(spec.target[0], spec.target[1])] = fv
            elif spec.kind == "stderr_obs":
                me_obs[spec.target[0]] = fv
            elif spec.kind == "corr_obs":
                corr_obs[(spec.target[0], spec.target[1])] = fv
            else:
                raise ValueError(f"unsupported estimated parameter {spec.name}")

        eff_params = _propagate_dependent_params(
            base_params, params, param_assignments, pinned=set(params.keys()),
        )
        # Re-evaluate base shock covariance if shocks; block references dependent parameters
        curr_base_cov = (
            _fixed_covariance(model, eff_params)
            if (params and dag is not None and any(
                expr.parameters()
                for d_kind in ("stderrs", "variances", "covariances", "correlations")
                for expr in dag.shocks_config.get(d_kind, {}).values()
            ))
            else base_cov
        )
        covariance = _build_covariance_with_overrides(
            curr_base_cov, shock_names, se_shocks, corr_shocks,
        )

        need_resolve = bool(params) or eff_params != base_params
        if need_resolve:
            seed_ss = None if is_linear_dag else last_valid_ss[0]
            try:
                solved = _resolve_dynare_model(
                    model,
                    eff_params,
                    states=state_set,
                    shock_cov=covariance,
                    previous_ss=seed_ss,
                    tol=solve_tol,
                    allow_singular=True if allow_unit_root else None,
                )
            except SteadyStateError:
                if seed_ss is not None and seed_ss != initial_ss:
                    solved = _resolve_dynare_model(
                        model,
                        eff_params,
                        states=state_set,
                        shock_cov=covariance,
                        previous_ss=initial_ss,
                        tol=solve_tol,
                        allow_singular=True if allow_unit_root else None,
                    )
                else:
                    raise
            if not is_linear_dag and not freeze_warm_ss[0] and getattr(solved, "steady_state", None) is not None:
                ss_vals = solved.steady_state
                if np.all(np.isfinite(np.asarray(ss_vals, dtype=float))):
                    last_valid_ss[0] = {str(k): float(v) for k, v in ss_vals.items()}
        else:
            solved = model

        ssm_orig = _observation_system(solved, obs_names, covariance, options, me_obs or None)
        if corr_obs:
            base_H = np.diag([float(me_obs.get(o, 0.0)) ** 2 for o in obs_names])
            ssm_orig.H = _build_covariance_with_overrides(base_H, obs_names, me_obs, corr_obs)

        if eff_lik_init == 1:
            a0, P0 = _stationary_init(ssm_orig)
            if a0 is None or P0 is None:
                raise ValueError("lik_init=1 requires a stationary transition and finite covariance")
            return solved, ssm_orig, a0, P0

        ssm_hat, diff_states, _ = _build_diffuse_dsge_ssm(
            ssm_orig,
            lik_init=eff_lik_init,
            harvey_scale_factor=harvey_kappa,
            diffuse_filter=bool(options.get("diffuse_filter")),
        )
        ssm_hat._orig_ssm = ssm_orig
        ssm_hat._diffuse_states = diff_states
        return solved, ssm_hat, ssm_hat._a0, ssm_hat._P0

    def likelihood(point, *, proposal=False):
        nonlocal calls
        calls += 1
        _, ssm_curr, a0, P0 = system(point)
        diff_states = getattr(ssm_curr, "_diffuse_states", None)
        if proposal and not diff_states:
            from ._ordered_sampling import _proposal_scores
            return _proposal_scores(ssm_curr, y, a0, P0)[burn:]
        scores_all, forecasts_centered, out = _filter(
            ssm_curr, y, a0, P0, diffuse_states=diff_states,
        )
        if proposal:
            return scores_all[burn:]
        forecasts_out = (
            forecasts_centered + sample_means[None, :]
            if sample_means is not None
            else forecasts_centered
        )
        return scores_all[burn:], forecasts_out, out["F"], ssm_curr, out["a_pred"][-1], out["P_pred"][-1]

    def objective(point):
        if priors and (np.any(point <= lower) or np.any(point >= upper)):
            return math.inf
        lp = _log_prior(priors, point) if priors else 0.
        if not math.isfinite(lp):
            raise RuntimeError("nonfinite log prior inside its support")
        return -float(likelihood(point)[0].sum()) - lp

    initial_lp = _log_prior(priors, initial) if priors else 0.
    if not math.isfinite(initial_lp):
        raise ValueError("nonfinite log prior at initial values")
    scores, forecasts, covariances, ssm, mean, prior_cov = likelihood(initial)
    initial_ll = float(scores.sum())

    mc = int(options["mode_compute"])
    optimized = mc in (1, 3, 4, 5, 6, 8)
    sampling = bool(options["mh_replic"])
    point = initial.copy()
    optimizer = None
    rejected = 0
    best = math.inf
    log = logging.getLogger(__name__)

    def evaluate(trial):
        nonlocal rejected, best
        if (not np.isfinite(trial).all() or np.any(trial < lower) or np.any(trial > upper)
                or (priors and (np.any(trial == lower) or np.any(trial == upper)))):
            rejected += 1
            return math.inf, None
        try:
            lp = _log_prior(priors, trial) if priors else 0.
            sample = likelihood(trial)[0]
            cost = -float(sample.sum()) - lp
        except (BlanchardKahnError, KleinResidualError, SteadyStateError, ValueError,
                np.linalg.LinAlgError, ArithmeticError):
            cost = math.inf
        if not math.isfinite(cost):
            rejected += 1
            return math.inf, None
        if not options.get("silent_optimizer") and cost < best:
            best = cost
            log.info("mode_compute=%s evaluation=%d objective=%.12g",
                     mc, calls, best)
        return cost, sample

    # Analytical cost & gradient closure for mode_compute in (1, 3) and NUTS sampler
    priors_by_name = {nm: p for nm, p in zip(names, priors)} if priors else {}

    def _analytic_log_joint_and_grad(trial: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal calls
        calls += 1
        return log_posterior_and_gradient(
            trial,
            names,
            model,
            y,
            obs_names,
            priors_by_name,
            presample=burn,
            lik_init=eff_lik_init,
            loglinear=bool(options.get("loglinear")),
            prefilter=prefilter,
            harvey_scale_factor=harvey_kappa,
            diffuse_filter=bool(options.get("diffuse_filter")),
        )

    def _analytic_cost_and_grad(trial: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal rejected, best
        if (not np.isfinite(trial).all() or np.any(trial < lower) or np.any(trial > upper)
                or (priors and (np.any(trial == lower) or np.any(trial == upper)))):
            rejected += 1
            return math.inf, np.zeros_like(trial)
        val, grad = _analytic_log_joint_and_grad(trial)
        if not math.isfinite(val) or not np.all(np.isfinite(grad)):
            rejected += 1
            return math.inf, np.zeros_like(trial)
        cost = float(-val)
        if not options.get("silent_optimizer") and cost < best:
            best = cost
            log.info("mode_compute=%s evaluation=%d objective=%.12g", mc, calls, best)
        return cost, -np.asarray(grad, dtype=float)

    optim_opts = _parse_optim_options(options.get("optim"))

    if mc == 1:
        fit = _optimize_mode_1(
            evaluate, initial, prior_std, lower, upper,
            open_bounds=bool(priors), cost_and_grad=_analytic_cost_and_grad, optim_opts=optim_opts,
        )
        optimizer = "scipy.optimize.L-BFGS-B (analytical score)"
    elif mc == 3:
        fit = _optimize_mode_3(
            evaluate, initial, prior_std, lower, upper,
            open_bounds=bool(priors), cost_and_grad=_analytic_cost_and_grad, optim_opts=optim_opts,
        )
        optimizer = "scipy.optimize.BFGS (analytical score)"
    elif mc == 4:
        from .mode import find_mode

        fit = find_mode(lambda z: evaluate(initial + prior_std * z)[0],
                        np.zeros_like(initial), method="csminwel", tol=1e-13, grad_tol=1e-5)
        fit.x = initial + prior_std * fit.x
        optimizer = "puremacro.csminwel (prior-scaled)"
    elif mc == 5:
        scales = prior_std if priors else (upper - lower) * .1
        fit = _score_slices(evaluate, initial, scales, lower, upper)
        optimizer = "puremacro.score_slices (date scores and csminwel)"
    elif mc == 6:
        fit = _optimize_mode_6(
            evaluate, initial, prior_std, lower, upper,
            seed=int(options.get("seed", 0)),
            open_bounds=bool(priors), cost_and_grad=_analytic_cost_and_grad, optim_opts=optim_opts,
        )
        optimizer = "puremacro.gmhmaxlik (adaptive Monte-Carlo)"
    elif mc == 8:
        optimizer = "scipy.optimize.Nelder-Mead"
        step = .1 * prior_std if priors else (upper - lower) * .05
        forward = initial + step < upper if priors else initial + step <= upper
        simplex = initial + np.diag(np.where(forward, step, -step))
        fit = minimize(
            lambda trial: evaluate(trial)[0], initial, method="Nelder-Mead",
            bounds=list(zip(lower, upper)),
            options={"xatol": 1e-8, "fatol": 1e-9, "maxiter": max(1000, 500 * len(specs)),
                     "initial_simplex": np.vstack([initial, simplex])},
        )

    if optimized:
        if not fit.success or not np.isfinite(fit.fun) or fit.fun > -initial_ll - initial_lp + 1e-8:
            target = "posterior mode" if priors else "bounded maximum likelihood"
            raise RuntimeError(f"{target} failed: {fit.message}")
        point = np.asarray(fit.x, dtype=float)
        scores, forecasts, covariances, ssm, mean, prior_cov = likelihood(point)
        sensitivities = []
        for j, name in enumerate(names):
            step_j = min(1e-5 * max(1., abs(point[j])), .01 * (upper[j] - lower[j]))
            if priors:
                step_j = min(step_j, 1e-4 * prior_std[j],
                             .01 * (point[j] - lower[j]), .01 * (upper[j] - point[j]))
            values = []
            neighbors = []
            for sign in (-1, 1):
                trial = point.copy()
                trial[j] = np.clip(point[j] + sign * step_j, lower[j], upper[j])
                if trial[j] != point[j]:
                    nearby = likelihood(trial)[0]
                    lp = _log_prior(priors, trial) if priors else 0.
                    values.append(-float(nearby.sum()) - lp)
                    neighbors.append((trial[j], nearby))
                else:
                    neighbors.append((point[j], scores))
            opt_tol = 1e-5 if mc == 6 else 1e-7
            if not values or min(values) < fit.fun - opt_tol:
                target = "posterior" if priors else "likelihood"
                raise RuntimeError(f"unresolved local {target} optimum for {name}")
            if not priors and all(value == fit.fun for value in values):
                raise RuntimeError(f"flat likelihood in {name}. Check identification.")
            (lo, left), (hi, right) = neighbors
            sensitivities.append((right - left) / (hi - lo))

        derivatives = np.column_stack(sensitivities)
        from ._ordered_sampling import _sensitivity_screen
        sensitivity = _sensitivity_screen(derivatives, 1e-6)
        score_rank = sensitivity["rank"]
        if sensitivity["status"] == "weak":
            warnings.warn("Weak local identification. Date-score sensitivities are nearly "
                          "collinear.", UserWarning, stacklevel=2)
        if score_rank < len(specs):
            warnings.warn(
                f"Rank-deficient date-score sensitivities ({score_rank}/{len(specs)}). "
                "Check parameter aliases and identification before interpreting estimates.",
                UserWarning, stacklevel=2,
            )

    parameters = pd.DataFrame(dict(initial=initial, lower=lower, upper=upper, estimate=point,
                                   at_bound=(point == lower) | (point == upper)),
                              index=pd.Index(names, name="parameter"))
    extra: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    if optimized:
        diagnostics["optimizer_rejections"] = rejected
        if mc == 5:
            diagnostics.update(optimizer_sweeps=fit.nit, projected_gradient=fit.projected_gradient)

    fitted_solved = system(point)[0]
    if not is_linear_dag and getattr(fitted_solved, "steady_state", None) is not None:
        last_valid_ss[0] = {str(k): float(v) for k, v in fitted_solved.steady_state.items()}
    freeze_warm_ss[0] = True
    if nonlinear_levels:
        steady = fitted_solved.steady_state.to_dict()
        residual = _residual_at(fitted_solved, fitted_solved._params, steady)
        if not math.isfinite(residual) or residual > 1e-8:
            raise ValueError("unverified steady state at the fitted parameters")
        diagnostics.update(linearization_point=steady, steady_state_residual=residual)

    restrictions = []
    if sensitivity and sensitivity["status"] != "full_local_rank":
        restrictions.append("Date-score sensitivities are " + sensitivity["status"].replace("_", " "))
    if priors:
        lp = _log_prior(priors, point)
        joint = float(scores.sum()) + lp
        distance = np.minimum(point - lower, upper - point)
        strict_laplace_8 = (
            mc == 8
            and is_linear_dag
            and not sampling
            and eff_lik_init == 1
            and not options.get("mode_file")
            and not prefilter
            and not any(s.kind.startswith("corr_") for s in specs)
        )
        allow_fallback_curv = bool(
            (mc in (0, 6))
            or (loaded_hh is not None and options["cova_compute"] == 0)
            or (sampling and (mc in (0, 1, 3, 6) or (options.get("posterior_sampling_method") or options.get("sampler")) in ("nuts", "hmc", "smc")))
        )
        if loaded_hh is not None and options["cova_compute"] == 0:
            extra, curvature_info = _fallback_proposal_curvature(
                objective, point, prior_std, distance, joint, names, loaded_hh=loaded_hh,
            )
        else:
            try:
                extra, curvature_info = _curvature(
                    objective, point, prior_std, distance, joint, names,
                    sampling=sampling,
                    local_steps=any(math.isinf(p["std"]) for p in priors),
                    strict_clearance=strict_laplace_8,
                )
            except RuntimeError:
                if not allow_fallback_curv:
                    raise
                extra, curvature_info = _fallback_proposal_curvature(
                    objective, point, prior_std, distance, joint, names, loaded_hh=loaded_hh,
                )
                restrictions.append("Local curvature regularized at non-stationary or boundary point")
        freeze_warm_ss[0] = False

        diagnostics.update(curvature_info)
        extra.update(initial_log_prior=initial_lp, log_prior=lp)
        parameters["prior"] = [p["dist"] for p in priors]
        parameters["prior_mean"] = [p["mean"] for p in priors]
        parameters["prior_sd"] = [p["std"] for p in priors]
        if any(p.get("boundary_pole") for p in priors):
            extra["laplace_log_marginal_likelihood"] = None
            diagnostics["boundary_pole"] = True
            from .priors import _beta_ab, _weibull_shape_scale
            poles = {}
            for name, prior in zip(names, priors):
                if prior.get("boundary_pole"):
                    dist_p = prior["dist"]
                    shift_p = float(prior.get("shift") or 0.0)
                    scale_p = float(prior.get("scale") or 1.0)
                    if dist_p == "beta":
                        shapes = _beta_ab((prior["mean"] - shift_p) / scale_p, prior["std"] / scale_p)
                        poles[name] = [i for i, shape in enumerate(shapes) if shape <= 1]
                    elif dist_p == "gamma":
                        poles[name] = [0]
                    elif dist_p == "weibull":
                        poles[name] = [0]
            diagnostics["boundary_poles"] = poles
            restrictions.append("Unbounded beta prior for " + ", ".join(poles)
                                + ". Local mode only, boundary exploration unverified")
            warnings.warn("Beta prior has a boundary pole. The stationary point is local only. "
                          "Laplace evidence withheld.", UserWarning, stacklevel=2)
        if restrictions:
            extra["laplace_log_marginal_likelihood"] = None
            diagnostics["approximation"] = "Local covariance only. " + ". ".join(restrictions) + "."
        parameters["local_sd"] = np.sqrt(np.diag(extra["local_covariance"]))

    if options.get("mode_check"):
        extra["mode_check"] = _mode_sections(likelihood, point, lower, upper, priors, names)

    if sampling:
        from ._ordered_sampling import _check_proposal_filter, _sample_chains

        has_diffuse = bool(getattr(ssm, "_diffuse_states", None))
        accelerated = (
            False
            if has_diffuse
            else _check_proposal_filter(
                options["mh_replic"] * options["mh_nblocks"] * len(y),
                scores, lambda: likelihood(point, proposal=True),
            )
        )
        invalid = outside = 0

        def log_likelihood_draw(trial):
            nonlocal invalid, outside
            if np.any(trial <= lower) or np.any(trial >= upper) or not np.isfinite(trial).all():
                outside += 1
                return -math.inf
            try:
                trial_scores = likelihood(trial, proposal=True) if accelerated else likelihood(trial)[0]
                value = float(trial_scores.sum())
                if math.isfinite(value):
                    return value
            except (BlanchardKahnError, KleinResidualError, SteadyStateError, ValueError,
                    np.linalg.LinAlgError, ArithmeticError):
                pass
            invalid += 1
            return -math.inf

        def log_density(trial):
            nonlocal outside
            if np.any(trial <= lower) or np.any(trial >= upper) or not np.isfinite(trial).all():
                outside += 1
                return -math.inf
            lp = _log_prior(priors, trial)
            if not math.isfinite(lp):
                return -math.inf
            ll_v = log_likelihood_draw(trial)
            return (lp + ll_v) if math.isfinite(ll_v) else -math.inf

        jscales = specs.jscale_vector(names)
        cov_for_sampler = extra["local_covariance"].to_numpy()
        if np.any(jscales != 1.0):
            cov_for_sampler = cov_for_sampler * np.outer(jscales, jscales)

        sample_out = _sample_chains(
            log_density,
            point,
            cov_for_sampler,
            names,
            options,
            priors=priors,
            log_likelihood_only=log_likelihood_draw,
            grad_log_joint=_analytic_log_joint_and_grad,
        )
        sampler_label = sample_out.pop("_sampler_label", "independent random-walk Metropolis chains")
        smc_mdd = sample_out.pop("_smc_mdd", None)
        smc_mdd_se = sample_out.pop("_smc_mdd_se", None)
        extra.update(sample_out)
        diagnostics.update(
            sampler=sampler_label,
            proposal_filter="scores only" if accelerated else "full",
            invalid_evaluations=invalid,
            outside_support=outside,
            rng="NumPy SeedSequence + PCG64",
        )
        if smc_mdd is not None:
            diagnostics["smc_log_marginal_likelihood"] = smc_mdd
            diagnostics["smc_mdd_se"] = smc_mdd_se

    if priors:
        from ._ordered_sampling import _convergence
        diagnostics["convergence"] = _convergence(
            extra.get("posterior_summary", pd.DataFrame()),
            extra.get("chain_diagnostics", pd.DataFrame()), restrictions,
        )
    if options.get("smoother") or options.get("filtered_vars") or options.get("forecast"):
        from ._ordered_inference import _inference

        draws = extra.get("posterior_draws")
        extra.update(_inference(model, system, frame, point, draws, options))
        diagnostics.update(
            path_parameters=("retained draws" if sampling else "posterior mode" if priors
                             else "maximum likelihood" if optimized else "initial values"),
            path_draws=len(draws) if sampling else 0,
            filtered_index="forecast origin",
            forecast_origin=str(frame.index[-1]),
            forecast_conditions="fitted terminal state, future innovations only within each parameter vector",
        )

    # Build fitted model calibrated to posterior mean (if sampled) or mode/MLE for downstream commands
    downstream_point = (
        extra["posterior_summary"]["mean"].to_numpy(dtype=float)
        if (sampling and "posterior_summary" in extra and not extra["posterior_summary"].empty)
        else point
    )
    try:
        downstream_model = system(downstream_point)[0]
    except Exception:
        downstream_model = fitted_solved

    # Terminal filter state for score_holdout: use unrotated ssm_orig + rotated terminal state
    holdout_ssm = getattr(ssm, "_orig_ssm", ssm)
    result_cls = OrderedPosteriorResult if priors else OrderedLikelihoodResult
    out_res = result_cls(
        parameters=parameters,
        observations=frame,
        forecast_covariance=_covariance_table(frame, covariances),
        _filter_state=_FilterState(
            holdout_ssm,
            mean.copy(),
            prior_cov.copy(),
            frame.index.copy(deep=True),
            tuple(frame.columns),
            fingerprint,
            bool(options.get("loglinear")),
            bool(options.get("logdata")),
            sample_means.copy() if sample_means is not None else None,
        ),
        forecasts=pd.DataFrame(forecasts, index=frame.index, columns=frame.columns),
        log_scores=pd.Series(scores, index=frame.index[burn:], name="log_score"),
        initial_log_likelihood=initial_ll,
        optimized=optimized,
        evaluations=calls,
        metadata=dict(
            options={k: v for k, v in options.items() if not str(k).startswith("_")},
            source_hashes=dict(sources),
            input_fingerprint=fingerprint,
            first_observation=str(frame.index[0]),
            first_scored=str(frame.index[burn]),
            last_observation=str(frame.index[-1]),
            observables=list(frame.columns),
            optimizer=optimizer,
            linearization="loglinear" if options.get("loglinear") else "first-order levels",
            observation_units="natural logs" if options.get("loglinear") else "model units",
            identification="untested",
            score_rank=score_rank,
            score_sensitivity=sensitivity,
            fitted_parameters=dict(getattr(downstream_model, "_params", None) or {}),
            scipy=scipy.__version__,
            numpy=np.__version__,
            **diagnostics,
        ),
        **extra,
    )
    object.__setattr__(out_res, "_fitted_model", downstream_model)
    return out_res


def _estimate(
    dag: Any,
    statements: Any = None,
    options: dict | None = None,
    sources: dict | None = None,
    fingerprint: str = "",
    *,
    path: Path | None = None,
    data: Any = None,
    defines: Mapping[str, Any] | None = None,
    option_state: dict[str, Any] | None = None,
) -> OrderedLikelihoodResult | OrderedPosteriorResult:
    """Execute ordered estimation command(s).

    Supports both:
    1. Legacy 5-arg call:
       ``_estimate(model, frame, options, sources, fingerprint)``
    2. Stage-2 Contract C2 sequential call:
       ``_estimate(dag, statements, *, path=None, data=None, defines=None, option_state=None)``
    """
    if isinstance(statements, pd.DataFrame) and options is not None:
        res = _estimate_single(dag, statements, options, sources or {}, fingerprint)
        return replace(res, step_results=(res,))

    import inspect as _inspect
    from ._ordered_datafile import _read_estimation_data
    from .dynare import _resolve_parsed_dag_model
    from .inspection import _ORDERED_OPTIONS

    stmt_list = list(statements or ())
    est_stmts = [
        s for s in stmt_list
        if getattr(s, "category", "") == "command" and getattr(s, "name", "") == "estimation"
    ]
    if not est_stmts:
        raise ValueError("_estimate requires at least one estimation statement")

    # Fast-path integration when invoked per-statement by `_execute_core` or `_execute_deterministic`
    # where `frame` has already been sliced by `_sample(...)` and `report.source_hashes` + `fingerprint` exist.
    _cf = _inspect.currentframe()
    caller_frame = _cf.f_back if _cf is not None else None
    caller_name = caller_frame.f_code.co_name if caller_frame is not None else ""
    if (
        len(est_stmts) == 1
        and isinstance(data, pd.DataFrame)
        and caller_frame is not None
        and caller_name in {"_execute_core", "_execute_deterministic"}
    ):
        clocs = caller_frame.f_locals
        pre_report = clocs.get("report")
        pre_fp = str(clocs.get("fingerprint") or "")
        pre_sources = dict(getattr(pre_report, "source_hashes", None) or {})
        pre_model = clocs.get("local") if caller_name == "_execute_deterministic" else clocs.get("model")
        prev_fitted = getattr(pre_report, "_last_fitted_model", None) if pre_report is not None else None
        curr_model = prev_fitted if prev_fitted is not None else pre_model
        if curr_model is not None:
            eff_opts = dict(_ORDERED_OPTIONS["estimation"])
            if option_state:
                eff_opts.update(option_state)
            stmt_opts = dict(getattr(est_stmts[0], "effective_options", None) or getattr(est_stmts[0], "options", {}) or {})
            eff_opts.update(stmt_opts)
            if eff_opts.get("mode_compute") is None and eff_opts.get("mh_replic") == 0:
                eff_opts["mode_compute"] = 5
            if path is not None:
                eff_opts.setdefault("_data_root", path.parent)
            step_res = _estimate_single(curr_model, data, eff_opts, pre_sources, pre_fp)
            updated_model = _apply_estimation_to_model(curr_model, step_res)
            prev_steps = tuple(getattr(pre_report, "_est_step_results", ()) or ())
            all_steps = (*prev_steps, step_res)
            if pre_report is not None:
                try:
                    object.__setattr__(pre_report, "_last_fitted_model", updated_model)
                    object.__setattr__(pre_report, "_est_step_results", all_steps)
                except Exception:
                    pass
            if caller_name == "_execute_deterministic":
                base_nl = clocs.get("base")
                pt_dict = clocs.get("point")
                scov = clocs.get("shock_cov")
                if base_nl is not None and isinstance(getattr(base_nl, "parameter_values", None), dict):
                    base_nl.parameter_values.update(getattr(updated_model, "_params", {}) or {})
                if isinstance(pt_dict, dict) and getattr(updated_model, "steady_state", None) is not None:
                    for k_ss, v_ss in updated_model.steady_state.items():
                        pt_dict[str(k_ss)] = float(v_ss)
                if isinstance(scov, np.ndarray) and getattr(updated_model, "_shock_cov", None) is not None:
                    upd_cov = np.asarray(updated_model._shock_cov, dtype=float)
                    if upd_cov.shape == scov.shape:
                        scov[:, :] = upd_cov
            final_one = replace(step_res, step_results=all_steps)
            object.__setattr__(final_one, "_fitted_model", updated_model)
            return final_one

    # Direct Contract C2 sequential execution over `statements`
    if hasattr(dag, "_dynare_equations"):
        curr_model = dag
        dag_obj = getattr(curr_model, "_dag", None)
    else:
        dag_obj = dag
        curr_model = _resolve_parsed_dag_model(dag_obj, {}, strict=False, allow_singular=True)
        object.__setattr__(curr_model, "_dag", dag_obj)
        if getattr(dag_obj, "varobs", None):
            object.__setattr__(curr_model, "_varobs", tuple(dag_obj.varobs))
        if getattr(dag_obj, "estimated_params", None):
            object.__setattr__(curr_model, "_estimated_params", dag_obj.estimated_params)
        if path is not None:
            object.__setattr__(curr_model, "_mod_base_dir", Path(path).parent)

    active_opts = dict(_ORDERED_OPTIONS["estimation"])
    if option_state:
        active_opts.update({k: v for k, v in option_state.items() if k in active_opts})

    step_results: list[OrderedLikelihoodResult] = []
    varobs = list(getattr(curr_model, "_varobs", None) or (dag_obj.varobs if dag_obj is not None else ()))

    for stmt in est_stmts:
        stmt_opts = dict(getattr(stmt, "effective_options", None) or getattr(stmt, "options", {}) or {})
        active_opts.update(stmt_opts)
        if active_opts.get("mode_compute") is None and active_opts.get("mh_replic") == 0:
            active_opts["mode_compute"] = 5
        raw_df, src_tag = _read_estimation_data(
            active_opts, mod_path=path, data=data, varobs=varobs,
        )
        sampled_df = _sample(raw_df, varobs, active_opts)
        payload = json.dumps(
            {"params": dict(getattr(curr_model, "_params", {}) or {}), "source": src_tag},
            sort_keys=True,
            default=float,
        ).encode()
        fp = sha256(
            payload + pd.util.hash_pandas_object(sampled_df, index=True).to_numpy().tobytes()
        ).hexdigest()
        src_hash = (
            sha256(Path(src_tag).read_bytes()).hexdigest()
            if Path(src_tag).is_file()
            else fp
        )
        run_opts = dict(active_opts)
        if path is not None:
            run_opts.setdefault("_data_root", Path(path).parent)
        step_res = _estimate_single(
            curr_model,
            sampled_df,
            run_opts,
            {src_tag: src_hash},
            fp,
        )
        step_results.append(step_res)
        curr_model = _apply_estimation_to_model(curr_model, step_res)

    final_res = replace(step_results[-1], step_results=tuple(step_results))
    object.__setattr__(final_res, "_fitted_model", curr_model)
    return final_res


def sw07_likelihood_program() -> str:
    """Construct a separate prior-free evaluation of the archived SW07 vector.

    The 40 linear equations and steady-state block come from the bundled
    Pfeifer model. This study declares 36 explicit initial values from the
    authors' mode file. It neither estimates a posterior nor replays the
    original Bayesian commands. Inspect the returned text before execution.
    Columns follow the seven native SW07 .mod names in varobs order.
    """
    from .smets_wouters import SHOCK_NAMES
    from .sw07_benchmark import _DYNARE_NAMES, _inputs

    # Verify the same authenticated source and mode as the two-solver benchmark.
    _, source, mode, _, _ = _inputs("authors")
    header, sep, body = source.partition("\nvar labobs")
    declarations, marker, model = body.partition("\nmodel(linear);")
    if not sep or not marker or declarations.count("cbeta=.9995;") != 1:
        raise ValueError("unexpected layout in the archived SW07 model")
    # Drop presentation metadata, and one undeclared, unused initial assignment.
    # The equations retain the #cbeta expression in terms of constebeta.
    declarations = re.sub(r"\$[^$]*\$|\(long_name\s*=\s*'[^']*'\)", "", declarations)
    declarations = declarations.replace("cbeta=.9995;", "")
    prefix = header + sep + declarations + marker + model.split("\nestimated_params;")[0]
    targets = "".join(
        ("stderr " if name in SHOCK_NAMES else "") + f"{name},{value:.17g};\n"
        for name, value in mode.items()
    )
    return (
        prefix + "\n// Separate likelihood evaluation at the archived posterior mode.\n"
        + "varobs " + " ".join(_DYNARE_NAMES) + ";\nestimated_params;\n" + targets
        + "end;\nestimation(order=1,mode_compute=0,lik_init=1,mh_replic=0,cova_compute=0);\n"
    )
