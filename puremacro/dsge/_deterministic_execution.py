"""Source-ordered deterministic experiments over the native model and solvers."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._parser import Parser, Tokenizer
from ._results import DynareCommandInvocation, DynareCommandResults
from .inspection import (
    _NEWS_SETUP, _NEWS_SOLVER, _ORDERED_OPTIONS, _OUTPUT_COMMANDS, _PF_COMMANDS,
    _STATIC_COMMANDS, _TEX_COMMANDS, _data_schema_error,
)
from .model import (
    NonlinearModel,
    _evaluate_assignments,
    _evaluate_covariance,
    _propagate_auxiliary_values,
    _read_inspected,
)


@dataclass(frozen=True)
class PerfectForesightSetup:
    """Resolved deterministic inputs at a particular setup command.

    Arrays are snapshots in declared variable/shock order. The terminal
    boundary is at ``periods + 1``. Later source declarations do not modify
    an existing setup; execute another setup (or ``simul``) to apply them.
    """
    periods: int
    variable_names: tuple[str, ...]
    shock_names: tuple[str, ...]
    y_init: np.ndarray
    y_end: np.ndarray
    exogenous_path: np.ndarray
    initial_path: np.ndarray
    parameters: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Describe the prepared horizon and declared array dimensions."""
        return (f"Perfect foresight setup: {self.periods} periods, "
                f"{len(self.variable_names)} endogenous variables, "
                f"{len(self.shock_names)} exogenous variables; terminal date {self.periods + 1}")

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of the resolved shock path with one-based dates."""
        return pd.DataFrame(self.exogenous_path.copy(),
                            index=pd.RangeIndex(1, self.periods + 1, name="t"),
                            columns=self.shock_names)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the resolved shock path as a DataFrame."""
        return self.to_frame()

    def to_markdown(self, **kwargs: Any) -> str:
        """Render the resolved shock path as a Markdown table."""
        from puremacro.reports import _df_to_markdown
        return _df_to_markdown(self.to_frame(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Render the resolved shock path as a LaTeX table."""
        from puremacro.reports import _df_to_latex
        return _df_to_latex(self.to_frame(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Render the resolved shock path as a Typst table."""
        from puremacro.reports import _df_to_typst
        return _df_to_typst(self.to_frame(), **kwargs)


def _block_parser(text: str, model: NonlinearModel, config: dict[str, Any]) -> Parser:
    parser = Parser(Tokenizer(text, strict=True).tokenize(), raw_text=text)
    parser.variables = list(model.variables)
    parser.shocks = list(model.shocks)
    parser.parameters = list(model.parameter_values)
    parser.param_values = dict(model.parameter_values)
    parser.shocks_config = deepcopy(config)
    return parser


def _execute_deterministic(model: Any, data: pd.DataFrame | None, sigma: Any,
                           report: Any) -> DynareCommandResults:
    from ._mod_execution import ModExecutionError, _selected_result
    from .perfect_foresight import solve_perfect_foresight

    if isinstance(model, NonlinearModel):
        base = model
    else:
        # A solved snapshot includes outputs of steady_state_model. Only its
        # independent inputs are legitimate overrides of the source program.
        computed = getattr(model._dag, "calibrated_parameters", ())
        original = getattr(model, "_ordered_inspection", None) or report
        base = _read_inspected(original, getattr(model, "_mod_base_dir", None), {
            key: value for key, value in model._params.items() if key not in computed
        })
        base = replace(base, source_hashes=report.source_hashes)
    base = replace(base, parameter_values=dict(base.parameter_values))
    records = [s for s in report.statements if s.category not in {
        "equation", "model-local", "comment", "macro directive", "empty statement"}]

    # Validate every supplied sample before the first numerical command.
    frames: dict[int, pd.DataFrame] = {}
    for statement in records:
        if statement.category != "command":
            continue
        if statement.name == "method_of_moments" and (data is not None or sigma is not None):
            raise ValueError("IRF matching reads the targets and shock scales from the file")
        if statement.name == "estimation":
            from ._ordered_datafile import _read_estimation_data
            from ._ordered_forecast import _sample
            if sigma is not None:
                raise ValueError("estimation takes shock variances from shocks and estimated_params, not sigma=")
            est_data = data
            if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
                est_data, _ = _read_estimation_data(
                    statement.effective_options,
                    mod_path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                    data=data,
                    varobs=base._dag.varobs,
                )
            frames[statement.index] = _sample(est_data, base._dag.varobs, statement.effective_options)
            continue
        if statement.name not in {"calib_smoother", "shock_decomposition"}:
            continue
        cur_data = data
        if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
            from ._ordered_datafile import _read_estimation_data
            cur_data, _ = _read_estimation_data(
                statement.effective_options,
                mod_path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                data=data,
                varobs=base._dag.varobs,
            )
        if not isinstance(cur_data, pd.DataFrame):
            raise ValueError(f"{statement.name} requires a data DataFrame")
        required = list(getattr(base._dag, "varobs", None) or [])
        error = _data_schema_error(cur_data, list(base.variables), required)
        if error:
            raise ValueError(error)
        options = statement.effective_options
        first = int(options["first_obs"]) - 1
        stop = None if options["nobs"] is None else first + int(options["nobs"])
        frame = cur_data.iloc[first:stop]
        if frame.empty or (stop is not None and stop > len(cur_data)):
            raise ValueError("Requested first_obs/nobs sample lies outside supplied data")
        frames[statement.index] = frame

    aux_info: dict[str, dict[str, Any]] = dict(getattr(base._dag, "auxiliary_variables", None) or {})
    initial = dict.fromkeys(base.variables + base.shocks, 0.0)
    terminal: dict[str, float] | None = None
    history: dict[str, float] = {}
    config: dict[str, Any] = {key: {} for key in ("stderrs", "variances", "covariances", "correlations", "anticipated")}
    # A caller-provided covariance takes precedence over the file. Continue
    # parsing every shocks block for dated paths and syntax validation.
    fixed_cov = model._shock_cov if getattr(model, "_shock_cov_overridden", False) else None

    def covariance() -> np.ndarray:
        if fixed_cov is not None:
            return np.array(fixed_cov, dtype=float, copy=True)
        return _evaluate_covariance(
            config, base.shocks, base.parameter_values, default=np.eye(len(base.shocks))
        )

    shock_cov = covariance()
    prepared: PerfectForesightSetup | None = None
    irf_studies = iter(report._irf_targets.studies) if getattr(report, "_irf_targets", None) else iter(())
    invocations: list[DynareCommandInvocation] = []
    aliases: dict[str, Any] = {}
    phase_started = False
    recalibrated_in_phase: set[str] = set()
    active_initval_defs: dict[str, Any] = {}
    active_endval_defs: dict[str, Any] = {}
    active_endval_indexed_zero: set[str] = set()
    active_histval_defs: dict[str, Any] = {}
    active_histval_indexed_zero: set[str] = set()
    active_shock_excerpts: list[str] = []
    revisions = []
    terminal_exogenous: list[float] = []
    has_initval = False
    has_steady = False

    def init_parameters() -> dict[str, float]:
        names = base._dag.evaluate_locals(base.parameter_values) if base._dag is not None else {}
        return {**names, **base.parameter_values}

    def results() -> DynareCommandResults:
        return DynareCommandResults(**aliases, histval=deepcopy(history) or None,
            endval=deepcopy(terminal), invocations=tuple(invocations),
            commands_executed=tuple(i.command for i in invocations if i.status == "success"))

    def snapshot() -> dict[str, Any]:
        return dict(parameters=dict(base.parameter_values), initial=dict(initial),
                    terminal=deepcopy(terminal), history=dict(history),
                    dated_shocks=deepcopy(config.get("anticipated", {})),
                    covariance=shock_cov.tolist(), source_hashes=report.source_hashes,
                    defines=dict(report.defines))

    def _apply_parameter_mutation(pname: str, p_expr: Any) -> float:
        nonlocal base, config, shock_cov, initial, terminal, history, has_steady
        new_params = dict(base.parameter_values)
        val = float(p_expr.eval({}, new_params))
        if not np.isfinite(val):
            raise ValueError(f"Nonfinite parameter assignment to {pname}")
        new_params[pname] = val
        recalibrated_in_phase.add(pname)
        param_ast_defs = dict(getattr(base._dag, "param_assignments", None) or {})
        param_ast_defs[pname] = p_expr
        changed = {pname}
        updated_deps: set[str] = set()
        for _ in range(len(param_ast_defs) + 1):
            progress = False
            for dep_name, dep_expr in param_ast_defs.items():
                if (
                    dep_name not in recalibrated_in_phase
                    and dep_name not in updated_deps
                    and (dep_expr.parameters() & changed)
                ):
                    dep_val = float(dep_expr.eval({}, new_params))
                    if not np.isfinite(dep_val):
                        raise ValueError(f"Nonfinite dependent parameter assignment to {dep_name}")
                    new_params[dep_name] = dep_val
                    changed.add(dep_name)
                    updated_deps.add(dep_name)
                    progress = True
            if not progress:
                break
        has_steady = False
        supplied_ss = None
        if base._dag is not None:
            base._dag.validate_overrides({pname: val})
            new_params, supplied_ss = base._dag.evaluate_calibration(new_params)
        new_guess = base._dag.evaluate_initval(new_params) if base._dag is not None else None
        new_dag = (
            replace(
                base._dag,
                parameter_values=dict(new_params),
                param_assignments=dict(param_ast_defs),
                steady_state=supplied_ss,
                guess=new_guess,
            )
            if base._dag is not None
            else None
        )
        base = replace(
            base,
            parameter_values=dict(new_params),
            steady_state=supplied_ss,
            guess=new_guess,
            _dag=new_dag,
            _compiled=None,
        )
        if active_shock_excerpts:
            re_config: dict[str, Any] = {
                key: {} for key in ("stderrs", "variances", "covariances", "correlations", "anticipated")
            }
            for shock_excerpt in active_shock_excerpts:
                s_parser = _block_parser(shock_excerpt, base, re_config)
                s_parser._parse_shocks_block()
                re_config = s_parser.shocks_config
            config = re_config
        shock_cov = covariance()
        base = replace(base, shock_cov=shock_cov.copy())
        initial = dict.fromkeys(base.variables + base.shocks, 0.0)
        if active_initval_defs:
            evaluated_init = _evaluate_assignments(
                active_initval_defs, init_parameters(), initial, auxiliary=aux_info
            )
            initial.update(evaluated_init)
            _propagate_auxiliary_values(initial, evaluated_init, aux_info, mode="all")
        if terminal is not None:
            terminal = dict(initial)
            if active_endval_defs:
                evaluated_end = _evaluate_assignments(
                    active_endval_defs, base.parameter_values, terminal, auxiliary=aux_info
                )
                terminal.update(evaluated_end)
                _propagate_auxiliary_values(
                    terminal,
                    evaluated_end,
                    aux_info,
                    mode="all",
                    indexed_zero=active_endval_indexed_zero,
                )
        if history and active_histval_defs:
            history = {}
            evaluated_hist = _evaluate_assignments(
                active_histval_defs, base.parameter_values, initial, auxiliary=aux_info
            )
            history.update(evaluated_hist)
            _propagate_auxiliary_values(
                history,
                evaluated_hist,
                aux_info,
                mode="histval",
                indexed_zero=active_histval_indexed_zero,
            )
        return val

    def static_equilibrium(values: dict[str, float], tolerance: float,
                           steady_opts: dict[str, Any] | None = None) -> dict[str, float]:
        # An analytical block supplies a domain-valid seed even without
        # initval. It does not replace the active exogenous context: after
        # endval the equations must still be solved and verified at that
        # experiment's permanent exogenous levels.
        guess = dict(values)
        if base.steady_state is not None:
            guess.update(base.steady_state)
        s_opts = steady_opts or {}
        h_steps = int(s_opts.get("homotopy_steps") or 1)
        maxit = int(s_opts.get("maxit") or 200)
        base_err: Exception | None = None
        try:
            if h_steps <= 1:
                return base.steady(exo_values=values, guess=guess, tol=tolerance)
        except Exception as exc_base:
            base_err = exc_base
        # Multi-method cascade fallback (hybr -> lm -> least_squares -> df-sane + homotopy)
        from ._steady_fsolve import solve_steady_cascade
        var_names = list(base.variables)
        exo_fixed = {s: float(values.get(s, 0.0)) for s in base.shocks}
        x0 = np.array([float(guess.get(v, 0.0)) for v in var_names], dtype=float)

        def _res_vec(x_arr: np.ndarray) -> np.ndarray:
            pt = {**exo_fixed, **dict(zip(var_names, map(float, x_arr)))}
            return np.asarray(base.static_residuals(pt), dtype=float)

        try:
            x_sol = solve_steady_cascade(
                _res_vec,
                x0,
                tol=tolerance,
                tolx=float(s_opts.get("tolx") or tolerance),
                maxit=maxit,
                homotopy_steps=h_steps,
            )
        except Exception:
            if base_err is not None:
                raise base_err
            raise
        solved_map = dict(values)
        solved_map.update(dict(zip(var_names, map(float, x_sol))))
        return solved_map

    def setup(options: dict[str, Any]) -> PerfectForesightSetup:
        nonlocal terminal
        horizon = int(options["periods"])
        if options.get("endval_steady"):
            values = dict(initial if terminal is None else terminal)
            values.update(static_equilibrium(values, float(options.get("tol", 1e-10))))
            terminal = values
        end = initial if terminal is None else terminal
        y_init = np.array([history.get(name, initial[name]) for name in base.variables])
        y_end = np.array([end[name] for name in base.variables])
        shocks = np.tile([end[name] for name in base.shocks], (horizon, 1))
        for name, declaration in config.get("anticipated", {}).items():
            if name not in base.shocks:
                raise ValueError(f"Dated shock {name!r} is not a compiled exogenous variable")
            for period, value in zip(declaration["periods"], declaration["values"]):
                if period > horizon:
                    raise ValueError(f"Shock {name} at period {period} exceeds setup horizon {horizon}")
                shocks[period - 1, base.shocks.index(name)] = value
        return PerfectForesightSetup(horizon, base.variables, base.shocks, y_init.copy(),
            y_end.copy(), np.asarray(shocks, dtype=float), np.tile(y_end, (horizon, 1)),
            dict(base.parameter_values))

    for statement in records:
        name = statement.name
        options = dict(statement.effective_options)
        current_result: Any = None
        if statement.category == "information update":
            from ._news import parse_news
            update = parse_news(_block_parser(statement.excerpt, base, {}))
            if update.date > 1:
                # A later calibration command cannot reprice an announcement.
                from ._ast import Const
                changes = tuple((key, t, op, Const(float(expr.eval({}, base.parameter_values))))
                                for key, t, op, expr in update.changes)
                revisions.append(update._replace(changes=changes))
                continue
            # Dynare treats numeric learnt_in=1 as an ordinary declaration.
            # Preserve earlier temporary shocks even if endval follows them.
            if update.permanent:
                terminal = dict(initial if terminal is None else terminal)
                for key, _, _, expression in update.changes:
                    terminal[key] = float(expression.eval({}, base.parameter_values))
            else:
                if update.overwrite:
                    config["anticipated"] = {}
                initial_parser = _block_parser("", base, config)
                for key, period, _, expression in update.changes:
                    value = float(expression.eval({}, base.parameter_values))
                    initial_parser._record_anticipated_shock(key, [period], [value])
                config = initial_parser.shocks_config
            continue
        if statement.category == "calibration assignment":
            if phase_started:
                parser = _block_parser(statement.excerpt, base, config)
                pname = str(parser._advance().value)
                parser._expect("ASSIGN")
                p_expr = parser.parse_expression()
                parser._expect("SEMI")
                _apply_parameter_mutation(pname, p_expr)
            continue
        if name in {"initval", "histval", "endval"}:
            parser = _block_parser(statement.excerpt, base, config)
            definitions = parser._parse_assignment_block(name)
            idx_zero = set(getattr(parser, "_indexed_zero_targets", set()))
            if name == "initval":
                has_initval = True
                has_steady = False
                active_initval_defs = dict(definitions)
                active_endval_defs = {}
                active_endval_indexed_zero = set()
                active_histval_defs = {}
                active_histval_indexed_zero = set()
                initial = dict.fromkeys(base.variables + base.shocks, 0.0)
                evaluated = _evaluate_assignments(definitions, init_parameters(), initial, auxiliary=aux_info)
                initial.update(evaluated)
                _propagate_auxiliary_values(initial, evaluated, aux_info, mode="all", indexed_zero=idx_zero)
                terminal = None
                history = {}
            elif name == "endval":
                active_endval_defs.update(definitions)
                active_endval_indexed_zero |= idx_zero
                terminal = dict(initial if terminal is None else terminal)
                evaluated = _evaluate_assignments(definitions, base.parameter_values, terminal, auxiliary=aux_info)
                terminal.update(evaluated)
                _propagate_auxiliary_values(terminal, evaluated, aux_info, mode="all", indexed_zero=idx_zero)
            else:
                active_histval_defs.update(definitions)
                active_histval_indexed_zero |= idx_zero
                evaluated = _evaluate_assignments(
                    definitions, base.parameter_values, {**initial, **history}, auxiliary=aux_info
                )
                history.update(evaluated)
                _propagate_auxiliary_values(history, evaluated, aux_info, mode="histval", indexed_zero=idx_zero)
            continue
        if name == "shocks":
            head = statement.excerpt.split(";", 1)[0]
            if "overwrite" in head:
                active_shock_excerpts = [statement.excerpt]
            else:
                active_shock_excerpts.append(statement.excerpt)
            parser = _block_parser(statement.excerpt, base, config)
            parser._parse_shocks_block()
            config = parser.shocks_config
            shock_cov = covariance()
            base = replace(base, shock_cov=shock_cov.copy())
            continue
        if statement.category != "command" or (
            name not in _ORDERED_OPTIONS and name not in _STATIC_COMMANDS and name != "set_param_value"
        ):
            continue

        phase_started = True
        recalibrated_in_phase = set()
        state = snapshot()
        if name == "method_of_moments":
            state["irf_study"] = sum(i.command == name for i in invocations) + 1
        active = initial if terminal is None else terminal
        point = active
        if (terminal is None and not has_initval and not has_steady and base.steady_state is not None):
            point = {**active, **base.steady_state}
        if name in _STATIC_COMMANDS - {"steady", "model_info"}:
            state["point"] = dict(point)
        if prepared is not None and name in {"perfect_foresight_solver", _NEWS_SOLVER}:
            state["prepared"] = dict(periods=prepared.periods, y_init=prepared.y_init.tolist(),
                y_end=prepared.y_end.tolist(), shocks=prepared.exogenous_path.tolist(),
                initial_path=prepared.initial_path.tolist(),
                parameters=dict(prepared.parameters))
        if statement.index in frames:
            state["data_hash"] = hashlib.sha256(pd.util.hash_pandas_object(
                frames[statement.index], index=True).to_numpy().tobytes()).hexdigest()
        state["sigma"] = sigma
        fingerprint = hashlib.sha256(json.dumps(state, sort_keys=True, default=float).encode()).hexdigest()
        common = dict(index=len(invocations), command=name, source=statement.location,
            requested_variables=statement.variables, explicit_options=deepcopy(statement.options),
            effective_options={**deepcopy(options), "input_state": deepcopy(state)},
            input_fingerprint=fingerprint)
        try:
            if name == "set_param_value":
                pname = str(statement.options["parameter"])
                param_expr: Any = getattr(statement, "_ast_expr", None)
                if param_expr is None:
                    sp_parser = _block_parser(statement.excerpt, base, config)
                    sp_parser._advance()  # set_param_value
                    sp_parser._expect("LPAREN")
                    sp_parser._expect("STRING")
                    sp_parser._expect("COMMA")
                    param_expr = sp_parser.parse_expression()
                val = _apply_parameter_mutation(pname, param_expr)
                common["effective_options"]["value"] = val
                current_result = {pname: val}
            elif name == "steady":
                solved_values = static_equilibrium(active, float(options.get("tol", 1e-10)), options)
                active.update(solved_values)
                has_steady = True
                current_result = pd.Series(solved_values, name="steady_state")
            elif name == "method_of_moments":
                from ._irf_matching import fit_irfs
                if any(active[shock] != 0 for shock in base.shocks):
                    raise ValueError("IRF matching requires zero exogenous reference values")
                local_base = replace(base, shock_cov=shock_cov.copy(),
                                     guess={v: point[v] for v in base.variables})
                current_result = fit_irfs(local_base, next(irf_studies), report.source_hashes, options)
                aliases[name] = current_result
            elif name == "model_info":
                from .structure import model_structure
                current_result = model_structure(base, static=bool(options.get("block_static")),
                                                 all_dates=bool(options.get("block_dynamic")))
            elif name in _STATIC_COMMANDS:
                from ._static_commands import evaluate_diagnostic
                # non_zero filters presentation only. Retain every equation.
                current_result = evaluate_diagnostic(name, base, point, {} if name == "resid" else options)
            elif name in _TEX_COMMANDS:
                from ._mod_latex import render

                current_result = render(name, base, invocations, options=options)
            elif name == "rplot":
                path = aliases["perfect_foresight"].path
                requested = list(statement.variables) or [
                    k for k in path if k not in base._dag.auxiliary_variables]
                current_result = path.loc[:, requested].copy()
            elif name in {"perfect_foresight_setup", _NEWS_SETUP}:
                prepared = setup(options)
                terminal_exogenous = [active[k] for k in base.shocks]
                current_result = deepcopy(prepared)
            elif name == _NEWS_SOLVER:
                from ._news import solve_news
                if prepared is None:
                    raise ValueError("missing conditional setup")
                current_result = solve_news(base, prepared, revisions, terminal_exogenous, options)
                terminal = current_result.terminal_levels.iloc[-1].to_dict()
                terminal.update(current_result.terminal_exogenous.iloc[-1].to_dict())
                aliases["perfect_foresight"] = deepcopy(current_result)
            elif name in {"perfect_foresight_solver", "simul"}:
                if name == "simul":
                    prepared = setup(options)
                if prepared is None:
                    raise ValueError("perfect_foresight_solver requires a preceding perfect_foresight_setup")
                if int(options["periods"]) != prepared.periods:
                    raise ValueError("Solver periods differ from setup; run perfect_foresight_setup again")
                solve_base = (
                    base
                    if prepared.parameters == base.parameter_values
                    else replace(
                        base,
                        parameter_values=dict(prepared.parameters),
                        _dag=(
                            replace(base._dag, parameter_values=dict(prepared.parameters))
                            if base._dag is not None
                            else None
                        ),
                        _compiled=None,
                    )
                )
                current_result = solve_perfect_foresight(solve_base, periods=prepared.periods,
                    y_init=prepared.y_init, y_end=prepared.y_end,
                    shocks=prepared.exogenous_path, initial_path=prepared.initial_path,
                    tol=float(options["tol"]), max_iter=int(options["maxit"]),
                    linear_solver=options["linear_solver"], mcp=bool(options["mcp"]))
                if not current_result.converged:
                    raise RuntimeError(f"Perfect foresight failed to converge (residual={current_result.residual_norm:g})")
                aliases["perfect_foresight"] = deepcopy(current_result)
                prepared = replace(prepared, initial_path=current_result.path.to_numpy(copy=True))
            elif (name == "stoch_simul" and options["order"] == 1 and options["periods"] == 0
                  and options["hp_filter"] is None):
                from ._ordered_unit_roots import _check_reference, ordered_first_order, ordered_solved_first_order
                from ._static_commands import transform_loglinear_model
                from .steady import StructuralSingularityError, _ALLOW_SINGULAR

                if any(active[shock] != 0 for shock in base.shocks):
                    raise ValueError("Stochastic commands require zero exogenous reference values; recenter shocks explicitly")
                reference = {v: point[v] for v in base.variables}
                spec = replace(base, steady_state=None, guess=reference, shock_cov=shock_cov.copy())
                analytical = base.steady_state if terminal is None and (has_steady or not has_initval) else None
                solve_kw: dict[str, Any] = {"order": 1}
                if options.get("qz_criterium") is not None:
                    solve_kw["qz_criterium"] = float(options["qz_criterium"])
                if options.get("loglinear") or "qz_criterium" in solve_kw:
                    normalized = False
                    try:
                        solved_m = spec.solve(**solve_kw)
                    except StructuralSingularityError:
                        if _ALLOW_SINGULAR.get() is False:
                            raise
                        ref_pt = spec.guess
                        if not spec._dag.is_linear:
                            _check_reference(spec, analytical)
                            ref_pt = analytical
                        solved_m = spec.solve(**solve_kw, steady_state=ref_pt)
                        normalized = True
                    if options.get("loglinear"):
                        solved_m = transform_loglinear_model(solved_m, requested_variables=statement.variables)
                        current_result = ordered_solved_first_order(
                            solved_m, options, sigma, normalized=normalized,
                            analytical=None, spec=None, variables=statement.variables,
                        )
                    else:
                        current_result = ordered_solved_first_order(
                            solved_m, options, sigma, normalized=normalized,
                            analytical=analytical, spec=spec, variables=statement.variables,
                        )
                else:
                    current_result = ordered_first_order(spec, options, sigma, analytical, variables=statement.variables)
                aliases["stoch_simul"] = deepcopy(current_result)
            else:
                if any(active[shock] != 0 for shock in base.shocks):
                    raise ValueError("Stochastic commands require zero exogenous reference values; recenter shocks explicitly")
                reference = {v: point[v] for v in base.variables}
                solve_kw = {"order": 1}
                if options.get("qz_criterium") is not None:
                    solve_kw["qz_criterium"] = float(options["qz_criterium"])
                local = replace(base, steady_state=None, guess=reference, shock_cov=shock_cov.copy()).solve(**solve_kw)
                if base._dag is not None and base._dag.varobs:
                    object.__setattr__(local, "_varobs", tuple(base._dag.varobs))
                if name == "estimation":
                    from ._ordered_estimation import _estimate
                    object.__setattr__(local, "_estimated_params", base._dag.estimated_params)
                    est_sig = inspect.signature(_estimate)
                    if "statements" in est_sig.parameters:
                        current_result = _estimate(
                            base._dag,
                            (statement,),
                            path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                            data=frames[statement.index],
                            defines=report.defines,
                            option_state=options,
                        )
                    else:
                        current_result = _estimate(local, frames[statement.index], options,
                                                   report.source_hashes, fingerprint)
                elif name == "osr":
                    from ._ordered_policy import optimize_rule

                    current_result, optimized = optimize_rule(local, base, report, options)
                    aliases["stoch_simul"] = optimized
                    common["effective_options"]["optimizer"] = "SLSQP" if options["opt_algo"] == 1 else "Nelder-Mead"
                elif name == "stoch_simul":
                    from ._static_commands import transform_loglinear_model

                    sim_local = (
                        transform_loglinear_model(local, requested_variables=statement.variables)
                        if options.get("loglinear")
                        else local
                    )
                    stoch_kw: dict[str, Any] = dict(
                        order=int(options["order"]),
                        irf=int(options["irf"]),
                        periods=int(options["periods"]),
                        ar=int(options["ar"]),
                        burn=int(options["drop"]),
                        hp_filter=options["hp_filter"],
                        pruning=options["pruning"],
                        sigma=sigma,
                    )
                    if "seed" in options and options["seed"] is not None:
                        stoch_kw["seed"] = int(options["seed"])
                    if int(options["periods"]) > 0 and int(options["order"]) == 1 and int(options.get("simul_replic") or 0) > 0:
                        stoch_kw["simul_replic"] = int(options["simul_replic"])
                    current_result = sim_local.stoch_simul(**stoch_kw)
                    current_result = current_result._with_irf_display(options, sim_local, sigma, statement.variables)
                    aliases["stoch_simul"] = deepcopy(current_result)
                elif name == "calib_smoother":
                    smoother_cov = local._shock_covariance(sigma) if sigma is not None else None
                    current_result = local.smoother(frames[statement.index],
                        prefilter=bool(options["prefilter"]), shock_cov=smoother_cov)
                    aliases["smoother"] = deepcopy(current_result)
                else:
                    current_result = local.shock_decomposition(frames[statement.index], sigma=sigma)
                    aliases["shock_decomposition"] = deepcopy(current_result)
            current_result = deepcopy(current_result)
            if name == "set_param_value":
                selected = current_result
            elif name == "osr":
                aliases[name] = current_result
                selected = _selected_result(aliases["stoch_simul"], statement.variables, "stoch_simul")
            elif name == "estimation":
                aliases[name] = current_result
                selected = _selected_result(current_result, statement.variables, name)
            elif name in _STATIC_COMMANDS:
                aliases[name] = current_result
                selected = current_result
                if name == "resid" and options["non_zero"]:
                    selected = current_result[current_result != 0].copy()
            elif name in _OUTPUT_COMMANDS or name == "method_of_moments":
                selected = current_result
            elif name in _PF_COMMANDS:
                selected = current_result
                if statement.variables and hasattr(current_result, "path"):
                    selected = current_result.path[list(statement.variables)].copy()
            else:
                selected = _selected_result(current_result, statement.variables, name,
                                            irf_count=options.get("irf"))
            invocations.append(DynareCommandInvocation(**common, status="success",
                result=current_result, selected_result=selected))
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**common, status="failed", result=current_result,
                error=f"{type(exc).__name__}: {exc}"))
            raise ModExecutionError(f"{statement.location.source}:{statement.location.line}: {name} failed: {exc}",
                                     results(), report) from exc
    return results()
