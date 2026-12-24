"""Source-ordered deterministic experiments over the native model and solvers."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import json
from typing import Any
import warnings

import numpy as np
import pandas as pd

from ._parser import Parser, Tokenizer, _declared_measurement_error
from ._results import DynareCommandInvocation, DynareCommandResults
from .inspection import _ORDERED_OPTIONS, _PF_COMMANDS, _data_schema_error
from .model import (
    NonlinearModel,
    _evaluate_assignments,
    _evaluate_covariance,
    _propagate_auxiliary_values,
    read_mod,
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
                           report: Any, journal: dict[str, Any]) -> DynareCommandResults:
    """Run the statements in order.

    ``journal`` keeps the statement in course after the first command, and
    ``results``, which returns what the commands before it produced.
    """
    from ._mod_execution import ModExecutionError, _command_without_variances, _selected_result
    from .perfect_foresight import solve_perfect_foresight

    if isinstance(model, NonlinearModel):
        base = model
    else:
        # A solved snapshot includes outputs of steady_state_model. Only its
        # independent inputs are legitimate overrides of the source program.
        computed = getattr(model._dag, "calibrated_parameters", ())
        base = read_mod(getattr(report, "_expanded_source"), params={
            key: value for key, value in model._params.items() if key not in computed})
    base = replace(base, parameter_values=dict(base.parameter_values))
    records = [s for s in report.statements if s.category not in {
        "equation", "model-local", "comment", "macro directive", "empty statement"}]

    # Validate every supplied sample before the first numerical command.
    frames: dict[int, pd.DataFrame] = {}
    for statement in records:
        if statement.name not in {"calib_smoother", "shock_decomposition"}:
            continue
        if not isinstance(data, pd.DataFrame):
            raise ValueError(f"{statement.name} requires a data DataFrame")
        required = list(getattr(base._dag, "varobs", None) or [])
        error = _data_schema_error(data, list(base.variables), required)
        if error:
            raise ValueError(error)
        options = statement.effective_options
        first = int(options["first_obs"]) - 1
        stop = None if options["nobs"] is None else first + int(options["nobs"])
        frame = data.iloc[first:stop]
        if frame.empty or (stop is not None and stop > len(data)):
            raise ValueError("Requested first_obs/nobs sample lies outside supplied data")
        frames[statement.index] = frame

    aux_info: dict[str, dict[str, Any]] = dict(getattr(base._dag, "auxiliary_variables", None) or {})
    initial = dict.fromkeys(base.variables + base.shocks, 0.0)
    terminal: dict[str, float] | None = None
    history: dict[str, float] = {}
    config: dict[str, Any] = {key: {} for key in ("stderrs", "variances", "covariances", "correlations", "anticipated")}
    # Dynare's M_.Sigma_e starts at zero and the shocks blocks fill it in. A
    # covariance given in Python stands in for a block the file does not have.
    shock_cov = np.zeros((len(base.shocks), len(base.shocks)))
    given = model._shock_cov
    if getattr(base._dag, "shock_cov", None) is None and given is not None:
        shock_cov = np.array(given, dtype=float, copy=True)
    prepared: PerfectForesightSetup | None = None
    invocations: list[DynareCommandInvocation] = []
    aliases: dict[str, Any] = {}
    phase_started = False
    steady_checked = False  # The block is reported once per calibration.
    recalibrated_in_phase: set[str] = set()
    active_initval_defs: dict[str, Any] = {}
    active_endval_defs: dict[str, Any] = {}
    active_endval_indexed_zero: set[str] = set()
    active_histval_defs: dict[str, Any] = {}
    active_histval_indexed_zero: set[str] = set()
    active_shock_excerpts: list[str] = []

    def measured(declared: dict[str, Any]) -> dict[str, float]:
        return _declared_measurement_error(
            declared, [*base.shocks, *getattr(base._dag, "det_shocks", ())],
            getattr(base._dag, "varobs", None) or [], base.variables, base.parameter_values)

    def results() -> DynareCommandResults:
        return DynareCommandResults(**aliases, histval=deepcopy(history) or None,
            endval=deepcopy(terminal), invocations=tuple(invocations),
            commands_executed=tuple(i.command for i in invocations if i.status == "success"))

    def snapshot() -> dict[str, Any]:
        return dict(parameters=dict(base.parameter_values), initial=dict(initial),
                    terminal=deepcopy(terminal), history=dict(history),
                    dated_shocks=deepcopy(config.get("anticipated", {})),
                    covariance=shock_cov.tolist(), source_hashes=report.source_hashes)

    def static_equilibrium(values: dict[str, float], tolerance: float) -> dict[str, float]:
        # An analytical block supplies a domain-valid seed even without
        # initval. It does not replace the active exogenous context: after
        # endval the equations must still be solved and verified at that
        # experiment's permanent exogenous levels.
        guess = dict(values)
        nonlocal steady_checked
        if base.steady_state is not None:
            guess.update(base.steady_state)
            steady_checked = True
        return base.steady(exo_values=values, guess=guess, tol=tolerance)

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

    def restated(position: int) -> tuple[set[str], set[Any], bool]:
        """Parameters and shock moments declared again before the next command.

        The flag is ``True`` when a ``shocks(overwrite)`` block discards the rest.
        """
        parameters: set[str] = set()
        moments: set[Any] = set()
        for later in records[position + 1:]:
            if later.name in _ORDERED_OPTIONS or later.name == "steady":
                break
            if later.category == "calibration assignment":
                parameters.add(later.name)
            elif later.name == "shocks":
                if "overwrite" in later.excerpt.split(";", 1)[0]:
                    return parameters, moments, True
                block = _block_parser(later.excerpt, base, {
                    key: {} for key in ("stderrs", "variances", "covariances", "correlations")})
                block._parse_shocks_block()
                for _, key, _ in block.shock_blocks[-1][2]:
                    moments.update((key,) if isinstance(key, str) else (key, key[::-1]))
        return parameters, moments, False

    journal["results"] = results
    for position, statement in enumerate(records):
        if phase_started:
            journal["statement"] = statement
        name = statement.name
        options = dict(statement.effective_options)
        current_result: Any = None
        if statement.category == "calibration assignment":
            if phase_started:
                parser = _block_parser(statement.excerpt, base, config)
                pname = str(parser._advance().value)
                parser._expect("ASSIGN")
                p_expr = parser.parse_expression()
                parser._expect("SEMI")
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
                moments = {
                    key for kind in ("stderrs", "variances", "covariances", "correlations")
                    for key, expression in config.get(kind, {}).items()
                    if expression.parameters() & changed
                }
                recomputed = sorted(updated_deps)
                if recomputed or moments:
                    again, moments_again, overwritten = restated(position)
                    recomputed = [dep for dep in recomputed if dep not in again]
                    if moments - moments_again and not overwritten:
                        recomputed.append("the variances of the shocks block")
                if recomputed:
                    warnings.warn(
                        f"Line {statement.location.line}: the new value of {pname} also changes "
                        f"{', '.join(recomputed)}, recomputed here from their expressions. Dynare "
                        "runs each statement once and would keep their earlier values. Restate "
                        f"them after {pname} to fix the values you want.",
                        UserWarning,
                        stacklevel=4,
                    )
                supplied_ss = None
                if base._dag is not None:
                    base._dag.validate_overrides({pname: val} if pname in base._dag.parameters else {})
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
                steady_checked = False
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
                shock_cov = _evaluate_covariance(
                    config, base.shocks, base.parameter_values, default=np.zeros((len(base.shocks), len(base.shocks)))
                )
                base = replace(base, shock_cov=shock_cov.copy(), _measurement_error=measured(config))
                # Reset boundary/steady-state seeds to the current calibration's declarations
                initial = dict.fromkeys(base.variables + base.shocks, 0.0)
                if active_initval_defs:
                    evaluated_init = _evaluate_assignments(
                        active_initval_defs, base.parameter_values, initial, auxiliary=aux_info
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
            continue
        if name in {"initval", "histval", "endval"}:
            parser = _block_parser(statement.excerpt, base, config)
            definitions = parser._parse_assignment_block(name)
            idx_zero = set(getattr(parser, "_indexed_zero_targets", set()))
            if name == "initval":
                active_initval_defs = dict(definitions)
                active_endval_defs = {}
                active_endval_indexed_zero = set()
                active_histval_defs = {}
                active_histval_indexed_zero = set()
                initial = dict.fromkeys(base.variables + base.shocks, 0.0)
                evaluated = _evaluate_assignments(definitions, base.parameter_values, initial, auxiliary=aux_info)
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
            shock_cov = _evaluate_covariance(
                config, base.shocks, base.parameter_values, default=np.zeros((len(base.shocks), len(base.shocks)))
            )
            base = replace(base, shock_cov=shock_cov.copy(), _measurement_error=measured(config))
            continue
        if name not in _ORDERED_OPTIONS and name != "steady":
            continue

        phase_started = True
        recalibrated_in_phase = set()
        state = snapshot()
        if prepared is not None and name == "perfect_foresight_solver":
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
            if name == "steady":
                active = initial if terminal is None else terminal
                solved_values = static_equilibrium(active, float(options.get("tol", 1e-10)))
                active.update(solved_values)
                current_result = pd.Series(solved_values, name="steady_state")
            elif name == "perfect_foresight_setup":
                prepared = setup(options)
                current_result = deepcopy(prepared)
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
            else:
                active = initial if terminal is None else terminal
                if any(active[shock] != 0 for shock in base.shocks):
                    raise ValueError("Stochastic commands require zero exogenous reference values; recenter shocks explicitly")
                if sigma is None and base.shocks and not np.any(shock_cov) and not active_shock_excerpts:
                    _command_without_variances(name)
                reference = {v: active[v] for v in base.variables}
                # Dynare evaluates steady_state_model for every command that
                # needs a steady state, with or without a steady; before it.
                if base.steady_state:
                    reference.update(base.steady_state)
                    if not steady_checked:
                        base._check_declared_steady_state()
                        steady_checked = True
                local = replace(base, steady_state=None, guess=reference, shock_cov=shock_cov.copy()).solve(order=1)
                if name == "stoch_simul":
                    current_result = local.stoch_simul(order=int(options["order"]), irf=int(options["irf"]),
                        periods=int(options["periods"]), ar=int(options["ar"]), burn=int(options["drop"]),
                        hp_filter=options["hp_filter"], pruning=options["pruning"], sigma=sigma)
                    aliases["stoch_simul"] = deepcopy(current_result)
                elif name == "calib_smoother":
                    local._warn_dropped_correlation("calib_smoother", sigma)
                    covariance = local._shock_covariance(sigma) if sigma is not None else None
                    current_result = local.smoother(frames[statement.index],
                        prefilter=bool(options["prefilter"]), shock_cov=covariance)
                    aliases["smoother"] = deepcopy(current_result)
                else:
                    current_result = local.shock_decomposition(
                        frames[statement.index], sigma=sigma, varobs=local._varobs)
                    aliases["shock_decomposition"] = deepcopy(current_result)
            current_result = deepcopy(current_result)
            if name in _PF_COMMANDS or name == "steady":
                selected = current_result
                if statement.variables and hasattr(current_result, "path"):
                    selected = current_result.path[list(statement.variables)].copy()
            else:
                selected = _selected_result(current_result, statement.variables, name)
            invocations.append(DynareCommandInvocation(**common, status="success",
                result=current_result, selected_result=selected))
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**common, status="failed", result=current_result,
                error=f"{type(exc).__name__}: {exc}"))
            raise ModExecutionError(f"{statement.location.source}:{statement.location.line}: {name} failed: {exc}",
                                     results(), report) from exc
    return results()
