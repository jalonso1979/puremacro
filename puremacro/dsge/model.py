"""Compiled equilibrium specifications independent of a solution algorithm.

``read_mod`` compiles the model but never solves a steady state or a local
rational-expectations approximation. The same specification supplies the
nonlinear residuals to transition, perturbation and explicit global adapters.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import inspect
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._equations import _steady_state_adapter
from .build import ModelError, SteadyStateError, _Vec


def _vector(value: Any, names: Sequence[str], label: str) -> np.ndarray:
    if isinstance(value, Mapping):
        missing = set(names) - set(value)
        if missing:
            raise ValueError(f"{label} is missing {sorted(missing)}")
        out = np.asarray([value[name] for name in names])
    else:
        out = np.asarray(value)
    if out.shape != (len(names),):
        raise ValueError(f"{label} must have shape {(len(names),)}, got {out.shape}")
    return out


def _evaluate_assignments(definitions: Mapping[str, Any] | None, params: Mapping[str, float],
                          previous: Mapping[str, float] | None = None,
                          auxiliary: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, float]:
    """Evaluate an assignment block in its explicit sequential value context."""
    values = dict(previous or {})
    out: dict[str, float] = {}
    aux_map = auxiliary or {}
    for name, node in (definitions or {}).items():
        environment: dict[Any, float] = dict(values)
        environment.update({(key, 0): value for key, value in values.items()})
        for k_name, k_val in values.items():
            if k_name in aux_map:
                info = aux_map[k_name]
                kind = info.get("kind")
                step = int(info.get("step", 0))
                root = str(info.get("root", ""))
                if kind == "lag":
                    environment[(root, -step)] = k_val
                elif kind == "exo_lag":
                    environment[(root, -(step - 1))] = k_val
                elif kind in ("lead", "exo_lead"):
                    environment[(root, step)] = k_val
        value = float(node.eval(environment, {**params, **values}))
        if not np.isfinite(value):
            raise ModelError(f"Nonfinite assignment to {name}")
        values[name] = out[name] = value
    return out


def _propagate_auxiliary_values(
    target: dict[str, float],
    evaluated: Mapping[str, float],
    auxiliary: Mapping[str, Mapping[str, Any]] | None,
    *,
    mode: str = "all",
    indexed_zero: set[str] | None = None,
) -> None:
    """Propagate root variable assignments to auxiliary lead/lag variables unless explicitly overridden."""
    if not auxiliary:
        return
    idx0 = indexed_zero or set()
    for aux_name, info in auxiliary.items():
        if aux_name in evaluated:
            target[aux_name] = float(evaluated[aux_name])
            continue
        root = str(info.get("root", ""))
        kind = info.get("kind")
        if root not in evaluated:
            continue
        if mode == "histval":
            if kind == "lag" and root not in idx0:
                target[aux_name] = float(evaluated[root])
            elif kind == "exo_lag" and int(info.get("step", 0)) == 1 and root not in idx0:
                target[aux_name] = float(evaluated[root])
            elif kind == "lead":
                target[aux_name] = float(evaluated[root])
        else:
            if kind in ("lag", "lead") and root not in idx0:
                target[aux_name] = float(evaluated[root])
            elif kind in ("exo_lag", "exo_lead") and root not in idx0:
                target[aux_name] = float(evaluated[root])


def _evaluate_covariance(config: Mapping[str, Any], names: Sequence[str],
                         params: Mapping[str, float], default: np.ndarray | None = None) -> np.ndarray:
    """Evaluate declared covariance expressions at one parameter snapshot."""
    from ._parser import _correlation_covariance

    keys = ("stderrs", "variances", "covariances", "correlations")
    if default is not None and not any(config.get(key) for key in keys):
        return np.array(default, dtype=float, copy=True)
    result = np.zeros((len(names), len(names)))
    for key, power in (("stderrs", 2), ("variances", 1)):
        for name, expression in config.get(key, {}).items():
            result[names.index(name), names.index(name)] = float(expression.eval({}, params)) ** power
    for (left, right), expression in config.get("covariances", {}).items():
        i, j = names.index(left), names.index(right)
        result[i, j] = result[j, i] = float(expression.eval({}, params))
    for left, right in config.get("correlations", {}):
        i, j = names.index(left), names.index(right)
        result[i, j] = result[j, i] = _correlation_covariance(config, (left, right), params)
    if not np.all(np.isfinite(result)) or np.any(np.diag(result) < 0):
        raise ModelError("Shock covariance must be finite with nonnegative variances")
    return result


def _calibration_snapshot(dag: Any, params: Mapping[str, float],
                          shock_cov: np.ndarray | None = None) -> Any:
    """Rebuild all parameter-dependent declarations without mutating the source."""
    merged, levels = dag.evaluate_calibration(params)
    if not all(np.isfinite(v) for v in merged.values()):
        raise ModelError("Parameters must have finite calibrated values")
    initial = dag.evaluate_initval(merged)
    history = _evaluate_assignments(dag.histval, merged, auxiliary=dag.auxiliary_variables)
    if history:
        _propagate_auxiliary_values(history, dict(history), dag.auxiliary_variables, mode="histval")
    terminal = _evaluate_assignments(dag.endval, merged, auxiliary=dag.auxiliary_variables)
    if terminal:
        _propagate_auxiliary_values(terminal, dict(terminal), dag.auxiliary_variables, mode="all")
    if shock_cov is None:
        shock_cov = _evaluate_covariance(dag.shocks_config, dag.shocks, merged, dag.shock_cov)
    return replace(dag, parameter_values=merged, steady_state=levels, guess=initial,
                   histval_values=history or None, endval_values=terminal or None,
                   shock_cov=shock_cov)


@dataclass
class NonlinearModel:
    """A calibrated equilibrium specification, without a solved policy rule.

    ``steady_state`` is an optional supplied analytical declaration, not a
    computed or certified equilibrium. ``guess`` contains the initial values.
    Call :meth:`steady` to compute and check an equilibrium explicitly.
    ``residuals`` accepts arrays in ``variables``/``shocks`` order, while
    ``compile_equations`` exposes the existing named-vector solver protocol.
    """

    variables: tuple[str, ...]
    shocks: tuple[str, ...]
    parameter_values: dict[str, float]
    equation_names: tuple[str, ...]
    steady_state: dict[str, float] | None = None
    guess: dict[str, float] | None = None
    timing: dict[str, tuple[int, ...]] = field(default_factory=dict)
    source_hashes: dict[str, str] = field(default_factory=dict)
    equation_sources: tuple[Any, ...] = ()
    histval_values: dict[str, float] | None = None
    endval_values: dict[str, float] | None = None
    shock_cov: np.ndarray | None = None
    _equations: Callable[..., Any] | None = field(default=None, repr=False)
    _dag: Any = field(default=None, repr=False)
    _compiled: Any = field(default=None, repr=False)
    _mod_source_text: str | None = field(default=None, repr=False)
    _mod_base_dir: Path | None = field(default=None, repr=False)
    _ordered_inspection: Any = field(default=None, repr=False)
    _static_sources: tuple[Any, ...] = field(default=(), repr=False)
    _parameter_overrides: dict[str, float] = field(default_factory=dict, repr=False)

    @classmethod
    def from_equations(
        cls, equations: Callable[..., Any], *, variables: Sequence[str],
        shocks: Sequence[str] = (), params: Mapping[str, float] | None = None,
        steady_state: Mapping[str, float] | Sequence[float] | None = None,
        guess: Mapping[str, float] | Sequence[float] | None = None,
        equation_names: Sequence[str] | None = None,
        timing: Mapping[str, Sequence[int]] | None = None,
        shock_cov: np.ndarray | None = None,
    ) -> NonlinearModel:
        """Wrap an array residual callback without evaluating or solving it.

        The callback accepts ``(lead, current, lag, shocks)`` and may declare
        keyword arguments ``params`` (a mapping) and ``steady_state`` (an array).
        Exceptions raised inside the callback propagate without retrying it.
        """
        names, exogenous = tuple(variables), tuple(shocks)
        if not names or len(set(names + exogenous)) != len(names + exogenous):
            raise ModelError("Declare distinct endogenous and exogenous names")
        if not callable(equations):
            raise TypeError("equations must be callable")
        parameters = {str(k): float(v) for k, v in (params or {}).items()}
        if not all(np.isfinite(v) for v in parameters.values()):
            raise ValueError("parameters must be finite")
        eq_names = tuple(equation_names or [f"equation_{i + 1}" for i in range(len(names))])
        if len(eq_names) != len(names) or len(set(eq_names)) != len(eq_names):
            raise ModelError("equation_names must contain one distinct name per variable")
        signature = inspect.signature(equations)

        def named_equations(lead, curr, lag, innovations, parameter_vector, steady_state=None):
            arrays = [np.asarray(list(v)) for v in (lead, curr, lag, innovations)]
            ss = None if steady_state is None else np.asarray(list(steady_state))
            bound = signature.bind_partial(*arrays)
            if "params" in signature.parameters:
                bound.arguments["params"] = {name: parameter_vector[name] for name in parameters}
            if "steady_state" in signature.parameters:
                bound.arguments["steady_state"] = ss
            bound.apply_defaults()
            return equations(*bound.args, **bound.kwargs)

        def values(value):
            return None if value is None else dict(zip(names, map(float, _vector(value, names, "values"))))

        covariance = None if shock_cov is None else np.array(shock_cov, dtype=float, copy=True)
        if covariance is not None and covariance.shape != (len(exogenous), len(exogenous)):
            raise ValueError("shock_cov shape must match the declared shocks")
        return cls(names, exogenous, parameters, eq_names, values(steady_state), values(guess),
                   timing={name: tuple(shifts) for name, shifts in (timing or {}).items()},
                   shock_cov=covariance, _equations=named_equations)

    @property
    def _params(self) -> dict[str, float]:
        return self.parameter_values

    @property
    def _shock_cov(self) -> np.ndarray | None:
        return self.shock_cov

    def compile_equations(self) -> Callable[..., Any]:
        """Return ``f(lead, current, lag, shocks, params, steady_state=None)``."""
        if self._equations is None:
            raise ModelError("The nonlinear specification has no compiled equations")
        return self._equations

    def residuals(self, lead: Any, current: Any, lag: Any, shocks: Any,
                  steady_state: Any = None) -> np.ndarray:
        """Evaluate original nonlinear equations, preserving complex inputs."""
        arrays = [_vector(v, self.variables, label)
                  for v, label in ((lead, "lead"), (current, "current"), (lag, "lag"))]
        innovations = _vector(shocks, self.shocks, "shocks")
        named = [_Vec(self.variables, v) for v in arrays]
        e = _Vec(self.shocks, innovations, what="shock")
        p = _Vec(tuple(self.parameter_values), tuple(self.parameter_values.values()), what="parameter")
        ss = None if steady_state is None else _Vec(
            self.variables, _vector(steady_state, self.variables, "steady_state"))
        out = np.asarray(_steady_state_adapter(self.compile_equations())(*named, e, p, steady_state=ss))
        if out.shape != (len(self.variables),):
            raise ModelError(f"Expected {len(self.variables)} residuals, got shape {out.shape}")
        return out

    def static_residuals(self, levels: Any, shocks: Any = None) -> np.ndarray:
        """Evaluate the equilibrium used by steady and resid in dynamic row order.

        The nth [static] equation replaces the nth [dynamic] equation.
        Unmarked equations use the same levels at all dates.
        """
        if shocks is None:
            shocks = np.zeros(len(self.shocks))
        equations = getattr(self.compile_equations(), "_static_equations", None)
        if equations is None:
            return self.residuals(levels, levels, levels, shocks, steady_state=levels)
        y = _Vec(self.variables, _vector(levels, self.variables, "levels"))
        e = _Vec(self.shocks, _vector(shocks, self.shocks, "shocks"), what="shock")
        p = _Vec(tuple(self.parameter_values), tuple(self.parameter_values.values()), what="parameter")
        return np.asarray(equations(y, y, y, e, p))

    def steady(self, *, exo_values: Mapping[str, float] | Sequence[float] | None = None,
               guess: Mapping[str, float] | Sequence[float] | None = None,
               tol: float = 1e-10) -> dict[str, float]:
        """Compute and verify a static equilibrium without a perturbation solve."""
        from .perfect_foresight import find_steady_state
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        initial = guess if guess is not None else self.steady_state or self.guess
        if self._dag is not None and initial is None:
            initial = dict.fromkeys(self.variables, 0.0)
        y = find_steady_state(self, exo_values=exo_values, guess=initial, tol=tol)
        if isinstance(exo_values, Mapping):
            e = np.array([exo_values.get(name, 0.0) for name in self.shocks])
        else:
            e = np.zeros(len(self.shocks)) if exo_values is None else np.asarray(exo_values)
        residual = self.static_residuals(y, e)
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(residual)) or np.max(np.abs(residual)) > tol:
            raise SteadyStateError(f"steady: no verified equilibrium; maximum residual {np.max(np.abs(residual))}")
        return dict(zip(self.variables, map(float, y)))

    @property
    def calibrated_parameters(self) -> tuple[str, ...]:
        """Names assigned by the steady-state block, in source order."""
        return getattr(self._dag, "calibrated_parameters", ())

    def recalibrate(self, params: Mapping[str, float]) -> NonlinearModel:
        """Return a new ``read_mod`` specification without solving or rerunning commands.

        Values supplied here override the current inputs. The steady-state
        block computes its own outputs, including any parameters assigned in
        that block. Initial values, boundary conditions and declared shock
        covariances are evaluated with the updated parameters. Top-level
        parameter assignments remain fixed.
        """
        if self._dag is None:
            raise ModelError("recalibrate requires a specification from read_mod")
        overrides = {str(k): float(v) for k, v in params.items()}
        unknown = set(overrides) - set(self._dag.parameters)
        if unknown:
            raise ModelError(f"Unknown parameters: {sorted(unknown)}")
        self._dag.validate_overrides(overrides)
        dag = _calibration_snapshot(self._dag, {**self.parameter_values, **overrides})
        return replace(
            self, _dag=dag, parameter_values=dict(dag.parameter_values),
            steady_state=dag.steady_state, guess=dag.guess, shock_cov=dag.shock_cov,
            histval_values=dag.histval_values, endval_values=dag.endval_values,
            _parameter_overrides={**self._parameter_overrides, **overrides},
        )

    def solve(self, *, order: int = 1, params: Mapping[str, float] | None = None, **kwargs: Any) -> Any:
        """Solve a local approximation, optionally recalibrating the specification first."""
        if params is not None:
            return self.recalibrate(params).solve(order=order, **kwargs)
        from .dynare import build_dynare
        if self._dag is not None and len(self._dag.equations) < len(self.variables):
            if order != 1 or kwargs:
                raise ValueError("Ordered Ramsey solves use the declared first-order specification.")
            from ._ordered_policy import solve_ramsey

            stmt = next(s for s in self._ordered_inspection.statements
                        if s.category == "command" and s.name == "ramsey_model")
            plan = solve_ramsey(self._dag, stmt.effective_options)
            for key in ("_dag", "_mod_source_text", "_mod_base_dir", "_ordered_inspection"):
                object.__setattr__(plan, key, getattr(self, key))
            return plan
        fixed_covariance = kwargs.get("shock_cov") is not None
        kwargs.setdefault("steady_state", self.steady_state)
        kwargs.setdefault("guess", self.guess)
        if self._dag is not None and kwargs["steady_state"] is None and kwargs["guess"] is None:
            # As in load_mod and ordered execution, an omitted initval means zero.
            kwargs["guess"] = dict.fromkeys(self.variables, 0.0)
        kwargs.setdefault("shock_cov", self.shock_cov)
        solved = build_dynare(self.compile_equations(), variables=self.variables,
            shocks=self.shocks, params=self.parameter_values, order=order, **kwargs)
        for name in ("_dag", "_compiled", "_mod_source_text", "_mod_base_dir", "_ordered_inspection"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(solved, name, value)
        first_order = getattr(solved, "first_order", solved)
        if self._dag is not None:
            object.__setattr__(first_order, "_dag", self._dag)
            object.__setattr__(first_order, "_shock_cov_overridden", fixed_covariance)
        return solved

    def solve_perfect_foresight(self, **kwargs: Any) -> Any:
        """Solve a deterministic transition from this unsolved specification."""
        from .perfect_foresight import solve_perfect_foresight
        return solve_perfect_foresight(self, **kwargs)

    def execute_mod_commands(self, data: Any = None, *, sigma: Any = None,
                             ordered: bool = True) -> Any:
        """Execute retained source commands; ordered execution is the default."""
        if not ordered:
            return self.solve().execute_mod_commands(data=data, sigma=sigma)
        from ._mod_execution import _execute_ordered
        return _execute_ordered(self, data, sigma)


def _source_rows(report: Any, dag: Any) -> dict[str, Any]:
    rows = tuple(s.location for s in report.statements if s.category == "equation")
    if not dag.dynamic_indices:
        return {"equation_sources": rows}
    return {"equation_sources": tuple(rows[i] for i in dag.dynamic_indices),
            "_static_sources": tuple(rows[i] for i in dag.static_indices)}


def read_mod(path_or_text: str | Path, *, params: Mapping[str, float] | None = None,
             base_dir: str | Path | None = None,
             defines: Mapping[str, int | float | bool] | None = None) -> NonlinearModel:
    """Read and compile a `.mod` specification without solving an equilibrium.

    Parameter overrides re-evaluate analytical steady-state assignments
    (including parameters), initial values and innovation covariances.
    Change the inputs to computed parameters. Top-level assignments remain
    fixed, following ``load_mod``. Source hashes and equation provenance are
    retained. Unsupported command semantics are checked when executing, not
    treated as a request to run the file while reading it. A trailing host
    study is excluded from the structural parse. Its diagnostics and the
    complete source are retained, so ordered execution still rejects it.
    """
    from .inspection import _read_source, inspect_mod
    _, _, source_dir = _read_source(path_or_text)
    source_dir = Path(base_dir).resolve() if base_dir is not None else source_dir
    report = inspect_mod(path_or_text, ordered=True, base_dir=source_dir, defines=defines)
    return _read_inspected(report, source_dir, params)


def _read_inspected(report, source_dir, params) -> NonlinearModel:
    """Compile a checked program with its original external calibration."""
    from .dynare import parse_mod

    if report.coverage != "complete":
        raise ModelError(report.summary())
    expanded = getattr(report, "_expanded_source")
    structural = expanded
    host = next((issue for issue in report.issues if issue.code == "HOST_SCRIPT"), None)
    if host is not None:
        # A completed specification can be read before a trailing host study
        # (e.g. the SW07 prior loop). Never feed that study to parse_mod or
        # hide later calibration, shocks, declarations or model equations.
        from ._mod_execution import ModCompatibilityError
        from .inspection import _line_offsets

        if (host.location is None or host.statement_index is None
                or not report.declarations.get("equations")
                or any(s.category not in {"comment", "external/script statement", "command"}
                       or s.name == "ramsey_model"
                       for s in report.statements[host.statement_index:])):
            raise ModCompatibilityError(report)
        span = host.location
        stop = _line_offsets(expanded)[span.expanded_line - 1] + span.expanded_column - 1
        structural = expanded[:stop]
    parsed = parse_mod(structural, base_dir=source_dir)
    dag = parsed.get("_dag")
    if dag is None:
        raise ModelError("read_mod requires the structured model parser")
    sidecar = getattr(report, "_steady_file", None)
    if sidecar:
        from ._steady_file import attach
        attach(dag, sidecar)
    for helper, digest in getattr(dag, "_external_hashes", {}).items():
        if report.source_hashes.get(helper) != digest:
            raise ModelError("External function changed during inspection. Reload the model.")
    # A validated Ramsey program omits the instrument rule. Its missing
    # equations are supplied by the planner FOCs only at solve time.
    is_ramsey = any(s.category == "command" and s.name == "ramsey_model" for s in report.statements)
    if is_ramsey and report.exit_code:
        from ._mod_execution import ModCompatibilityError
        raise ModCompatibilityError(report)
    if len(dag.equations) != len(dag.variables) and not is_ramsey:
        raise ModelError(f"Expected one equation per variable, got {len(dag.equations)} equations and {len(dag.variables)} variables")
    overrides = {str(k): float(v) for k, v in (params or {}).items()}
    unknown = set(overrides) - set(dag.parameters)
    if unknown:
        raise ModelError(f"Unknown parameters: {sorted(unknown)}")
    dag.validate_overrides(overrides)
    dag = _calibration_snapshot(dag, overrides)
    names = tuple(dag.equation_tags.get(i, {}).get("name", f"equation_{i + 1}")
                  for i in range(len(dag.equations)))
    timing = {v: tuple(sorted({shift for eq in dag.equations for name, shift in eq.variables() if name == v}))
              for v in dag.variables}
    result = NonlinearModel(tuple(dag.variables), tuple(dag.shocks), dict(dag.parameter_values), names,
        steady_state=dag.steady_state, guess=dag.guess, timing=timing,
        source_hashes=dict(report.source_hashes),
        **_source_rows(report, dag),
        histval_values=dag.histval_values,
        endval_values=dag.endval_values,
        shock_cov=dag.shock_cov,
        _equations=parsed["equations"], _dag=dag, _compiled=parsed["_compiled"],
        _mod_source_text=expanded, _mod_base_dir=source_dir, _ordered_inspection=report,
        _parameter_overrides=overrides)
    return result
