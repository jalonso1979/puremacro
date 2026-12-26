"""Recursive companions for equations from a Dynare model.

The companion assigns each source equation one role. Explicit identities
eliminate contemporaneous variables, innovation laws advance observed states,
and global methods integrate the remaining residuals conditional on today.
No stochastic equation is multiplied through by a future random variable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping

import numpy as np

from ._ast import BinOp, Call, Const, Node, UnaryOp, Var
from .build import ModelError
from .global_solution import (
    EquilibriumProblem, TimeIterationResult, gaussian_quadrature, solve_time_iteration,
)
from .inspection import _read_source
from .model import NonlinearModel, read_mod
from .projection import ProjectionResult, solve_projection

if TYPE_CHECKING:
    from .local_global import LocalDecisionRule

_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_COORD = rf"{_NAME}(?:\(\s*-1\s*\))?"
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_Coord = tuple[str, int]
_Env = dict[str | _Coord, float]


@dataclass(kw_only=True)
class _RecursiveProblem(EquilibriumProblem):
    """Keep the compiled observation and accounting maps for dated policy replay."""

    variables: tuple[str, ...]
    observe: Callable[[Mapping[str, float], np.ndarray], np.ndarray]
    reconstruct: Callable[[np.ndarray, np.ndarray], dict[str, float]]


@dataclass
class _Spec:
    source: str
    observe: tuple[str, ...] = ()
    choose: tuple[str, ...] = ()
    identities: tuple[str, ...] = ()
    expect: tuple[str, ...] = ()
    innovations: dict[str, str] = field(default_factory=dict)
    domain: dict[str, tuple[float, float]] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    initial: dict[str, float] = field(default_factory=dict)
    feasible: list[BinOp] = field(default_factory=list)
    complementarity: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, int | str] = field(default_factory=dict)
    method: str = "time_iteration"
    options: dict[str, Any] = field(default_factory=dict)


def _number(value: str) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ModelError(f"Expected a finite number, received {value!r}")
    return x


def _positive_int(token: str, option: str) -> int:
    if not re.fullmatch(r"[0-9]{1,9}", token) or int(token) == 0:
        raise ModelError(f"{option} requires a positive integer")
    return int(token)


def _solve_options(row: str, spec: _Spec) -> None:
    """Parse a closed list of typed literals. Never evaluate solver expressions."""
    call = re.fullmatch(r"solve\s*\((.*)\)", row, re.S)
    if not call:
        raise ModelError("Expected solve(method=...) after the recursive block")
    args = call[1].strip()
    pos = 0
    while pos < len(args):
        item = re.compile(
            rf"({_NAME})\s*=\s*(\[[^\[\]]*\]|{_NAME}|{_NUMBER})\s*(,\s*|$)"
        ).match(args, pos)
        if not item or (item[3] and item.end() == len(args)):
            raise ModelError(f"Invalid solve option near {args[pos:pos+40]!r}")
        name, token = item[1], item[2]
        pos = item.end()
        if name in spec.options:
            raise ModelError(f"Duplicate solve option {name}")
        if name in ("method", "basis", "seed"):
            choices = {
                "method": ("perturbation", "projection", "time_iteration"),
                "basis": ("chebyshev", "linear", "smolyak"),
                "seed": ("perturbation1", "perturbation2"),
            }[name]
            if token not in choices:
                raise ModelError(f"Expected solve option {name} to be one of {choices}")
            spec.options[name] = token
        elif name in ("order", "quadrature_order", "max_iter", "orders"):
            if name == "orders" and token.startswith("["):
                spec.options[name] = tuple(_positive_int(v.strip(), name) for v in token[1:-1].split(","))
            else:
                spec.options[name] = _positive_int(token, name)
            if name == "order" and spec.options[name] not in (1, 2):
                raise ModelError("Perturbation order must be 1 or 2")
            if name == "quadrature_order" and spec.options[name] > 100:
                raise ModelError("quadrature_order must be between 1 and 100")
        elif name == "tol" and re.fullmatch(_NUMBER, token):
            spec.options[name] = _number(token)
            if spec.options[name] <= 0:
                raise ModelError("tol must be positive")
        elif name == "strict" and token in ("true", "false"):
            spec.options[name] = token == "true"
        else:
            raise ModelError(f"Unknown or invalid solve option {name}={token}")
    if "method" not in spec.options:
        raise ModelError("Specify a solve method")
    spec.method = spec.options.pop("method")
    global_options = {"basis", "orders", "quadrature_order", "tol", "max_iter", "seed", "strict"}
    allowed = {"order", "strict"} if spec.method == "perturbation" else global_options
    invalid = spec.options.keys() - allowed
    if invalid:
        raise ModelError(f"Unsupported option for {spec.method}: {sorted(invalid)}")


def _parse(text: str) -> _Spec:
    # The grammar is deliberately small. No Python expression evaluation,
    # dynamic dispatch to a named solver or arbitrary file commands.
    text = re.sub(r"(?://|%)[^\r\n]*", "", text)
    rows = [part.strip() for part in text.strip().split(";")]
    if rows.pop():
        raise ModelError("Expected a final semicolon in the recursive companion")
    match = re.fullmatch(r'use\s+"([^"\r\n]+\.mod)"', rows[0]) if rows else None
    if not match or rows[1:2] != ["recursive"]:
        raise ModelError('Begin the companion with use "model.mod"; recursive;')
    spec = _Spec(match[1])
    if rows[-1].startswith("solve"):
        _solve_options(rows.pop(), spec)
    if rows[-1] != "end":
        raise ModelError("Expected end; after the recursive declarations")
    for row in rows[2:-1]:
        if m := re.fullmatch(r"(observe|choose|identities|expect|feasible)\s+(.+)", row, re.S):
            role, body = m.groups()
            parts = tuple(part.strip() for part in body.split(","))
            if role == "feasible":
                for part in parts:
                    test = re.fullmatch(rf"({_NAME})\s*(>=|<=|>|<)\s*({_NUMBER})", part)
                    if not test:
                        raise ModelError(f"invalid feasibility test {part!r}")
                    spec.feasible.append(BinOp(test[2], Var(test[1]), Const(_number(test[3]))))
                continue
            pattern = _COORD if role == "observe" else _NAME
            if not all(re.fullmatch(pattern, part) for part in parts):
                raise ModelError(f"invalid {role} list in {row!r}")
            names = tuple(re.sub(r"\s+", "", part) for part in parts)
            if getattr(spec, role) or len(set(names)) != len(names):
                raise ModelError(f"duplicate {role} declaration or name in {row!r}")
            setattr(spec, role, names)
        elif m := re.fullmatch(rf'equation\s+({_NAME})\s*=\s*([0-9]+|"[^"\r\n]+")', row):
            if m[1] in spec.aliases:
                raise ModelError(f"duplicate equation alias in {row!r}")
            spec.aliases[m[1]] = (m[2][1:-1] if m[2].startswith('"') else
                                  _positive_int(m[2], "equation index"))
        elif m := re.fullmatch(rf"innovation\s+({_NAME})\s*,\s*gaussian\(\s*({_NAME})\s*\)", row):
            if m[1] in spec.innovations:
                raise ModelError(f"duplicate innovation equation {m[1]}")
            spec.innovations[m[1]] = m[2]
        elif m := re.fullmatch(
            rf"(domain|bounds)\s+({_COORD})\s*=\s*\[\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\]", row
        ):
            intervals = spec.domain if m[1] == "domain" else spec.bounds
            name = re.sub(r"\s+", "", m[2])
            if name in intervals:
                raise ModelError(f"duplicate {m[1]} for {name}")
            lo, hi = _number(m[3]), _number(m[4])
            if not lo < hi:
                raise ModelError(f"{m[1]} for {name} needs increasing bounds")
            intervals[name] = (lo, hi)
        elif m := re.fullmatch(rf"initial\s+({_NAME})\s*=\s*({_NUMBER})", row):
            if m[1] in spec.initial:
                raise ModelError(f"duplicate initial value for {m[1]}")
            spec.initial[m[1]] = _number(m[2])
        elif m := re.fullmatch(rf"complementarity\s+({_NAME})\s*,\s*({_NAME})", row):
            if m[1] in spec.complementarity or m[2] in spec.complementarity.values():
                raise ModelError(f"duplicate complementarity pairing in {row!r}")
            spec.complementarity[m[1]] = m[2]
        else:
            raise ModelError(f"invalid recursive statement {row!r}")
    if not spec.observe or not spec.choose or not spec.expect:
        raise ModelError("The companion requires observe, choose and expect declarations")
    if set(spec.domain) != set(spec.observe):
        raise ModelError("Declare a domain for each and only each observed coordinate")
    if not set(spec.bounds) <= set(spec.choose):
        raise ModelError("Only chosen variables can have bounds")
    if spec.initial and set(spec.initial) != set(spec.choose):
        raise ModelError("Supply one initial value per control or omit all initial values")
    for eq, ctl in spec.complementarity.items():
        if eq not in spec.expect or ctl not in spec.bounds:
            raise ModelError("Pair an expect equation with a bounded control in complementarity")
    return spec


def _isolate(row: Node, target: _Coord, name: str) -> Node:
    """Solve F=0 for a single additively separable target, including c+k=y."""
    value: Node = Const(0)
    while not isinstance(row, Var):
        if isinstance(row, UnaryOp) and row.op in ("+", "-"):
            if row.op == "-":
                value = -value
            row = row.expr
        elif isinstance(row, BinOp) and row.op in ("+", "-"):
            left, right = row.left, row.right
            in_left = target in left.variables()
            if in_left == (target in right.variables()):
                raise ModelError(f"{name}: expected a single occurrence of {target[0]}")
            if in_left:
                value = value - right if row.op == "+" else value + right
                row = left
            else:
                value = value - left if row.op == "+" else left - value
                row = right
        else:
            raise ModelError(f"{name}: isolate {target[0]} additively in its source equation")
    return value


def _validate_calls(row: Node, name: str) -> None:
    # A nonfinite argument can disappear inside min/max or a comparison.
    if isinstance(row, Const) and not math.isfinite(row.value):
        raise ModelError(f"{name}: recursive equations require finite constants")
    if isinstance(row, Call):
        if row.func.lower() in ("steady_state", "expectation"):
            raise ModelError(f"{name}: {row.func.upper()} is unsupported in recursive equations")
        for arg in row.args:
            _validate_calls(arg, name)
    elif isinstance(row, BinOp):
        _validate_calls(row.left, name)
        _validate_calls(row.right, name)
    elif isinstance(row, UnaryOp):
        _validate_calls(row.expr, name)


def _role_maps(spec: _Spec, model: NonlinearModel) -> tuple[
    tuple[_Coord, ...], dict[str, Node], dict[str, tuple[str, Node]], list[tuple[_Coord, str, Node]],
]:
    """Ensure exact equation coverage and a recursive information structure."""
    dag = model._dag
    aliases: dict[int, str] = {}
    for alias, source in spec.aliases.items():
        if isinstance(source, str):
            if model.equation_names.count(source) != 1:
                raise ModelError(f"Expected a unique dynamic equation named {source!r}")
            index = model.equation_names.index(source)
        else:
            if source > len(model.equation_names):
                raise ModelError("Equation alias index exceeds the number of dynamic equations")
            index = source - 1
        if index in aliases:
            raise ModelError(f"duplicate alias for dynamic equation {index + 1}")
        aliases[index] = alias
    names = tuple(aliases.get(i, name) for i, name in enumerate(model.equation_names))
    equations: dict[str, Node] = dict(zip(names, dag.equations))
    if len(equations) != len(names):
        raise ModelError("Source model has duplicate equation names")
    if (dag.auxiliary_variables or dag.det_shocks or dag.shocks_config.get("anticipated")
            or dag.trend_vars or dag.log_trend_vars or dag.deflators or dag.log_deflators):
        raise ModelError("Recursive models require stationary equations with at most one lead and lag, "
                         "and no auxiliary variables or deterministic shock paths")
    roles = spec.identities + spec.expect + tuple(spec.innovations)
    if set(roles) != set(equations) or len(roles) != len(equations):
        raise ModelError("Assign every source equation exactly once to identities, expect or innovation. "
                         f"Received {roles}, available {tuple(equations)}")
    if len(spec.choose) != len(spec.expect):
        raise ModelError("Specify one expect equation per control")
    if sorted(spec.innovations.values()) != sorted(model.shocks):
        raise ModelError("Assign each source shock to exactly one innovation law")
    # Local expansion can fold away an invalid literal, as in sign(NaN).
    # Check the raw expressions as well as the resulting calibrated DAG.
    for record in dag.source_statements:
        if record["category"] == "calibration assignment" or (
                dag.local_variables and record["category"] in {"model-local", "equation"}):
            _validate_calls(record["expr"], f'{record["category"]} on line {record["line"]}')
    for i, (name, row) in enumerate(equations.items()):
        if dag.equation_tags.get(i, {}).keys() - {"name", "dynamic"}:
            raise ModelError(f"{name}: only name and dynamic tags are supported on recursive equations")
        _validate_calls(row, name)
        if row.parameters() - model.parameter_values.keys():
            raise ModelError(f"{name}: calibrate all parameters before solving")

    states = tuple((s[:-4], -1) if s.endswith("(-1)") else (s, 0) for s in spec.observe)
    variables = set(model.variables)
    observed = {n for n, lag in states if lag == 0}
    if not ({n for n, _ in states} | set(spec.choose)) <= variables or observed & set(spec.choose):
        raise ModelError("Observe and choose must name distinct current endogenous variables")
    endogenous = {(v, 0) for v in variables}
    for test in spec.feasible:
        if not test.variables() <= endogenous:
            raise ModelError("Each feasible test must name a current endogenous variable")

    # A current observation is advanced by its own source row at t+1.
    # The row may depend on today's endogenous vector and tomorrow's
    # innovation, never on a contemporaneous choice at the next date.
    laws: dict[str, tuple[str, Node]] = {}
    for name, shock in spec.innovations.items():
        row = equations[name]
        coords = row.variables()
        candidates = coords & {(n, 0) for n in observed}
        if len(candidates) != 1 or (shock, 0) not in coords:
            raise ModelError(f"{name}: the innovation must define one observation and use {shock}")
        target = next(iter(candidates))
        if target[0] in laws or coords - {target, (shock, 0)} - {(n, -1) for n in variables}:
            raise ModelError(f"{name}: expected a separate law using only lagged variables and {shock}")
        laws[target[0]] = (name, _isolate(row, target, name))
    if laws.keys() != observed:
        raise ModelError("Each current observation needs its own innovation equation")

    known = set(states) | {(v, 0) for v in spec.choose}
    identities = []
    for name in spec.identities:
        row = equations[name]
        unknown = row.variables() - known
        if len(unknown) != 1 or not unknown <= endogenous:
            raise ModelError(f"{name}: order identities to determine one new current variable, "
                             f"unresolved coordinates are {sorted(unknown)}")
        target = next(iter(unknown))
        identities.append((target, name, _isolate(row, target, name)))
        known.add(target)
    if not endogenous <= known:
        raise ModelError("The declarations do not determine every current endogenous variable")
    for name in spec.expect:
        missing = equations[name].variables() - known - {(n, 1) for n in variables}
        if missing:
            raise ModelError(f"{name}: undeclared lag or direct shock {sorted(missing)}")
    return states, equations, laws, identities


def _compile(spec: _Spec, model: NonlinearModel, quadrature_order: int,
             companion_hash: str) -> EquilibriumProblem:
    states, equations, laws, identities = _role_maps(spec, model)
    controls = tuple((s, 0) for s in spec.choose)
    parameters = dict(model.parameter_values)
    expected_rows = [equations[n] for n in spec.expect]
    shocks = model.shocks
    config = model._dag.shocks_config
    if (not isinstance(quadrature_order, (int, np.integer))
            or isinstance(quadrature_order, (bool, np.bool_)) or not 1 <= quadrature_order <= 100):
        raise ModelError("quadrature_order must be an integer from 1 to 100")
    if shocks:
        for field_name in ("stderrs", "variances", "covariances", "correlations"):
            for key, expr in config[field_name].items():
                _validate_calls(expr, f"{field_name} {key}")
        for key, inputs in config.get("correlation_inputs", {}).items():
            for expr, _ in inputs:
                _validate_calls(expr, f"shock scale for {key}")
        if set(config["stderrs"]) | set(config["variances"]) != set(shocks):
            raise ModelError("Declare the variance or standard deviation of every innovation")
        if set(config["stderrs"]) & set(config["variances"]):
            raise ModelError("Specify each shock variance only once")
        if any(x.eval({}, parameters) < 0 for x in config["stderrs"].values()):
            raise ModelError("A shock standard deviation cannot be negative")
        pairs = [*config["covariances"], *config["correlations"]]
        if any(i == j for i, j in pairs) or len(set(map(frozenset, pairs))) != len(pairs):
            raise ModelError("Use one covariance or correlation per pair of distinct shocks")
        if any(abs(x.eval({}, parameters)) > 1 for x in config["correlations"].values()):
            raise ModelError("Shock correlations must lie between -1 and 1")
        nodes, weights = gaussian_quadrature(model.shock_cov, order=quadrature_order)
    else:
        nodes, weights = np.zeros((1, 0)), np.ones(1)

    # Use only exact (variable, shift) keys. A missing lag must never fall
    # through to the AST evaluator's undated-name fallback.
    def evaluate(row: Node, env: _Env) -> float:
        value = row.eval(env, parameters)
        if isinstance(value, complex) or not math.isfinite(value):
            raise ValueError("Non-real or non-finite value in a recursive equation")
        return float(value)

    def assign(name: str, target: _Coord, rhs: Node, env: _Env) -> None:
        env[target] = evaluate(rhs, env)
        # Check the original unisolated expression with the computed value.
        if abs(evaluate(equations[name], env)) > 1.e-10 * max(1., abs(env[target])):
            raise ValueError(f"{name}: reconstructed variable violates its source equation")

    def current(state: np.ndarray, control: np.ndarray) -> _Env:
        env: _Env = {coord: float(v) for coord, v in zip(states, state)}
        env.update({coord: float(v) for coord, v in zip(controls, control)})
        for target, name, rhs in identities:
            assign(name, target, rhs, env)
        return env

    def admissible(state: np.ndarray, control: np.ndarray) -> bool:
        try:
            env = current(state, control)
        except (ArithmeticError, ValueError):
            return False
        return all(test.eval(env, parameters) for test in spec.feasible)

    def reconstruct(state: np.ndarray, control: np.ndarray) -> dict[str, float]:
        env = current(state, control)
        return {v: env[v, 0] for v in model.variables}

    def observe(lags: Mapping[str, float], innovation: np.ndarray) -> np.ndarray:
        following: _Env = {(v, -1): value for v, value in lags.items()}
        following.update({(e, 0): float(value) for e, value in zip(shocks, innovation)})
        for v, (name, rhs) in laws.items():
            assign(name, (v, 0), rhs, following)
        return np.asarray([following[coord] for coord in states])

    def transition(state: np.ndarray, control: np.ndarray, innovation: np.ndarray) -> np.ndarray:
        return observe(reconstruct(state, control), innovation)

    def residual(state: np.ndarray, control: np.ndarray, next_state: np.ndarray,
                 next_control: np.ndarray, innovation: np.ndarray) -> np.ndarray:
        env = current(state, control)
        following = current(next_state, next_control)
        env.update({(v, 1): following[v, 0] for v in model.variables})
        return np.asarray([evaluate(row, env) for row in expected_rows])

    return _RecursiveProblem(
        variables=tuple(model.variables), observe=observe, reconstruct=reconstruct,
        state_names=spec.observe, control_names=spec.choose,
        domain=tuple(spec.domain[n] for n in spec.observe),
        transition=transition, residual=residual, admissible=admissible,
        control_bounds=[spec.bounds.get(n, (-np.inf, np.inf)) for n in spec.choose],
        complementarity={spec.expect.index(eq): spec.choose.index(ctl)
                         for eq, ctl in spec.complementarity.items()},
        equation_names=spec.expect, shock_nodes=nodes, shock_weights=weights,
        metadata={"source_hashes": dict(model.source_hashes), "companion_sha256": companion_hash,
                  "equation_aliases": dict(spec.aliases),
                  "method": spec.method, "solve_options": dict(spec.options),
                  "parameters": dict(parameters), "identities": spec.identities,
                  "innovations": dict(spec.innovations), "shock_names": shocks,
                  "initial_policy": tuple(spec.initial[n] for n in spec.choose) if spec.initial else None},
    )


def _read_recursive_inputs(path_or_text: str | Path, params: Mapping[str, float] | None,
                           base_dir: str | Path | None) -> tuple[_Spec, NonlinearModel, str]:
    """Read once so every solver and integration rule uses the same sources."""
    text, _, directory = _read_source(path_or_text)
    if len(text.encode("utf-8")) > 2_000_000:
        raise ModelError("Recursive companion size limit exceeded (2 MB)")
    spec = _parse(text)
    source = (Path(base_dir) if base_dir is not None else directory) / spec.source
    model = read_mod(source, params=params)
    return spec, model, hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_recursive_mod(path_or_text: str | Path, *, params: Mapping[str, float] | None = None,
                       base_dir: str | Path | None = None, quadrature_order: int | None = None,
                       ) -> EquilibriumProblem:
    """Compile a PureMacro recursive companion into an equilibrium problem.

    Read the referenced model relative to the companion file or `base_dir`.
    The problem captures a model snapshot. No steady state, perturbation
    solution, projection or other file commands are run. Explicitly assign
    every source equation as an identity, innovation law or expected residual.
    The integration order defaults to the declared value, otherwise three.
    See the recursive companion guide for the grammar and timing restrictions.
    """
    spec, model, digest = _read_recursive_inputs(path_or_text, params, base_dir)
    if quadrature_order is None:
        quadrature_order = spec.options.get("quadrature_order", 3)
    return _compile(spec, model, quadrature_order, digest)


def _solve_recursive_loaded(spec: _Spec, model: NonlinearModel, digest: str, *,
                            initial_policy: Any = None, method: str | None = None,
                            quadrature_order: int | None = None, **options: Any,
                            ) -> TimeIterationResult | ProjectionResult | LocalDecisionRule:
    """Solve from the parsed snapshot without re-reading the source or companion."""
    from .local_global import _local_rule
    from .global_solution import _integer

    if method in (None, "declared"):
        method = spec.method
    if method not in ("time_iteration", "projection", "perturbation"):
        raise ModelError("Expected method=time_iteration, projection or perturbation")
    # A new method starts with its own defaults. In particular, switching
    # to perturbation cannot inherit the approximation grid from projection.
    settings = dict(spec.options) if method == spec.method else {}
    if initial_policy is not None and "seed" not in options:
        settings.pop("seed", None)
    settings.update(options)
    if method == "perturbation" and (initial_policy is not None or quadrature_order is not None
                                     or settings.keys() - {"order", "strict"}):
        raise ModelError("Perturbation accepts only order and strict in a recursive companion")
    if quadrature_order is None:
        quadrature_order = settings.pop("quadrature_order", 3)
    else:
        settings.pop("quadrature_order", None)
    problem = _compile(spec, model, quadrature_order, digest)

    def local(order: int, strict: bool = True) -> LocalDecisionRule:
        if _integer(order, "order") not in (1, 2):
            raise ValueError("Recursive perturbation order must be 1 or 2")
        if not isinstance(strict, bool):
            raise ValueError("strict must be boolean")
        lagged = [v for v in model.variables if -1 in model.timing[v]]
        solution = model.solve(order=order, states=lagged, strict=strict)
        return _local_rule(problem, solution, order)

    if method == "perturbation":
        return local(settings.get("order", 1), settings.get("strict", True))
    if "seed" in settings:
        seed = settings.pop("seed")
        if initial_policy is not None or seed not in ("perturbation1", "perturbation2"):
            raise ModelError("Choose either initial_policy or a perturbation1 or perturbation2 seed")
        rule = local(1 if seed == "perturbation1" else 2)

        def seed_policy(s: np.ndarray) -> np.ndarray:
            return np.clip(rule(s), *problem.bounds(s))

        initial_policy = seed_policy
    if initial_policy is None:
        initial_policy = problem.metadata["initial_policy"]
    if initial_policy is None:
        raise ModelError("Supply initial values, seed=perturbation1 or pass initial_policy")
    if method == "projection":
        return solve_projection(problem, initial_policy, **settings)
    return solve_time_iteration(problem, initial_policy, **settings)


def solve_recursive_mod(path_or_text: str | Path, *, initial_policy: Any = None,
                        params: Mapping[str, float] | None = None,
                        base_dir: str | Path | None = None, quadrature_order: int | None = None,
                        method: str | None = None, **options: Any,
                        ) -> TimeIterationResult | ProjectionResult | LocalDecisionRule:
    """Solve a recursive companion by its declared method or an explicit override.

    Absent a declaration, time iteration remains the default. Changing
    methods discards the other method's solve options. Within a method,
    Python arguments override the declared options. For a global solve,
    an explicit initial policy overrides the seed or constant initial values.
    A perturbation seed is clipped only at the control bounds. A direct
    perturbation solve returns an unconstrained local rule in observed levels.
    """
    spec, model, digest = _read_recursive_inputs(path_or_text, params, base_dir)
    return _solve_recursive_loaded(spec, model, digest, initial_policy=initial_policy,
                                   method=method, quadrature_order=quadrature_order, **options)
