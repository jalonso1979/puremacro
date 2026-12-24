"""Shared reading rules for the inputs of the deterministic path solvers.

Three things decide which experiment a path solver runs and cannot be recovered
from a small residual afterwards: the date and the shock each exogenous number
belongs to, the equation each complementarity bound relaxes, and whether the
terminal boundary is a rest point. The helpers here read them explicitly and
raise or warn instead of guessing.
"""
from __future__ import annotations

import re
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ._ast import BinOp, Node

# A boundary further than this from a rest point, relative to max(1, |y|), is
# reported. Steady states typed with four or more decimals stay below it.
_REST_TOL = 1e-4


# ---------------------------------------------------------------------------
# Labelled vectors and shock tables
# ---------------------------------------------------------------------------
def _text_labels(labels: Any) -> tuple[str, ...] | None:
    """Labels as strings when every one of them is a string, else ``None``."""
    values = tuple(labels)
    return values if values and all(isinstance(v, str) for v in values) else None


def _check_names(given: Sequence[str], declared: Sequence[str], label: str, what: str) -> None:
    unknown = [name for name in given if name not in declared]
    if unknown:
        raise ValueError(f"{label} names {unknown}, which the model does not declare; "
                         f"declared {what}s: {list(declared)}")
    if len(set(given)) != len(given):
        raise ValueError(f"{label} repeats a {what} name: {list(given)}")


def model_auxiliaries(model: Any) -> Mapping[str, Mapping[str, Any]]:
    """Variables a parsed model adds for longer leads and lags, by name."""
    return getattr(getattr(model, "_dag", None) or model, "auxiliary_variables", None) or {}


def align_vector(values: Any, names: Sequence[str] | None, label: str,
                 auxiliary: Mapping[str, Mapping[str, Any]] | None = None) -> np.ndarray:
    """One value per variable, in the order of ``names``.

    A mapping, or a Series labelled with strings, is read by name: unknown and
    missing names raise. Anything else is positional. ``names=None`` stands for
    a residual callable whose variables were not named. The auxiliary variable
    of a longer lead or lag takes the value given for its variable.
    """
    labels = None
    if isinstance(values, pd.Series):
        labels = _text_labels(values.index)
        if labels is not None and names is not None:
            values = dict(zip(labels, values.to_numpy())) if len(set(labels)) == len(labels) else values
    if isinstance(values, Mapping):
        if names is None:
            raise ValueError(f"{label} is a mapping, so variable_names is needed to order it")
        _check_names(tuple(str(key) for key in values), names, label, "variable")
        values = dict(values)
        for name, info in (auxiliary or {}).items():
            if name not in values and info.get("kind") in ("lag", "lead") and info.get("root") in values:
                values[name] = values[str(info["root"])]
        missing = [name for name in names if name not in values]
        if missing:
            created = [name for name in missing if name in (auxiliary or {})]
            note = "" if not created else (
                f"; {created} were added for leads or lags of the shocks, and model.steady() returns them too")
            raise ValueError(f"{label} has no value for {missing}{note}")
        return np.array([float(values[name]) for name in names], dtype=float)
    if labels is not None and names is not None:
        _check_names(labels, names, label, "variable")
    return np.asarray(values, dtype=float).ravel()


def align_states(values: Any, states: Sequence[str], variables: Sequence[str], label: str) -> np.ndarray | None:
    """The states of a labelled vector in their own order, or ``None`` for a positional one.

    A mapping or a Series labelled with strings may name any variable of the
    model; every state is required and the other variables are not used.
    """
    if isinstance(values, pd.Series):
        labels = _text_labels(values.index)
    else:
        labels = tuple(str(key) for key in values) if isinstance(values, Mapping) else None
    if labels is None:
        return None
    _check_names(labels, variables, label, "variable")
    missing = [name for name in states if name not in labels]
    if missing:
        raise ValueError(f"{label} has no value for {missing}")
    return np.array([float(values[name]) for name in states], dtype=float)


def align_path(values: Any, names: Sequence[str] | None, label: str) -> np.ndarray:
    """A dates-by-variables table; a DataFrame is read by column name."""
    if isinstance(values, pd.DataFrame) and names is not None:
        columns = _text_labels(values.columns)
        if columns is not None:
            _check_names(columns, names, label, "variable")
            missing = [name for name in names if name not in columns]
            if missing:
                raise ValueError(f"{label} has no column for {missing}")
            values = values[list(names)]
    return np.asarray(values, dtype=float)


def align_shocks(shocks: Any, names: Sequence[str] | None, label: str = "shocks",
                 *, reference: Mapping[str, Any] | None = None, dates: int | None = None) -> np.ndarray:
    """A dates-by-shocks array in the declared shock order.

    A DataFrame with text columns and a mapping ``{shock: path}`` are read by
    name. Unknown names raise. An omitted shock is zero at every date, unless
    ``reference`` declares another value for it, in which case zero would be a
    different experiment and the omission raises. The paths of a mapping may be
    shorter than each other or than ``dates``: the remaining dates are zero under
    the same condition. Arrays, and tables without text columns, are read in order.
    ``names=None`` stands for a residual callable whose shocks were not named.
    """
    table: dict[str, np.ndarray] | None = None
    if isinstance(shocks, Mapping):
        if names is None:
            raise ValueError(f"{label} is a mapping, but the shocks of a residual function have no "
                             "names; pass an array with one column per shock")
        table = {str(key): np.atleast_1d(np.asarray(path, dtype=float)).ravel()
                 for key, path in shocks.items()}
        given: tuple[str, ...] = tuple(table)
    elif isinstance(shocks, pd.DataFrame) and names is not None:
        columns = _text_labels(shocks.columns)
        if columns is not None:
            given = columns
            _check_names(given, names, label, "shock")
            table = {name: np.asarray(shocks[name], dtype=float) for name in given}
    elif isinstance(shocks, pd.Series) and names is not None and len(names) > 1:
        if not isinstance(shocks.name, str):
            raise ValueError(f"{label} is a single unnamed series and the model declares "
                             f"{len(names)} shocks: {list(names)}")
        given = (shocks.name,)
        table = {shocks.name: np.asarray(shocks, dtype=float)}
    if table is None:
        return np.asarray(shocks, dtype=float)

    assert names is not None
    _check_names(given, names, label, "shock")
    rows = max((len(path) for path in table.values()), default=0)
    if isinstance(shocks, Mapping) and dates is not None:
        rows = max(rows, int(dates))
    for name in names:
        value = 0.0 if reference is None else float(reference.get(name, 0.0))
        if value != 0.0 and len(table.get(name, ())) < rows:
            missing = "omits" if name not in table else "ends before the last date for"
            raise ValueError(f"{label} {missing} {name!r}, whose declared value is {value:g}, not zero; "
                             "give its path explicitly")
    out = np.zeros((rows, len(names)), dtype=float)
    for name, path in table.items():
        out[:len(path), list(names).index(name)] = path
    return out


def simulated_dates(shocks: Any, periods: int, burn: int) -> int:
    """Dates to which the paths of a shock mapping are completed in a simulation with burn-in.

    As with an array, values for the returned dates only leave nothing for the
    burn-in; a longer path covers it too.
    """
    longest = max((np.size(path) for path in shocks.values()), default=0) if isinstance(shocks, Mapping) else 0
    return periods if longest <= periods else periods + burn


def check_shock_columns(exo: np.ndarray, names: Sequence[str], label: str = "shocks") -> np.ndarray:
    """Require one column per declared shock; a vector is accepted for one shock."""
    n = len(names)
    if exo.ndim == 1 and n == 1:
        return exo
    if exo.ndim != 2 or exo.shape[1] != n:
        raise ValueError(f"{label} has shape {exo.shape}, but the model declares {n} shock(s) "
                         f"{list(names)}: pass one row per date and one column per shock")
    return exo


def fit_shock_dates(exo: np.ndarray, periods: int, label: str = "shocks",
                    *, horizon_name: str = "n_periods", stacklevel: int = 3) -> np.ndarray:
    """The rows of ``exo`` for dates ``1..periods``, never dropping a value silently.

    Row 0 is date 1. A path of ``periods + 2`` rows whose first and last rows
    are zero is still read in the older layout, with one boundary row at each
    end, and warns. Other surplus rows are ignored: with a warning when they
    hold anything other than zeros or a repetition of the last row kept.
    """
    rows = int(exo.shape[0])
    if rows == periods:
        return exo
    if rows < periods:
        raise ValueError(f"{label} length ({rows}) must be at least {horizon_name} ({periods})")
    head, inner = exo[:periods], exo[1:periods + 1]
    if rows == periods + 2 and not np.array_equal(head, inner):
        if np.any(exo[0] != 0.0) or np.any(exo[-1] != 0.0):
            raise ValueError(
                f"{label} has {rows} rows for {periods} periods, and its first or last row is not zero: "
                f"it is unclear whether row 0 is date 1 or a boundary row. Pass exactly {periods} rows, "
                "with row 0 for date 1")
        warnings.warn(
            f"{label} has {rows} rows for {periods} periods and is read with one boundary row at each end: "
            f"row 1 is date 1. Pass exactly {periods} rows, with row 0 for date 1, to avoid this layout.",
            UserWarning, stacklevel=stacklevel)
        return inner
    dropped = exo[periods:]
    if np.any(dropped != 0.0) and not np.array_equal(dropped, np.broadcast_to(head[-1], dropped.shape)):
        warnings.warn(
            f"{label} has {rows} rows for {periods} periods: rows {periods} to {rows - 1} are ignored, "
            f"although they are not zero. Raise the number of periods to include them.",
            UserWarning, stacklevel=stacklevel)
    return head


# ---------------------------------------------------------------------------
# Complementarity bounds and the equations they relax
# ---------------------------------------------------------------------------
def normalize_mcp_bounds(
    bounds: Mapping[Any, Any],
) -> dict[Any, tuple[float | None, float | None]]:
    """Bounds as finite ordered pairs; ``-inf`` below and ``inf`` above mean no bound."""
    out: dict[Any, tuple[float | None, float | None]] = {}
    for key, pair in bounds.items():
        if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != 2:
            raise ValueError("MCP bounds must be (lower, upper) pairs")
        lower = None if pair[0] is None or pair[0] == -np.inf else float(pair[0])
        upper = None if pair[1] is None or pair[1] == np.inf else float(pair[1])
        if ((lower is not None and not np.isfinite(lower)) or
                (upper is not None and not np.isfinite(upper)) or
                (lower is not None and upper is not None and lower > upper)):
            raise ValueError("MCP bounds must be finite and ordered; use None for an absent bound")
        out[key] = (lower, upper)
    return out


def _variable_index(key: Any, names: Sequence[str]) -> int:
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        index = int(key)
        if not 0 <= index < len(names):
            raise ValueError(f"MCP variable index {index} is outside the model")
        return index
    if str(key) not in names:
        raise ValueError(f"MCP variable {key!r} not in model variables {tuple(names)}")
    return list(names).index(str(key))


def mcp_pair(value: Any, n: int) -> tuple[int, float]:
    """A row index, or a ``(row, sign)`` pair, as a checked pair."""
    row, sign = (int(value), 1.0) if isinstance(value, (int, np.integer)) else (int(value[0]), float(value[1]))
    if not 0 <= row < n or sign not in (-1.0, 1.0):
        raise ValueError("MCP mapping requires a valid row and a sign of +1 or -1")
    return row, sign


def unpaired_mcp_bounds(bounds: Mapping[Any, tuple[float | None, float | None]],
                        equations: Mapping[Any, Any] | None) -> bool:
    """Whether some bound still needs its equation."""
    return any(tuple(pair) != (None, None) and key not in (equations or {}) for key, pair in bounds.items())


def _equation_text(equation: Node) -> str:
    if isinstance(equation, BinOp) and equation.op == "-":
        text = f"{equation.left.to_python()} = {equation.right.to_python()}"
    else:
        text = f"{equation.to_python()} = 0"
    text = re.sub(r"\b(?:curr|params)\.(\w+)", r"\1", text)
    text = re.sub(r"\blead\.(\w+)", r"\1(+1)", text)
    text = re.sub(r"\blag\.(\w+)", r"\1(-1)", text)
    return text if len(text) <= 120 else text[:117] + "..."


def _incidence(model: Any, residual: Callable[..., Any], names: Sequence[str],
               points: Sequence[np.ndarray], exogenous: Any) -> tuple[np.ndarray, np.ndarray, list[Node] | None]:
    """Which variables each equation contains, and the sign of its current-date derivatives.

    The incidence comes from the parsed equations when there are any, and from
    differences of the residual function at several points otherwise.
    """
    n = len(names)
    contains, sign = np.zeros((n, n), dtype=bool), np.zeros((n, n))
    for point in points:
        for column in range(n):
            step = 1e-6 * max(1.0, abs(float(point[column])))
            plus, minus = point.copy(), point.copy()
            plus[column] += step
            minus[column] -= step
            for date in range(3):
                sides = []
                for moved in (plus, minus):
                    arguments = [point, point, point]
                    arguments[date] = moved
                    with np.errstate(all="ignore"):
                        try:
                            values = np.asarray(residual(*arguments, exogenous), dtype=float).ravel()
                        except (ArithmeticError, ValueError):
                            break
                    if values.shape != (n,):
                        raise ValueError(f"The residual function returned {values.size} equations, expected {n}")
                    sides.append(values)
                if len(sides) < 2:
                    continue
                derivative = (sides[0] - sides[1]) / (2.0 * step)
                derivative = np.where(np.isfinite(derivative), derivative, 0.0)
                nonzero = np.abs(derivative) > 1e-8 * float(np.max(np.abs(derivative), initial=0.0))
                contains[:, column] |= nonzero
                if date == 1:
                    sign[:, column] = np.where((sign[:, column] == 0.0) & nonzero, np.sign(derivative), sign[:, column])
    dag = getattr(model, "_dag", None) or model
    equations = getattr(dag, "equations", None)
    if (not isinstance(equations, (list, tuple)) or len(equations) != n
            or not all(isinstance(equation, Node) for equation in equations)):
        return contains, sign, None
    for row, equation in enumerate(equations):
        used = {name for name, _ in equation.variables()}
        contains[row] = [name in used for name in names]
    return contains, sign, list(equations)


def resolve_mcp_equations(
    model: Any,
    residual: Callable[..., Any],
    names: Sequence[str],
    reference: np.ndarray,
    exogenous: Any,
    bounds: Mapping[Any, tuple[float | None, float | None]],
    *,
    tagged: Mapping[str, tuple[int, float]] | None = None,
    stated: Mapping[Any, Any] | None = None,
    start: np.ndarray | None = None,
) -> dict[Any, tuple[int, float]]:
    """Pair each bounded variable with the equation its bound relaxes.

    That equation is an economic statement: a bound on a policy rate relaxes the
    policy rule, a borrowing limit relaxes the Euler equation, in which the debt
    does not even appear. So the pairing is the one ``stated`` by the caller for
    that variable, or taken from the equation tagged for it, or from the structure
    of the system when only one row can be relaxed: with the variable at its bound,
    the other rows must still determine the other variables. Every other case
    raises and lists the candidates. The order of the variables plays no role.
    """
    n = len(names)
    tagged, stated = dict(tagged or {}), dict(stated or {})
    keys = {key: _variable_index(key, names) for key, pair in bounds.items() if tuple(pair) != (None, None)}
    resolved = {key: tagged[names[index]] for key, index in keys.items() if names[index] in tagged}
    resolved.update({key: mcp_pair(pair, n) for key, pair in stated.items() if key in keys})
    if len(resolved) == len(keys):
        return resolved
    points = [reference] if start is None else [reference, start]
    # Off the reference point, so that a derivative that vanishes there is seen.
    points.append(reference + 0.01 * np.maximum(1.0, np.abs(reference)) * np.sin(1.0 + np.arange(n)))
    contains, sign, equations = _incidence(model, residual, names, points, exogenous)
    # A bound can take the place of any row; a tagged one takes its own.
    possible = contains.copy()
    for key, index in keys.items():
        possible[:, index] = True
        if key in resolved:
            possible[:, index] = np.arange(n) == resolved[key][0]

    def text(row: int) -> str:
        if equations is None:
            return f"equation {row + 1}"
        dag = getattr(model, "_dag", None) or model
        name = getattr(dag, "equation_tags", {}).get(row, {}).get("name")
        return f"equation {row + 1}{'' if name is None else f' [{name}]'}: {_equation_text(equations[row])}"

    for key, index in keys.items():
        if key in resolved:
            continue
        name = names[index]
        others = np.delete(possible, index, axis=1)
        rows = [row for row in range(n) if n == 1 or np.all(maximum_bipartite_matching(
            csr_matrix(np.delete(others, row, axis=0)), perm_type="column") >= 0)]
        if len(rows) == 1 and sign[rows[0], index] != 0.0:
            resolved[key] = (rows[0], float(sign[rows[0], index]))
            continue
        listed = "\n".join(
            f"  ({row}, {int(sign[row, index]) if sign[row, index] else '1 or -1'})  {text(row)}"
            for row in (rows or range(n)))
        tag = "" if equations is None else f", or tag the equation with [mcp='{name} > bound']"
        given = "".join(f"{other!r}: {pair!r}, " for other, pair in stated.items())
        raise ValueError(
            f"mcp_bounds limits {name!r} but does not say which equation the bound relaxes, and each choice is a "
            f"different model. Pass mcp_equations={{{given}{key!r}: (row, sign)}}{tag}. For a policy rate it is the "
            "policy rule; for a quantity, such as debt or investment, it is the first-order condition for that quantity. "
            "The sign is 1 when the left minus the right side of the equation is nonnegative at a binding lower "
            f"bound. Candidates (row, sign):\n{listed}")
    return resolved


# ---------------------------------------------------------------------------
# Terminal boundary
# ---------------------------------------------------------------------------
def warn_if_not_at_rest(
    residual: Callable[..., Any],
    boundary: np.ndarray,
    exogenous: np.ndarray,
    names: Sequence[str],
    *,
    mcp_specs: Sequence[tuple] = (),
    label: str = "y_end",
    hint: str = "",
    stacklevel: int = 3,
) -> bool:
    """Warn when ``boundary`` is not a rest point at the terminal exogenous values.

    The check needs a terminal exogenous value, so it runs only when the path
    ends in zeros or in a repeated row. It is silent when the model has no lead
    through which the boundary could act on the path. Returns whether it warned.

    Each equation is read in units of its terms: with marginal utility of 1e-10
    the Euler equation holds to 1e-9 at any capital stock.
    """
    from .steady import _joint_terms, _own_levels

    last = np.asarray(exogenous[-1], dtype=float)
    settled = len(exogenous) > 1 and np.array_equal(exogenous[-1], exogenous[-2])
    if not settled and np.any(last != 0.0):
        return False
    n = len(boundary)
    level = np.abs(np.asarray(boundary, dtype=float))
    weight = np.ones(n)
    # The levels whose derivatives are taken with a step relative to them: one of 1e-6 would
    # take marginal utility of 1e-9 across zero. A smaller level joins them below, unless it is
    # a zero with rounding, for which a relative step would return noise.
    fine = (level > 1e-9) & (level < 1e-3)

    def evaluate(lead: np.ndarray, current: np.ndarray, lag: np.ndarray) -> np.ndarray | None:
        with np.errstate(all="ignore"):
            try:
                values = np.asarray(residual(lead, current, lag, last), dtype=float).ravel()
            except (ArithmeticError, ValueError):
                return None
        return values if values.shape == (n,) and np.isfinite(values).all() else None

    def static_system(point: np.ndarray) -> tuple[np.ndarray, dict[int, int]] | None:
        """Static residuals with binding bounds in place of the equations they relax."""
        pinned: dict[int, int] = {}
        values = evaluate(point, point, point)
        if values is None:
            return None
        scaled = weight * values
        for v_idx, e_idx, sign, kind, lower, upper, _ in mcp_specs:
            bound = {"PINNED": lower, "LOWER": lower, "UPPER": upper}.get(kind)
            value, margin = float(point[v_idx]), sign * float(values[e_idx])
            if kind == "TWO_SIDED":
                bound = lower if value - lower <= upper - value else upper
            if bound is None:
                continue
            slack, toward = (value - bound, margin) if bound == lower else (bound - value, -margin)
            if kind == "PINNED" or slack < toward:
                scaled[e_idx] = value - bound
                pinned[e_idx] = v_idx
        return scaled, pinned

    def pin(matrix: np.ndarray, pinned: Mapping[int, int]) -> np.ndarray:
        matrix = matrix.copy()
        for row, column in pinned.items():
            matrix[row] = 0.0
            matrix[row, column] = 1.0
        return matrix

    def column(point: np.ndarray, j: int, lead_only: bool) -> np.ndarray | None:
        size = abs(float(point[j]))
        step = 1e-3 * size if fine[j] and size > 0.0 else 1e-6 * max(1.0, size)
        plus, minus = point.copy(), point.copy()
        plus[j] += step
        minus[j] -= step
        up, down = ((evaluate(side, point, point) if lead_only else evaluate(side, side, side))
                    for side in (plus, minus))
        if up is None or down is None:
            if fine[j] or not 0.0 < size <= 1e-9:
                return None
            fine[j] = True
            return column(point, j, lead_only)
        return (up - down) / (2.0 * step)

    def slopes(point: np.ndarray, pinned: Mapping[int, int], lead_only: bool = False) -> np.ndarray | None:
        matrix = np.zeros((n, n))
        for j in range(n):
            values = column(point, j, lead_only)
            if values is None:
                return None
            matrix[:, j] = values
        return pin(weight[:, None] * matrix, pinned)

    def static(point: np.ndarray) -> np.ndarray:
        values = evaluate(point, point, point)
        return np.full(n, np.nan) if values is None else values

    raw = evaluate(boundary, boundary, boundary)
    if raw is None:
        return False
    if float(np.max(np.abs(raw), initial=0.0)) <= 1e-9:
        # At rest if the residuals are also small next to the terms of their equations. A level
        # below 1e-9 is taken as zero here; if it is not one, its equation does not hold.
        clean = np.where(level <= 1e-9, 0.0, boundary)
        near = raw if np.array_equal(clean, boundary) else static(clean)
        if float(np.max(np.abs(near), initial=0.0)) <= 1e-9 and not np.any(
                np.abs(near) > 1e-7 * _joint_terms(static, clean, n)):
            return False
    system = static_system(boundary)
    assert system is not None
    left, pinned = system
    plain, lead_block = slopes(boundary, {}), slopes(boundary, {}, lead_only=True)
    if plain is None or lead_block is None:
        return False
    # A level below 1e-9 that no equation sets against another level is a zero with rounding.
    kept = _own_levels(np.abs(lead_block) + np.abs(plain - lead_block), level, 1e-9)[0]
    for j in map(int, np.flatnonzero(kept & (level > 0.0) & ~fine & (level <= 1e-9))):
        fine[j] = True
        both = column(boundary, j, False), column(boundary, j, True)
        if both[0] is None or both[1] is None:
            return False
        plain[:, j], lead_block[:, j] = both
    level = np.where(kept, level, 0.0)
    unit = np.maximum(1.0, level)
    terms = (np.abs(lead_block) + np.abs(plain - lead_block)) @ level
    sized = terms > np.finfo(float).tiny
    acts = np.max(np.abs(lead_block), axis=0) > 1e-8 * max(1.0, float(np.max(np.abs(pin(plain, pinned)), initial=0.0)))
    # A lead also acts when it carries a share of the terms of its equation, whatever their size.
    acts |= np.max(np.abs(lead_block[sized]) / terms[sized, None], axis=0, initial=0.0) * unit > 1e-8
    if not acts.any():
        return False
    # A level below one is compared with one, unless a smaller change in its lead moves an
    # equation by the size of its terms: marginal utility of 1e-10 is compared with itself.
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.min(np.where((lead_block != 0.0) & sized[:, None],
                                terms[:, None] / np.abs(lead_block), np.inf), axis=0, initial=np.inf)
    own = np.where((level > 0.0) & (level < 1.0), np.maximum(level, np.minimum(1.0, reach)), unit)
    weight[sized] = 1.0 / terms[sized]

    def newton_step(matrix: np.ndarray, residuals: np.ndarray) -> np.ndarray:
        return (own / unit) * np.linalg.lstsq(matrix * (own / unit), -residuals, rcond=None)[0]

    gap, matrix = weight * left, pin(weight[:, None] * plain, pinned)
    gap[list(pinned)] = left[list(pinned)]
    distance = newton_step(matrix, gap)
    unsolvable = float(np.max(np.abs(matrix @ distance + gap))) > 1e-6 * max(1.0, float(np.max(np.abs(gap))))

    def moved(change: np.ndarray) -> np.ndarray:
        # Where the rest point is zero, the level given is a zero with noise.
        at_zero = np.abs(boundary + change) <= 1e-6 * level
        return np.where(acts, np.abs(change) / np.where(at_zero, unit, own), 0.0)

    if float(np.max(moved(distance))) <= _REST_TOL and not unsolvable:
        return False
    # One linear step spreads the gap of a variable that is far from rest over
    # the others, including those with a lead. Look for the steady state itself.
    point, residuals = boundary.copy(), gap
    for _ in range(50):
        size = float(np.max(np.abs(residuals)))
        if size <= 1e-10:
            distance, unsolvable = point - boundary, False
            break
        direction, share = newton_step(matrix, residuals), 1.0
        trial = None
        while share > 1e-6:
            trial = static_system(point + share * direction)
            if trial is not None and float(np.max(np.abs(trial[0]))) < size:
                break
            trial, share = None, 0.5 * share
        if trial is None:
            break
        point, (residuals, active) = point + share * direction, trial
        updated = slopes(point, active)
        if updated is None:
            break
        matrix = updated
    relative = moved(distance)
    worst = int(np.argmax(relative))
    if relative[worst] <= _REST_TOL and not unsolvable:
        return False
    size = float(np.max(np.abs(left)))
    shown = f"{size:.3g}" if size > 1e-9 else f"{np.max(np.abs(gap)):.3g} of the size of its terms"
    warnings.warn(
        f"{label} is not a rest point of the model at the terminal exogenous values: the static residual is "
        f"{shown}, and {names[worst]!r} is about {abs(distance[worst]):.3g} away from rest. "
        "The end of the path then follows the boundary and not the model. "
        f"{hint}Pass check_terminal=False if this boundary is intended.",
        UserWarning, stacklevel=stacklevel)
    return True
