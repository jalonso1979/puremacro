"""Robust block-triangular steady-state solver and homotopy continuation.

Implements Dynare-parity deterministic steady-state solving under the zero-dependency
Pyodide runtime contract:
- Hopcroft-Karp maximum bipartite matching between equations and variables (O(|E|*sqrt(|V|))).
- Tarjan strongly connected components (SCC) on the matching-induced dependency graph (O(|V|+|E|)).
- Dulmage-Mendelsohn structural singularity decomposition diagnosing over- and under-determined
  subsets when a complete matching fails.
- Topological block-by-block solver: 1D scalar root (Brent / secant) for singletons,
  vector root (hybr / lm / df-sane) for coupled blocks.
- solve_algo menu: "block" (default), "hybr", "lm", "df-sane".
- Homotopy continuation across parameter paths with adaptive step bisection on solver failure.

Structural singularity contract (``solve_algo="block"``)
-------------------------------------------------------
When the numeric incidence matrix admits no complete equation-variable matching, the
static system is structurally singular: its Jacobian is rank deficient for every value
of the variables, so a steady state, if one exists, is not locally unique. :func:`steady`
then runs one full-system MINPACK ``hybr`` solve from the guess, re-checks the matching
at the point it reaches, and decides as follows.

1. Complete matching at that point: the singularity was an artefact of the guess
   neighbourhood (for example a kink that is flat near the guess). The root is
   returned as a regular steady state, ``info["fallback_reason"] ==
   "incomplete_matching_at_guess"``.
2. Identity rows only (``info["singularity_kind"] == "identity_rows"``): every
   over-determined equation involves no variable at all, i.e. it reads ``0 = 0`` in
   the steady state. This is the static form of a unit-root law of motion
   (``z = z(-1) + e``), which leaves the level of ``z`` (and of whatever depends on
   it) free. A steady state is returned by default with a
   :class:`StructuralSingularityWarning` naming the free variables and
   ``info["structurally_singular"] = True``; ``allow_singular=False`` raises instead.
   When the equations come with leads and lags (a .mod file, ``build_dynare``), the
   variable with the unit root keeps the level of the guess and the others follow
   (``info["levels_kept"]``), whatever the order of the variables; otherwise it is
   the ``hybr`` point.
   So is the point of a model whose equations determine every variable when leads,
   current values and lags count as different unknowns, and lose one only because the
   dates add up to nothing: a price level that cumulates inflation, ``p = p(-1) + pi``
   (``info["singularity_kind"] == "unit_root"``).
3. Any other structure (structurally duplicated equations, i.e. a subset of equations
   that involves fewer variables than equations, such as ``x = 1`` and ``2x = 2``; a
   variable that enters no equation; inconsistent equations):
   :class:`StructuralSingularityError` naming the Dulmage-Mendelsohn over- and
   under-determined sets, unless the caller opts in: with
   ``steady(..., allow_singular=True)``; with the same keyword on
   :func:`~puremacro.dsge.build`, :func:`~puremacro.dsge.build_dynare` and
   :func:`~puremacro.dsge.load_mod`, which forward it to this solver and keep it on
   the model, so every later re-solve at other parameter values (``osr``, widgets,
   estimation, SMC, gradients) honours it too; or inside
   ``with allow_structural_singularity():``, which applies to every solve in the
   block. ``allow_structural_singularity``, :class:`StructuralSingularityWarning` and
   :class:`StructuralSingularityError` are exported from :mod:`puremacro.dsge` as
   well as from this module. Under the opt-in the ``hybr`` point is returned with
   the warning. An inconsistent system, where ``hybr`` does not converge, raises in
   every mode.

In cases 2 and 3 the returned point is one element of a continuum of steady states and
depends on the guess. In a random walk ``y = y(-1) + e`` with ``c = 2y``, the guess
``(y, c) = (4, 3)`` gives ``(4, 8)`` when the lag is written as such. Written as
``xp.y - x.y - e.e``, for :func:`~puremacro.dsge.build`, it gives the ``hybr`` point
``(1.5, 3)``: ``hybr`` moves the free variables as well.

What the check does not catch: it is structural (it looks only at which variables
enter which equation). Equations that are numerically collinear but have a complete
incidence, such as ``x + y = 2`` and ``2x + 2y = 4``, have a complete matching, so
they are solved as one coupled block by ``hybr``; the returned point is again one
member of a continuum (from the guess ``(0.3, 5)`` this system returns
``(122.067..., -120.067...)``), with ``info["structurally_singular"] = False`` and no
warning. Dynare's check has the same scope: ``dmperm`` works on the sparsity pattern
of the Jacobian.

Dynare's ``dynare_solve`` (``solve_algo`` 2 or 4, ``matlab/optimization/dynare_solve.m``
in the Dynare 8 sources) also takes a Dulmage-Mendelsohn decomposition of the static
Jacobian: it skips a non-square block whose equations already hold at the initial
value, solves under-determined blocks, and errors only on an over-determined block
that does not hold. Case 2 is therefore Dynare's behaviour for unit-root models, plus
a warning.

Import note: ``puremacro.dsge`` re-exports the function :func:`steady` under the name
``steady``, which hides this submodule as an attribute of the package. Import the
names of this module with ``from puremacro.dsge.steady import ...``. For
convenience the function also carries :func:`allow_structural_singularity`,
:class:`StructuralSingularityWarning` and :class:`StructuralSingularityError` as
attributes, so ``puremacro.dsge.steady.allow_structural_singularity()`` works too.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import warnings
from collections import deque
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import scipy.optimize

from .build import SteadyStateError

_LOG = logging.getLogger(__name__)


class StructuralSingularityError(SteadyStateError):
    """Raised when a DSGE model is structurally singular in steady state.

    Attributes
    ----------
    overdetermined_equations : tuple[str, ...]
        Equations that overconstrain variables.
    overdetermined_variables : tuple[str, ...]
        Variables involved in the overdetermined block.
    underdetermined_equations : tuple[str, ...]
        Equations involved in the underdetermined block.
    underdetermined_variables : tuple[str, ...]
        Variables that cannot be uniquely determined.
    well_determined_equations : tuple[str, ...]
        Equations in the well-determined square core.
    well_determined_variables : tuple[str, ...]
        Variables in the well-determined square core.
    matching_size : int
        Size of the maximum matching found.
    n_equations : int
        Total number of equations.
    n_variables : int
        Total number of variables.
    hybr_point : numpy.ndarray or None
        The point a full-system ``hybr`` solve reached, where the matching was
        re-checked and found incomplete (a root of the static system, in the order
        of the variables), or ``None`` when that solve did not converge and the
        diagnosis is the one at the guess.
    """

    def __init__(
        self,
        message: str,
        *,
        overdetermined_equations: Sequence[str] = (),
        overdetermined_variables: Sequence[str] = (),
        underdetermined_equations: Sequence[str] = (),
        underdetermined_variables: Sequence[str] = (),
        well_determined_equations: Sequence[str] = (),
        well_determined_variables: Sequence[str] = (),
        matching_size: int = 0,
        n_equations: int = 0,
        n_variables: int = 0,
        hybr_point: np.ndarray | None = None,
    ):
        super().__init__(message)
        self.hybr_point = None if hybr_point is None else np.asarray(hybr_point, dtype=float).copy()
        self.overdetermined_equations = tuple(overdetermined_equations)
        self.overdetermined_variables = tuple(overdetermined_variables)
        self.underdetermined_equations = tuple(underdetermined_equations)
        self.underdetermined_variables = tuple(underdetermined_variables)
        self.well_determined_equations = tuple(well_determined_equations)
        self.well_determined_variables = tuple(well_determined_variables)
        self.matching_size = int(matching_size)
        self.n_equations = int(n_equations)
        self.n_variables = int(n_variables)


class StructuralSingularityWarning(RuntimeWarning):
    """Emitted when :func:`steady` returns a point of a structurally singular model.

    Raised by default for a unit root and under the opt-in
    (``allow_singular=True`` or :func:`allow_structural_singularity`) for any other
    structure; see the module docstring. The returned steady state is one point of a
    continuum and depends on the guess; ``info`` carries the Dulmage-Mendelsohn sets
    under the same keys as :class:`StructuralSingularityError`.
    """


# The puremacro package directory (``.../puremacro/``), used to attribute the
# structural-singularity warning to the caller's frame.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

# Ambient default for ``steady(allow_singular=None)``: None (unit roots only),
# True (any structure hybr can satisfy) or False (always raise). A ContextVar rather
# than a module global so that the setting is scoped to one ``with`` block, thread
# and task.
_ALLOW_SINGULAR: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "puremacro_dsge_allow_structural_singularity", default=None
)


def _singular_policy(allow_singular: bool | None) -> bool | None:
    """``allow_singular``, or the setting of :func:`allow_structural_singularity` when it is None."""
    return _ALLOW_SINGULAR.get() if allow_singular is None else bool(allow_singular)


@contextlib.contextmanager
def allow_structural_singularity(allow: bool | None = True) -> Iterator[None]:
    """Scope in which :func:`steady` accepts (or refuses) structurally singular models.

    Sets the default of ``steady(allow_singular=None)`` for every call made inside
    the ``with`` block, including the calls that :func:`~puremacro.dsge.build`,
    :func:`~puremacro.dsge.build_dynare` and :func:`~puremacro.dsge.load_mod` make
    without forwarding the keyword. An explicit ``allow_singular=True/False`` passed
    to :func:`steady` still wins.

    Parameters
    ----------
    allow : bool or None, default True
        ``True`` accepts the full-system ``hybr`` point of any structurally singular
        model it can solve (with a :class:`StructuralSingularityWarning`);
        ``False`` raises :class:`StructuralSingularityError` for every structurally
        singular model, unit roots included; ``None`` restores the default
        (accept a unit root with a warning, raise otherwise).

    Examples
    --------
    >>> import puremacro.dsge as dsge                                   # doctest: +SKIP
    >>> from puremacro.dsge.steady import allow_structural_singularity  # doctest: +SKIP
    >>> with allow_structural_singularity():                            # doctest: +SKIP
    ...     m = dsge.build(eqs, variables=..., states=..., shocks=..., guess=...)
    >>> with allow_structural_singularity(False):                       # doctest: +SKIP
    ...     m = dsge.load_mod("model.mod")   # strict: unit roots raise too

    Notes
    -----
    Import it with ``from puremacro.dsge.steady import allow_structural_singularity``
    (``puremacro.dsge.steady`` is also the function :func:`steady`, which carries
    this context manager as an attribute).

    The setting lives in a :class:`contextvars.ContextVar`, so it applies to the
    current thread or asyncio task only. Threads and processes started inside the
    ``with`` block (``threading.Thread``, ``concurrent.futures`` pools,
    ``multiprocessing``) do not see it, unless the interpreter is configured to
    let new threads inherit the context; there, pass ``allow_singular=True``
    explicitly or enter the context manager inside the worker.
    """
    token = _ALLOW_SINGULAR.set(None if allow is None else bool(allow))
    try:
        yield
    finally:
        _ALLOW_SINGULAR.reset(token)


class _Vec:
    """Lightweight named vector supporting attribute, key, and index access."""
    __slots__ = ("_names", "_values", "_index", "_what")

    def __init__(self, names: Sequence[str], values: np.ndarray | Sequence[float], what: str = "variable"):
        object.__setattr__(self, "_names", tuple(names))
        object.__setattr__(self, "_values", np.asarray(values, dtype=float))
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(names)})
        object.__setattr__(self, "_what", what)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[self._index[name]]
        except KeyError:
            raise AttributeError(f"no {self._what} named {name!r}; declared: {list(self._names)}") from None

    def __getitem__(self, key: str | int | slice) -> Any:
        if isinstance(key, str):
            try:
                return self._values[self._index[key]]
            except KeyError:
                raise KeyError(f"no {self._what} named {key!r}; declared: {list(self._names)}") from None
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._names)

    def __repr__(self) -> str:
        body = ", ".join(f"{n}={v:.4g}" for n, v in zip(self._names, self._values))
        return f"<{self._what}s {body}>"


def hopcroft_karp(
    n_u: int,
    n_v: int,
    adj: list[list[int]],
) -> tuple[dict[int, int | None], dict[int, int | None]]:
    """Hopcroft-Karp maximum cardinality bipartite matching in O(|E| * sqrt(|V|))."""
    pair_u: dict[int, int | None] = {u: None for u in range(n_u)}
    pair_v: dict[int, int | None] = {v: None for v in range(n_v)}
    dist: dict[int | None, float] = {}
    inf = float("inf")

    def bfs() -> bool:
        queue: deque[int] = deque()
        for u in range(n_u):
            if pair_u[u] is None:
                dist[u] = 0.0
                queue.append(u)
            else:
                dist[u] = inf
        dist[None] = inf

        while queue:
            u = queue.popleft()
            if dist[u] < dist[None]:
                for v in adj[u]:
                    pu = pair_v[v]
                    if dist.get(pu, inf) == inf:
                        dist[pu] = dist[u] + 1.0
                        if pu is not None:
                            queue.append(pu)
        return dist[None] != inf

    def dfs(u: int | None) -> bool:
        if u is not None:
            for v in adj[u]:
                pu = pair_v[v]
                if dist.get(pu, inf) == dist[u] + 1.0:
                    if dfs(pu):
                        pair_v[v] = u
                        pair_u[u] = v
                        return True
            dist[u] = inf
            return False
        return True

    while bfs():
        for u in range(n_u):
            if pair_u[u] is None:
                dfs(u)

    return pair_u, pair_v


def dulmage_mendelsohn(
    n_u: int,
    n_v: int,
    adj: list[list[int]],
    pair_u: dict[int, int | None],
    pair_v: dict[int, int | None],
) -> dict[str, list[int]]:
    """Dulmage-Mendelsohn decomposition for bipartite graph structural singularity."""
    rev_adj: list[list[int]] = [[] for _ in range(n_v)]
    for u in range(n_u):
        for v in adj[u]:
            rev_adj[v].append(u)

    unmatched_u = [u for u in range(n_u) if pair_u[u] is None]
    unmatched_v = [v for v in range(n_v) if pair_v[v] is None]

    # 1. Overdetermined block: traverse alternating paths from unmatched equations
    visited_u_over: set[int] = set(unmatched_u)
    visited_v_over: set[int] = set()
    queue_u: deque[int] = deque(unmatched_u)
    while queue_u:
        u = queue_u.popleft()
        for v in adj[u]:
            if v not in visited_v_over:
                visited_v_over.add(v)
                pu = pair_v[v]
                if pu is not None and pu not in visited_u_over:
                    visited_u_over.add(pu)
                    queue_u.append(pu)

    # 2. Underdetermined block: traverse alternating paths from unmatched variables
    visited_v_under: set[int] = set(unmatched_v)
    visited_u_under: set[int] = set()
    queue_v: deque[int] = deque(unmatched_v)
    while queue_v:
        v = queue_v.popleft()
        for u in rev_adj[v]:
            if u not in visited_u_under:
                visited_u_under.add(u)
                pv = pair_u[u]
                if pv is not None and pv not in visited_v_under:
                    visited_v_under.add(pv)
                    queue_v.append(pv)

    # 3. Well-determined block: remaining vertices
    all_u = set(range(n_u))
    all_v = set(range(n_v))
    e_well = all_u - visited_u_over - visited_u_under
    v_well = all_v - visited_v_over - visited_v_under

    return {
        "overdetermined_equations": sorted(visited_u_over),
        "overdetermined_variables": sorted(visited_v_over),
        "underdetermined_equations": sorted(visited_u_under),
        "underdetermined_variables": sorted(visited_v_under),
        "well_determined_equations": sorted(e_well),
        "well_determined_variables": sorted(v_well),
    }


def tarjan_scc(n: int, graph: list[list[int]]) -> list[list[int]]:
    """Tarjan strongly connected components algorithm in topological execution order."""
    indices = [-1] * n
    lowlink = [-1] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []
    idx = 0

    for root in range(n):
        if indices[root] != -1:
            continue
        call_stack = [(root, 0)]
        indices[root] = lowlink[root] = idx
        idx += 1
        stack.append(root)
        on_stack[root] = True

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = graph[v]
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = idx
                    idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    lowlink[p] = min(lowlink[p], lowlink[v])
                if lowlink[v] == indices[v]:
                    scc: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        scc.append(w)
                        if w == v:
                            break
                    sccs.append(scc)

    return sccs


def _large_unit_incidence(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    points: Sequence[np.ndarray],
    incidence: np.ndarray,
) -> None:
    """Add, in place, the entries a derivative threshold misses because of units.

    A variable measured in units of 1e7 enters a ratio with a derivative of
    1e-7, below any fixed tolerance, although a one per cent change in it moves
    the equation. Such an entry is recognised by how the residual responds to
    the step: a thousand times larger relative step gives a response some
    thousand times larger, whereas the rounding left by a term that cancels in
    the steady state (``z - z(-1)``) does not grow.
    """
    for point in points:
        for j in np.flatnonzero(np.abs(point) > 1e2):
            responses = []
            for step in (1e-6, 1e-3):
                up, down = point.copy(), point.copy()
                up[j] *= 1.0 + step
                down[j] *= 1.0 - step
                try:
                    with np.errstate(all="ignore"):
                        responses.append(np.abs(
                            np.asarray(residual_fn(up), dtype=float)
                            - np.asarray(residual_fn(down), dtype=float)
                        ))
                except Exception:
                    break
            if len(responses) == 2 and np.all(np.isfinite(responses)):
                small, large = responses
                incidence[:, j] |= (small > 0.0) & (large > 30.0 * small)


def numeric_incidence_matrix(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_base: np.ndarray,
    n_points: int = 5,
    tol: float = 1e-8,
    seed: int = 42,
) -> np.ndarray:
    """Construct union numeric incidence matrix across random neighborhood points."""
    x0 = np.asarray(x_base, dtype=float)
    n_v = len(x0)
    r0 = np.asarray(residual_fn(x0), dtype=float)
    n_u = len(r0)

    rng = np.random.RandomState(seed)
    incidence = np.zeros((n_u, n_v), dtype=bool)

    points = [x0]
    for _ in range(max(0, n_points - 1)):
        pert = rng.uniform(-0.05, 0.05, size=n_v) * np.maximum(1.0, np.abs(x0))
        pt = x0 + pert
        points.append(pt)

    for pt in points:
        try:
            r_center = np.asarray(residual_fn(pt), dtype=float)
            if not np.all(np.isfinite(r_center)):
                continue
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            continue

        for j in range(n_v):
            h = 1e-6 * max(1.0, abs(pt[j]))
            pt_plus = pt.copy()
            pt_plus[j] += h
            try:
                r_plus = np.asarray(residual_fn(pt_plus), dtype=float)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                continue

            pt_minus = pt.copy()
            pt_minus[j] -= h
            try:
                r_minus = np.asarray(residual_fn(pt_minus), dtype=float)
                diff = np.abs(r_plus - r_minus) / (2.0 * h)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                diff = np.abs(r_plus - r_center) / h

            if np.any(np.isnan(diff)):
                continue
            incidence[:, j] |= (diff > tol)

    _large_unit_incidence(residual_fn, points[:2], incidence)

    # Fallback for any equation with no detected variables: mark variable with max derivative
    for i in range(n_u):
        if not np.any(incidence[i, :]):
            for j in range(n_v):
                h = 1e-6 * max(1.0, abs(x0[j]))
                x_p = x0.copy()
                x_p[j] += h
                try:
                    d = abs(residual_fn(x_p)[i] - r0[i]) / h
                    if d > 1e-12:
                        incidence[i, j] = True
                except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                    pass

    return incidence


# A level beyond this is taken to be in a unit of its own (currency, persons).
_LARGE_LEVEL = 1e2


def _term_sizes(residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, n_eq: int) -> np.ndarray:
    """Size of each variable's terms in each equation, ``|x_j df_i/dx_j|``."""
    terms = np.zeros((n_eq, len(x)))
    step = 1e-6
    with np.errstate(all="ignore"):
        for j in np.flatnonzero(np.isfinite(x) & (x != 0.0)):
            up, down = x.copy(), x.copy()
            up[j] *= 1.0 + step
            down[j] *= 1.0 - step
            try:
                moved = np.asarray(residual_fn(up), dtype=float) - np.asarray(residual_fn(down), dtype=float)
            except Exception:
                continue
            terms[:, j] = np.where(np.isfinite(moved), np.abs(moved), 0.0) / (2.0 * step)
    return terms


def _last_digit_noise(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, residuals: np.ndarray,
) -> np.ndarray:
    """How much each residual moves when the levels move in their last digits."""
    noise = np.zeros(len(residuals))
    with np.errstate(all="ignore"):
        for k in range(8):
            # From -8 to 8 units in the last place, unequal across levels and rounds.
            digits = np.floor(17.0 * np.modf(0.6180339887498949 * np.arange(1, len(x) + 1) + 0.4142135623730951 * k)[0]) - 8.0
            nearby = x * (1.0 + np.finfo(float).eps * digits)
            try:
                moved = np.abs(np.asarray(residual_fn(nearby), dtype=float) - residuals)
            except Exception:
                continue
            noise = np.maximum(noise, np.where(np.isfinite(moved), moved, 0.0))
    return noise


def _ran_off(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, start: np.ndarray, tol: float,
) -> bool:
    """Whether rounding at the levels ``x`` hides more than ``tol`` of an equation, and at ``start`` did not.

    ``p = p(-1) + pi`` has no steady state when ``pi`` is 0.01, but at ``p = 5e14`` the sum
    ``p + pi`` is ``p``. Where the equations leave a level free, a root finder can run it up to
    such a size, and the equation then says nothing (:func:`_steady_violation` reads it as
    rounding). Where they determine every level, as in an identity in billions, it is no reason
    to doubt ``x``.
    """
    def hidden(levels: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            residuals = np.asarray(residual_fn(levels), dtype=float)
        terms = _term_sizes(residual_fn, levels, len(residuals)).sum(axis=1)
        return np.maximum(1e-12 * terms, 4.0 * _last_digit_noise(residual_fn, levels, residuals))

    at_x = hidden(x)
    return bool(np.any(at_x > tol)) and bool(np.any(at_x > np.maximum(tol, 100.0 * hidden(start))))


# A direction in which the Jacobian of the static model, with its coefficients scaled to one,
# is this small relative to its largest one is a level that the steady state leaves free.
FREE_LEVEL_TOL = 1e-10


def _joint_terms(residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, n_eq: int) -> np.ndarray:
    """A quick reading of the terms of each equation: its response when every level moves at once.

    At most the sum of :func:`_term_sizes`, and less where the responses offset each other.
    """
    # Unequal steps, so that terms that offset each other at equal steps still show.
    move = 1e-6 * (0.5 + 0.5 * np.modf(0.6180339887498949 * np.arange(1, len(x) + 1))[0])
    try:
        with np.errstate(all="ignore"):
            moved = np.asarray(residual_fn(x * (1.0 + move)), dtype=float) - np.asarray(
                residual_fn(x * (1.0 - move)), dtype=float)
    except Exception:
        return np.zeros(n_eq)
    return np.where(np.isfinite(moved), np.abs(moved), 0.0) / 2e-6


def _own_levels(size: np.ndarray, level: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """``(own, terms)``: the levels that are not a zero with rounding, and the terms they give each equation.

    ``size`` holds the derivatives of the equations, in absolute value. A level below ``tol``
    counts when some equation sets it against another level: marginal utility of 1e-12 against
    consumption in ``lam = c^(-gamma)``, but not ``z`` of 1e-17 in ``y = exp(z)*k^alpha``.
    """
    parts, own = size * level, level > tol
    while True:
        terms = parts[:, own].sum(axis=1)
        joins = ~own & np.any((terms[:, None] > 0.0) & (parts > 1e-6 * terms[:, None]), axis=0)
        if not np.any(joins):
            return own, terms
        own |= joins


def _own_scales(size: np.ndarray, level: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """``(1/height, unit)``: the size of the terms of each equation and the unit of each variable.

    The unit of a variable is its level. That of a zero is the change that would move an
    equation by the size of its terms.
    """
    own, terms = _own_levels(size, level, tol)
    weight = np.max(np.divide(size, terms[:, None], out=np.zeros_like(size), where=terms[:, None] > 0.0),
                    axis=0, initial=0.0)
    unit = np.where(own, level, 1.0 / np.where(weight > 0.0, weight, 1.0))
    height = np.max(size * unit, axis=1, initial=0.0)
    return 1.0 / np.where(height > 0.0, height, 1.0), unit


def _hold_at_zero(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, small: np.ndarray, jacobian: np.ndarray,
) -> bool:
    """Whether the equations of the levels ``small`` hold to six digits when those levels are zero.

    The equations of a multiplier contain nothing but multipliers when its constraint costs
    nothing. ``lam = c^(-gamma)`` does not hold at zero, however small marginal utility is.
    """
    at_zero = np.where(small, 0.0, x)
    theirs = np.any(jacobian[:, small] != 0.0, axis=1)
    with np.errstate(all="ignore"):
        residuals = np.abs(np.asarray(residual_fn(at_zero), dtype=float))[theirs]
    terms = _term_sizes(residual_fn, at_zero, len(jacobian)).sum(axis=1)[theirs]
    return bool(np.all(residuals <= 1e-6 * terms))


def _levels_off(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, tol: float, *, typed: bool = True,
) -> np.ndarray:
    """The levels that a Newton step moves by more than 1e-6 of their size.

    The step is taken in the units of the model, so it sees that the capital stock is wrong
    where the residual of its Euler equation, in units of marginal utility, is 1e-12. A level
    that is zero to within ``tol`` does not count and, with ``typed=True``, neither does one that
    is right to three digits and to within ``tol``. Nor do levels below ``tol`` that can be zero
    (:func:`_hold_at_zero`): the multipliers of constraints that cost nothing, which a solver
    returns as 1e-30.
    """
    off = np.zeros(len(x), dtype=bool)
    try:
        with np.errstate(all="ignore"):
            f = np.asarray(residual_fn(x), dtype=float)
            jacobian = _difference_jacobian(residual_fn, x)
            jacobian = np.where(np.isfinite(jacobian), jacobian, 0.0)
            rows, cols = _own_scales(np.abs(jacobian), np.abs(x), tol)
            u, s, vt = np.linalg.svd(rows[:, None] * jacobian * cols)
            fixed = s > FREE_LEVEL_TOL * s[0]
            right = x - cols * (vt[fixed].T @ ((u.T[fixed] @ (rows * f)) / s[fixed]))
    except Exception:
        return off
    if not np.all(np.isfinite(right)):
        return off
    gap, high = np.abs(x - right), np.maximum(np.abs(x), np.abs(right))
    own, _ = _own_levels(np.abs(jacobian), high, tol)
    near = (gap <= tol) & (~own | (typed & (gap <= 1e-3 * np.abs(x))))
    off = (gap > 1e-6 * high) & ~near
    small = (np.abs(x) <= tol) & (off | ~own)
    if np.any(off & small) and _hold_at_zero(residual_fn, x, small, jacobian):
        off &= ~small
    return off


def _steady_violation(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    residuals: np.ndarray,
    tol: float,
) -> np.ndarray:
    """How far each equation is from holding at ``x``, to compare with ``tol``.

    The absolute residual, except where the size of the terms makes it say something
    else. An accounting identity in billions cannot hold to 1e-8: a residual
    below 1e-12 of the terms of its equation, or no larger than what the last
    digits of the levels do to it, is rounding and counts as zero. And marginal
    utility is 1e-9 at a consumption in billions, or at one of 16 with a risk aversion
    of 7.5, so its Euler equation "holds" to 1e-8 at any capital stock: when the terms of
    an equation are smaller than one and a level in it is off (:func:`_levels_off`), a
    residual above 1e-6 of them is reported relative to them. The equation
    ``z = 0.9*z(-1)`` at ``z = 1e-17`` holds: that level is a zero with rounding.
    Residuals that are not finite become infinite.
    """
    size = np.abs(np.asarray(residuals, dtype=float))
    size = np.where(np.isfinite(size), size, np.inf)
    x = np.asarray(x, dtype=float)
    above = np.isfinite(size) & (size > tol)
    if not np.any(above) and not np.any(size > 1e-7 * _joint_terms(residual_fn, x, len(size))):
        return size
    by_variable = _term_sizes(residual_fn, x, len(size))
    terms = by_variable.sum(axis=1)
    faint = ~above & (terms > 0.0) & (terms < 1.0) & (size > 1e-6 * terms)
    if np.any(faint):
        faint &= np.any(by_variable[:, _levels_off(residual_fn, x, tol)] > 0.0, axis=1)
    rounding = above & (size <= 1e-12 * terms)
    if np.any(above & ~rounding):
        rounding |= above & (size <= 4.0 * _last_digit_noise(residual_fn, x, np.asarray(residuals, dtype=float)))
    size[faint] /= terms[faint]
    size[rounding] = 0.0
    return size


def _level_order(
    blocks: Sequence[np.ndarray], states: Sequence[int], variables: Sequence[str],
) -> list[int]:
    """The variables in the order in which they keep their level where a unit root leaves it free.

    ``blocks`` are the derivatives of the equations with respect to the variables at each date.
    The level that stays is that of the variable with the unit root, and those that depend on
    it follow: technology ``z = z(-1) + e`` stays, output and capital move with the parameters.
    So the ``states`` go first, because the free level is an initial condition; among them, the
    variable that the fewest others determine; then one whose law of motion is written in
    changes. The name decides what is left, so the order of the variables never matters.
    """
    n = len(variables)
    by_date = np.array([np.asarray(block, dtype=float) for block in blocks])
    total, size = by_date.sum(axis=0), np.abs(by_date).sum(axis=0)
    enters = size > 0.0
    _, equation = hopcroft_karp(n, n, [list(np.flatnonzero(row)) for row in enters])
    behind = np.eye(n, dtype=bool)
    for j, i in equation.items():
        behind[j] |= True if i is None else enters[i]
    for _ in range(max(n, 2).bit_length()):
        behind = (behind.astype(float) @ behind.astype(float)) > 0.0
    in_changes = np.any(enters & (np.abs(total) <= 1e-6 * size), axis=0)
    first = set(states)
    return sorted(range(n), key=lambda j: (
        j not in first, int(behind[j].sum()), not in_changes[j], str(variables[j])))


def _held_levels(
    jacobian: np.ndarray, scales: tuple[np.ndarray, np.ndarray], order: Sequence[int],
) -> list[int]:
    """The variables that keep their level where the static ``jacobian`` leaves one free."""
    rows, cols = scales
    _, s, vt = np.linalg.svd(rows[:, None] * jacobian * cols)
    free = ~(s > FREE_LEVEL_TOL * s[0])
    return _pinning_variables(vt[free].T, order) if np.any(free) else []


def _pinning_variables(null: np.ndarray, order: Sequence[int]) -> list[int]:
    """The first variables of ``order`` whose levels fix every direction in the columns of ``null``."""
    rest, candidates = null.copy(), np.asarray(order)
    held: list[int] = []
    for _ in range(null.shape[1]):
        size = np.linalg.norm(rest[candidates], axis=1)
        held.append(int(candidates[np.argmax(size > 0.01 * size.max())]))
        unit = rest[held[-1]] / np.linalg.norm(rest[held[-1]])
        rest = rest - np.outer(rest @ unit, unit)
    return held


def _newton_in_own_units(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    jacobian_fn: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    scales: tuple[np.ndarray, np.ndarray],
    tol: float,
    *,
    levels: tuple[np.ndarray, Sequence[int]] | None = None,
    regular: bool = False,
) -> np.ndarray | None:
    """Steady state by damped Newton steps from ``start``, or ``None``.

    ``scales`` are the row and column factors that bring the coefficients of the Jacobian close
    to one: whether it is singular, how long a step is and whether the residuals fall is judged
    in those units, so that writing a variable in millions changes nothing. The steps go on
    until rounding stops them, and the point is accepted by :func:`_steady_violation`.

    Where the static Jacobian is singular the model leaves a level free (a unit root), and a
    least-squares step would leave it wherever ``start`` had it. With ``levels = (values,
    order)``, the first variables of ``order`` that fix such a level keep their ``values``, so
    the answer does not depend on ``start``. ``regular=True`` gives ``None`` there instead.
    """
    start = np.asarray(start, dtype=float)
    x = _newton_steps(residual_fn, jacobian_fn, start, scales, levels=levels, regular=regular)
    if x is None:
        return None
    # A level of zero that only rounding moved is zero: a positive one would be read in logs.
    cols = scales[1]
    x = np.where((start == 0.0) & (np.abs(x / cols) < 1e-15 * np.max(np.abs(x / cols), initial=0.0)), 0.0, x)
    violation = _steady_violation(residual_fn, x, np.asarray(residual_fn(x), dtype=float), tol)
    return x if np.max(violation, initial=0.0) <= tol else None


def _newton_steps(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    jacobian_fn: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    scales: tuple[np.ndarray, np.ndarray],
    *,
    levels: tuple[np.ndarray, Sequence[int]] | None = None,
    regular: bool = False,
) -> np.ndarray | None:
    """Where the damped steps of :func:`_newton_in_own_units` stop, or ``None`` if they cannot start."""
    rows, cols = scales

    def step_at(x: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            with np.errstate(all="ignore"):
                f = rows * np.asarray(residual_fn(x), dtype=float)
                u, s, vt = np.linalg.svd(rows[:, None] * jacobian_fn(x) * cols)
        except Exception:
            return np.inf, x
        free = ~(s > FREE_LEVEL_TOL * s[0])
        if regular and np.any(free):
            return np.inf, x
        step = vt[~free].T @ ((u.T[~free] @ f) / s[~free])
        size = np.max(np.abs(f), initial=0.0)
        if levels is not None and np.any(free):
            null, held = vt[free].T, _pinning_variables(vt[free].T, levels[1])
            off = ((x - levels[0]) / cols)[held]
            step = step + null @ np.linalg.solve(null[held], off - step[held])
            size = max(size, np.max(np.abs(off)))
        return (float(size), cols * step) if np.isfinite(size) else (np.inf, x)

    x = start
    size, step = step_at(x)
    for _ in range(30):
        if not 0.0 < size < np.inf:
            break
        short = np.max(np.abs(step / cols)) <= 1e-7 * np.max(np.abs(x / cols))
        share = 1.0
        ahead = step_at(x - step)
        while not ahead[0] < size and not short and share > 1e-3:
            share *= 0.5
            ahead = step_at(x - share * step)
        if not ahead[0] < size:
            break
        done = short and ahead[0] > 0.5 * size
        x = x - share * step
        size, step = ahead
        if done:
            break
    return x if np.isfinite(size) else None


def _units_at(residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(height, unit)``: the size of each equation's terms and of each variable where a level
    is large, one elsewhere."""
    large = np.isfinite(x) & (np.abs(x) > _LARGE_LEVEL)
    by_variable = _term_sizes(residual_fn, x, len(x))
    terms = by_variable.sum(axis=1)
    height = np.where(np.any(by_variable[:, large] > 0.0, axis=1) & (terms > 0.0), terms, 1.0)
    return height, np.where(large, np.abs(x), 1.0)


def _difference_jacobian(residual_fn: Callable[[np.ndarray], np.ndarray], y: np.ndarray) -> np.ndarray:
    """Derivatives by central differences relative to each level."""
    steps = 1e-6 * np.where(y != 0.0, np.abs(y), 1.0)
    return np.column_stack([
        (np.asarray(residual_fn(y + e), dtype=float) - np.asarray(residual_fn(y - e), dtype=float))
        / (2.0 * h) for h, e in zip(steps, np.diag(steps))])


def _newton_from(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, tol: float,
    units: tuple[np.ndarray, np.ndarray],
) -> np.ndarray | None:
    """:func:`_newton_in_own_units` with derivatives by differences relative to each level."""
    height, unit = units
    return _newton_in_own_units(
        residual_fn, lambda y: _difference_jacobian(residual_fn, y), x, (1.0 / height, unit), tol)


def _newton_by_terms(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, tol: float,
) -> np.ndarray | None:
    """Damped Newton steps from ``x`` with each equation in units of its own terms, or ``None``.

    The units are taken again on the way, because the terms of an equation in marginal utility
    can change by orders of magnitude between ``x`` and the steady state.
    """
    def jacobian(y: np.ndarray) -> np.ndarray:
        return _difference_jacobian(residual_fn, y)

    y = np.asarray(x, dtype=float)
    for _ in range(4):
        with np.errstate(all="ignore"):
            size = np.abs(jacobian(y))
        moved = _newton_steps(
            residual_fn, jacobian, y, _own_scales(np.where(np.isfinite(size), size, 0.0), np.abs(y), tol))
        if moved is None:
            return None
        arrived = np.array_equal(moved, y)
        y = moved
        if arrived or not np.any(_levels_off(residual_fn, y, tol, typed=False)):
            break
    residuals = np.asarray(residual_fn(y), dtype=float)
    return y if np.max(_steady_violation(residual_fn, y, residuals, tol), initial=0.0) <= tol else None


def _solve_in_own_units(
    residual_fn: Callable[[np.ndarray], np.ndarray], starts: Sequence[np.ndarray], tol: float,
) -> np.ndarray | None:
    """Root of the system with its levels and equations in units of their own, or ``None``.

    ``starts`` are the point where a solver stopped and, optionally, the one it left from. First
    large levels and their equations are scaled to one (:func:`_solve_at_large_levels`). Then
    every equation is taken in units of its terms (:func:`_newton_by_terms`), if a level is large
    or the residuals of the first point are within ``tol`` only because the terms are small.
    """
    points = [x for x in (np.asarray(start, dtype=float) for start in starts) if np.all(np.isfinite(x))]
    large = [bool(np.any(np.abs(x) > _LARGE_LEVEL)) for x in points]
    for x, scaled in zip(points, large):
        found = _solve_at_large_levels(residual_fn, x, tol) if scaled else None
        if found is not None:
            return found
    if not points or not (any(large) or np.max(
            np.abs(np.asarray(residual_fn(points[0]), dtype=float)), initial=0.0) <= tol):
        return None
    for x in points:
        try:
            found = _newton_by_terms(residual_fn, x, tol)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if found is not None:
            return found
    return None


def _solve_at_large_levels(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, tol: float,
) -> np.ndarray | None:
    """Root from ``x`` with large levels and their equations scaled to one, or ``None``."""
    height, unit = _units_at(residual_fn, x)
    try:
        with np.errstate(all="ignore"):
            sol = scipy.optimize.root(
                lambda z: np.asarray(residual_fn(z * unit), dtype=float) / height,
                x / unit, method="hybr", tol=1e-12)
            found = np.asarray(sol.x, dtype=float) * unit
            residuals = np.asarray(residual_fn(found), dtype=float)
        if np.all(np.isfinite(found)) and np.max(_steady_violation(residual_fn, found, residuals, tol)) <= tol:
            return found
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return _newton_from(residual_fn, x, tol, (height, unit))


def _settle_small_terms(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, tol: float,
) -> np.ndarray:
    """``x``, or the steady state next to it if ``tol`` left a level off by more than 1e-6 of its size.

    That happens where the terms of an equation are small: a residual of 1e-10 says little about
    a marginal utility of 1e-9.
    """
    size = np.abs(np.asarray(residual_fn(x), dtype=float))
    if not np.any(size > 1e-7 * _joint_terms(residual_fn, x, len(size))) or not np.any(
            _levels_off(residual_fn, x, tol, typed=False)):
        return x
    finer = _newton_by_terms(residual_fn, x, tol)
    return x if finer is None else finer


def _warn_if_singular(info: Mapping[str, Any]) -> None:
    """Show the diagnosis of a structurally singular steady state."""
    # Attribute the warning to the first frame outside the puremacro package
    # (the user's steady()/build()/load_mod() call), so the default filter
    # shows it once per call site rather than once per library line.
    if info.get("structurally_singular"):
        frame: Any = sys._getframe(0)
        level = 1
        while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
            frame = frame.f_back
            level += 1
        warnings.warn(
            StructuralSingularityWarning(info.get("singularity_diagnosis", "structurally singular")),
            stacklevel=level,
        )


def _params_to_dict(params: Any) -> dict[str, float]:
    if hasattr(params, "_names") and hasattr(params, "_values"):
        return {n: float(v) for n, v in zip(params._names, params._values)}
    if isinstance(params, Mapping):
        return {k: float(v) for k, v in params.items()}
    return {}


def _real_residuals(values: Any) -> np.ndarray:
    """``values`` as floats, NaN where an equation has no real value.

    A power of a negative number, such as ``(1/bet - 1)^0.33`` with ``bet > 1``, is complex.
    """
    out = np.asarray(values)
    if np.iscomplexobj(out):
        out = np.where(out.imag == 0.0, out.real, np.nan)
    return np.asarray(out, dtype=float)


def _create_residual_evaluator(
    equations: Callable,
    variables: Sequence[str],
    shocks: Sequence[str] | None,
    default_params: Any,
) -> tuple[Callable[..., np.ndarray], int]:
    """Wrap equations into a standard (x_arr, params) -> resid callable.

    With ``dated=True`` the callable takes the levels at each date one after the other: lead,
    current and lag (call mode 5) or next and current (call mode 4).
    """
    var_tuple = tuple(variables)
    shock_tuple = tuple(shocks or ())
    def_params = _params_to_dict(default_params)

    # Probe signature
    x_test = np.ones(len(var_tuple))
    x_v = _Vec(var_tuple, x_test, "variable")
    e_v = _Vec(shock_tuple, np.zeros(len(shock_tuple)), "shock")
    p_v = _Vec(list(def_params.keys()), list(def_params.values()), "parameter")

    call_mode = 0  # 5: dynare, 4: build, 2: (x, p), 1: (x)

    try:
        res = equations(x_v, x_v, x_v, e_v, p_v)
        if hasattr(res, "__len__"):
            call_mode = 5
    except TypeError:
        pass

    if call_mode == 0:
        try:
            res = equations(x_v, x_v, e_v, p_v)
            if hasattr(res, "__len__"):
                call_mode = 4
        except TypeError:
            pass

    if call_mode == 0:
        try:
            res = equations(x_test, def_params)
            if hasattr(res, "__len__"):
                call_mode = 2
        except TypeError:
            pass

    if call_mode == 0:
        call_mode = 1

    def evaluate(
        x_arr: np.ndarray, params: Mapping[str, float] | None = None, dated: bool = False,
    ) -> np.ndarray:
        p_dict = def_params if params is None else _params_to_dict(params)
        dates = [_Vec(var_tuple, level, "variable") for level in np.reshape(x_arr, (-1, len(var_tuple)))]
        if call_mode == 5:
            e_vec = _Vec(shock_tuple, np.zeros(len(shock_tuple)), "shock")
            p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), "parameter")
            return _real_residuals(equations(*(dates if dated else dates * 3), e_vec, p_vec))
        elif call_mode == 4:
            e_vec = _Vec(shock_tuple, np.zeros(len(shock_tuple)), "shock")
            p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), "parameter")
            return _real_residuals(equations(*(dates if dated else dates * 2), e_vec, p_vec))
        elif call_mode == 2:
            return np.asarray(equations(x_arr, p_dict), dtype=float)
        else:
            return np.asarray(equations(x_arr), dtype=float)

    return evaluate, call_mode


def _solve_singleton_block(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_curr: np.ndarray,
    var_idx: int,
    eq_idx: int,
    tol: float,
) -> float:
    """Solve a 1D singleton equation for one unknown variable."""
    x0 = float(x_curr[var_idx])

    def g(val: float) -> float:
        x_tmp = x_curr.copy()
        x_tmp[var_idx] = val
        res = residual_fn(x_tmp)
        return float(res[eq_idx])

    g0 = g(x0)
    if abs(g0) <= tol:
        return x0

    # Try bracket search for brentq
    bracket = None
    deltas = [0.05, 0.2, 1.0, 5.0, 20.0, 100.0, 500.0, 2000.0]
    for d in deltas:
        for val_other in (x0 - d, x0 + d):
            try:
                g_other = g(val_other)
                if np.isfinite(g_other) and g0 * g_other < 0:
                    a, b = min(x0, val_other), max(x0, val_other)
                    bracket = (a, b)
                    break
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                continue
        if bracket is not None:
            break

    if bracket is not None:
        try:
            sol = scipy.optimize.root_scalar(g, bracket=bracket, method="brentq", xtol=1e-12, rtol=1e-12)
            if sol.converged:
                return float(sol.root)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            pass

    # Try secant
    x1 = x0 + 0.01 if abs(x0) < 1.0 else x0 * 1.01
    try:
        sol = scipy.optimize.root_scalar(g, x0=x0, x1=x1, method="secant", xtol=1e-12)
        if sol.converged and abs(g(sol.root)) <= max(tol, 1e-6):
            return float(sol.root)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        pass

    # Fallback to 1D hybr
    sol_root = scipy.optimize.root(lambda v: [g(v[0])], [x0], method="hybr", tol=1e-12)
    if sol_root.success:
        return float(sol_root.x[0])

    # Fallback to relaxed tol hybr
    sol_root2 = scipy.optimize.root(lambda v: [g(v[0])], [x0], method="hybr", tol=tol)
    if sol_root2.success:
        return float(sol_root2.x[0])

    return x0


def _solve_coupled_block(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_curr: np.ndarray,
    var_indices: list[int],
    eq_indices: list[int],
    sub_algo: str,
    tol: float,
) -> np.ndarray:
    """Solve a coupled block of m equations in m variables."""
    m_vars = list(var_indices)
    m_eqs = list(eq_indices)
    xi_0 = x_curr[m_vars].copy()

    def block_res(v: np.ndarray) -> np.ndarray:
        x_tmp = x_curr.copy()
        x_tmp[m_vars] = v
        r = residual_fn(x_tmp)
        return r[m_eqs]

    method = "hybr" if sub_algo == "block" else sub_algo
    sol = scipy.optimize.root(block_res, xi_0, method=method, tol=1e-12)
    if not sol.success or np.max(np.abs(sol.fun)) > tol:
        relaxed = scipy.optimize.root(block_res, xi_0, method=method, tol=tol)
        if relaxed.success and np.max(np.abs(relaxed.fun)) <= tol:
            sol = relaxed

    if not sol.success and method != "lm":
        lm_sol = scipy.optimize.root(block_res, xi_0, method="lm")
        if lm_sol.success and np.max(np.abs(lm_sol.fun)) <= tol:
            sol = lm_sol

    return np.asarray(sol.x, dtype=float)


#: Incidence lists, the two sides of the maximum matching, and its size (:func:`_structure_at`).
_Structure = tuple[list[list[int]], dict[int, "int | None"], dict[int, "int | None"], int]


def _structure_at(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    n_vars: int,
) -> _Structure:
    """Numeric incidence (5-point union) and maximum matching at ``x``."""
    inc = numeric_incidence_matrix(residual_fn, x, n_points=5)
    adj = [[j for j in range(n_vars) if inc[i, j]] for i in range(n_vars)]
    pair_u, pair_v = hopcroft_karp(n_vars, n_vars, adj)
    matching_size = sum(1 for u in pair_u if pair_u[u] is not None)
    return adj, pair_u, pair_v, matching_size


def _singularity_report(
    adj: list[list[int]],
    pair_u: dict[int, int | None],
    pair_v: dict[int, int | None],
    matching_size: int,
    variables: Sequence[str],
    eq_names: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Dulmage-Mendelsohn sets by name, plus the human-readable diagnosis."""
    n_vars = len(variables)
    dm = dulmage_mendelsohn(n_vars, n_vars, adj, pair_u, pair_v)
    report: dict[str, Any] = {
        "overdetermined_equations": [eq_names[i] for i in dm["overdetermined_equations"]],
        "overdetermined_variables": [variables[j] for j in dm["overdetermined_variables"]],
        "underdetermined_equations": [eq_names[i] for i in dm["underdetermined_equations"]],
        "underdetermined_variables": [variables[j] for j in dm["underdetermined_variables"]],
        "well_determined_equations": [eq_names[i] for i in dm["well_determined_equations"]],
        "well_determined_variables": [variables[j] for j in dm["well_determined_variables"]],
        "matching_size": int(matching_size),
    }
    over_eqs, over_vars = report["overdetermined_equations"], report["overdetermined_variables"]
    under_eqs, under_vars = report["underdetermined_equations"], report["underdetermined_variables"]
    well_eqs, well_vars = report["well_determined_equations"], report["well_determined_variables"]

    lines = [
        f"Model is structurally singular in steady state (maximum bipartite matching size: {matching_size} / {n_vars})."
    ]
    if over_eqs:
        lines.append(
            f"- Over-determined block ({len(over_eqs)} equations constrain {len(over_vars)} variables):"
        )
        lines.append(f"  Equations: {over_eqs}")
        lines.append(f"  Variables: {over_vars}")
    if under_vars:
        lines.append(
            f"- Under-determined block ({len(under_vars)} variables appear in only {len(under_eqs)} equations):"
        )
        lines.append(f"  Variables: {under_vars}")
        lines.append(f"  Equations: {under_eqs}")
    if well_eqs:
        lines.append(
            f"- Well-determined core: {len(well_eqs)} equations in {len(well_vars)} variables."
        )
    return report, "\n".join(lines)


# Every backticked snippet here must run as written (a test executes them).
_OPT_IN_HINT = (
    "The steady state is not locally unique. To accept the point a full-system hybr "
    "solve reaches from the guess (it depends on the guess), pass allow_singular=True "
    "to steady(), build(), build_dynare() or load_mod(), or import "
    "`from puremacro.dsge import allow_structural_singularity` and wrap the call in "
    "`with allow_structural_singularity():`; "
    "alternatively supply steady_state= explicitly."
)


_RAN_OFF = (
    "\nA full-system hybr solve from the guess ran a level that the equations leave free up to where "
    "rounding hides them, which is not a steady state. A price level with p = p(-1) + pi has none "
    "unless pi is zero: write the model in growth rates or in deviations from the trend."
)


def _is_identity_rows_only(report: Mapping[str, Any]) -> bool:
    """True when every over-determined equation involves no variable (``0 = 0``).

    That is the static image of a unit-root law of motion: the equation carries
    no steady-state information and leaves the under-determined levels free.
    """
    return bool(report["overdetermined_equations"]) and not report["overdetermined_variables"]


def _dates_determine_every_variable(
    dated_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, n_dates: int,
) -> bool:
    """True when the equations match every variable once each date counts as an unknown.

    A static system without a complete matching then lacks one only because the coefficients
    of a variable at different dates add up to zero: a unit root.
    """
    n = len(x)
    by_date = numeric_incidence_matrix(dated_fn, np.tile(x, n_dates), n_points=5)
    incidence = np.asarray(by_date.reshape(n, n_dates, n).any(axis=1))
    pairs, _ = hopcroft_karp(n, n, [list(np.flatnonzero(row)) for row in incidence])
    return all(match is not None for match in pairs.values())


def _resolve_incomplete_matching(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_init: np.ndarray,
    variables: Sequence[str],
    eq_names: Sequence[str],
    tol: float,
    allow_singular: bool | None,
    structure_at_guess: _Structure | None,
    reason: str,
    dated: tuple[Callable[[np.ndarray], np.ndarray], int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Full-system hybr solve when the block decomposition cannot be used.

    ``reason`` is ``"structural_singularity"`` (no complete matching at the guess)
    or ``"nonfinite_initial_residual"`` (no incidence can be computed at the guess).
    The structure is re-checked at the hybr point: a complete matching there
    returns the root as a regular steady state; an incomplete one is accepted
    (``info["structurally_singular"] = True``) when ``allow_singular`` is True, or
    when it is None and the singularity is that of a unit root (identity rows, or
    :func:`_dates_determine_every_variable`); otherwise
    :class:`StructuralSingularityError` is raised. ``dated`` is the residual of
    the levels at each date, and the number of dates.
    """
    n_vars = len(variables)
    x_fb: np.ndarray | None = None
    info_fb: dict = {}
    fb_error: BaseException | None = None
    try:
        x_fb, info_fb = _solve_direct_system(residual_fn, x_init, method="hybr", tol=tol)
    except (SteadyStateError, ValueError, ArithmeticError, np.linalg.LinAlgError, Exception) as exc:
        fb_error = exc

    if x_fb is None and structure_at_guess is None:
        # Non-finite residual at the guess and hybr did not converge: nothing
        # structural can be said, keep the solver's own error.
        assert fb_error is not None
        raise fb_error
    structure = _structure_at(residual_fn, x_fb, n_vars) if x_fb is not None else structure_at_guess
    assert structure is not None
    info_fb["fallback_from_block"] = True
    info_fb["fallback_reason"] = reason
    if structure_at_guess is not None:
        info_fb["matching_size_at_guess"] = int(structure_at_guess[3])

    if x_fb is not None and structure[3] == n_vars:
        # Regular at the root: the incomplete matching was local to the guess
        # (or the guess could not be evaluated). The root is structurally regular.
        info_fb["structurally_singular"] = False
        info_fb["matching_size"] = int(structure[3])
        if reason == "structural_singularity":
            info_fb["fallback_reason"] = "incomplete_matching_at_guess"
        _LOG.info(
            "steady: block decomposition not used (%s); a full-system hybr solve found a "
            "root with a complete matching (max residual %.3e).",
            info_fb["fallback_reason"], float(info_fb["max_residual"]),
        )
        return x_fb, info_fb

    kind, report, diagnosis = _singularity_kind(
        structure, x_init if x_fb is None else x_fb, variables, eq_names, dated)
    held: list[int] = []
    if dated is not None and dated[1] == 3 and kind != "general" and allow_singular is not False:
        kept = _at_the_levels_of_the_guess(
            residual_fn, [x for x in (x_fb, x_init) if x is not None], x_init, dated[0], variables, tol)
        if kept is not None:
            if x_fb is None:
                info_fb.update(solve_algo="newton", converged=True)
            x_fb, held = kept
            info_fb["max_residual"] = float(np.max(np.abs(residual_fn(x_fb))))
    ran_off = x_fb is not None and not held and _ran_off(residual_fn, x_fb, x_init, tol)
    if x_fb is None or ran_off:
        raise StructuralSingularityError(
            _singularity_report(*structure, variables, eq_names)[1]
            + (_RAN_OFF if ran_off else
               "\n(A full-system hybr solve from the guess did not converge either.)"),
            n_equations=n_vars,
            n_variables=n_vars,
            hybr_point=None,
            **report,
        ) from fb_error
    info_fb.update(_accepted_singularity(
        kind, report, diagnosis, allow_singular, x_fb, float(info_fb["max_residual"]),
        "the level of the guess (initval)", [variables[j] for j in held]))
    return x_fb, info_fb


def _singularity_kind(
    structure: _Structure, x: np.ndarray, variables: Sequence[str], eq_names: Sequence[str],
    dated: tuple[Callable[[np.ndarray], np.ndarray], int] | None,
) -> tuple[str, dict[str, Any], str]:
    """``(kind, report, diagnosis)`` of an incomplete matching at ``x``."""
    report, diagnosis = _singularity_report(*structure, variables, eq_names)
    if _is_identity_rows_only(report):
        return "identity_rows", report, diagnosis + (
            "\nEvery over-determined equation involves no variable (0 = 0 in the steady "
            "state), the static form of a unit-root law of motion such as z = z(-1) + e: "
            "the levels of the under-determined variables are free."
        )
    if dated is not None and _dates_determine_every_variable(dated[0], x, dated[1]):
        return "unit_root", report, diagnosis + (
            "\nEvery variable is determined once its dates count separately, as in "
            "p = p(-1) + pi, which only says pi = 0 in the steady state: the model has a unit "
            "root and the levels of the under-determined variables are free."
        )
    return "general", report, diagnosis


def _accepts_singular(kind: str, allow_singular: bool | None) -> bool:
    """Whether a structurally singular model of this ``kind`` is solved, with a warning."""
    return allow_singular is True or (allow_singular is None and kind != "general")


def _accepted_singularity(
    kind: str, report: Mapping[str, Any], diagnosis: str, allow_singular: bool | None,
    x: np.ndarray, max_residual: float, which_level: str, kept: Sequence[str],
) -> dict[str, Any]:
    """What ``info`` says of a structurally singular point ``x``, or :class:`StructuralSingularityError`.

    ``kept`` are the variables that keep the level a unit root leaves free, and ``which_level``
    says where that level comes from.
    """
    if not _accepts_singular(kind, allow_singular):
        raise StructuralSingularityError(
            diagnosis
            + f"\nA full-system hybr solve from the guess reached a point with max residual "
            f"{max_residual:.3e}, where the matching is still incomplete. "
            + _OPT_IN_HINT,
            n_equations=len(x),
            n_variables=len(x),
            hybr_point=x,
            **report,
        )
    return {
        "structurally_singular": True,
        "singularity_kind": kind,
        **report,
        "levels_kept": list(kept),
        "singularity_diagnosis": diagnosis
        + "\nThe steady state is not unique: "
        + (f"{', '.join(kept)} {'keeps' if len(kept) == 1 else 'keep'} {which_level}, and the "
           "levels that depend on it follow." if kept else
           "the returned point is the one a full-system hybr solve reached from the guess, and "
           "it depends on the guess.")
        + ("" if allow_singular is True else
           " Pass allow_singular=False to steady(), build(), build_dynare() or "
           "load_mod(), or wrap the call in "
           "`with allow_structural_singularity(False):` "
           "(from puremacro.dsge), to raise instead."),
    }


def _at_the_levels_of_the_guess(
    residual_fn: Callable[[np.ndarray], np.ndarray], starts: Sequence[np.ndarray], guess: np.ndarray,
    dated_fn: Callable[[np.ndarray], np.ndarray], variables: Sequence[str], tol: float,
) -> tuple[np.ndarray, list[int]] | None:
    """The steady state in which the level a unit root leaves free is that of ``guess``.

    ``hybr`` moves such a level too, by an amount that depends on the order of the variables.
    Returns the levels and the variables that keep theirs (:func:`_level_order`), or ``None``
    when Newton steps from none of the ``starts`` arrive. ``dated_fn`` takes lead, current and
    lagged levels.
    """
    n = len(variables)
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                by_date = _difference_jacobian(dated_fn, np.tile(start, 3)).reshape(n, 3, n)
                blocks = [by_date[:, date] for date in range(3)]
                order = _level_order(blocks, np.flatnonzero(np.any(blocks[2] != 0.0, axis=0)).tolist(), variables)
                size = np.max(np.abs(np.where(np.isfinite(blocks), blocks, 0.0)), axis=0)
                scales = _own_scales(size, np.abs(start), tol)
                held = _held_levels(_difference_jacobian(residual_fn, start), scales, order)
                if held and np.allclose(start[held], guess[held], rtol=1e-12, atol=0.0) and np.max(
                        _steady_violation(residual_fn, start, residual_fn(start), tol)) <= tol:
                    return start, held
                found = _newton_in_own_units(
                    residual_fn, lambda y: _difference_jacobian(residual_fn, y), start, scales, tol,
                    levels=(guess, order))
                if found is not None:
                    return found, _held_levels(_difference_jacobian(residual_fn, found), scales, order)
        except Exception:
            continue
    return None


def _keep_free_levels(
    residual_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, guess: np.ndarray,
    dated_fn: Callable[[np.ndarray], np.ndarray], variables: Sequence[str], equation_names: Sequence[str],
    tol: float, allow_singular: bool | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``x``, the point where a root finder stopped, with the level that a unit root leaves free at ``guess``.

    For :func:`~puremacro.dsge.find_steady_state` and ``read_mod(...).steady()``, which would
    otherwise move that level, unlike :func:`steady`. The second result is what ``info`` says of
    a unit root, and is empty where there is none. The policy of ``allow_singular`` applies to
    unit roots only: another singular structure is returned as it was found.
    """
    structure = _structure_at(residual_fn, x, len(variables))
    if structure[3] == len(variables):
        return x, {}
    kind, report, diagnosis = _singularity_kind(structure, x, variables, equation_names, (dated_fn, 3))
    if kind == "general":
        return x, {}
    kept = _at_the_levels_of_the_guess(residual_fn, (x, guess), guess, dated_fn, variables, tol)
    held: list[int] = []
    if kept is not None:
        x, held = kept
    return x, _accepted_singularity(
        kind, report, diagnosis, allow_singular, x, float(np.max(np.abs(residual_fn(x)))),
        "the level of the guess (initval)", [variables[j] for j in held])


def _solve_block_system(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_init: np.ndarray,
    variables: Sequence[str],
    equation_names: Sequence[str] | None,
    tol: float,
    max_iter: int = 100,
    allow_singular: bool | None = None,
    dated: tuple[Callable[[np.ndarray], np.ndarray], int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Execute Hopcroft-Karp + Tarjan block-triangular steady-state solve.

    See the module docstring for the structural-singularity contract. The
    returned ``info`` always has ``structurally_singular`` and
    ``fallback_from_block``; ``full_system_polish`` is ``True`` when the block
    pass left a residual above ``tol`` and a full-system ``hybr`` polish
    (Dynare's "Call solver on the full nonlinear problem.") produced the answer;
    that polish, and a fallback that finds a structurally regular root, are also
    logged at ``INFO`` level on the ``puremacro.dsge.steady`` logger.
    """
    n_vars = len(variables)
    eq_names = list(equation_names) if equation_names else [f"eq_{i+1}" for i in range(n_vars)]

    # 0. Check initial residual finiteness: no incidence can be built from a
    #    non-finite point, so solve the full system and check the structure there.
    try:
        r_init = np.asarray(residual_fn(x_init), dtype=float)
        finite_init = bool(np.all(np.isfinite(r_init)))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        finite_init = False
    if not finite_init:
        return _resolve_incomplete_matching(
            residual_fn, x_init, variables, eq_names, tol, allow_singular,
            structure_at_guess=None, reason="nonfinite_initial_residual", dated=dated,
        )

    # 1-2. 5-point numeric incidence matrix and Hopcroft-Karp maximum matching
    adj, pair_u, pair_v, matching_size = _structure_at(residual_fn, x_init, n_vars)

    # 3. Structural singularity: raise, or return the full-system hybr point with
    #    the diagnosis recorded in info (see the module docstring for which).
    if matching_size < n_vars:
        return _resolve_incomplete_matching(
            residual_fn, x_init, variables, eq_names, tol, allow_singular,
            structure_at_guess=(adj, pair_u, pair_v, matching_size),
            reason="structural_singularity", dated=dated,
        )

    # 4. Dependency graph on variables: variable j depends on variable k if k enters pair_v[j]
    dep_graph: list[list[int]] = [[] for _ in range(n_vars)]
    for j in range(n_vars):
        eq_idx = pair_v[j]
        assert eq_idx is not None
        for k in adj[eq_idx]:
            if k != j:
                dep_graph[j].append(k)

    # 5. Tarjan SCC in topological execution order
    sccs = tarjan_scc(n_vars, dep_graph)

    # 6. Block-by-block sequential solve
    x_curr = np.asarray(x_init, dtype=float).copy()
    blocks_info = []
    for block in sccs:
        b_vars = list(block)
        b_eqs = [pair_v[j] for j in b_vars]
        blocks_info.append(tuple(variables[j] for j in b_vars))

        if len(b_vars) == 1:
            j = b_vars[0]
            i = b_eqs[0]
            assert i is not None
            x_curr[j] = _solve_singleton_block(residual_fn, x_curr, j, i, tol)
        else:
            eq_list = [i for i in b_eqs if i is not None]
            x_curr[b_vars] = _solve_coupled_block(residual_fn, x_curr, b_vars, eq_list, "hybr", tol)

    # Final residual check
    r_final = residual_fn(x_curr)
    max_res = float(np.max(np.abs(r_final)))
    polished = False
    if max_res > tol:
        # Full-system polish attempt (Dynare dynare_solve.m, solve_algo 2|4:
        # "Call solver on the full nonlinear problem."). The matching is complete,
        # so a root found here is structurally regular; it is flagged in info.
        polish = scipy.optimize.root(residual_fn, x_curr, method="hybr", tol=tol)
        if polish.success and np.max(np.abs(polish.fun)) <= tol:
            _LOG.info(
                "steady: the block pass left max residual %.3e > tol %.3e; "
                "called hybr on the full nonlinear problem (max residual %.3e).",
                max_res, tol, float(np.max(np.abs(polish.fun))),
            )
            x_curr = np.asarray(polish.x, dtype=float)
            r_final = polish.fun
            max_res = float(np.max(np.abs(r_final)))
            polished = True

    if np.max(_steady_violation(residual_fn, x_curr, r_final, tol)) > tol:
        scaled = _solve_in_own_units(residual_fn, (x_curr, x_init), tol)
        if scaled is not None:
            x_curr, polished = scaled, True
            r_final = residual_fn(x_curr)
            max_res = float(np.max(np.abs(r_final)))
    if np.max(_steady_violation(residual_fn, x_curr, r_final, tol)) > tol:
        raise SteadyStateError(
            f"steady state did not converge from the supplied guess: "
            f"max residual {max_res:.3e} > tol {tol:.3e}."
        )
    if np.any(np.abs(x_curr) > _LARGE_LEVEL):
        # The marginal utility of a consumption in billions is below tol at any capital stock.
        finer = _newton_from(residual_fn, x_curr, tol, _units_at(residual_fn, x_curr))
        if finer is not None:
            x_curr = finer
    x_curr = _settle_small_terms(residual_fn, x_curr, tol)
    max_res = float(np.max(np.abs(residual_fn(x_curr))))

    info = {
        "solve_algo": "block",
        "converged": True,
        "max_residual": max_res,
        "blocks": blocks_info,
        "n_blocks": len(sccs),
        "matching": {eq_names[i]: variables[j] for i, j in pair_u.items() if j is not None},
        "matching_size": int(matching_size),
        "structurally_singular": False,
        "fallback_from_block": False,
        "full_system_polish": polished,
    }
    return x_curr, info


def _solve_direct_system(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_init: np.ndarray,
    method: str,
    tol: float,
) -> tuple[np.ndarray, dict]:
    """Execute direct full-system root solve via hybr, lm, or df-sane."""
    x0 = np.asarray(x_init, dtype=float)
    if method == "hybr":
        sol = scipy.optimize.root(residual_fn, x0, method="hybr", tol=1e-12)
        if not sol.success:
            relaxed = scipy.optimize.root(residual_fn, x0, method="hybr", tol=tol)
            if relaxed.success:
                sol = relaxed
    else:
        sol = scipy.optimize.root(residual_fn, x0, method=method, tol=tol)

    max_res = float(np.max(np.abs(sol.fun))) if (hasattr(sol, "fun") and np.all(np.isfinite(sol.fun))) else float("inf")
    x_out = np.asarray(sol.x, dtype=float)
    if not np.isfinite(max_res) or np.max(_steady_violation(residual_fn, x_out, sol.fun, tol)) > tol:
        scaled = _solve_in_own_units(residual_fn, (x_out, x0), tol)
        if scaled is not None:
            x_out = scaled
            max_res = float(np.max(np.abs(residual_fn(x_out))))
    if not np.isfinite(max_res) or np.max(_steady_violation(residual_fn, x_out, residual_fn(x_out), tol)) > tol:
        raise SteadyStateError(
            f"steady state did not converge from the supplied guess: {getattr(sol, 'message', 'tolerance not reached')}"
        )
    x_out = _settle_small_terms(residual_fn, x_out, tol)
    max_res = float(np.max(np.abs(residual_fn(x_out))))

    info = {
        "solve_algo": method,
        "converged": True,
        "max_residual": max_res,
        "iterations": getattr(sol, "nfev", 0),
    }
    return x_out, info


def steady(
    equations: Callable,
    variables: Sequence[str],
    guess: Sequence[float] | Mapping[str, float] | np.ndarray,
    params: Mapping[str, float] | None = None,
    *,
    shocks: Sequence[str] | None = None,
    solve_algo: str = "block",
    homotopy: Mapping[str, tuple[float, float]] | None = None,
    homotopy_steps: int = 10,
    tol: float = 1e-8,
    max_iter: int = 100,
    equation_names: Sequence[str] | None = None,
    allow_singular: bool | None = None,
) -> tuple[np.ndarray, dict]:
    """Solve for the deterministic steady state of a DSGE model.

    Finds ``x`` with ``f(x, x, x, 0, p) = 0`` (all leads and lags at the same
    value, shocks at zero), to ``max|f| <= tol`` in the units of the residuals.

    Parameters
    ----------
    equations : callable
        Residual function. Accepted signatures: Dynare-style
        ``(lead, curr, lag, shocks, p)``, :func:`~puremacro.dsge.build`-style
        ``(xp, x, e, p)``, ``(x_array, params_dict)`` or ``(x_array)``.
    variables : sequence of str
        Variable names, one per equation.
    guess : sequence, mapping or ndarray
        Starting point, in the order of ``variables`` or keyed by name.
    params : mapping, optional
        Parameter values.
    shocks : sequence of str, optional
        Shock names (set to zero in the steady state).
    solve_algo : {"block", "hybr", "lm", "df-sane"}, default "block"
        ``"block"``: Hopcroft-Karp matching, Tarjan block-triangular ordering and
        a block-by-block solve, with the structural-singularity contract below.
        The others call :func:`scipy.optimize.root` on the full system with no
        structural analysis and return whatever root that solver reaches.
    homotopy : mapping, optional
        ``{param: (start, target)}``; walk the parameters linearly from start to
        target, warm-starting each solve, with adaptive step bisection.
    homotopy_steps : int, default 10
        Initial number of homotopy steps.
    tol : float, default 1e-8
        Acceptance tolerance on ``max|f|``. An equation whose terms are smaller than one,
        such as an Euler equation in a marginal utility of 1e-12, must also hold to 1e-6 of
        them where a level would otherwise be off by more than 1e-6 of its size.
    max_iter : int, default 100
        Kept for API compatibility; unused.
    equation_names : sequence of str, optional
        Names used in diagnoses (default ``eq_1``, ``eq_2``, ...).
    allow_singular : bool or None, default None
        What to do when ``solve_algo="block"`` finds no complete matching between
        equations and variables (a structurally singular static system, whose
        steady state is not locally unique); see the module docstring.
        ``True`` returns the point a full-system ``hybr`` solve reaches from the
        guess for any structure, emits a :class:`StructuralSingularityWarning`
        and records the diagnosis in ``info``. ``False`` raises
        :class:`StructuralSingularityError` for every structurally singular
        model. ``None`` (default) uses the ambient setting of
        :func:`allow_structural_singularity` (``from puremacro.dsge.steady
        import allow_structural_singularity``); outside such a block it accepts,
        with the warning, only a unit root (every over-determined equation reads
        ``0 = 0``, or the dates of the equations determine every variable, as
        in ``p = p(-1) + pi``) and raises for any other structure. In every mode an incomplete matching that is an
        artefact of the guess neighbourhood (complete at the root ``hybr``
        finds) is not an error.

    Returns
    -------
    x : ndarray
        The steady state, in the order of ``variables``.
    info : dict
        ``solve_algo``, ``converged``, ``max_residual`` and, for the block solver:

        - ``structurally_singular`` (bool): the matching is incomplete at the
          returned point. When ``True`` (unit roots by default, anything
          under ``allow_singular=True``) there are also ``singularity_kind``
          (``"identity_rows"``, ``"unit_root"`` or ``"general"``),
          ``underdetermined_variables``, ``underdetermined_equations``,
          ``overdetermined_equations``, ``overdetermined_variables``,
          ``well_determined_equations``, ``well_determined_variables``,
          ``matching_size``, ``levels_kept`` (the variables that keep the level
          of the guess, empty for a ``hybr`` point) and
          ``singularity_diagnosis`` (the warning text).
        - ``fallback_from_block`` (bool): the answer came from a full-system
          ``hybr`` solve instead of the block pass; ``fallback_reason`` is then
          ``"structural_singularity"``, ``"incomplete_matching_at_guess"`` or
          ``"nonfinite_initial_residual"`` (with ``solve_algo == "hybr"``, or
          ``"newton"`` where only Newton steps at a kept level arrive).
        - ``full_system_polish`` (bool): the block pass left ``max|f| > tol`` and
          a full-system ``hybr`` polish from its end point produced the answer
          (Dynare's "Call solver on the full nonlinear problem."). The matching
          is complete, so the answer is a structurally regular root within
          ``tol``; the polish is recorded here and in an ``INFO`` record on the
          ``puremacro.dsge.steady`` logger, with no warning.
        - ``blocks``, ``n_blocks``, ``matching``: the block decomposition, when
          it was used.

        With ``homotopy``, also ``homotopy_steps`` and ``bisections``. If an
        intermediate point of the path was accepted as structurally singular but
        the target is not, ``structurally_singular_on_path = True`` and the
        diagnosis of that point is under ``path_singularity``.

    Raises
    ------
    StructuralSingularityError
        Structurally singular model under ``solve_algo="block"`` that the
        ``allow_singular`` policy does not accept, or any structurally singular
        model whose full-system ``hybr`` solve does not converge (inconsistent
        equations). Carries the Dulmage-Mendelsohn sets as attributes. Under
        ``homotopy`` it is raised as is when the start (``s = 0``) or the target
        (``s = 1``) is singular at a ``hybr`` root, which bisection cannot avoid;
        when continuation stalls on an intermediate singular point, the error is
        raised with the stall position prepended to its message.
    SteadyStateError
        No root within ``tol`` from the guess (or along the homotopy path).
    ValueError
        Unknown ``solve_algo`` or wrong ``equation_names`` length.

    Notes
    -----
    Structural singularity is judged on the numeric incidence matrix (union
    over the point and four random neighbours), as in
    :func:`numeric_incidence_matrix`. The check is structural only: collinear
    equations with a complete incidence (``x + y = 2`` and ``2x + 2y = 4``) have
    a complete matching, are solved as one coupled block by ``hybr``, and return
    a guess-dependent point without a warning. Dynare's ``dynare_solve``
    (``solve_algo`` 2 or 4) skips non-square Dulmage-Mendelsohn blocks that
    hold at the initial value and solves under-determined ones, so it too
    returns a guess-dependent point for unit-root models; here the point
    comes with a warning, the variable with the unit root keeps the level of
    the guess when the equations have leads and lags, and any other singular
    structure requires the opt-in. For unit-root models the usual way to pin the level is to supply
    the steady state (``steady_state=`` in ``build`` or a
    ``steady_state_model`` block).
    """
    valid_algos = ("block", "hybr", "lm", "df-sane")
    if solve_algo not in valid_algos:
        raise ValueError(
            f"unknown solve_algo {solve_algo!r}; must be one of {list(valid_algos)}"
        )

    var_list = list(variables)
    n_vars = len(var_list)

    if equation_names is not None and len(equation_names) != n_vars:
        raise ValueError(
            f"equation_names length {len(equation_names)} does not match number of variables {n_vars}"
        )

    allow = _singular_policy(allow_singular)

    # Initial guess array
    if isinstance(guess, Mapping):
        missing = [v for v in var_list if v not in guess]
        if missing:
            raise SteadyStateError(f"guess is missing values for {missing}")
        x0 = np.array([float(guess[v]) for v in var_list], dtype=float)
    else:
        x0 = np.asarray(guess, dtype=float)
        if len(x0) != n_vars:
            raise SteadyStateError(
                f"guess length {len(x0)} does not match number of variables {n_vars}"
            )

    evaluator, call_mode = _create_residual_evaluator(equations, var_list, shocks, params)
    n_dates = {5: 3, 4: 2}.get(call_mode)

    def _solve_at_p(p_current: Mapping[str, float] | None, x_start: np.ndarray) -> tuple[np.ndarray, dict]:
        res_fn = lambda x: evaluator(x, p_current)
        if solve_algo == "block":
            return _solve_block_system(
                res_fn,
                x_start,
                variables=var_list,
                equation_names=equation_names,
                tol=tol,
                max_iter=max_iter,
                allow_singular=allow,
                dated=None if n_dates is None else (lambda z: evaluator(z, p_current, dated=True), n_dates),
            )
        else:
            found, info = _solve_direct_system(
                res_fn,
                x_start,
                method=solve_algo,
                tol=tol,
            )
            if _ran_off(res_fn, found, x_start, tol) and _structure_at(res_fn, x_start, n_vars)[3] < n_vars:
                raise SteadyStateError("steady state did not converge from the supplied guess." + _RAN_OFF)
            return found, info

    # Path 1: Direct solve (no homotopy)
    if not homotopy:
        x_out, info_out = _solve_at_p(params, x0)
        _warn_if_singular(info_out)
        return x_out, info_out

    # Path 2: Homotopy continuation with adaptive step bisection
    p_base = _params_to_dict(params)
    for k in homotopy:
        if k not in p_base:
            p_base[k] = homotopy[k][0]

    # Initial solve at s = 0.0
    p_start = dict(p_base)
    for k, (v_start, _) in homotopy.items():
        p_start[k] = float(v_start)

    def _params_note(p: Mapping[str, float]) -> str:
        return ", ".join(f"{k}={p[k]:.6g}" for k in homotopy)

    try:
        x_curr, info_last = _solve_at_p(p_start, x0)
    except StructuralSingularityError as exc:
        # A structural diagnosis is not a homotopy failure: pass it through intact.
        exc.add_note(f"(raised by steady() at the homotopy start s=0: {_params_note(p_start)})")
        raise
    except SteadyStateError as e:
        raise SteadyStateError(
            f"Homotopy initialization failed at s=0.0: {e}"
        ) from e

    singular_info: dict | None = info_last if info_last.get("structurally_singular") else None

    s = 0.0
    step = 1.0 / max(1, int(homotopy_steps))
    min_step = 1e-4
    max_step = 0.5
    bisections = 0
    total_steps = 0
    last_error: SteadyStateError | None = None
    last_error_s = 0.0

    while s < 1.0 - 1e-12:
        s_try = min(1.0, s + step)
        p_try = dict(p_base)
        for k, (v_start, v_target) in homotopy.items():
            p_try[k] = float((1.0 - s_try) * v_start + s_try * v_target)

        try:
            x_new, info_new = _solve_at_p(p_try, x_curr)
            success = True
        except StructuralSingularityError as exc:
            if s_try >= 1.0 - 1e-12 and exc.hybr_point is not None:
                # The target itself has a root at which the matching is incomplete:
                # no step size can avoid it, so report the structure, not a stall.
                exc.add_note(
                    f"(raised by steady() at the homotopy target s=1: {_params_note(p_try)})"
                )
                raise
            # An intermediate singular point (or a target where hybr did not
            # converge from this warm start) may be stepped around: bisect.
            last_error, last_error_s = exc, s_try
            success = False
        except SteadyStateError as exc:
            last_error, last_error_s = exc, s_try
            success = False

        if success:
            s = s_try
            x_curr = x_new
            info_last = info_new
            if info_new.get("structurally_singular"):
                singular_info = info_new
            total_steps += 1
            step = min(step * 2.0, max_step, 1.0 - s)
        else:
            step /= 2.0
            bisections += 1
            if step < min_step:
                stall = (
                    f"Homotopy continuation stalled at s={s:.4f} with step size {step:.2e} < "
                    f"min_step {min_step:.2e}. Failed to reach target parameters."
                )
                if isinstance(last_error, StructuralSingularityError):
                    # Keep the structural diagnosis of the last failed step visible.
                    err = last_error
                    raise StructuralSingularityError(
                        f"{stall} The last failed step, s={last_error_s:.4f}, is "
                        f"structurally singular:\n{err}",
                        overdetermined_equations=err.overdetermined_equations,
                        overdetermined_variables=err.overdetermined_variables,
                        underdetermined_equations=err.underdetermined_equations,
                        underdetermined_variables=err.underdetermined_variables,
                        well_determined_equations=err.well_determined_equations,
                        well_determined_variables=err.well_determined_variables,
                        matching_size=err.matching_size,
                        n_equations=err.n_equations,
                        n_variables=err.n_variables,
                        hybr_point=err.hybr_point,
                    ) from last_error
                raise SteadyStateError(stall) from last_error

    # Verify at target parameters
    p_target = dict(p_base)
    for k, (_, v_target) in homotopy.items():
        p_target[k] = float(v_target)

    r_final = evaluator(x_curr, p_target)
    max_res = float(np.max(np.abs(r_final)))

    info = {
        "solve_algo": solve_algo,
        "converged": True,
        "max_residual": max_res,
        "homotopy_steps": total_steps,
        "bisections": bisections,
    }
    if solve_algo == "block":
        info["structurally_singular"] = bool(info_last.get("structurally_singular", False))
        info["fallback_from_block"] = bool(info_last.get("fallback_from_block", False))
        info["full_system_polish"] = bool(info_last.get("full_system_polish", False))
        if info_last.get("fallback_reason"):
            info["fallback_reason"] = info_last["fallback_reason"]
        if "matching_size" in info_last:
            info["matching_size"] = info_last["matching_size"]
        diag_keys = (
            "overdetermined_equations", "overdetermined_variables",
            "underdetermined_equations", "underdetermined_variables",
            "well_determined_equations", "well_determined_variables",
            "matching_size", "singularity_kind", "levels_kept", "singularity_diagnosis",
        )
        if info["structurally_singular"]:
            # The target point itself is singular: its diagnosis at top level.
            for key in diag_keys:
                if key in info_last:
                    info[key] = info_last[key]
        if singular_info is not None:
            info["structurally_singular_on_path"] = True
            if not info["structurally_singular"]:
                # Only an intermediate point was singular: keep its diagnosis
                # apart, so the top-level keys describe the returned point.
                info["path_singularity"] = {
                    key: singular_info[key] for key in diag_keys if key in singular_info
                }
    _warn_if_singular(info)
    return x_curr, info


# ``puremacro.dsge`` re-exports the function ``steady`` under the submodule's own
# name, so ``puremacro.dsge.steady`` resolves to the function, not to this module.
# Hang the public names of this module on the function as well, so that the dotted
# path ``puremacro.dsge.steady.allow_structural_singularity()`` works either way.
steady.allow_structural_singularity = allow_structural_singularity  # type: ignore[attr-defined]
steady.StructuralSingularityWarning = StructuralSingularityWarning  # type: ignore[attr-defined]
steady.StructuralSingularityError = StructuralSingularityError  # type: ignore[attr-defined]
