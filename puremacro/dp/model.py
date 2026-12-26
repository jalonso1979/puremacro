"""Declarative front end for dynamic programs: ``puremacro.dp.Model``.

A model is declared with symbolic equations (strings in Dynare expression
syntax) and compiled to the existing ``puremacro.vfi`` solvers, so the same
specification drives the infinite-horizon VFI engine (``VFIProblem``), the
life-cycle engine (``FiniteHorizonProblem``) and the stationary-equilibrium
loop (``stationary_equilibrium``) without the user writing return-function
closures, grid broadcasting or positional parameter lists.

Example (Aiyagari 1994)::

    from puremacro import dp

    m = dp.Model("aiyagari")
    m.parameters(beta=0.96, gamma=1.0, alpha=0.36, delta=0.08)
    m.prices(r=(0.005, 0.0396))
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.2, n=5))
    m.state("a", np.linspace(1e-4, 80.0, 150))
    m.local("w = (1 - alpha)*(alpha/(r + delta))^(alpha/(1 - alpha))")
    m.local("c = w*exp(z) + (1 + r)*a - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    m.aggregate(K="a", L="exp(z)")
    m.clear("K - L*(alpha/(r + delta))^(1/(1 - alpha))")
    sol = m.solve(tol=1e-9, howard=40)

Timing: ``a`` is the current value of a state and ``a(+1)`` its next-period
value, which the discrete solvers choose on the state's own grid. Identifiers
that are neither states, shocks nor the discrete choice resolve, in order, to
locals, parameters, prices, aggregates (only in ``clear``) and ``age`` (only in
finite-horizon models).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import root

from puremacro import _backend as _bk
from puremacro.core.results import _TabularResultMixin
from puremacro.dp._expr import (
    ModelSpecError,
    compile_function,
    emit,
    is_relational,
    parse,
    split_assignment,
    symbols,
)
from puremacro.dp._results import DPSolution
from puremacro.solvers.diagnostics import make_solver_diagnostic_record
from puremacro.vfi.discretize import markov_stationary
from puremacro.vfi.equilibrium import stationary_equilibrium
from puremacro.vfi.finite_horizon import FiniteHorizonProblem, life_cycle_distribution
from puremacro.vfi.olg import stationary_age_weights
from puremacro.vfi.problem import VFIProblem

_METHODS = ("vfi", "policy_iteration", "egm", "hjb")


@dataclass(frozen=True)
class VectorEquilibriumResult(_TabularResultMixin):
    """Solved declarative general equilibrium (1 or more prices, stationary or OLG)."""

    prices: dict[str, float]
    residuals: dict[str, float]
    price: Any
    residual: float
    solution: Any
    distribution: np.ndarray
    problem: Any
    n_evals: int
    converged: bool = True
    solver_diagnostics: Any = None


def _matches_grid_transition(candidate, target, grid, xp):
    """Match the law to a unique grid point, allowing local floating-point roundoff."""
    # Only the candidate grid component is read on the host. The larger
    # state-by-choice array produced by the law stays on its compute backend.
    levels = _bk.to_numpy(candidate)
    dtype = levels.dtype if levels.dtype.kind == "f" else np.dtype(float)
    nodes = grid.astype(dtype, copy=False).astype(float, copy=False)
    if not np.all(np.isfinite(nodes)) or np.any(nodes[1:] <= nodes[:-1]):
        raise ModelSpecError("transition grid points are indistinguishable on this backend")
    # Dividing before subtracting also handles two very large opposite-signed nodes.
    gaps = nodes[1:] / 4 - nodes[:-1] / 4
    quarter_gap = np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
    eps = np.finfo(dtype).eps
    roundoff = np.maximum((4 * eps) * np.abs(nodes), (16 * eps) * quarter_gap)
    radius = np.minimum(quarter_gap, roundoff)
    index = np.minimum(np.searchsorted(nodes, levels), len(nodes) - 1)
    on_grid = nodes[index] == levels
    return xp.array(on_grid) & (xp.abs(candidate - target) <= xp.array(radius[index]))


class Model:
    """A dynamic program declared symbolically and solved by compilation.

    Every declaration method returns the model, so calls chain. Nothing is
    solved or validated until :meth:`solve` (or :meth:`check`).
    """

    def __init__(self, name: str = "dp model"):
        self.name = str(name)
        self._params: dict[str, Any] = {}
        self._prices: dict[str, tuple[float, float]] = {}
        self._shocks: list[tuple[str, Any]] = []
        self._states: list[tuple[str, np.ndarray]] = []
        self._chosen: list[str] | None = None
        self._transitions: dict[str, str] = {}
        self._bernoulli: dict[str, str] = {}
        self._categorical: dict[str, tuple[str, ...]] = {}
        self._continuous: tuple[str, float, float] | None = None
        self._discrete: tuple[str, np.ndarray] | None = None
        self._locals: list[tuple[str, Any]] = []
        self._reward: str | None = None
        self._constraints: list = []
        self._beta = "beta"
        self._horizon: int | None = None
        self._survival = None
        self._terminal = None
        self._newborns: Any = None
        self._aggregates: dict[str, Any] = {}
        self._clear: str | None = None
        self._clear_eqs: list[str] = []
        self._taste: float | str | None = None
        self._taste_homotopy: Any = None
        self._controls: list[str] = []
        self._drift: dict[str, str] = {}
        self._rate = "rho"
        self._agg_shocks: list[tuple[str, Any]] = []
        self._agg_state: tuple[str, np.ndarray, str] | None = None
        self._functions: dict[str, Any] = {}
        # Populated only by the additive .mod reader. Ordinary solve() keeps its
        # existing defaults; solve_mod() explicitly applies file solve options.
        self._mod_source: dict[str, Any] | None = None
        self._mod_options: dict[str, Any] = {}
        self._mod_value: str | None = None
        self._mod_controls: dict[str, str] = {}  # successor state -> control name

    # ------------------------------------------------------------------ declarations
    def parameters(self, **values) -> Model:
        """Calibrated parameters. A length-T array is an age-varying parameter
        (finite horizon only) and means its value at the current age."""
        for k, v in values.items():
            arr = np.asarray(v, dtype=float)
            self._params[k] = float(arr) if arr.ndim == 0 else arr
        return self

    def functions(self, **callables) -> Model:
        """Register custom array-compatible functions usable in model expressions."""
        for k, fn in callables.items():
            if not callable(fn):
                raise ModelSpecError(f"function {k!r} must be callable; got {type(fn).__name__}")
            self._functions[str(k)] = fn
        return self

    def prices(self, **brackets) -> Model:
        """Equilibrium prices with their root-finding bracket, e.g. ``r=(0.0, 0.04)``
        or vector prices ``r=(0.0, 0.06), tau=(0.0, 0.5)``."""
        for k, br in brackets.items():
            lo, hi = (float(x) for x in br)
            if not lo < hi:
                raise ModelSpecError(f"price {k!r}: bracket must satisfy lo < hi; got {br}")
            self._prices[k] = (lo, hi)
        return self

    def exogenous(self, name: str, process) -> Model:
        """An exogenous Markov shock (``dp.AR1`` or ``dp.Markov``). Several shocks
        are independent and enter as their product chain, first-declared slowest."""
        if not (hasattr(process, "discretize") or hasattr(process, "generator")):
            raise ModelSpecError(f"shock {name!r}: process must be dp.AR1, dp.Markov or dp.Jump")
        self._shocks.append((str(name), process))
        return self

    def state(self, name: str, grid) -> Model:
        """An endogenous state and its grid; its next value ``name(+1)`` is chosen on this grid."""
        g = np.asarray(grid, dtype=float).ravel()
        if g.size < 2 or not np.all(np.isfinite(g)) or np.any(np.diff(g) <= 0):
            raise ModelSpecError(f"state {name!r}: grid must be finite, strictly increasing, >= 2 points")
        self._states.append((str(name), g))
        return self

    def choose(self, *targets: str) -> Model:
        """Declare which next-period states are choices, e.g. ``choose("a(+1)")``.
        Optional: every state without a transition law is a choice by default."""
        names = []
        for t in targets:
            node = parse(t, [s for s, _ in self._states])
            syms = symbols(node)
            if len(syms) != 1 or next(iter(syms))[1] != 1:
                raise ModelSpecError(f"choose() takes next-period states like 'a(+1)'; got {t!r}")
            names.append(next(iter(syms))[0])
        self._chosen = (self._chosen or []) + names
        return self

    def discrete(self, name: str, values) -> Model:
        """A contemporaneous discrete choice over ``values`` (e.g. labour supply)."""
        if self._discrete is not None:
            raise ModelSpecError("only one discrete choice is supported")
        v = np.asarray(values, dtype=float).ravel()
        if v.size < 1:
            raise ModelSpecError(f"discrete choice {name!r} needs at least one value")
        self._discrete = (str(name), v)
        return self

    def transition(self, state: str, expression: str) -> Model:
        """Determine a state's next grid point from today's state and decisions.

        The discrete Bellman solvers enforce equality on the declared grid.
        An action whose next point is off the grid is infeasible.
        """
        if state in self._transitions or state in self._bernoulli or state in self._categorical:
            raise ModelSpecError(f"duplicate transition for {state!r}")
        self._transitions[state] = expression
        return self

    def bernoulli(self, state: str, probability: str) -> Model:
        """Draw a binary successor after today's discrete action.

        The expression gives Pr(state(+1) = 1) given current state, shocks
        and action. Conditional on those inputs the draw is independent of
        next period's exogenous innovation. Supports one binary state,
        stationary VFI or policy iteration and the NumPy backend.
        """
        if state in self._transitions or state in self._bernoulli or state in self._categorical:
            raise ModelSpecError(f"duplicate transition for {state!r}")
        self._bernoulli[state] = probability
        return self

    def categorical(self, state: str, probabilities) -> Model:
        """Draw a successor from the state's grid after today's decisions.

        Supply one expression per grid point, in grid order. Multiple draws
        are independent conditional on the current state, shocks and action.
        """
        if state in self._transitions or state in self._bernoulli or state in self._categorical:
            raise ModelSpecError(f"duplicate transition for {state!r}")
        if isinstance(probabilities, str):
            raise ModelSpecError("categorical probabilities must be a sequence of expressions")
        terms = tuple(str(p).strip() for p in probabilities)
        if not all(terms):
            raise ModelSpecError("empty categorical probability")
        self._categorical[state] = terms
        return self

    def continuous(self, name: str, bounds) -> Model:
        """Add one bounded scalar action to a categorical model in discrete time.

        The objective conditional on each grid choice must be unimodal over
        the entire interval. Feasibility may depend on the discrete choices.
        """
        limits = np.asarray(bounds, dtype=float)
        if (self._continuous or not str(name).isidentifier() or limits.shape != (2,)
                or not np.isfinite(limits).all() or not limits[0] < limits[1]):
            raise ModelSpecError("continuous needs one control with finite increasing bounds")
        self._continuous = str(name), float(limits[0]), float(limits[1])
        return self

    def local(self, *definitions: str) -> Model:
        """Named subexpressions, ``"c = w*exp(z) + (1+r)*a - a(+1)"``, usable in any later equation."""
        for d in definitions:
            name, expr = split_assignment(d)
            self._locals.append((name, expr))
        return self

    def reward(self, expr: str) -> Model:
        """Per-period payoff (felicity). ``crra(c, gamma)`` is built in."""
        self._reward = str(expr)
        return self

    def subject_to(self, *constraints: str) -> Model:
        """Feasibility conditions such as ``"c > 0"``; infeasible choices get payoff -inf."""
        self._constraints.extend(str(c) for c in constraints)
        return self

    def taste_shocks(self, scale, *, homotopy: Any = None) -> Model:
        """Type-I extreme value shocks on the discrete choice with scale ``scale``
        (a number or a parameter name): values become log-sums and choices logit.
        Optional ``homotopy`` (``True`` or descending schedule of scales) enables
        EV1 taste-shock scale continuation. Solved by ``method="egm"`` only."""
        if not isinstance(scale, str):
            scale = float(scale)
            if not np.isfinite(scale) or scale < 0:
                raise ModelSpecError(f"taste-shock scale must be >= 0; got {scale}")
        self._taste = scale
        self._taste_homotopy = homotopy
        return self

    def aggregate_shock(self, name: str, process) -> Model:
        """An aggregate Markov shock (``dp.AR1`` or ``dp.Markov``) common to all agents,
        e.g. TFP in Krusell and Smith (1998). Independent of the idiosyncratic shocks."""
        if not hasattr(process, "discretize"):
            raise ModelSpecError(f"aggregate shock {name!r}: process must be dp.AR1 or dp.Markov")
        self._agg_shocks.append((str(name), process))
        return self

    def aggregate_state(self, name: str, grid, *, mean: str) -> Model:
        """An aggregate state that agents forecast (Krusell and Smith 1998), e.g.
        ``aggregate_state("K", np.linspace(30, 50, 7), mean="a")``: K is the
        population mean of the state ``a`` and agents perceive
        ``log K(+1) = b0[Z] + b1[Z]*log K`` per aggregate-shock state; ``solve``
        finds the coefficients as the fixed point of simulate-and-regress."""
        g = np.asarray(grid, dtype=float).ravel()
        if g.size < 2 or np.any(g <= 0) or np.any(np.diff(g) <= 0):
            raise ModelSpecError(f"aggregate state {name!r}: grid must be positive and strictly increasing")
        self._agg_state = (str(name), g, str(mean))
        return self

    def control(self, *names: str) -> Model:
        """Continuous-time controls (e.g. consumption ``"c"``), chosen at each instant."""
        self._controls.extend(str(n) for n in names)
        return self

    def drift(self, state: str, expr: str) -> Model:
        """Continuous time: the law of motion d(state)/dt, e.g. ``drift("a", "r*a + w*z - c")``.
        A model with a drift is solved by ``method="hjb"``."""
        self._drift[str(state)] = str(expr)
        return self

    def discount_rate(self, rho: str = "rho") -> Model:
        """Continuous time: name of the discount-rate parameter (default ``rho``)."""
        self._rate = str(rho)
        return self

    def discount(self, beta: str = "beta") -> Model:
        """Name of the discount-factor parameter (default ``beta``)."""
        self._beta = str(beta)
        return self

    def horizon(self, T: int, *, survival=None, terminal=None, newborns=None) -> Model:
        """Finite horizon of ``T`` ages (life cycle). ``survival`` is a length-T
        array of conditional survival probabilities, ``terminal`` the
        (n_states, n_shocks) continuation value after the last age, ``newborns``
        the age-0 distribution (default: all mass at the lowest grid point, shocks
        at their stationary distribution)."""
        if int(T) < 1:
            raise ModelSpecError(f"horizon must be >= 1; got {T}")
        self._horizon = int(T)
        self._survival = survival
        self._terminal = terminal
        self._newborns = newborns
        return self

    def aggregate(self, **expressions: str) -> Model:
        """Aggregates as integrals over the stationary distribution, e.g. ``K="a"``.
        An expression in shocks and parameters only is integrated against the
        shocks' stationary distribution."""
        for k, e in expressions.items():
            self._aggregates[k] = str(e)
        return self

    def clear(self, *equations: str) -> Model:
        """Market-clearing residual(s) (zero in equilibrium) in aggregates, prices and parameters.

        Pass one equation per declared price in ``prices(**brackets)``, either in one
        call ``m.clear(eq1, eq2)`` or chained ``m.clear(eq1).clear(eq2)``.
        """
        if not equations:
            raise ModelSpecError("clear() needs at least one market-clearing expression")
        eqs = [str(expr) for expr in equations]
        if (
            len(eqs) == 1
            and len(self._prices) <= 1
            and len(self._clear_eqs) == 1
        ):
            self._clear_eqs = eqs
        else:
            self._clear_eqs.extend(eqs)
        self._clear = self._clear_eqs[0]
        return self

    # ------------------------------------------------------------------ compilation
    def check(self) -> _Compiled:
        """Validate the specification and compile it; raises ModelSpecError with the reason."""
        return _Compiled(self)

    def solve(self, method: str | None = None, *, backend: str = "numpy", tol: float = 1e-8,
              howard: int = 20, max_iter: int = 10_000, distribution: bool = True,
              xtol: float = 1e-6, max_evals: int = 100, ks: dict | None = None,
              taste_homotopy: Any = None) -> DPSolution:
        """Compile and solve.

        ``method`` defaults to ``"hjb"`` for a model with a ``drift`` and ``"vfi"``
        otherwise. ``method="vfi"``: discrete VFI with ``howard`` policy-improvement steps
        for infinite horizons, backward induction for a finite horizon.
        ``method="policy_iteration"`` uses sparse policy evaluation and a
        Bellman residual stopping tolerance on stationary NumPy grids.
        ``method="egm"``: the endogenous grid method (continuous policies, no
        grid search) for one-asset models whose budget is
        ``c + a(+1) = R*a + y(z)``; the compiler checks that and raises
        ModelSpecError otherwise. ``tol`` is the EGM consumption tolerance and
        ``howard``/``backend`` do not apply. With prices and a ``clear``
        condition the household solve is wrapped in a brentq root-find (``xtol``).
        ``method="hjb"``: the implicit upwind scheme for continuous-time models
        (one state with a ``drift`` linear in one ``control``); ``tol`` and
        ``max_iter`` go to the HJB iteration.

        When ``max_iter`` is exhausted the outcome depends on the engine: the
        one-asset ``"vfi"`` and ``"egm"`` engines (discrete-choice EGM included)
        return no ``converged`` field and raise ``RuntimeError``; the two-asset
        EGM solver and ``"hjb"`` emit a ``RuntimeWarning`` and return the last
        iterate with ``sol.raw.converged = False``, as does the Krusell-Smith
        loop at ``max_outer`` (``sol.equilibrium.converged``).
        ``dp_sequence_jacobian`` and ``dp_nonlinear_transition`` refuse an
        unconverged two-asset household with ``RuntimeError``.

        With an ``aggregate_state`` the household VFI sits inside the
        Krusell-Smith loop; ``ks`` holds its options (``T``, ``burn_in``,
        ``seed``, ``damping``, ``tol``, ``max_outer``, initial ``mu0``, ``b0``,
        ``b1``), see ``puremacro.dp._ks.solve_ks``.
        """
        t0 = time.perf_counter()
        if method is None:
            method = "hjb" if self._drift else "vfi"
        if method not in _METHODS:
            raise ModelSpecError(f"method must be one of {_METHODS}; got {method!r}")
        self._check_grid_solver(method, backend)
        if method == "hjb":
            from puremacro.dp._hjb import HJBPlan

            sol = HJBPlan(self).solve(tol=tol, max_iter=max_iter, distribution=distribution,
                                      xtol=xtol, max_evals=max_evals)
        else:
            if self._drift or self._controls:
                raise ModelSpecError("a model with drift() or control() is continuous-time; use method='hjb'")
            sol = self.check().solve(method=method, backend=backend, tol=tol, howard=howard,
                                     max_iter=max_iter, distribution=distribution, xtol=xtol,
                                     max_evals=max_evals, ks=ks, taste_homotopy=taste_homotopy)
        sol.elapsed = time.perf_counter() - t0
        sol._provenance = {"settings": dict(
            method=method, backend=backend, tol=tol, howard=howard, max_iter=max_iter,
            distribution=distribution, xtol=xtol, max_evals=max_evals, ks=ks,
            taste_homotopy=taste_homotopy)}
        return sol

    def _check_grid_solver(self, method, backend):
        if self._continuous and not self._categorical:
            raise ModelSpecError("continuous requires a categorical transition in discrete time")
        if self._categorical and (self._drift or self._controls or self._agg_state or self._agg_shocks
                                  or self._taste is not None or self._bernoulli or backend != "numpy"
                                  or method not in {"vfi", "policy_iteration"}):
            raise ModelSpecError("categorical requires NumPy VFI or policy iteration, without aggregate "
                                 "risk, taste shocks or Bernoulli syntax. Use categorical for all draws.")
        if self._categorical and self._prices and self._horizon:
            raise ModelSpecError("finite-horizon categorical models require fixed prices")
        if self._bernoulli and (self._horizon is not None or self._drift or self._controls
                                or self._agg_state or self._agg_shocks or self._taste is not None
                                or backend != "numpy" or method not in {"vfi", "policy_iteration"}):
            raise ModelSpecError("Bernoulli transitions require stationary NumPy VFI or "
                                 "policy_iteration without aggregate risk or taste shocks")
        if self._transitions and (self._drift or self._agg_state or method not in {"vfi", "policy_iteration"}):
            raise ModelSpecError("exact grid transitions require discrete-time VFI or policy_iteration without aggregate risk")
        if method == "policy_iteration" and (self._horizon is not None or self._agg_state
                                              or self._drift or self._taste is not None or backend != "numpy"):
            raise ModelSpecError("policy_iteration requires a stationary discrete-time NumPy model without aggregate risk or taste shocks")

    def __repr__(self) -> str:
        return (f"Model({self.name!r}, states={[s for s, _ in self._states]}, "
                f"shocks={[s for s, _ in self._shocks]}, prices={list(self._prices)})")


def _check_distinct_kinds(m: Model) -> None:
    """A name is at most one of parameter, price, local, aggregate and function; otherwise one
    meaning would silently shadow the other."""
    kind_of: dict[str, str] = {}
    for kind, keys in (("a parameter", m._params), ("a price", m._prices),
                       ("a local", [n for n, _ in m._locals]), ("an aggregate", m._aggregates),
                       ("a function", m._functions)):
        for k in keys:
            if kind_of.setdefault(k, kind) != kind:
                raise ModelSpecError(f"{k!r} is declared as both {kind_of[k]} and {kind}")


class _Compiled:
    """A validated model with generated household, aggregate and clearing functions."""

    model: Model
    state_names: list[str]
    state_grids: list[np.ndarray]
    shock_names: list[str]
    finite: bool
    z_grids: list[np.ndarray]
    P: np.ndarray
    z_arg: Any
    beta: float
    param_names: list[str]
    locals: list[tuple[str, Any]]
    local_names: list[str]
    reward: Any
    constraints: list[Any]
    aggregates: dict[str, Any]
    household: Any
    _local_deps: dict[str, set]
    _agg_fns: dict[str, Any]
    _agg_exogenous: dict[str, bool]
    _clear_fn: Any

    def __init__(self, m: Model):
        self.model = m
        if not m._states:
            raise ModelSpecError("declare at least one state with state()")
        if m._reward is None:
            raise ModelSpecError("declare the payoff with reward()")
        self.state_names = [s for s, _ in m._states]
        self.state_grids = [g for _, g in m._states]
        determined = m._transitions.keys() | m._bernoulli.keys() | m._categorical.keys()
        if m._categorical or m._continuous:
            m._check_grid_solver("vfi", "numpy")
            if m._discrete and (not np.isfinite(m._discrete[1]).all()
                                or np.unique(m._discrete[1]).size != m._discrete[1].size):
                raise ModelSpecError("categorical actions need distinct finite levels")
        unknown = determined - set(self.state_names)
        if unknown:
            raise ModelSpecError(f"transition targets must be declared endogenous states: {sorted(unknown)}")
        if m._bernoulli:
            m._check_grid_solver("vfi", "numpy")
            if len(self.state_names) != 1 or not np.array_equal(self.state_grids[0], [0., 1.]):
                raise ModelSpecError("a Bernoulli transition requires one state on the [0, 1] grid")
            if (m._discrete is None or not np.isfinite(m._discrete[1]).all()
                    or np.unique(m._discrete[1]).size != m._discrete[1].size):
                raise ModelSpecError("a Bernoulli transition needs a discrete action with distinct finite levels")
        free_states = [s for s in self.state_names if s not in determined]
        if m._chosen is not None and sorted(m._chosen) != sorted(free_states):
            raise ModelSpecError(
                "the discrete VFI engine chooses every state without a transition law; "
                f"choose() named {m._chosen}, free states are {free_states}"
            )
        self.shock_names = ([s for s, _ in m._shocks] + [s for s, _ in m._agg_shocks]
                            + ([m._agg_state[0]] if m._agg_state else []))
        self.finite = m._horizon is not None
        names = self.state_names + self.shock_names + ([m._discrete[0]] if m._discrete else [])
        if m._continuous:
            names.append(m._continuous[0])
        if len(set(names)) != len(names):
            raise ModelSpecError(f"state, shock and choice names must be distinct; got {names}")
        reserved = set(names) | {"age"}
        for k in list(m._params) + list(m._prices) + [n for n, _ in m._locals] + list(m._aggregates) + list(m._functions):
            if k in reserved:
                raise ModelSpecError(f"name {k!r} is already a state, shock, choice or 'age'")
        _check_distinct_kinds(m)

        # exogenous chain
        jumps = [n for n, p in m._shocks if not hasattr(p, "discretize")]
        if jumps:
            raise ModelSpecError(f"shocks {jumps} are dp.Jump (continuous time); discrete-time models "
                                 "take dp.AR1 or dp.Markov")
        if m._shocks:
            chains = [p.discretize() for _, p in m._shocks]
            self.z_grids = [np.asarray(g, dtype=float) for g, _ in chains]
            P = np.asarray(chains[0][1], dtype=float)
            for _, Pk in chains[1:]:
                P = np.kron(P, np.asarray(Pk, dtype=float))
            self.P = P
        else:
            self.z_grids = []
            self.P = np.ones((1, 1))
        if m._bernoulli or m._categorical:
            kind = "Bernoulli" if m._bernoulli else "categorical"
            if any(grid.size == 0 or not np.isfinite(grid).all() for grid in self.z_grids):
                raise ModelSpecError(f"{kind} shock grids must be finite and nonempty")
            if (not np.all(np.isfinite(self.P)) or np.any(self.P < 0)
                    or not np.allclose(self.P.sum(axis=1), 1., rtol=0., atol=1e-12)):
                raise ModelSpecError(f"{kind} shock transition rows must be probabilities summing to one")
            self.P = self.P / self.P.sum(axis=1, keepdims=True)
        self.P_idio = self.P
        self.P_agg: np.ndarray = np.ones((1, 1))
        if m._agg_shocks and m._agg_state is None:
            raise ModelSpecError("aggregate_shock() needs an aggregate_state() that agents forecast")
        if m._agg_state is not None:
            kname, kgrid, mean = m._agg_state
            if self.finite or m._prices or m._discrete or len(self.state_names) != 1:
                raise ModelSpecError("aggregate risk (Krusell-Smith) supports one state, an infinite "
                                     "horizon, no discrete choice and no prices()")
            if mean != self.state_names[0]:
                raise ModelSpecError(f"aggregate state {kname!r}: mean must be the state "
                                     f"{self.state_names[0]!r}; got {mean!r}")
            for k, proc in m._agg_shocks:
                g, Pk = proc.discretize()
                self.z_grids.append(np.asarray(g, dtype=float))
                self.P_agg = np.kron(self.P_agg, np.asarray(Pk, dtype=float))
            self.z_grids.append(kgrid)
            self.P = np.kron(np.kron(self.P_idio, self.P_agg), np.eye(kgrid.size))   # set per forecast rule
        if self.finite and len(self.z_grids) > 1:
            raise ModelSpecError("FiniteHorizonProblem takes one exogenous shock; combine them with dp.Markov")
        self.z_arg = (self.z_grids[0] if len(self.z_grids) == 1
                      else list(self.z_grids) if self.z_grids else np.zeros(1))

        # beta
        if m._beta not in m._params or np.ndim(m._params[m._beta]) != 0:
            raise ModelSpecError(f"discount factor {m._beta!r} must be a scalar parameter")
        self.beta = float(m._params[m._beta])
        if m._bernoulli and not 0 < self.beta < 1:
            raise ModelSpecError("a stationary Bernoulli model requires 0 < beta < 1")

        # parameters passed to the household function: params then prices
        for k, v in m._params.items():
            if np.ndim(v) and not self.finite:
                raise ModelSpecError(f"parameter {k!r} is an array; age-varying parameters need horizon()")
            if np.ndim(v) and np.shape(v) != (m._horizon,):
                raise ModelSpecError(f"age-varying parameter {k!r} must have length {m._horizon}")
        self.param_names = list(m._params) + list(m._prices)
        clear_eqs = list(m._clear_eqs) if m._clear_eqs else ([m._clear] if m._clear is not None else [])
        if m._prices and not clear_eqs:
            raise ModelSpecError("prices were declared but no clear() condition")
        if clear_eqs and not m._prices:
            raise ModelSpecError("clear() needs a price declared with prices()")
        if m._prices and len(m._prices) != len(clear_eqs):
            raise ModelSpecError(
                f"declared {len(m._prices)} equilibrium prices {list(m._prices)} "
                f"but {len(clear_eqs)} clear() equations; counts must match"
            )
        self._clear_eqs_list = clear_eqs
        if m._taste is not None:
            if m._discrete is None:
                raise ModelSpecError("taste_shocks() needs a discrete choice")
            if isinstance(m._taste, str) and (m._taste not in m._params or np.ndim(m._params[m._taste])):
                raise ModelSpecError(f"taste-shock scale {m._taste!r} must be a scalar parameter")

        # parse
        timed = names
        fns = m._functions
        self.locals = [(n, parse(e, timed, functions=fns)) for n, e in m._locals]
        self.local_names = [n for n, _ in self.locals]
        if len(set(self.local_names)) != len(self.local_names):
            raise ModelSpecError(f"local names must be unique; got {self.local_names}")
        self.reward = parse(m._reward, timed, functions=fns)
        if is_relational(self.reward):
            raise ModelSpecError("reward() must be an expression, not a condition")
        self.constraints = [parse(c, timed, functions=fns) for c in m._constraints]
        for c, txt in zip(self.constraints, m._constraints):
            if not is_relational(c):
                raise ModelSpecError(f"constraint {txt!r} must be a comparison such as 'c > 0'")
        self.aggregates = {k: parse(e, timed, functions=fns) for k, e in m._aggregates.items()}

        self._local_deps = self._resolve_local_deps()
        if m._categorical:
            from ._categorical import compile_laws
            self.categorical_laws, self._law_functions = compile_laws(self, timed)
        if m._bernoulli:
            state, probability = next(iter(m._bernoulli.items()))
            p = parse(probability, timed, functions=fns)
            if is_relational(p):
                raise ModelSpecError("Bernoulli probability must be a numerical expression")
            for node in (self.reward, p, *self.constraints):
                if any(lead != 0 for _, lead in self._deps(node)):
                    raise ModelSpecError(f"Bernoulli transition for {state!r}, payoff and constraints "
                                         "must use only current values")
            self._probability_fn = self._household_function("_dp_probability", p)
        self.transition_laws = {}
        for state, expression in m._transitions.items():
            rhs = parse(expression, timed, functions=fns)
            if m._continuous and (m._continuous[0], 0) in self._deps(rhs):
                raise ModelSpecError("a deterministic grid transition cannot depend on the continuous control")
            if is_relational(rhs) or any(t != 0 and (s not in free_states or t != 1)
                                         for s, t in self._deps(rhs)):
                raise ModelSpecError(f"transition for {state!r} requires a level determined by current values or chosen next states")
            self.transition_laws[state] = rhs
        self.household = self._household_function("_dp_reward", self.reward, mask=True)
        self._agg_fns = {k: self._household_function(f"_dp_agg_{k}", n) for k, n in self.aggregates.items()}
        self._agg_exogenous = {k: not (self._deps(n) & self._endogenous_syms()) for k, n in self.aggregates.items()}
        self._clear_fns = [self._clear_function(eq, idx) for idx, eq in enumerate(self._clear_eqs_list)]
        self._clear_fn = self._clear_fns[0] if self._clear_fns else None

    # -------------------------------------------------------------- symbol handling
    def _endogenous_syms(self) -> set:
        out = {(s, 0) for s in self.state_names} | {(s, 1) for s in self.state_names}
        if self.model._discrete:
            out.add((self.model._discrete[0], 0))
        if self.model._continuous:
            out.add((self.model._continuous[0], 0))
        return out

    def _resolve_local_deps(self) -> dict:
        deps: dict[str, set] = {}
        for i, (name, node) in enumerate(self.locals):
            earlier = set(self.local_names[:i])
            acc = set()
            for sym in symbols(node):
                if sym[0] in earlier and sym[1] == 0:
                    acc |= deps[sym[0]]
                else:
                    acc.add(sym)
            deps[name] = acc
        return deps

    def _deps(self, node) -> set:
        acc = set()
        for sym in symbols(node):
            if sym[0] in self._local_deps and sym[1] == 0:
                acc |= self._local_deps[sym[0]]
            else:
                acc.add(sym)
        return acc

    def _resolver(self, where: str, *, allow_aggregates: bool = False):
        m = self.model
        states, shocks = set(self.state_names), set(self.shock_names)
        dname = m._discrete[0] if m._discrete else None
        locals_ = set(self.local_names)
        params = set(self.param_names)

        def resolve(name: str, lead: int) -> str:
            if name in states:
                if lead in (0, 1):
                    return f"{'s' if lead == 0 else 'n'}_{name}"
                raise ModelSpecError(f"{where}: {name}({lead:+d}) — only {name} and {name}(+1) are allowed")
            if lead != 0:
                raise ModelSpecError(f"{where}: {name}({lead:+d}) — only states take a timing index")
            if name in shocks:
                return f"x_{name}"
            if name == dname:
                return f"d_{name}"
            if m._continuous and name == m._continuous[0]:
                return f"u_{name}"
            if name in locals_:
                return f"l_{name}"
            if name in params:
                return f"p_{name}"
            if allow_aggregates and name in self.aggregates:
                return f"g_{name}"
            if name == "age" and self.finite:
                return "age"
            raise ModelSpecError(f"{where}: unknown name {name!r} (not a state, shock, choice, local, parameter or price)")

        return resolve

    def _household_args(self) -> list[str]:
        m = self.model
        args = [f"d_{m._discrete[0]}"] if m._discrete else []
        if m._continuous:
            args.append(f"u_{m._continuous[0]}")
        args += [f"n_{s}" for s in self.state_names] + [f"s_{s}" for s in self.state_names]
        args += [f"x_{s}" for s in self.shock_names] if self.shock_names else ["_x_none"]
        if self.finite:
            args.append("age")
        args += [f"p_{p}" for p in self.param_names]
        return args

    def _household_function(self, fname: str, node, *, mask: bool = False):
        fns = self.model._functions
        body = []
        for k, v in self.model._params.items():
            if np.ndim(v):
                body.append(f"p_{k} = p_{k}[age]")
        for name, lnode in self.locals:
            body.append(f"l_{name} = {emit(lnode, self._resolver(f'local {name!r}'), functions=fns)}")
        expr = emit(node, self._resolver(fname.replace('_dp_', '')), functions=fns)
        if not mask:
            return compile_function(fname, self._household_args(), body, expr, functions=fns)
        body.append(f"_R = {expr}")
        if self.model._categorical:
            # Reserve -inf for infeasibility from an explicit constraint.
            # An undefined but admissible payoff must reach the finite check.
            body.append("_R = xp.where(_R == -_inf, xp.nan, _R)")
        # An undefined payoff must not silently remove a feasible action from
        # a Bernoulli kernel. Explicit constraints still mask excluded pairs.
        initial = "True" if self.model._bernoulli or self.model._categorical else "(_R == _R)"
        ok = [initial] + [f"({emit(c, self._resolver('constraint'), functions=fns)})" for c in self.constraints]
        namespace: dict[str, Any] = {"_matches_grid_transition": _matches_grid_transition}
        for state, rhs in self.transition_laws.items():
            grid_name = f"_grid_{state}"
            namespace[grid_name] = self.state_grids[self.state_names.index(state)]
            target = emit(rhs, self._resolver(f"transition for {state!r}"), functions=fns)
            ok.append(f"_matches_grid_transition(n_{state}, {target}, {grid_name}, xp)")
        body.append(f"_ok = {' & '.join(ok)}")
        return compile_function(fname, self._household_args(), body, "xp.where(_ok, _R, -_inf)",
                                namespace=namespace, functions=fns)

    def _clear_function(self, expr_text: str | None = None, idx: int = 0):
        fns = self.model._functions
        scalar_locals = [
            (n, node) for n, node in self.locals
            if not (self._local_deps[n] & (self._endogenous_syms() | {(s, 0) for s in self.shock_names}))
        ]
        args = [f"g_{k}" for k in self.aggregates] + [f"p_{p}" for p in self.param_names]
        resolve = self._resolver("clear", allow_aggregates=True)
        scalar_names = {n for n, _ in scalar_locals}

        household_names = set(self.state_names + self.shock_names)
        if self.model._discrete:
            household_names.add(self.model._discrete[0])
        if self.model._continuous:
            household_names.add(self.model._continuous[0])

        def resolve_clear(name, lead):
            if name in household_names or (name == "age" and self.finite):
                raise ModelSpecError(f"clear: {name!r} varies by household; use an aggregate")
            if name in self.local_names and name not in scalar_names:
                raise ModelSpecError(f"clear: local {name!r} depends on states or shocks; use an aggregate")
            return resolve(name, lead)

        body = [f"l_{n} = {emit(node, resolve_clear, functions=fns)}" for n, node in scalar_locals]
        src_eq = str(self.model._clear or "") if expr_text is None else expr_text
        node = parse(src_eq, [], functions=fns)
        return compile_function(f"_dp_clear_{idx}", args, body, emit(node, resolve_clear, functions=fns), functions=fns)

    def clear_residuals(self, aggs: dict, params: dict) -> np.ndarray:
        return np.array(
            [float(fn(*aggs.values(), *params.values(), xp=np)) for fn in self._clear_fns],
            dtype=float,
        )

    # ------------------------------------------------------------------ parameters
    def param_values(self, prices: dict | None = None) -> dict:
        vals = {f"p_{k}": v for k, v in self.model._params.items()}
        for k in self.model._prices:
            if prices is None or k not in prices:
                vals[f"p_{k}"] = np.nan
            else:
                vals[f"p_{k}"] = float(prices[k])
        return vals

    @property
    def a_arg(self):
        return self.state_grids[0] if len(self.state_grids) == 1 else list(self.state_grids)

    @property
    def d_grid(self):
        return None if self.model._discrete is None else self.model._discrete[1]

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, fn, sol, params: dict, age: int | None = None) -> np.ndarray:
        """Evaluate a household-signature function at the solved policy, shape (n_a, n_z)."""
        if self.model._categorical:
            from ._categorical import evaluate
            return evaluate(self, fn, sol, params, age)
        pold = None
        if sol.policy_d is not None:
            pold = sol.policy_d if age is None else sol.policy_d[age]
        shape = tuple(g.size for g in self.state_grids)
        n_a = int(np.prod(shape))
        cur = [c.reshape(n_a, 1) for c in np.meshgrid(*self.state_grids, indexing="ij")]
        if self.model._bernoulli:
            from puremacro.dp._stochastic import conditional_mean

            z = [zc.reshape(1, -1) for zc in np.meshgrid(*self.z_grids, indexing="ij")]
            args = [*cur, *(z or [np.zeros((1, 1))]), *params.values()]
            action = self.d_grid[pold]
            # Average the expression itself, not a plug-in at the mean successor.
            return conditional_mean(sol.success_probability, fn(action, np.float64(0), *args, xp=np),
                                    fn(action, np.float64(1), *args, xp=np))
        if hasattr(sol, "aprime"):          # EGM: continuous next-state values
            pol = np.asarray(sol.aprime if age is None else sol.aprime[age])
            nxt = [pol]
        else:
            pol = sol.policy_aprime if age is None else sol.policy_aprime[age]
            nxt_idx = np.unravel_index(np.asarray(pol), shape)
            nxt = [g[i] for g, i in zip(self.state_grids, nxt_idx)]
        zs: list[np.ndarray] = [np.zeros((1, 1))]
        if self.z_grids:
            n_z = int(np.prod([g.size for g in self.z_grids]))
            zs = [zc.reshape(1, n_z) for zc in np.meshgrid(*self.z_grids, indexing="ij")]

        def call(dv, nxt_):
            args: list[Any] = [dv] if self.model._discrete else []
            args += nxt_ + cur + zs
            if self.finite:
                args.append(int(age or 0))
            args += list(params.values())
            return np.broadcast_to(np.asarray(fn(*args, xp=np), dtype=float), pol.shape)

        probs = getattr(sol, "choice_prob", None)
        if probs is None:
            return call(self.model._discrete[1][pold] if self.model._discrete else None, nxt).copy()
        # taste shocks: average over options with their choice probabilities
        probs = probs if age is None else probs[age]
        aps = sol.aprime_by_choice if age is None else sol.aprime_by_choice[age]
        out = np.zeros(pol.shape)
        discrete = self.model._discrete
        if discrete is not None:
            for k, dv in enumerate(discrete[1]):
                with np.errstate(invalid="ignore"):
                    out += np.where(probs[k] > 0, probs[k] * call(dv, [aps[k]]), 0.0)
        return out

    def aggregate_values(self, sol, mu, params: dict) -> dict:
        out = {}
        if self.finite:
            J = int(self.model._horizon or mu.shape[0])
            w_age = stationary_age_weights(J, survival=self.model._survival)
            pi = markov_stationary(self.P) if any(self._agg_exogenous.values()) else None
            for k, fn in self._agg_fns.items():
                if self._agg_exogenous[k] and pi is not None:
                    out[k] = float(
                        sum(float(w_age[j]) * float(pi @ self.evaluate(fn, sol, params, age=j)[0]) for j in range(J))
                    )
                else:
                    out[k] = float(
                        sum(float(w_age[j]) * float(np.sum(mu[j] * self.evaluate(fn, sol, params, age=j))) for j in range(J))
                    )
            return out
        for k, fn in self._agg_fns.items():
            if self._agg_exogenous[k]:
                pi = markov_stationary(self.P)
                v = self.evaluate(fn, sol, params)[0]
                out[k] = float(pi @ v)
            else:
                out[k] = float(np.sum(mu * self.evaluate(fn, sol, params)))
        return out

    # ------------------------------------------------------------------ solving
    def _vfi_problem(self, params: dict, options: dict) -> VFIProblem:
        return VFIProblem(a_grid=self.a_arg, z_grid=self.z_arg, P_z=self.P,
                          return_fn=self.household, beta=self.beta, params=params,
                          d_grid=self.d_grid, options=options)

    def solve(self, *, method="vfi", backend, tol, howard, max_iter, distribution, xtol,
              max_evals, ks=None, taste_homotopy=None) -> DPSolution:
        t0 = time.perf_counter()
        m = self.model
        if m._agg_state is not None:
            if method not in ("vfi", "egm"):
                raise ModelSpecError("aggregate risk (Krusell-Smith) is solved with method='vfi' or 'egm'")
            from puremacro.dp._ks import solve_ks

            options = dict(tol=tol, n_howard=int(howard), howard=int(howard) > 0, max_iter=max_iter)
            res = solve_ks(self, method=method, backend=backend, options=options, **(ks or {}))
            res.elapsed = time.perf_counter() - t0
            return res
        if ks:
            raise ModelSpecError("ks= options need an aggregate_state()")
        if m._categorical:
            from ._categorical import solve_categorical
            return solve_categorical(self, method, tol, max_iter, howard, distribution, xtol, max_evals)
        if m._bernoulli:
            from puremacro.dp._stochastic import solve_bernoulli

            m._check_grid_solver(method, backend)
            return solve_bernoulli(self, method=method, tol=tol, max_iter=max_iter,
                                   howard=howard, distribution=distribution)
        if method == "egm":
            res = self._solve_egm(tol, max_iter, distribution, xtol, max_evals, taste_homotopy=taste_homotopy)
            res.elapsed = time.perf_counter() - t0
            return res
        if m._taste is not None:
            raise ModelSpecError("taste shocks are solved by method='egm' only")
        options = dict(tol=tol, n_howard=int(howard), howard=int(howard) > 0, max_iter=max_iter)
        if method == "policy_iteration":
            options = dict(method=method, tol=tol, max_iter=max_iter)
        if self.finite:
            if m._prices:
                res = self._solve_vector_equilibrium(
                    solver_fn=lambda params: self._solve_finite_with_params(params, backend),
                    xtol=xtol,
                    max_evals=max_evals,
                    method_label="vfi-finite",
                )
            else:
                res = self._solve_finite(backend)
            res.elapsed = time.perf_counter() - t0
            return res
        if m._prices:
            if len(m._prices) == 1:
                res = self._solve_equilibrium(backend, options, xtol, max_evals)
            else:
                def _vfi_hh(params: dict) -> tuple[Any, np.ndarray, Any]:
                    pr = self._vfi_problem(params, options)
                    sl = pr.solve(backend)
                    return sl, pr.stationary_distribution(sl), pr

                res = self._solve_vector_equilibrium(
                    solver_fn=_vfi_hh,
                    xtol=xtol,
                    max_evals=max_evals,
                    method_label=options.get("method", "vfi"),
                )
            res.elapsed = time.perf_counter() - t0
            return res
        params = self.param_values()
        prob = self._vfi_problem(params, options)
        sol = prob.solve(backend)
        mu = prob.stationary_distribution(sol) if distribution else None
        aggs = self.aggregate_values(sol, mu, params) if (mu is not None and self.aggregates) else {}
        return DPSolution(self, sol, params=params, distribution=mu, aggregates=aggs, method=method,
                          elapsed=time.perf_counter() - t0)

    def _solve_egm(self, tol, max_iter, distribution, xtol, max_evals, *, taste_homotopy=None) -> DPSolution:
        from puremacro.dp._egm import EGMPlan

        plan = EGMPlan(self)
        hom = taste_homotopy if taste_homotopy is not None else self.model._taste_homotopy
        if self.finite:
            if self.model._prices:
                def _egm_lc_hh(params: dict) -> tuple[Any, np.ndarray, Any]:
                    if hasattr(plan, "illiquid_name"):
                        sl = plan.solve_life_cycle(params)
                    else:
                        sl = plan.solve_life_cycle(params, taste_homotopy=hom)
                    return sl, plan.distribution(sl), None

                return self._solve_vector_equilibrium(
                    solver_fn=_egm_lc_hh,
                    xtol=xtol,
                    max_evals=max_evals,
                    method_label="egm",
                )
            params = self.param_values()
            if hasattr(plan, "illiquid_name"):
                sol_lc = plan.solve_life_cycle(params)
            else:
                sol_lc = plan.solve_life_cycle(params, taste_homotopy=hom)
            mu_lc = plan.distribution(sol_lc) if distribution else None
            aggs_lc = self.aggregate_values(sol_lc, mu_lc, params) if (mu_lc is not None and self.aggregates) else {}
            return DPSolution(self, sol_lc, params=params, distribution=mu_lc, aggregates=aggs_lc, method="egm")
        if self.model._prices:
            if len(self.model._prices) == 1 and not hasattr(plan, "illiquid_name") and hom is None:
                eq, params, aggs = plan.equilibrium(tol=tol, max_iter=max_iter, xtol=xtol, max_evals=max_evals)
                (pname, _), = self.model._prices.items()
                return DPSolution(self, eq.solution, params=params, distribution=eq.distribution,
                                  aggregates=aggs, prices={pname: eq.price}, equilibrium=eq, method="egm")

            def _egm_inf_hh(params: dict) -> tuple[Any, np.ndarray, Any]:
                if hasattr(plan, "illiquid_name"):
                    sl = plan.solve_household(params, tol=tol, max_iter=max_iter)
                else:
                    sl = plan.solve_household(params, tol=tol, max_iter=max_iter, taste_homotopy=hom)
                return sl, plan.distribution(sl), None

            return self._solve_vector_equilibrium(
                solver_fn=_egm_inf_hh,
                xtol=xtol,
                max_evals=max_evals,
                method_label="egm",
            )
        params = self.param_values()
        if hasattr(plan, "illiquid_name"):
            sol = plan.solve_household(params, tol=tol, max_iter=max_iter)
        else:
            sol = plan.solve_household(params, tol=tol, max_iter=max_iter, taste_homotopy=hom)
        mu = plan.distribution(sol) if distribution else None
        aggs = self.aggregate_values(sol, mu, params) if (mu is not None and self.aggregates) else {}
        return DPSolution(self, sol, params=params, distribution=mu, aggregates=aggs, method="egm")

    def _solve_vector_equilibrium(
        self,
        *,
        solver_fn: Any,
        xtol: float,
        max_evals: int,
        method_label: str,
    ) -> DPSolution:
        from scipy.optimize import brentq

        p_names = tuple(self.model._prices.keys())
        k_dim = len(p_names)
        lo = np.array([self.model._prices[k][0] for k in p_names], dtype=float)
        hi = np.array([self.model._prices[k][1] for k in p_names], dtype=float)
        counter = {"n": 0}
        best: dict[str, Any] = {"err": float("inf")}

        def _eval_vec(x_vec: np.ndarray) -> np.ndarray:
            counter["n"] += 1
            p_map = {nm: float(x_vec[i]) for i, nm in enumerate(p_names)}
            params = self.param_values(p_map)
            sol, mu, prob = solver_fn(params)
            aggs = self.aggregate_values(sol, mu, params)
            res = self.clear_residuals(aggs, params)
            err = float(np.max(np.abs(res))) if np.all(np.isfinite(res)) else float("inf")
            if err < best["err"]:
                best.update(err=err, x=x_vec.copy(), p_map=p_map, params=params, sol=sol, mu=mu, prob=prob, aggs=aggs, res=res.copy())
            return res

        if k_dim == 1:
            p_star = float(brentq(lambda val: float(_eval_vec(np.array([float(val)]))[0]), float(lo[0]), float(hi[0]), xtol=xtol, maxiter=max_evals))
            _eval_vec(np.array([p_star]))
        else:
            x0 = 0.5 * (lo + hi)
            p0 = np.clip((x0 - lo) / (hi - lo), 1e-12, 1.0 - 1e-12)
            u0 = np.log(p0 / (1.0 - p0))
            max_fev = max(40, int(max_evals) * k_dim)

            def _obj_u(u_vec: np.ndarray) -> np.ndarray:
                if counter["n"] >= max_fev:
                    return np.asarray(best.get("res", np.ones(k_dim)), dtype=float)
                sig = 1.0 / (1.0 + np.exp(-np.clip(u_vec, -36.0, 36.0)))
                xc = lo + (hi - lo) * sig
                rv = _eval_vec(xc)
                return rv if np.all(np.isfinite(rv)) else np.full(k_dim, 1e6, dtype=float)

            opt = root(
                _obj_u,
                u0,
                method="hybr",
                options={"eps": 1e-8, "xtol": max(1e-13, float(xtol)), "maxfev": max_fev},
            )
            sig_f = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(opt.x, dtype=float), -36.0, 36.0)))
            _eval_vec(lo + (hi - lo) * sig_f)
            if best["err"] > max(float(xtol) * 10.0, 1e-6) and counter["n"] < max_fev:
                # Direct box-extended polish from best candidate
                def _obj_x(xv: np.ndarray) -> np.ndarray:
                    xc = np.clip(xv, lo, hi)
                    rv_in = _eval_vec(xc)
                    return rv_in + 1e2 * (xv - xc)

                rem = max(20, max_fev - counter["n"])
                pol = root(
                    _obj_x,
                    np.asarray(best.get("x", x0), dtype=float),
                    method="hybr",
                    options={"eps": 1e-7, "xtol": max(1e-13, float(xtol)), "maxfev": rem},
                )
                _eval_vec(np.clip(np.asarray(pol.x, dtype=float), lo, hi))

        p_map_star = dict(best["p_map"])
        res_vec = np.asarray(best["res"], dtype=float)
        res_dict = {f"eq_{i}": float(res_vec[i]) for i in range(k_dim)}
        max_res = float(np.max(np.abs(res_vec)))
        conv = bool(max_res <= max(float(xtol) * 10.0, 1e-6) and math.isfinite(max_res))
        diag = make_solver_diagnostic_record(
            converged=conv,
            iterations=int(counter["n"]),
            stopping_reason="tolerance_met" if conv else "max_evaluations",
            solver_method="dp_vector_ge_hybr" if k_dim > 1 else "dp_scalar_ge_brentq",
            tolerance=float(xtol),
            is_accurate=conv,
            max_residual=max_res,
            residual_norm=float(np.linalg.norm(res_vec)),
            residual_type="declarative_market_clearing",
            accuracy_tolerance=max(float(xtol) * 10.0, 1e-6),
            residuals=res_dict,
            is_supported=True,
            regime="interior",
            evidence={"prices": p_map_star},
        )
        eq_obj = VectorEquilibriumResult(
            prices=p_map_star,
            residuals=res_dict,
            price=float(best["x"][0]) if k_dim == 1 else tuple(float(v) for v in best["x"]),
            residual=max_res if k_dim > 1 else float(res_vec[0]),
            solution=best["sol"],
            distribution=best["mu"],
            problem=best["prob"],
            n_evals=int(counter["n"]),
            converged=conv,
            solver_diagnostics=diag,
        )
        return DPSolution(
            self,
            best["sol"],
            params=best["params"],
            distribution=best["mu"],
            aggregates=best["aggs"],
            prices=p_map_star,
            equilibrium=eq_obj,
            method=method_label,
        )

    def _solve_finite_with_params(self, params: dict, backend: str) -> tuple[Any, np.ndarray, Any]:
        m = self.model
        prob = FiniteHorizonProblem(
            a_grid=self.a_arg,
            z_grid=self.z_arg,
            P_z=self.P,
            return_fn=self.household,
            beta=self.beta,
            horizon=int(m._horizon or 0),
            params=params,
            d_grid=self.d_grid,
            terminal_value=m._terminal,
            survival=m._survival,
        )
        sol = prob.solve(backend)
        dist = life_cycle_distribution(sol, self.P, m._newborns)
        return sol, dist, prob

    def _solve_equilibrium(self, backend, options, xtol, max_evals) -> DPSolution:
        (pname, (lo, hi)), = self.model._prices.items()

        def build_problem(price):
            return self._vfi_problem(self.param_values({pname: price}), options)

        def market_residual(price, sol, mu, prob):
            params = self.param_values({pname: price})
            aggs = self.aggregate_values(sol, mu, params)
            return float(self._clear_fn(*aggs.values(), *params.values(), xp=np))

        eq = stationary_equilibrium(build_problem, market_residual, (lo, hi), backend=backend,
                                    xtol=xtol, max_evals=max_evals)
        params = self.param_values({pname: eq.price})
        aggs = self.aggregate_values(eq.solution, eq.distribution, params)
        return DPSolution(self, eq.solution, params=params, distribution=eq.distribution,
                          aggregates=aggs, prices={pname: eq.price}, equilibrium=eq, method=options.get("method", "vfi"))

    def _solve_finite(self, backend) -> DPSolution:
        m = self.model
        params = self.param_values()
        prob = FiniteHorizonProblem(a_grid=self.a_arg, z_grid=self.z_arg, P_z=self.P,
                                    return_fn=self.household, beta=self.beta,
                                    horizon=int(m._horizon or 0), params=params, d_grid=self.d_grid,
                                    terminal_value=m._terminal, survival=m._survival)
        sol = prob.solve(backend)
        dist = life_cycle_distribution(sol, self.P, m._newborns)
        return DPSolution(self, sol, params=params, distribution=dist)


__all__ = ["Model", "VectorEquilibriumResult"]
