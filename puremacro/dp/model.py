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
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.2, n=5, method="rouwenhorst"))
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

import time
import warnings
from typing import Any

import numpy as np

from puremacro import _backend as _bk
from puremacro._warnings import _caller_stacklevel
from puremacro.dp._expr import (
    ModelSpecError,
    calls,
    compile_function,
    emit,
    is_relational,
    parse,
    split_assignment,
    split_crra_constant,
    substitute,
    symbols,
)
from puremacro.dp._results import DPSolution
from puremacro.vfi.discretize import markov_stationary
from puremacro.vfi.equilibrium import stationary_equilibrium
from puremacro.vfi.finite_horizon import FiniteHorizonProblem, life_cycle_distribution
from puremacro.vfi.problem import VFIProblem

_METHODS = ("vfi", "policy_iteration", "egm", "hjb")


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
        self._taste: float | str | None = None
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
        """Equilibrium prices with their root-finding bracket, e.g. ``r=(0.0, 0.04)``.
        Phase 1 supports one price (scalar ``stationary_equilibrium``)."""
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

    def taste_shocks(self, scale) -> Model:
        """Type-I extreme value shocks on the discrete choice with scale ``scale``
        (a number or a parameter name): values become log-sums and choices logit.
        Solved by ``method="egm"`` only."""
        if not isinstance(scale, str):
            scale = float(scale)
            if not np.isfinite(scale) or scale < 0:
                raise ModelSpecError(f"taste-shock scale must be >= 0; got {scale}")
        self._taste = scale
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

    def clear(self, expr: str) -> Model:
        """Market-clearing residual (zero in equilibrium) in aggregates, prices and parameters."""
        self._clear = str(expr)
        return self

    # ------------------------------------------------------------------ compilation
    def check(self) -> _Compiled:
        """Validate the specification and compile it; raises ModelSpecError with the reason."""
        return _Compiled(self)

    def solve(self, method: str | None = None, *, backend: str = "numpy", tol: float = 1e-8,
              howard: int = 20, max_iter: int = 10_000, distribution: bool = True,
              xtol: float = 1e-6, max_evals: int = 100, ks: dict | None = None) -> DPSolution:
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
        ``howard``/``backend`` do not apply. For every method ``tol`` is absolute
        while the interquartile range of ``V`` (or median consumption under EGM)
        lies between 1 and 100, and is scaled in proportion outside, so policies
        do not depend on the unit of account. With prices and a ``clear``
        condition the household solve is wrapped in a brentq root-find (``xtol``).
        ``method="hjb"``: the implicit upwind scheme for continuous-time models
        (one state with a ``drift`` linear in one ``control``); ``tol`` and
        ``max_iter`` go to the HJB iteration.

        A ``RuntimeWarning`` names any state with more than 0.1% of households
        on its last grid node: the grid then truncates their choice. With an
        ``aggregate_state`` the share is the mean over the simulated path.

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
                                     max_evals=max_evals, ks=ks)
        sol.elapsed = time.perf_counter() - t0
        sol._provenance = {"settings": dict(
            method=method, backend=backend, tol=tol, howard=howard, max_iter=max_iter,
            distribution=distribution, xtol=xtol, max_evals=max_evals, ks=ks)}
        _warn_if_truncated(sol)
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


def _warn_if_truncated(sol: DPSolution) -> None:
    """Warn when the top of a grid, and not the household, limits accumulation."""
    from puremacro._solution_checks import TOP_MASS_LIMIT, top_shares

    for name, share in (top_shares(sol) or {}).items():
        if not share > TOP_MASS_LIMIT:
            continue
        from puremacro.dp._preflight import _stationarity

        reason = _stationarity(sol._c, None, sol.prices or None)
        cure = ("Raise the top of the grid." if reason is None else
                f"Households save without bound because {reason}, so no grid is long enough: "
                "lower the return or raise the rate of time preference.")
        warnings.warn(
            f"{100 * share:.3g}% of households are at the top of the asset grid for {name} "
            f"({name} = {sol.grids[name][-1]:g}). The grid acts as an upper bound on {name}, so its mean, "
            f"inequality and any market-clearing price depend on it. {cure}",
            RuntimeWarning, stacklevel=_caller_stacklevel(),
        )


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
    reward_net: Any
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
        if len(m._prices) > 1:
            raise ModelSpecError("phase 1 supports one equilibrium price (scalar brentq)")
        if m._prices and m._clear is None:
            raise ModelSpecError("prices were declared but no clear() condition")
        if m._clear is not None and not m._prices:
            raise ModelSpecError("clear() needs a price declared with prices()")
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
        self.reward_net, constant = self._split_reward()
        self._reward_constant_fn = None if constant is None else self._constant_function(constant)
        self.household = self._household_function("_dp_reward", self.reward_net, mask=True)
        self._agg_fns = {k: self._household_function(f"_dp_agg_{k}", n) for k, n in self.aggregates.items()}
        self._agg_exogenous = {k: not (self._deps(n) & self._endogenous_syms()) for k, n in self.aggregates.items()}
        self._clear_fn = self._clear_function() if m._clear is not None else None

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

    def _split_reward(self):
        """The payoff the solvers maximize and the constant they leave out.

        ``crra(c, gamma)`` carries the additive constant -1/(1-gamma). Kept in
        the objective, it swamps the utility of consumption once c^(1-gamma)
        falls below its rounding error, and choices become arbitrary. Locals
        that hold a ``crra`` term are written into the payoff to reach it.
        """
        if "crra" in self.model._functions:
            return self.reward, None
        holders: dict[str, Any] = {}
        for name, node in self.locals:
            full = substitute(node, holders)
            if calls(full, "crra"):
                holders[name] = full
        decided = self._endogenous_syms()
        net, constant = split_crra_constant(
            substitute(self.reward, holders), lambda node: not (self._deps(node) & decided))
        return (self.reward, None) if constant is None else (net, constant)

    def _constant_function(self, node):
        """Compile a payoff term that depends on shocks, age and parameters only."""
        expanded: dict[str, Any] = {}
        for name, local in self.locals:
            expanded[name] = substitute(local, expanded)
        ages = [f"p_{k} = p_{k}[age]" for k, v in self.model._params.items() if np.ndim(v)]
        args = [f"x_{s}" for s in self.shock_names] or ["_x_none"]
        args += (["age"] if self.finite else []) + [f"p_{p}" for p in self.param_names]
        fns = self.model._functions
        return compile_function("_dp_reward_constant", args, ages,
                                emit(substitute(node, expanded), self._resolver("reward"), functions=fns),
                                functions=fns)

    def value_offset(self, params: dict) -> np.ndarray | None:
        """Present value of the payoff constant the solvers leave out of ``V``.

        Shape (n_z,), or (T, 1, n_z) over a finite horizon, so that it
        broadcasts against the value function; None when nothing was left out.
        """
        if self._reward_constant_fn is None:
            return None
        n_z = self.P.shape[0]
        zs = [z.ravel() for z in np.meshgrid(*self.z_grids, indexing="ij")] or [np.zeros(1)]

        def flow(*age):
            value = self._reward_constant_fn(*zs, *age, *params.values(), xp=np)
            return np.broadcast_to(np.asarray(value, dtype=float), (n_z,))

        if not self.finite:
            k = flow()
            if not k.any():
                return None
            if np.ptp(k) == 0.0:
                return k / (1.0 - self.beta)
            return np.linalg.solve(np.eye(n_z) - self.beta * self.P, k)
        T = int(self.model._horizon or 0)
        survival = np.ones(T) if self.model._survival is None else np.asarray(self.model._survival, dtype=float)
        out, later = np.empty((T, 1, n_z)), np.zeros(n_z)
        for age in range(T - 1, -1, -1):
            later = flow(age) + self.beta * survival[age] * (self.P @ later)
            out[age, 0] = later
        return out if out.any() else None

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

    def _clear_function(self):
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
        node = parse(self.model._clear, [], functions=fns)
        return compile_function("_dp_clear", args, body, emit(node, resolve_clear, functions=fns), functions=fns)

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
              max_evals, ks=None) -> DPSolution:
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
            res = self._solve_egm(tol, max_iter, distribution, xtol, max_evals)
            res.elapsed = time.perf_counter() - t0
            return res
        if m._taste is not None:
            raise ModelSpecError("taste shocks are solved by method='egm' only")
        options = dict(tol=tol, n_howard=int(howard), howard=int(howard) > 0, max_iter=max_iter)
        if method == "policy_iteration":
            options = dict(method=method, tol=tol, max_iter=max_iter)
        if self.finite:
            if m._prices:
                raise ModelSpecError("equilibrium with a finite horizon (OLG) is not in phase 1")
            res = self._solve_finite(backend)
            res.elapsed = time.perf_counter() - t0
            return res
        if m._prices:
            res = self._solve_equilibrium(backend, options, xtol, max_evals)
            res.elapsed = time.perf_counter() - t0
            return res
        params = self.param_values()
        prob = self._vfi_problem(params, options)
        sol = prob.solve(backend)
        mu = prob.stationary_distribution(sol) if distribution else None
        aggs = self.aggregate_values(sol, mu, params) if (mu is not None and self.aggregates) else {}
        return DPSolution(self, sol, params=params, distribution=mu, aggregates=aggs, method=method,
                          elapsed=time.perf_counter() - t0)

    def _solve_egm(self, tol, max_iter, distribution, xtol, max_evals) -> DPSolution:
        from puremacro.dp._egm import EGMPlan

        plan = EGMPlan(self)
        if self.finite:
            if self.model._prices:
                raise ModelSpecError("equilibrium with a finite horizon (OLG) is not supported yet")
            params = self.param_values()
            sol_lc = plan.solve_life_cycle(params)
            return DPSolution(self, sol_lc, params=params, distribution=plan.distribution(sol_lc), method="egm")
        if self.model._prices:
            eq, params, aggs = plan.equilibrium(tol=tol, max_iter=max_iter, xtol=xtol, max_evals=max_evals)
            (pname, _), = self.model._prices.items()
            return DPSolution(self, eq.solution, params=params, distribution=eq.distribution,
                              aggregates=aggs, prices={pname: eq.price}, equilibrium=eq, method="egm")
        params = self.param_values()
        sol = plan.solve_household(params, tol=tol, max_iter=max_iter)
        mu = plan.distribution(sol) if distribution else None
        aggs = self.aggregate_values(sol, mu, params) if (mu is not None and self.aggregates) else {}
        return DPSolution(self, sol, params=params, distribution=mu, aggregates=aggs, method="egm")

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


__all__ = ["Model"]
