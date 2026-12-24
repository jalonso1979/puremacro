"""Dynare-compatible DSGE modelling interface and pure-Python .mod parser.

Bridges the gap between Dynare's canonical dynamic representation:
    E_t [ f(y_{t+1}, y_t, y_{t-1}, u_t; θ) ] = 0

and puremacro's rational expectations solvers:
1. **Natural Lead-Lag Syntax**: write equilibrium equations as
   ``eqs(lead, curr, lag, shocks, params)`` using standard economic conventions
   (e.g., ``curr.c`` for c_t, ``lead.c`` for c_{t+1}, ``lag.k`` for k_{t-1}).
2. **Automatic Variable Classification**: automatically identifies predetermined
   state variables (variables appearing with lags in f) and forward-looking jump
   variables, eliminating the manual ``states=[...]`` requirement.
3. **Pure-Python .mod File Parser**: reads standard Dynare ``.mod`` files directly
   into solved ``LinearModel`` objects with decision rules (`oo_.dr`), theoretical
   moments, and variance decomposition on any device with zero MATLAB/Octave.

References
----------
Adjemian, S. et al. (2011). Dynare: Reference Manual, Version 4. Dynare Working Papers 1.
Schmitt-Grohé, S. and Uribe, M. (2004). Solving dynamic general equilibrium
    models using a second-order approximation to the policy function. JEDC 28, 755-775.
"""
from __future__ import annotations

import copy
import dataclasses
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    from puremacro.dsge._results import (
        DSGEForecastResult,
        StochSimulResult,
    )

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.special

from puremacro.dsge.build import (
    LinearModel,
    ModelError,
    SteadyStateError,
    _Vec,
    _CSTEP,
    _FDSTEP,
    _jacobian,
    _verify_jacobian,
    _warn_rejected_steady_state,
    _warn_undeclared_variance,
)
from puremacro.dsge._ast import GENERATED_CODE_BUILTINS, BinOp, Const
from puremacro.dsge._equations import _steady_state_adapter
from puremacro.dsge._estimated_params import (
    declared_estimation,
    parse_estimated_params,
    parse_estimated_params_bounds,
    parse_estimated_params_init,
)
from puremacro.dsge._qz import (  # noqa: F401  (_equilibration is imported from here)
    _equilibration, solver_threshold,
)
from puremacro.dsge.klein import KleinSolution, klein_solve
from puremacro.dsge._moments import _early_sizes
from puremacro.dsge.pruning import PrunedDSGESolution, Order3PrunedSolution
from puremacro.dsge.steady import (
    _accepted_singularity, _create_residual_evaluator, _held_levels, _level_order,
    _newton_in_own_units, _real_residuals, _singular_policy, _singularity_kind,
    _steady_violation, _structure_at, _warn_if_singular,
)
from puremacro.dsge._macro import preprocess_macro, DynareMacroError
from puremacro.dsge._parser import (
    DynareParseError,
    ParsedModelDAG,
    Parser,
    Tokenizer,
    _INERT_STATEMENTS,
    _check_parameter_names,
    _declared_measurement_error,
    _shock_block_parameters,
    _evaluate_text,
    _read_expression,
    _require_calibrated,
    _substitute_node,
    _warn_constant_regime,
    _warn_kept_shock_scale,
    _warn_unused_statements,
    parse_mod_to_dag,
)
from puremacro.dsge._piecewise import prepare_equation, refine_switching_steady
from puremacro.dsge._symbolic import compile_derivatives, CompiledDerivatives
from puremacro.dsge._sylvester import (
    SylvesterWorkCounts,
    _solve_consistent_linear,
    solve_dense_sylvester_fallback,
    solve_generalized_sylvester_kronecker,
    solve_order3_sylvester_kronecker,
    solve_order1_sylvester,
)
from puremacro.dsge._utils import model_info, write_latex_dynamic_model, detect_linear_model
from puremacro.dsge.smc import (
    SMCSampler,
    SMCResult,
    bootstrap_particle_filter,
    smc_estimate,
)
from puremacro.dsge.ramsey import (
    _planner_discount,
    ramsey_model,
    RamseyResult,
    detrend_bgp,
    detrend_model,
)


def _remove_comments(text: str) -> str:
    """Strip C-style (//, /* */) and MATLAB-style (%) comments."""
    # Block comments /* ... */
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)
    # Line comments // and %
    text = re.sub(r"(//|%).*$", "", text, flags=re.MULTILINE)
    return text


class DynareFeatureError(NotImplementedError):
    """A .mod construct puremacro recognises but does not implement yet.

    Deliberately **not** a ``ValueError``: callers wrap parse failures in
    ``except ValueError`` and this must not be swallowed by them. Silently
    solving a different model from the one the file describes is the failure
    this class exists to prevent.
    """


# Dynare macro-processor syntax. Directives are line-oriented (``@#define``,
# ``@#for``, ``@#if``, ``@#include``, ...); ``@{expr}`` is inline interpolation.
# Both are matched on comment-stripped text, so ``% @#define N = 2`` stays a
# comment.
_MACRO_DIRECTIVE = re.compile(r"^[^\S\n]*@#\s*\w+", re.M)
_MACRO_INTERPOLATION = re.compile(r"@\{")


def _check_no_macro_directives(clean_text: str) -> None:
    """Refuse a .mod file that has remaining unrecognised macro directives."""
    found = _MACRO_DIRECTIVE.search(clean_text) or _MACRO_INTERPOLATION.search(clean_text)
    if found is None:
        return
    raise DynareFeatureError(
        f"this .mod file uses an unsupported Dynare macro directive ({found.group(0).strip()!r} "
        f"at character {found.start()})."
    )


class _InferredStates(tuple):
    """State names the solver found itself, rather than ones the caller chose.

    A plain ``tuple`` in every other respect. Solvers that see more of the
    model than the first-order Jacobian (its curvature, other parameter
    values) may add to an inferred list; a list the caller passed as
    ``states=`` is used as given, with a warning when it is incomplete.
    """

    __slots__ = ()


def _symbolic_lags(equations: Any, compiled: Any, variables: Sequence[str]) -> set[str] | None:
    """Variables a parsed model's equations contain at ``t-1`` (Dynare's ``M_.state_var``).

    ``None`` for a model without a symbolic form.
    """
    pattern = getattr(compiled, "sparsity_pattern", None) if compiled is not None else None
    names = list(variables)
    if (
        isinstance(pattern, Mapping)
        and "A_minus" in pattern
        and list(getattr(compiled, "variables", ()) or ()) == names
    ):
        columns = np.asarray(pattern["A_minus"], dtype=int).reshape(-1, 2)[:, 1]
        return {names[j] for j in set(columns.tolist())}
    dag = getattr(equations, "_dag", None)
    if dag is not None and list(getattr(dag, "variables", ()) or ()) == names:
        return {
            name for eq in dag.equations for name, lead in eq.variables()
            if lead == -1 and name in names
        }
    return None


def _lead_lag_jacobians(
    equations: Callable,
    variables: Sequence[str],
    shocks: Sequence[str],
    par_vec: _Vec,
    ss_arr: np.ndarray,
    method: str,
    *,
    verify: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Jacobians of ``f(lead, curr, lag, shocks)`` at the steady state.

    Returns ``(A_plus, A_0, A_minus, B_u)`` = ``(df/d lead, df/d curr,
    df/d lag, df/d shocks)``. With ``verify=True`` (complex step only) each
    block is cross-checked against a central finite difference in a fixed
    random direction and :class:`ModelError` is raised when they disagree —
    the only way to catch a residual function that is not analytic, since
    complex-step returns a *wrong* derivative through ``abs()``, ``max()``
    or a ``float()`` cast without any error.
    """
    variables = list(variables)
    shocks = list(shocks)
    n_vars, n_shocks = len(variables), len(shocks)
    ss_arr = np.asarray(ss_arr, dtype=float)
    e_zero = np.zeros(n_shocks)

    evaluate = _steady_state_adapter(equations)
    ss_v = _Vec(variables, ss_arr)

    def f_lead(v):
        d = np.asarray(v).dtype
        return evaluate(_Vec(variables, v), _Vec(variables, ss_arr.astype(d)),
                        _Vec(variables, ss_arr.astype(d)), _Vec(shocks, e_zero.astype(d)),
                        par_vec, steady_state=ss_v)

    def f_curr(v):
        d = np.asarray(v).dtype
        return evaluate(_Vec(variables, ss_arr.astype(d)), _Vec(variables, v),
                        _Vec(variables, ss_arr.astype(d)), _Vec(shocks, e_zero.astype(d)),
                        par_vec, steady_state=ss_v)

    def f_lag(v):
        d = np.asarray(v).dtype
        return evaluate(_Vec(variables, ss_arr.astype(d)), _Vec(variables, ss_arr.astype(d)),
                        _Vec(variables, v), _Vec(shocks, e_zero.astype(d)),
                        par_vec, steady_state=ss_v)

    def f_shock(e):
        d = np.asarray(e).dtype
        return evaluate(_Vec(variables, ss_arr.astype(d)), _Vec(variables, ss_arr.astype(d)),
                        _Vec(variables, ss_arr.astype(d)), _Vec(shocks, e),
                        par_vec, steady_state=ss_v)

    A_plus = _jacobian(f_lead, ss_arr, n_vars, method)
    A_0 = _jacobian(f_curr, ss_arr, n_vars, method)
    A_minus = _jacobian(f_lag, ss_arr, n_vars, method)
    B_u = _jacobian(f_shock, e_zero, n_vars, method) if n_shocks else np.zeros((n_vars, 0))

    if verify and method == "complex":
        for label, f, x0, J in (
            ("lead (t+1)", f_lead, ss_arr, A_plus),
            ("current (t)", f_curr, ss_arr, A_0),
            ("lag (t-1)", f_lag, ss_arr, A_minus),
            ("shock", f_shock, e_zero, B_u),
        ):
            _verify_jacobian(label, f, x0, J)

    return A_plus, A_0, A_minus, B_u


def _solve_lead_lag_system(
    A_plus: np.ndarray,
    A_0: np.ndarray,
    A_minus: np.ndarray,
    B_u: np.ndarray,
    state_idx: Sequence[int],
    *,
    strict: bool,
    qz_criterium: float = 1.0 + 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, KleinSolution, np.ndarray, np.ndarray]:
    r"""Solve the lead-lag system via Klein's generalized Schur solver.

    Transforms the first-order conditions ``A_+ E_t y_{t+1} + A_0 y_t +
    A_- s_{t-1} + B_u u_t = 0`` into the standard Klein state-space system
    ``A E_t z_{t+1} = B z_t + C u_t`` by stacking ``z_t = [s_{t-1}; y_t]``,
    so the system is the ``n`` model equations plus ``n_s`` identity rows
    ``s_t = P_s y_t``; nothing is dropped, and a variable may appear at
    ``t-1``, ``t`` and ``t+1`` at once (TFP in every textbook Euler
    equation, C/I/Pi in medium-scale models). The unique stable solution
    ``y_t = F_full s_{t-1} + L_full u_t`` is Dynare's ``ghx`` / ``ghu``
    directly, and ``s_t = G s_{t-1} + N u_t`` with ``G = P_s F_full``,
    ``N = P_s L_full``.

    Returns ``(A_klein, B_klein, C_klein, solution, F_full, L_full)``.
    """
    return _solve_balanced_lead_lag(
        A_plus, A_0, A_minus, B_u, state_idx, strict=strict, qz_criterium=qz_criterium,
    )[:6]


def _solve_balanced_lead_lag(
    A_plus: np.ndarray,
    A_0: np.ndarray,
    A_minus: np.ndarray,
    B_u: np.ndarray,
    state_idx: Sequence[int],
    *,
    strict: bool,
    qz_criterium: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, KleinSolution, np.ndarray, np.ndarray, float]:
    """:func:`_solve_lead_lag_system` plus the relative residual of the solved rule.

    :func:`klein_solve` chooses the units and measures the residual in them. In the
    model's own units, rounding in the equation of a variable measured in billions
    would swamp the equations of the rates, or be taken for a failure.
    """
    idx = list(state_idx)
    A, B, C = _lead_lag_pencil(A_plus, A_0, A_minus, B_u, idx)
    sol_full = klein_solve(A, B, n_pre=len(idx), C=C, strict=strict, div=qz_criterium)
    F_full = np.asarray(sol_full.F, dtype=float)
    L_full = np.asarray(sol_full.L, dtype=float)
    return A, B, C, sol_full, F_full, L_full, sol_full.residual


def _lead_lag_pencil(
    A_plus: np.ndarray, A_0: np.ndarray, A_minus: np.ndarray, B_u: np.ndarray,
    state_idx: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(A, B, C)`` of the stacked Klein system (see :func:`_solve_lead_lag_system`)."""
    n = A_0.shape[0]
    n_s = len(state_idx)
    n_u = B_u.shape[1]
    P_s = np.zeros((n_s, n))
    for j, idx in enumerate(state_idx):
        P_s[j, idx] = 1.0

    A_klein = np.zeros((n + n_s, n + n_s))
    B_klein = np.zeros((n + n_s, n + n_s))
    C_klein = np.zeros((n + n_s, n_u))
    A_klein[:n, n_s:] = A_plus
    B_klein[:n, :n_s] = -A_minus[:, list(state_idx)]
    B_klein[:n, n_s:] = -A_0
    C_klein[:n, :] = -B_u
    A_klein[n:, :n_s] = np.eye(n_s)
    B_klein[n:, n_s:] = P_s
    return A_klein, B_klein, C_klein


def _searching_from_zero(started: bool, build: Callable[..., Any]) -> Callable[..., Any]:
    """``build`` saying, when it finds no steady state, that the file gave the search no starting point."""
    if not started:
        return build

    def built(*args: Any, **kwargs: Any) -> Any:
        try:
            return build(*args, **kwargs)
        except SteadyStateError as exc:
            if type(exc) is not SteadyStateError:
                raise
            raise SteadyStateError(
                f"{exc} The file gives no starting values, so the search started from zero: write them in an "
                "initval or steady_state_model block, or pass guess=."
            ) from exc

    return built


def build_dynare(
    equations: Callable | str | Path,
    *,
    variables: Sequence[str] | None = None,
    shocks: Sequence[str] | None = None,
    params: Mapping[str, float] | None = None,
    steady_state: Mapping[str, float] | Sequence[float] | None = None,
    guess: Mapping[str, float] | Sequence[float] | None = None,
    solve_algo: str = "block",
    homotopy: Mapping[str, tuple[float, float]] | None = None,
    homotopy_steps: int = 10,
    states: Sequence[str] | None = None,
    order: int = 1,
    shock_cov: np.ndarray | None = None,
    tol: float = 1e-8,
    method: str = "complex",
    verify_derivatives: bool = True,
    check_steady_state: bool = True,
    strict: bool = True,
    qz_criterium: float = 1.0 + 1e-8,
    allow_singular: bool | None = None,
) -> LinearModel | PrunedDSGESolution | Order3PrunedSolution:
    """Solve a DSGE model written in Dynare canonical lead-lag form.

    The model ``E_t f(y_{t+1}, y_t, y_{t-1}, u_t) = 0`` is linearised in
    levels around the steady state and solved as the Klein system whose
    predetermined vector stacks the lagged states ``s_{t-1}`` and whose
    non-predetermined vector is *every* current variable, with identity
    rows ``s_t = P_s y_t``. Variables that appear at ``t-1`` and ``t+1``
    simultaneously (the TFP process inside an Euler equation, habits,
    investment adjustment costs) are handled exactly; nothing is dropped.
    The decision rules come out in Dynare's timing,
    ``y_t = ys + ghx (s_{t-1} - ss) + ghu u_t``.

    Parameters
    ----------
    equations : Callable | str | Path
        Either a function of five arguments ``eqs(lead, curr, lag, shocks, params)``,
        or a Dynare ``.mod`` file path / source string. When a string or Path is
        passed, model loading delegates directly to :func:`load_mod`.
    variables : Sequence[str], optional
        Names of all endogenous variables in model order (required when equations is Callable).
    shocks : Sequence[str], optional
        Names of structural innovations (required when equations is Callable).
    params : Mapping[str, float], optional
        Parameter values.
    steady_state : Mapping[str, float] | Sequence[float], optional
        Exact steady-state values. Verified against the equations.
    guess : Mapping[str, float] | Sequence[float], optional
        Initial guess for numerical steady-state solver.
    states : Sequence[str], optional
        Predetermined state variables. If None (default), **automatically
        detected**: every variable the equations contain with a lag, read from
        the parsed equations of a ``.mod`` model (as Dynare does, whatever the
        coefficient's value) or from the Jacobian with respect to ``lag`` of a
        callable. An explicit list sets the order and is used as given; if it
        omits a lagged variable that lag is dropped and a ``UserWarning`` says
        so.
    order : {1, 2, 3}, default 1
        Perturbation order: 1 (linear), 2 (pruned quadratic), 3 (pruned cubic).
    shock_cov : np.ndarray, optional
        Innovation covariance Σ_u. Used as the default for theoretical
        moments, IRF sizes (one standard deviation) and simulations, and
        for the second-order risk correction. Without it each innovation has
        variance 1: ``irf`` reports responses to a unit innovation as usual,
        while moments, simulations and orders 2 and 3 warn that their scale
        was not declared.
    tol : float, default 1e-8
        Numerical tolerance for steady-state residual check.
    method : {'complex', 'central'}, default 'complex'
        Differentiation method for Jacobians (and, at order 2, Hessians).
    verify_derivatives : bool, default True
        Cross-check the complex-step Jacobians against finite differences
        and raise :class:`ModelError` if they disagree — the only way to
        catch a residual function that is not analytic (``abs``, ``max``,
        ``float()`` casts), since complex-step fails silently on those.
    check_steady_state : bool, default True
        Verify that the supplied steady state solves the equations.
    strict : bool, default True
        Raise :class:`~puremacro.dsge.klein.BlanchardKahnError` when the
        model has no unique stable solution. With ``strict=False`` the
        model is returned with ``solution.eu`` flagged and zero matrices;
        its decision-rule methods then refuse to run.
    qz_criterium : float, default 1.0 + 1e-8
        Eigenvalue modulus above which a root counts as explosive.
    allow_singular : bool or None, default None
        Forwarded to :func:`~puremacro.dsge.steady.steady` when the steady
        state is solved for (``guess=`` without ``steady_state=``): what to do
        when the static system is structurally singular. ``None`` uses the
        ambient :func:`~puremacro.dsge.steady.allow_structural_singularity`
        setting (by default, a unit-root law of motion is accepted with a
        :class:`~puremacro.dsge.steady.StructuralSingularityWarning` and any
        other structure raises
        :class:`~puremacro.dsge.steady.StructuralSingularityError`); ``True``
        accepts any structure the full-system solve can satisfy, with the
        warning; ``False`` raises for every structurally singular model.

    Returns
    -------
    LinearModel | PrunedDSGESolution
        Solved model equipped with `.decision_rules()`, `.theoretical_moments()`,
        `.fevd()`, `.irf()`, and `.simulate()` (order 1), or the pruned
        second-order solution (order 2) or third-order solution (order 3),
        which carry the first-order model as ``.first_order``. The
        ``info`` dict of the steady-state solve is kept as
        ``LinearModel.steady_state_info`` (``None`` when ``steady_state=``
        was supplied).
    """
    if isinstance(equations, (str, Path)):
        return load_mod(
            equations,
            params=params,
            steady_state=steady_state,
            guess=guess,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            states=states,
            order=order,
            shock_cov=shock_cov,
            tol=tol,
            method=method,
            verify_derivatives=verify_derivatives,
            strict=strict,
            qz_criterium=qz_criterium,
            allow_singular=allow_singular,
        )

    if variables is None:
        raise TypeError("build_dynare() missing required keyword-only argument: 'variables'")
    if shocks is None:
        raise TypeError("build_dynare() missing required keyword-only argument: 'shocks'")

    if method not in ("complex", "central"):
        raise ValueError(f"unknown method {method!r}; expected 'complex' or 'central'")

    if order == 2:
        return solve_dynare_2nd_order(
            equations,
            variables=variables,
            shocks=shocks,
            params=params,
            steady_state=steady_state,
            guess=guess,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            states=states,
            shock_cov=shock_cov,
            tol=tol,
            method=method,
            verify_derivatives=verify_derivatives,
            check_steady_state=check_steady_state,
            strict=strict,
            allow_singular=allow_singular,
            qz_criterium=qz_criterium,
        )
    elif order == 3:
        return solve_dynare_3rd_order(
            equations,
            variables=variables,
            shocks=shocks,
            params=params,
            steady_state=steady_state,
            guess=guess,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            states=states,
            shock_cov=shock_cov,
            tol=tol,
            method=method,
            verify_derivatives=verify_derivatives,
            check_steady_state=check_steady_state,
            strict=strict,
            allow_singular=allow_singular,
            qz_criterium=qz_criterium,
        )
    elif order != 1:
        raise ValueError(f"unsupported perturbation order {order}; must be 1, 2, or 3")

    variables = list(variables)
    shocks = list(shocks)
    if len(set(variables)) != len(variables):
        raise ModelError(f"duplicate variable names in {variables}")
    if len(set(shocks)) != len(shocks):
        raise ModelError(f"duplicate shock names in {shocks}")
    par_dict = dict(params or {})
    par_vec = _Vec(list(par_dict.keys()), list(par_dict.values()), what="parameter")
    n_vars = len(variables)
    n_shocks = len(shocks)

    # 1. Steady-state solve / verification
    def ss_res(y_arr: np.ndarray) -> np.ndarray:
        y_v = _Vec(variables, y_arr, what="variable")
        e_0 = _Vec(shocks, np.zeros(n_shocks), what="shock")
        return _real_residuals(equations(y_v, y_v, y_v, e_0, par_vec))

    ss_info: dict | None = None
    if steady_state is not None:
        if isinstance(steady_state, Mapping):
            missing = [v for v in variables if v not in steady_state]
            if missing:
                raise ModelError(f"steady_state is missing values for {missing}")
            ss_arr = np.array([float(steady_state[v]) for v in variables])
        else:
            ss_arr = np.asarray(steady_state, dtype=float)
        res_0 = ss_res(ss_arr)
        if res_0.shape != (n_vars,):
            raise ModelError(
                f"equations() returned {res_0.shape[0] if res_0.ndim else 1} "
                f"residual(s) for {n_vars} variables — a square system needs one "
                f"equation per variable"
            )
        violation = _steady_violation(ss_res, ss_arr, res_0, tol)
        max_err = float(np.max(violation))
        if check_steady_state and max_err > tol:
            worst_eq = int(np.argmax(violation))
            raise SteadyStateError(
                f"the supplied steady state does not solve the model: "
                f"max|f(ss, ss, 0)| = {max_err:.3e}"
                + (" of the size of its terms" if abs(res_0[worst_eq]) <= tol else "")
                + f". Worst equation: index {worst_eq}."
            )
    else:
        if guess is None:
            raise SteadyStateError("must supply either 'steady_state' or 'guess'")
        if isinstance(guess, Mapping):
            g_arr = np.array([float(guess.get(v, 1.0)) for v in variables])
        else:
            g_arr = np.asarray(guess, dtype=float)
        res_g = ss_res(g_arr)
        if res_g.shape != (n_vars,):
            raise ModelError(
                f"equations() returned {res_g.shape[0] if res_g.ndim else 1} "
                f"residual(s) for {n_vars} variables — a square system needs one "
                f"equation per variable"
            )
        from .steady import steady
        ss_arr, ss_info = steady(
            equations,
            variables=variables,
            guess=guess,
            params=par_dict,
            shocks=shocks,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            tol=tol,
            allow_singular=allow_singular,
        )

    compiled = getattr(equations, "_compiled", None)
    if isinstance(compiled, CompiledDerivatives) and (check_steady_state or steady_state is None):
        polished = refine_switching_steady(compiled, ss_arr, par_dict, ss_res)
        if polished is not ss_arr and ss_info is not None:
            ss_info["max_residual"] = float(np.max(np.abs(ss_res(polished))))
        ss_arr = polished
    ss_series = pd.Series(ss_arr, index=variables, name="steady_state")

    # 2. Jacobians at steady state:  A_+ = df/d(lead), A_0 = df/d(curr),
    #    A_- = df/d(lag), B_u = df/d(shocks)
    if compiled is not None:
        if isinstance(compiled, CompiledDerivatives):
            compiled._validate_perturbation(ss_arr, par_dict, 1)
        A_plus, A_0, A_minus, B_u = compiled.eval_first_order(
            lead=ss_arr,
            curr=ss_arr,
            lag=ss_arr,
            shocks=np.zeros(n_shocks),
            params=par_dict,
        )
    else:
        A_plus, A_0, A_minus, B_u = _lead_lag_jacobians(
            equations, variables, shocks, par_vec, ss_arr, method,
            verify=verify_derivatives,
        )
    if isinstance(steady_state, _MovedSteadyState):
        # The derivatives are rounded too, whatever the levels: one of zero does not move.
        A_plus, A_0, A_minus, B_u = map(_moved_in_the_last_digit, (A_plus, A_0, A_minus, B_u))
    unbounded = ~np.isfinite(np.hstack([A_plus, A_0, A_minus, B_u]))
    if unbounded.any():
        # The solver would stop with "array must not contain infs or NaNs".
        at = sorted({int(j) % n_vars for j in np.nonzero(unbounded.any(axis=0))[0] if j < 3 * n_vars})
        where = f" ({', '.join(f'{variables[j]} = {ss_arr[j]:.6g}' for j in at[:5])})" if at else ""
        raise SteadyStateError(
            f"The derivatives of equation {', '.join(str(i + 1) for i in np.nonzero(unbounded.any(axis=1))[0])} "
            f"are not finite at the steady state{where}, so the model cannot be solved around that point. "
            "Give starting values near another steady state."
        )

    # 3. Infer states from lagged inputs unless the caller specifies them.
    #    The parser has already converted beginning-of-period stocks. A parsed
    #    model says which variables it contains at t-1; a callable is asked
    #    through its Jacobian, where a lag it does not use is exactly zero. No
    #    threshold: the size of a column depends on the variable's units.
    live = _live_lag_columns(A_minus, variables)
    if states is None:
        lagged = live | (_symbolic_lags(equations, compiled, variables) or set())
        states_tuple: tuple[str, ...] = _InferredStates(v for v in variables if v in lagged)
    else:
        states_tuple = tuple(states)
        unknown = [s for s in states_tuple if s not in variables]
        if unknown:
            raise ModelError(f"states {unknown} are not in variables {variables}")
        if len(set(states_tuple)) != len(states_tuple):
            raise ModelError(f"duplicate state names in {list(states_tuple)}")
        omitted = [v for v in variables if v in live and v not in states_tuple]
        if isinstance(states, _InferredStates):
            states_tuple = _InferredStates(
                states if not omitted
                else (v for v in variables if v in states_tuple or v in omitted)
            )
        elif omitted:
            warnings.warn(
                f"states={list(states_tuple)} leaves out {omitted}, which the equations use "
                "with a lag. Their lags are dropped, so the solution returned is that of a "
                "different model: shocks to these variables lose their persistence and every "
                "response and moment that depends on it is wrong. List every lagged variable, "
                "or omit states= to have them found (Dynare's predetermined_variables names "
                "only stocks; states= is not that list).",
                UserWarning,
                stacklevel=2,
            )

    controls_tuple = tuple(v for v in variables if v not in states_tuple)

    if len(states_tuple) == 0:
        raise ModelError(
            "no predetermined state variables detected: column norm of A_- is zero for all variables. "
            "Pass explicit states=[...] if this is an atypical model."
        )

    # 4. Klein QZ on the stacked system z_t = [s_{t-1}; y_t]
    state_idx = [variables.index(v) for v in states_tuple]
    A_klein, B_klein, C_klein, sol_full, F_full, L_full = _solve_lead_lag_system(
        A_plus, A_0, A_minus, B_u, state_idx, strict=strict, qz_criterium=qz_criterium,
    )

    n_s = len(states_tuple)
    ctrl_idx = [variables.index(v) for v in controls_tuple]
    if tuple(sol_full.eu) == (1, 1):
        G = F_full[state_idx]
        N = L_full[state_idx]
        F = F_full[ctrl_idx]
        L = L_full[ctrl_idx]
    else:
        G = np.zeros((n_s, n_s))
        N = np.zeros((n_s, n_shocks))
        F = np.zeros((len(ctrl_idx), n_s))
        L = np.zeros((len(ctrl_idx), n_shocks))

    solution = KleinSolution(
        G=G, F=F, N=N, L=L, eu=tuple(sol_full.eu), eigenvalues=sol_full.eigenvalues,
        residual=sol_full.residual, div=sol_full.div,
    )

    # Dynare-form models are approximated in levels: every reported
    # deviation is a level deviation, whatever the sign of the steady state.
    units = {v: "level" for v in variables}

    res_norm = float(np.max(np.abs(ss_res(ss_arr))))

    model = LinearModel(
        variables=tuple(variables),
        states=states_tuple,
        controls=controls_tuple,
        shocks=tuple(shocks),
        steady_state=ss_series,
        units=units,
        solution=solution,
        A=A_klein,
        B=B_klein,
        C=C_klein,
        method=method,
        residual_norm=res_norm,
        _dynare_equations=equations,
        _params=par_dict,
        _A_plus=A_plus,
        _A_0=A_0,
        _A_minus=A_minus,
        _B_u=B_u,
        _shock_cov=None if shock_cov is None else np.asarray(shock_cov, dtype=float),
        timing="dynare",
    )
    dag = getattr(equations, "_dag", None)
    is_linear = getattr(compiled, "is_linear", False) if compiled is not None else False
    if dag is not None and getattr(dag, "is_linear", False):
        is_linear = True
    if dag is not None:
        object.__setattr__(model, "_dag", dag)
        if getattr(dag, "steady_state_model", None):
            object.__setattr__(model, "_steady_state_model_fn", dag._steady_state_model_fn)
    elif hasattr(equations, "_steady_state_model_fn"):
        object.__setattr__(
            model, "_steady_state_model_fn", getattr(equations, "_steady_state_model_fn")
        )
    if compiled is not None:
        object.__setattr__(model, "_compiled", compiled)
    object.__setattr__(model, "_is_linear", is_linear)
    object.__setattr__(model, "_qz_criterium", qz_criterium)
    object.__setattr__(model, "_steady_state_info", ss_info)
    # Kept so that every re-solve at other parameter values
    # (_resolve_dynare_model: osr, widgets, estimation, SMC, gradients)
    # honours the caller's structural-singularity opt-in.
    object.__setattr__(model, "_allow_singular", allow_singular)
    return model


def _first_order_pieces(
    m: "LinearModel", vars_list: list[str], shocks_list: list[str]
) -> tuple:
    """Unpack the first-order rules a second-order solve needs from ``m``.

    Returns ``(states, controls, n_x, n_y, g_x, g_u, P_s, P_c, h_x, h_u)``
    where ``g_x``/``g_u`` are Dynare's ``ghx``/``ghu`` over all variables and
    ``P_s``/``P_c`` select the state and control rows.
    """
    states_list = list(m.states)
    controls_list = list(m.controls)
    n_x, n_y, n_v = len(states_list), len(controls_list), len(vars_list)

    dr = m.decision_rules()
    g_x = dr.ghx.loc[vars_list, states_list].to_numpy()
    g_u = dr.ghu.loc[vars_list, shocks_list].to_numpy()

    P_s = np.zeros((n_x, n_v))
    for j, name in enumerate(states_list):
        P_s[j, vars_list.index(name)] = 1.0

    P_c = np.zeros((n_y, n_v))
    for j, name in enumerate(controls_list):
        P_c[j, vars_list.index(name)] = 1.0

    return (states_list, controls_list, n_x, n_y,
            g_x, g_u, P_s, P_c, P_s @ g_x, P_s @ g_u)


def _lag_curvature_states(
    H_f: np.ndarray, vars_list: list[str], states_list: list[str], n_v: int
) -> list[str]:
    """Variables whose lag enters f only through a second-order term.

    For a callable, ``build_dynare`` classifies a variable as a state from the
    column of ``df/d(lag)``, which is exactly zero for a variable whose lag appears
    only inside a quadratic (``y = v(-1)^2``, ``y = a(-1)*b(-1)``).  Such a variable
    is missing from the state vector, so its whole curvature block of ``ghxx``
    is silently zero.  The lag block of the Hessian sees it: if ``f`` does not
    depend on ``lag_j`` at all, row and column ``2N + j`` of ``H_f`` are
    identically zero (the perturbed coordinate never reaches the residual), so
    any other entry there is a genuine second-order lag dependence, whatever its
    size in the units of the variable.
    """
    lag_block = np.abs(H_f[:, 2 * n_v:3 * n_v, :]).max(axis=(0, 2))
    known = set(states_list)
    return [
        v for j, v in enumerate(vars_list)
        if v not in known and float(lag_block[j]) > 0.0
    ]


def _warn_missed_curvature(
    solver: str, missed: list[str], states_list: list[str], cause: Exception | None = None,
) -> None:
    """Say which second-order lag terms the higher-order rules leave out."""
    if cause is None:
        reason = (
            f"these names are not in the states={list(states_list)!r} you passed. "
        )
        remedy = "Add them to states=."
    else:
        reason = (
            "df/d(lag) does not see it and re-solving with it as a state failed "
            f"({type(cause).__name__}: {cause}). "
        )
        remedy = "Pass an explicit states=[...] to control the state vector."
    warnings.warn(
        f"{solver}: the lag of {missed} enters the model through a second-order term but "
        + reason
        + "Their curvature contribution to ghxx, ghxu and the risk correction ghs2 is "
        "dropped, so those coefficients and the ergodic mean are wrong. " + remedy,
        UserWarning,
        stacklevel=3,
    )


def solve_dynare_2nd_order(
    equations: Callable,
    *,
    variables: Sequence[str],
    shocks: Sequence[str],
    params: Mapping[str, float] | None = None,
    steady_state: Mapping[str, float] | Sequence[float] | None = None,
    guess: Mapping[str, float] | Sequence[float] | None = None,
    solve_algo: str = "block",
    homotopy: Mapping[str, tuple[float, float]] | None = None,
    homotopy_steps: int = 10,
    states: Sequence[str] | None = None,
    shock_cov: np.ndarray | None = None,
    tol: float = 1e-8,
    method: str = "complex",
    verify_derivatives: bool = True,
    check_steady_state: bool = True,
    strict: bool = True,
    allow_singular: bool | None = None,
    qz_criterium: float = 1.0 + 1e-8,
) -> PrunedDSGESolution:
    """Solve second-order DSGE perturbation with pruning (Schmitt-Grohé & Uribe 2004, Kim et al. 2008).

    Solves for the quadratic policy matrices (``ghxx``, ``ghxu``, ``ghuu``)
    and the volatility risk correction (``ghs2``) of Dynare's second-order
    decision rule

        y_t = ys + 0.5 ghs2 + ghx x + ghu u + 0.5 ghxx (x ⊗ x)
              + ghxu (x ⊗ u) + 0.5 ghuu (u ⊗ u),      x = s_{t-1} - ss,

    from the canonical dynamic representation
    ``E_t [ f(y_{t+1}, y_t, y_{t-1}, u_t; θ) ] = 0``.

    Parameters
    ----------
    equations : Callable
        Function of five arguments: ``eqs(lead, curr, lag, shocks, params)``.
    variables : Sequence[str]
        Names of all endogenous variables in model order.
    shocks : Sequence[str]
        Names of structural innovations.
    params : Mapping[str, float], optional
        Parameter values.
    steady_state : Mapping[str, float] | Sequence[float], optional
        Exact steady state. Verified against equilibrium conditions.
    guess : Mapping[str, float] | Sequence[float], optional
        Initial guess for numerical steady-state solver.
    states : Sequence[str], optional
        Predetermined states. If None, auto-detected from the columns of
        ``df/d(lag)`` and then widened, Dynare-style, with any variable whose
        lag reaches the model only through a second-order term (``y = v(-1)^2``,
        ``y = a(-1)*b(-1)``) — such a variable has an all-zero column in
        ``df/d(lag)`` but a non-zero lag block in the Hessian, and leaving it
        out would zero its whole contribution to ``ghxx``. An explicit list is
        used as given; if it omits such a variable a ``UserWarning`` says so.
    shock_cov : np.ndarray, optional
        Covariance matrix of innovations Σ_u used for the risk correction
        ``ghs2`` and as the default shock covariance of the returned
        solution. Defaults to the identity matrix, with a ``UserWarning``: the
        risk correction and every mean then rest on innovations with a standard
        deviation of 1. (When the model comes from a .mod file,
        :func:`load_mod` passes the ``shocks;`` block instead, in which a shock
        the block does not mention has variance 0.)
    tol : float, default 1e-8
        Tolerance for steady-state residual check.
    method : {'complex', 'central'}, default 'complex'
        Differentiation method. ``'central'`` uses finite differences for
        the Jacobians and the Hessians (about 1e-5 relative accuracy) and
        is the choice for residual functions that are not analytic.
    verify_derivatives : bool, default True
        Cross-check complex-step Jacobians against finite differences.
    check_steady_state : bool, default True
        Verify that a supplied steady state solves the equations.
    strict : bool, default True
        Raise :class:`~puremacro.dsge.klein.BlanchardKahnError` when the
        first-order model has no unique stable solution.
    allow_singular : bool or None, default None
        Forwarded to the steady-state solve (see :func:`build_dynare`).
    qz_criterium : float, default 1.0 + 1e-8
        Eigenvalue modulus above which a root of the first-order solution counts
        as explosive (see :func:`build_dynare`).

    Returns
    -------
    PrunedDSGESolution
        Second-order pruned DSGE solution equipped with `.simulate()` and
        `.girf()`. Its steady-state summaries are ``.ergodic_mean()`` (alias
        ``.stochastic_steady_state()``), the unconditional mean of the pruned
        solution; ``.risky_steady_state()``, the zero-shock fixed point where
        only the risk term ``0.5 ghs2 sigma^2`` acts; and
        ``.risk_decomposition()``, which splits the ergodic mean into that
        risk term and the state and shock curvature terms.
    """
    if method not in ("complex", "central"):
        raise ValueError(f"unknown method {method!r}; expected 'complex' or 'central'")
    if shock_cov is None and len(shocks):
        _warn_undeclared_variance("order=2 solution", list(shocks), stacklevel=4)

    # 1. Solve 1st-order model via Klein QZ
    m = build_dynare(
        equations,
        variables=variables,
        shocks=shocks,
        params=params,
        steady_state=steady_state,
        guess=guess,
        solve_algo=solve_algo,
        homotopy=homotopy,
        homotopy_steps=homotopy_steps,
        states=states,
        order=1,
        tol=tol,
        method=method,
        verify_derivatives=verify_derivatives,
        check_steady_state=check_steady_state,
        strict=True,
        allow_singular=allow_singular,
        qz_criterium=qz_criterium,
    )

    assert isinstance(m, LinearModel), "Order 2 perturbation requires a solved LinearModel"
    assert m.steady_state is not None, "Order 2 perturbation requires steady state series"

    vars_list = list(m.variables)
    shocks_list = list(m.shocks)

    N = len(vars_list)
    n_e = len(shocks_list)

    (states_list, controls_list, n_x, n_y,
     g_x, g_u, P_s, P_c, h_x, h_u) = _first_order_pieces(m, vars_list, shocks_list)

    compiled = getattr(equations, "_compiled", None) or getattr(m, "_compiled", None)
    dag = getattr(equations, "_dag", None) or getattr(m, "_dag", None)
    if isinstance(compiled, CompiledDerivatives):
        compiled._validate_perturbation(m.steady_state.to_numpy(), dict(params or {}), 2)
    is_linear = getattr(m, "_is_linear", False) or (compiled is not None and getattr(compiled, "is_linear", False))
    par_dict = dict(params or {})
    par_vec = _Vec(list(par_dict.keys()), list(par_dict.values()), what="parameter")

    if is_linear:
        if shock_cov is None:
            sigma_u = np.eye(n_e)
        else:
            sigma_u = np.asarray(shock_cov, dtype=float)
            if sigma_u.shape != (n_e, n_e):
                raise ValueError(f"shock_cov must be ({n_e}, {n_e}), got {sigma_u.shape}")
        g_xx = np.zeros((N, n_x**2), dtype=float)
        g_xu = np.zeros((N, n_x * n_e), dtype=float)
        g_uu = np.zeros((N, n_e**2), dtype=float)
        g_ss = np.zeros(N, dtype=float)
        H_xx = P_s @ g_xx
        G_xx = P_c @ g_xx
        H_xu = P_s @ g_xu
        G_xu = P_c @ g_xu
        H_uu = P_s @ g_uu
        G_uu = P_c @ g_uu
        H_ss = P_s @ g_ss
        G_ss = P_c @ g_ss
        sol = PrunedDSGESolution(
            G=h_x,
            N=h_u,
            F=P_c @ g_x,
            L=P_c @ g_u,
            H_xx=H_xx,
            H_sigmasigma=H_ss,
            G_xx=G_xx,
            G_sigmasigma=G_ss,
            state_names=tuple(states_list),
            control_names=tuple(controls_list),
            shock_names=tuple(shocks_list),
            H_xu=H_xu,
            H_uu=H_uu,
            G_xu=G_xu,
            G_uu=G_uu,
            steady_state=m.steady_state,
            variable_names=tuple(vars_list),
            ghx=g_x,
            ghu=g_u,
            ghxx=g_xx,
            ghxu=g_xu,
            ghuu=g_uu,
            ghs2=g_ss,
            params=par_dict,
            shock_cov=sigma_u,
            first_order=m,
        )
        if dag is not None:
            object.__setattr__(sol, "_dag", dag)
        if compiled is not None:
            object.__setattr__(sol, "_compiled", compiled)
        object.__setattr__(sol, "_is_linear", True)
        A_plus_lin = np.asarray(m._A_plus, dtype=float)
        A_0_lin = np.asarray(m._A_0, dtype=float)
        A_hat_lin = A_0_lin + A_plus_lin @ g_x @ P_s
        object.__setattr__(sol, "_sylvester_work", {})
        object.__setattr__(sol, "_A_hat", A_hat_lin)
        object.__setattr__(sol, "_A_plus", A_plus_lin)
        object.__setattr__(sol, "_K_xx", np.zeros((N, n_x**2), dtype=float))
        object.__setattr__(sol, "_rhs_sig", np.zeros(N, dtype=float))
        object.__setattr__(sol, "_curved", (np.zeros((0, 3), dtype=int),))
        object.__setattr__(sol, "_curved_sizes", (np.zeros(0),))
        return sol

    # 2. First and second derivatives of f at the steady state, stacked
    #    over (lead, curr, lag, shocks)
    ss_arr = m.steady_state.loc[vars_list].to_numpy()
    e0_arr = np.zeros(n_e)
    u0 = np.concatenate([ss_arr, ss_arr, ss_arr, e0_arr])
    K_vars = 3 * N + n_e

    par_dict = dict(params or {})
    par_vec = _Vec(list(par_dict.keys()), list(par_dict.values()), what="parameter")

    A_plus = np.asarray(m._A_plus, dtype=float)
    A_0 = np.asarray(m._A_0, dtype=float)

    if compiled is not None:
        H_f = compiled.eval_second_order(
            lead=ss_arr,
            curr=ss_arr,
            lag=ss_arr,
            shocks=e0_arr,
            params=par_dict,
        )
    else:
        def eval_f(u_vec):
            lead = _Vec(vars_list, u_vec[0:N])
            curr = _Vec(vars_list, u_vec[N:2 * N])
            lag = _Vec(vars_list, u_vec[2 * N:3 * N])
            shk = _Vec(shocks_list, u_vec[3 * N:3 * N + n_e])
            return np.asarray(equations(lead, curr, lag, shk, par_vec))

        if method == "complex":
            hc = _CSTEP

            def grad_f(u_vec):
                G_mat = np.zeros((N, K_vars))
                base = np.asarray(u_vec, dtype=complex)
                for q in range(K_vars):
                    pert = base.copy()
                    pert[q] += 1j * hc
                    G_mat[:, q] = eval_f(pert).imag / hc
                return G_mat

            hd = 1e-5
        else:
            def grad_f(u_vec):
                G_mat = np.zeros((N, K_vars))
                base = np.asarray(u_vec, dtype=float)
                for q in range(K_vars):
                    step = _FDSTEP * max(1.0, abs(base[q]))
                    up, dn = base.copy(), base.copy()
                    up[q] += step
                    dn[q] -= step
                    G_mat[:, q] = (eval_f(up).astype(float) - eval_f(dn).astype(float)) / (2.0 * step)
                return G_mat

            hd = 1e-4

        H_f = np.zeros((N, K_vars, K_vars))
        for p in range(K_vars):
            scale = max(1.0, abs(u0[p]))
            h_step = hd * scale
            up = u0.copy()
            up[p] += h_step
            um = u0.copy()
            um[p] -= h_step
            gp = grad_f(up)
            gm = grad_f(um)
            H_f[:, p, :] = (gp - gm) / (2.0 * h_step)

    for i in range(N):
        H_f[i] = 0.5 * (H_f[i] + H_f[i].T)

    # 2b. A variable whose lag enters only through a second-order term has an
    #     all-zero column in df/d(lag), so the first-order state detection in
    #     build_dynare misses it and its entire curvature block of ghxx would
    #     come out zero.  The Hessian does not depend on the state split, so we
    #     can screen it here and re-solve the first-order model with the state
    #     set Dynare would have used (every variable that appears lagged).
    missed_states = _lag_curvature_states(H_f, vars_list, states_list, N)
    inferred = states is None or isinstance(states, _InferredStates)
    if missed_states and inferred:
        enlarged = [v for v in vars_list if v in set(states_list) | set(missed_states)]
        try:
            m = build_dynare(
                equations,
                variables=variables,
                shocks=shocks,
                params=params,
                steady_state=steady_state,
                guess=guess,
                states=_InferredStates(enlarged),
                order=1,
                tol=tol,
                method=method,
                verify_derivatives=verify_derivatives,
                check_steady_state=check_steady_state,
                strict=True,
                allow_singular=allow_singular,
                qz_criterium=qz_criterium,
            )
            assert isinstance(m, LinearModel)
            (states_list, controls_list, n_x, n_y,
             g_x, g_u, P_s, P_c, h_x, h_u) = _first_order_pieces(m, vars_list, shocks_list)
            A_plus = np.asarray(m._A_plus, dtype=float)
            A_0 = np.asarray(m._A_0, dtype=float)
        except Exception as exc:
            _warn_missed_curvature("solve_dynare_2nd_order", missed_states, states_list, exc)
    elif missed_states:
        _warn_missed_curvature("solve_dynare_2nd_order", missed_states, states_list)

    # 3. Second-order systems for g_xx, g_xu, g_uu.  With
    #    y_{t+1} = g(h(x, u), u', σ), y_t = g(x, u), y_{t-1} -> x (states only):
    I_states = np.zeros((N, n_x))
    for j, s in enumerate(states_list):
        I_states[vars_list.index(s), j] = 1.0

    M_x = np.vstack([g_x @ h_x, g_x, I_states, np.zeros((n_e, n_x))])
    M_u = np.vstack([g_x @ h_u, g_u, np.zeros((N, n_e)), np.eye(n_e)])

    K_xx_tensor = np.zeros((N, n_x**2))
    K_xu_tensor = np.zeros((N, n_x * n_e))
    K_uu_tensor = np.zeros((N, n_e**2))
    for i in range(N):
        K_xx_tensor[i] = (M_x.T @ H_f[i] @ M_x).flatten()
        K_xu_tensor[i] = (M_x.T @ H_f[i] @ M_u).flatten()
        K_uu_tensor[i] = (M_u.T @ H_f[i] @ M_u).flatten()

    # (A_0 + A_+ g_x P_s) g_xx + A_+ g_xx (h_x ⊗ h_x) = -K_xx
    A_hat = A_0 + A_plus @ g_x @ P_s
    sylvester_work: dict[int, SylvesterWorkCounts] = {}
    try:
        g_xx_res = solve_generalized_sylvester_kronecker(
            A_hat, A_plus, h_x, K_xx_tensor, return_work_counts=True,
        )
        assert isinstance(g_xx_res, tuple)
        g_xx, sylvester_work[2] = g_xx_res
    except np.linalg.LinAlgError as exc:
        if "inconsistent" in str(exc).lower():
            raise
        g_xx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xx_tensor, order=2, cause=exc,
        )
    except Exception as exc:
        g_xx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xx_tensor, order=2, cause=exc,
        )

    H_xx = P_s @ g_xx
    G_xx = P_c @ g_xx

    # State-shock cross terms: A_hat g_xu = -[ A_+ g_xx (h_x ⊗ h_u) + K_xu ]
    hx_hu = np.kron(h_x, h_u)
    rhs_xu = -(A_plus @ g_xx @ hx_hu + K_xu_tensor)
    g_xu = _solve_consistent_linear(A_hat, rhs_xu, context="Order-2 state-shock cross term (ghxu)")

    H_xu = P_s @ g_xu
    G_xu = P_c @ g_xu

    # Shock quadratic terms: A_hat g_uu = -[ A_+ g_xx (h_u ⊗ h_u) + K_uu ]
    hu_hu = np.kron(h_u, h_u)
    rhs_uu = -(A_plus @ g_xx @ hu_hu + K_uu_tensor)
    g_uu = _solve_consistent_linear(A_hat, rhs_uu, context="Order-2 shock quadratic term (ghuu)")

    H_uu = P_s @ g_uu
    G_uu = P_c @ g_uu

    # 4. Volatility correction g_σσ. Differentiating twice in σ, with
    #    y_{t+1} = g(h(x,u), σ ε', σ) and g_σ = 0:
    #        (A_0 + A_+ g_x P_s + A_+) g_σσ = -[ A_+ g_uu vec(Σ_u)
    #                                          + Σ_i tr(g_u' f_i,y+y+ g_u Σ_u) ]
    #    The first term is next period's *own* shock curvature g_uu — not
    #    g_xx (h_u ⊗ h_u), which would treat u_{t+1} as if it entered
    #    through the state.
    if shock_cov is None:
        sigma_u = np.eye(n_e)
    else:
        sigma_u = np.asarray(shock_cov, dtype=float)
        if sigma_u.shape != (n_e, n_e):
            raise ValueError(f"shock_cov must be ({n_e}, {n_e}), got {sigma_u.shape}")

    W_vec = np.zeros(N)
    for i in range(N):
        W_vec[i] = np.trace(g_u.T @ H_f[i, 0:N, 0:N] @ g_u @ sigma_u)

    vec_sigma = sigma_u.flatten()
    rhs_sig = -(A_plus @ g_uu @ vec_sigma + W_vec)

    sys_sig = A_hat + A_plus
    g_ss = _solve_consistent_linear(sys_sig, rhs_sig, context="Order-2 volatility correction (ghs2)")

    H_ss = P_s @ g_ss
    G_ss = P_c @ g_ss

    sol = PrunedDSGESolution(
        G=h_x,
        N=h_u,
        F=P_c @ g_x,
        L=P_c @ g_u,
        H_xx=H_xx,
        H_sigmasigma=H_ss,
        G_xx=G_xx,
        G_sigmasigma=G_ss,
        state_names=tuple(states_list),
        control_names=tuple(controls_list),
        shock_names=tuple(shocks_list),
        H_xu=H_xu,
        H_uu=H_uu,
        G_xu=G_xu,
        G_uu=G_uu,
        steady_state=m.steady_state,
        variable_names=tuple(vars_list),
        ghx=g_x,
        ghu=g_u,
        ghxx=g_xx,
        ghxu=g_xu,
        ghuu=g_uu,
        ghs2=g_ss,
        params=par_dict,
        shock_cov=sigma_u,
        first_order=m,
    )
    if dag is not None:
        object.__setattr__(sol, "_dag", dag)
    if compiled is not None:
        object.__setattr__(sol, "_compiled", compiled)
    object.__setattr__(sol, "_is_linear", False)
    object.__setattr__(sol, "_sylvester_work", sylvester_work)
    object.__setattr__(sol, "_A_hat", A_hat)
    object.__setattr__(sol, "_A_plus", A_plus)
    object.__setattr__(sol, "_K_xx", K_xx_tensor)
    object.__setattr__(sol, "_rhs_sig", rhs_sig)
    # Where the second derivatives are not zero: a product moves if both its factors do, and
    # has the rounding error of each factor times the size of the other.
    object.__setattr__(sol, "_curved", (np.argwhere(H_f),))
    object.__setattr__(sol, "_curved_sizes", (np.abs(H_f[np.nonzero(H_f)]),))
    return sol


class _MovedSteadyState(dict):
    """A steady state moved in its last digit, to measure what rounding does to a rule.

    :func:`build_dynare` then moves the first derivatives of the equations as well.
    """


def _moved_in_the_last_digit(values: Any) -> np.ndarray:
    """``values`` one unit in the last digit further from zero; a zero stays."""
    values = np.asarray(values, dtype=float)
    return np.where(values != 0.0, np.nextafter(values, np.copysign(np.inf, values)), 0.0)


# The third-order terms of a rule: coefficients, arguments (states x, shocks u) and the divisor
# of the Taylor series.
_THIRD_ORDER_TERMS = (
    ("ghxxx", "xxx", 6.0), ("ghxxu", "xxu", 2.0), ("ghxuu", "xuu", 2.0), ("ghuuu", "uuu", 6.0),
    ("ghxss", "x", 2.0), ("ghuss", "u", 2.0),
)
# First-order terms that add up to this many times the movement of their variable offset each
# other. The credit cycle model of Kiyotaki and Moore loses the fourth digit of its third-order
# terms at about 400.
_OFFSETTING_TERMS = 30.0


def _warn_third_order_rounding(
    sol: Order3PrunedSolution, again: Callable[[dict[str, float]], Order3PrunedSolution],
) -> None:
    """Warn if rounding reaches the fourth digit of the third-order terms of ``sol``.

    When two states always move together, the rule has large coefficients that offset each
    other, and each order multiplies the rounding error of the one before by them: first-order
    terms that are right to twelve digits can leave none at third order. The error is measured.
    ``again`` solves the model with the steady state and the first derivatives of the equations
    moved in their last digit, and the third-order terms of both rules are compared for
    movements of typical size, each variable in units of its own first-order movement. Every
    model has derivatives to move. The levels alone would change nothing in a model written in
    deviations from its steady state, where all of them are zero. A rule whose first-order
    terms do not offset each other is not solved twice.
    """
    sd_u = np.sqrt(np.maximum(np.diag(sol.shock_cov), 0.0))
    sd_u = np.where(sd_u > 0.0, sd_u, 1.0)               # a response can be asked for any shock
    impact = (sol.N * sd_u).T
    size_x = _early_sizes(sol.G, impact)
    size_y = np.hypot(_early_sizes(sol.G, impact, sol.ghx), np.linalg.norm(sol.ghu * sd_u, axis=1))
    first = np.abs(sol.ghx) @ size_x + np.abs(sol.ghu) @ sd_u
    moves = size_y > 1e-10 * first                       # the other variables are rounding error
    if not np.any(first[moves] > _OFFSETTING_TERMS * size_y[moves]):
        return

    def third(rule: Order3PrunedSolution, other: Order3PrunedSolution | None = None) -> float:
        """Largest third-order term of a variable, or largest difference between two rules."""
        total = np.zeros(size_y.size)
        for name, arguments, divisor in _THIRD_ORDER_TERMS:
            term = np.abs(getattr(rule, name) - (0.0 if other is None else getattr(other, name)))
            term = term.reshape((size_y.size, *(size_x.size if a == "x" else sd_u.size for a in arguments)))
            for a in reversed(arguments):
                term = term @ (size_x if a == "x" else sd_u)
            total += term / divisor
        return float(np.max(total[moves] / size_y[moves], initial=0.0))

    levels = dict(zip(sol.steady_state.index, _moved_in_the_last_digit(sol.steady_state).tolist()))
    cause = "two states that always move together have very large coefficients that offset each other"
    advice = (
        "irf, girf and simulate use these terms at order 3; the terms of first and second order "
        "are accurate. Write the model with only one of the two states."
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved = again(levels)
        size, change = third(sol), third(sol, moved)
    except Exception as exc:
        warnings.warn(
            "the third-order terms of the rule cannot be trusted: the model was not solved again "
            "with the steady state and the derivatives of the equations moved in their last digit "
            f"({type(exc).__name__}: {exc}). This happens when {cause}. {advice}",
            RuntimeWarning, stacklevel=3,
        )
        return
    if change > 1e-4 * size:
        warnings.warn(
            f"the third-order terms of the rule carry a relative rounding error of about "
            f"{change / size:.0e}, because {cause}: that share of them changes when the steady "
            f"state and the derivatives of the equations move in their last digit. {advice}",
            RuntimeWarning, stacklevel=3,
        )


def solve_dynare_3rd_order(
    equations: Callable,
    *,
    variables: Sequence[str],
    shocks: Sequence[str],
    params: Mapping[str, float] | None = None,
    steady_state: Mapping[str, float] | Sequence[float] | None = None,
    guess: Mapping[str, float] | Sequence[float] | None = None,
    solve_algo: str = "block",
    homotopy: Mapping[str, tuple[float, float]] | None = None,
    homotopy_steps: int = 10,
    states: Sequence[str] | None = None,
    shock_cov: np.ndarray | None = None,
    tol: float = 1e-8,
    method: str = "complex",
    verify_derivatives: bool = True,
    check_steady_state: bool = True,
    strict: bool = True,
    allow_singular: bool | None = None,
    qz_criterium: float = 1.0 + 1e-8,
) -> Order3PrunedSolution:
    """Solve third-order DSGE perturbation with pruning (Andreasen et al. 2018).

    Solves for the cubic policy tensors (ghxxx, ghxxu, ghxuu, ghuuu) and the
    volatility-risk slope corrections (ghxss, ghuss) of Dynare's third-order
    decision rule:

        y_t = ys + 0.5 ghs2 + ghx x + ghu u + 0.5 ghxx (x ⊗ x)
              + ghxu (x ⊗ u) + 0.5 ghuu (u ⊗ u)
              + (1/6) ghxxx (x ⊗ x ⊗ x) + 0.5 ghxxu (x ⊗ x ⊗ u)
              + 0.5 ghxuu (x ⊗ u ⊗ u) + (1/6) ghuuu (u ⊗ u ⊗ u)
              + 0.5 ghxss x σ^2 + 0.5 ghuss u σ^2,    x = s_{t-1} - ss,

    from the canonical dynamic representation
    E_t [ f(y_{t+1}, y_t, y_{t-1}, u_t; θ) ] = 0.

    Parameters
    ----------
    equations : Callable
        Function of five arguments: eqs(lead, curr, lag, shocks, params).
    variables : Sequence[str]
        Names of all endogenous variables in model order.
    shocks : Sequence[str]
        Names of structural innovations.
    params : Mapping[str, float], optional
        Parameter values.
    steady_state : Mapping[str, float] | Sequence[float], optional
        Exact steady state. Verified against equilibrium conditions.
    guess : Mapping[str, float] | Sequence[float], optional
        Initial guess for numerical steady-state solver.
    states : Sequence[str], optional
        Predetermined states, as in :func:`solve_dynare_2nd_order`.
    shock_cov : np.ndarray, optional
        Covariance matrix of innovations Σ_u. Defaults to the identity matrix,
        with a ``UserWarning``.
    tol : float, default 1e-8
        Tolerance for steady-state residual check.
    method : {'complex', 'central'}, default 'complex'
        Differentiation method.
    verify_derivatives : bool, default True
        Cross-check complex-step Jacobians against finite differences.
    check_steady_state : bool, default True
        Verify that a supplied steady state solves the equations.
    strict : bool, default True
        Raise BlanchardKahnError when the model has no unique stable solution.
    allow_singular : bool or None, default None
        Forwarded to the steady-state solve (see :func:`build_dynare`).
    qz_criterium : float, default 1.0 + 1e-8
        Eigenvalue modulus above which a root of the first-order solution counts
        as explosive (see :func:`build_dynare`).

    Returns
    -------
    Order3PrunedSolution
        Third-order pruned DSGE solution equipped with `.simulate()` and
        `.girf()`. Its steady-state summaries are ``.ergodic_mean()`` (alias
        ``.stochastic_steady_state()``), the unconditional mean of the pruned
        solution; ``.risky_steady_state()``, the zero-shock fixed point where
        only the risk term ``0.5 ghs2 sigma^2`` acts (the third-order
        component is zero without shocks); and ``.risk_decomposition()``,
        which splits the ergodic mean into that risk term and the state and
        shock curvature terms.
    """
    if method not in ("complex", "central"):
        raise ValueError(f"unknown method {method!r}; expected 'complex' or 'central'")
    if shock_cov is None and len(shocks):
        _warn_undeclared_variance("order=3 solution", list(shocks), stacklevel=4)

    # 1. Solve 1st-order model via Klein QZ
    m = build_dynare(
        equations,
        variables=variables,
        shocks=shocks,
        params=params,
        steady_state=steady_state,
        guess=guess,
        solve_algo=solve_algo,
        homotopy=homotopy,
        homotopy_steps=homotopy_steps,
        states=states,
        order=1,
        tol=tol,
        method=method,
        verify_derivatives=verify_derivatives,
        check_steady_state=check_steady_state,
        strict=True,
        allow_singular=allow_singular,
        qz_criterium=qz_criterium,
    )

    assert isinstance(m, LinearModel), "Order 3 perturbation requires a solved LinearModel"
    assert m.steady_state is not None, "Order 3 perturbation requires steady state series"

    vars_list = list(m.variables)
    shocks_list = list(m.shocks)

    N = len(vars_list)
    n_e = len(shocks_list)

    (states_list, controls_list, n_x, n_y,
     g_x, g_u, P_s, P_c, h_x, h_u) = _first_order_pieces(m, vars_list, shocks_list)

    compiled = getattr(equations, "_compiled", None) or getattr(m, "_compiled", None)
    dag = getattr(equations, "_dag", None) or getattr(m, "_dag", None)
    if isinstance(compiled, CompiledDerivatives):
        compiled._validate_perturbation(m.steady_state.to_numpy(), dict(params or {}), 3)
    is_linear = getattr(m, "_is_linear", False) or (compiled is not None and getattr(compiled, "is_linear", False))
    par_dict = dict(params or {})
    par_vec = _Vec(list(par_dict.keys()), list(par_dict.values()), what="parameter")

    if shock_cov is None:
        sigma_u = np.eye(n_e)
    else:
        sigma_u = np.asarray(shock_cov, dtype=float)
        if sigma_u.shape != (n_e, n_e):
            raise ValueError(f"shock_cov must be ({n_e}, {n_e}), got {sigma_u.shape}")

    if is_linear:
        g_xx = np.zeros((N, n_x**2), dtype=float)
        g_xu = np.zeros((N, n_x * n_e), dtype=float)
        g_uu = np.zeros((N, n_e**2), dtype=float)
        g_ss = np.zeros(N, dtype=float)
        g_xxx = np.zeros((N, n_x**3), dtype=float)
        g_xxu = np.zeros((N, (n_x**2) * n_e), dtype=float)
        g_xuu = np.zeros((N, n_x * (n_e**2)), dtype=float)
        g_uuu = np.zeros((N, n_e**3), dtype=float)
        g_x_ss = np.zeros((N, n_x), dtype=float)
        g_u_ss = np.zeros((N, n_e), dtype=float)

        sol = Order3PrunedSolution(
            G=h_x,
            N=h_u,
            F=P_c @ g_x,
            L=P_c @ g_u,
            H_xx=P_s @ g_xx,
            H_sigmasigma=P_s @ g_ss,
            G_xx=P_c @ g_xx,
            G_sigmasigma=P_c @ g_ss,
            H_xxx=P_s @ g_xxx,
            H_xxu=P_s @ g_xxu,
            H_xuu=P_s @ g_xuu,
            H_uuu=P_s @ g_uuu,
            H_x_sigmasigma=P_s @ g_x_ss,
            H_u_sigmasigma=P_s @ g_u_ss,
            G_xxx=P_c @ g_xxx,
            G_xxu=P_c @ g_xxu,
            G_xuu=P_c @ g_xuu,
            G_uuu=P_c @ g_uuu,
            G_x_sigmasigma=P_c @ g_x_ss,
            G_u_sigmasigma=P_c @ g_u_ss,
            state_names=tuple(states_list),
            control_names=tuple(controls_list),
            shock_names=tuple(shocks_list),
            H_xu=P_s @ g_xu,
            H_uu=P_s @ g_uu,
            G_xu=P_c @ g_xu,
            G_uu=P_c @ g_uu,
            steady_state=m.steady_state,
            variable_names=tuple(vars_list),
            ghx=g_x,
            ghu=g_u,
            ghxx=g_xx,
            ghxu=g_xu,
            ghuu=g_uu,
            ghs2=g_ss,
            ghxxx=g_xxx,
            ghxxu=g_xxu,
            ghxuu=g_xuu,
            ghuuu=g_uuu,
            ghxss=g_x_ss,
            ghuss=g_u_ss,
            params=par_dict,
            shock_cov=sigma_u,
            first_order=m,
        )
        if dag is not None:
            object.__setattr__(sol, "_dag", dag)
        if compiled is not None:
            object.__setattr__(sol, "_compiled", compiled)
        object.__setattr__(sol, "_is_linear", True)
        A_plus_lin = np.asarray(m._A_plus, dtype=float)
        A_0_lin = np.asarray(m._A_0, dtype=float)
        A_hat_lin = A_0_lin + A_plus_lin @ g_x @ P_s
        object.__setattr__(sol, "_sylvester_work", {})
        object.__setattr__(sol, "_A_hat", A_hat_lin)
        object.__setattr__(sol, "_A_plus", A_plus_lin)
        object.__setattr__(sol, "_K_xx", np.zeros((N, n_x**2), dtype=float))
        object.__setattr__(sol, "_K_xxx", np.zeros((N, n_x**3), dtype=float))
        object.__setattr__(sol, "_K_x_ss", np.zeros((N, n_x), dtype=float))
        object.__setattr__(sol, "_rhs_sig", np.zeros(N, dtype=float))
        object.__setattr__(sol, "_rhs_uss", np.zeros((N, n_e), dtype=float))
        object.__setattr__(sol, "_curved", (np.zeros((0, 3), dtype=int), np.zeros((0, 4), dtype=int)))
        object.__setattr__(sol, "_curved_sizes", (np.zeros(0), np.zeros(0)))
        return sol

    # 2. Coordinates and derivative evaluation
    ss_arr = m.steady_state.loc[vars_list].to_numpy()
    e0_arr = np.zeros(n_e)
    u0 = np.concatenate([ss_arr, ss_arr, ss_arr, e0_arr])
    K_vars = 3 * N + n_e

    A_plus = np.asarray(m._A_plus, dtype=float)
    A_0 = np.asarray(m._A_0, dtype=float)

    if compiled is not None:
        H_f = compiled.eval_second_order(
            lead=ss_arr,
            curr=ss_arr,
            lag=ss_arr,
            shocks=e0_arr,
            params=par_dict,
        )
    else:
        def eval_f(u_vec):
            lead = _Vec(vars_list, u_vec[0:N])
            curr = _Vec(vars_list, u_vec[N:2 * N])
            lag = _Vec(vars_list, u_vec[2 * N:3 * N])
            shk = _Vec(shocks_list, u_vec[3 * N:3 * N + n_e])
            return np.asarray(equations(lead, curr, lag, shk, par_vec))

        if method == "complex":
            hc = _CSTEP
            def grad_f(u_vec):
                G_mat = np.zeros((N, K_vars))
                base = np.asarray(u_vec, dtype=complex)
                for q in range(K_vars):
                    pert = base.copy()
                    pert[q] += 1j * hc
                    G_mat[:, q] = eval_f(pert).imag / hc
                return G_mat
            hd = 1e-5
        else:
            def grad_f(u_vec):
                G_mat = np.zeros((N, K_vars))
                base = np.asarray(u_vec, dtype=float)
                for q in range(K_vars):
                    step = _FDSTEP * max(1.0, abs(base[q]))
                    up, dn = base.copy(), base.copy()
                    up[q] += step
                    dn[q] -= step
                    G_mat[:, q] = (eval_f(up).astype(float) - eval_f(dn).astype(float)) / (2.0 * step)
                return G_mat
            hd = 1e-4

        H_f = np.zeros((N, K_vars, K_vars))
        for p in range(K_vars):
            scale = max(1.0, abs(u0[p]))
            h_step = hd * scale
            up = u0.copy()
            up[p] += h_step
            um = u0.copy()
            um[p] -= h_step
            gp = grad_f(up)
            gm = grad_f(um)
            H_f[:, p, :] = (gp - gm) / (2.0 * h_step)

    for i in range(N):
        H_f[i] = 0.5 * (H_f[i] + H_f[i].T)

    missed_states = _lag_curvature_states(H_f, vars_list, states_list, N)
    inferred = states is None or isinstance(states, _InferredStates)
    if missed_states and inferred:
        enlarged = [v for v in vars_list if v in set(states_list) | set(missed_states)]
        try:
            m = build_dynare(
                equations,
                variables=variables,
                shocks=shocks,
                params=params,
                steady_state=steady_state,
                guess=guess,
                states=_InferredStates(enlarged),
                order=1,
                tol=tol,
                method=method,
                verify_derivatives=verify_derivatives,
                check_steady_state=check_steady_state,
                strict=True,
                allow_singular=allow_singular,
                qz_criterium=qz_criterium,
            )
            assert isinstance(m, LinearModel)
            (states_list, controls_list, n_x, n_y,
             g_x, g_u, P_s, P_c, h_x, h_u) = _first_order_pieces(m, vars_list, shocks_list)
            A_plus = np.asarray(m._A_plus, dtype=float)
            A_0 = np.asarray(m._A_0, dtype=float)
        except Exception as exc:
            _warn_missed_curvature("solve_dynare_3rd_order", missed_states, states_list, exc)
    elif missed_states:
        _warn_missed_curvature("solve_dynare_3rd_order", missed_states, states_list)

    # 3. Second-order systems
    I_states = np.zeros((N, n_x))
    for j, s in enumerate(states_list):
        I_states[vars_list.index(s), j] = 1.0

    M_x = np.vstack([g_x @ h_x, g_x, I_states, np.zeros((n_e, n_x))])
    M_u = np.vstack([g_x @ h_u, g_u, np.zeros((N, n_e)), np.eye(n_e)])

    K_xx_tensor = np.zeros((N, n_x**2))
    K_xu_tensor = np.zeros((N, n_x * n_e))
    K_uu_tensor = np.zeros((N, n_e**2))
    for i in range(N):
        K_xx_tensor[i] = (M_x.T @ H_f[i] @ M_x).flatten()
        K_xu_tensor[i] = (M_x.T @ H_f[i] @ M_u).flatten()
        K_uu_tensor[i] = (M_u.T @ H_f[i] @ M_u).flatten()

    A_hat = A_0 + A_plus @ g_x @ P_s
    sylvester_work_3: dict[int, SylvesterWorkCounts] = {}
    try:
        g_xx_res = solve_generalized_sylvester_kronecker(
            A_hat, A_plus, h_x, K_xx_tensor, return_work_counts=True,
        )
        assert isinstance(g_xx_res, tuple)
        g_xx, sylvester_work_3[2] = g_xx_res
    except np.linalg.LinAlgError as exc:
        if "inconsistent" in str(exc).lower():
            raise
        g_xx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xx_tensor, order=2, cause=exc,
        )
    except Exception as exc:
        g_xx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xx_tensor, order=2, cause=exc,
        )

    hx_hu = np.kron(h_x, h_u)
    rhs_xu = -(A_plus @ g_xx @ hx_hu + K_xu_tensor)
    g_xu = _solve_consistent_linear(A_hat, rhs_xu, context="Order-3 state-shock cross term (ghxu)")

    hu_hu = np.kron(h_u, h_u)
    rhs_uu = -(A_plus @ g_xx @ hu_hu + K_uu_tensor)
    g_uu = _solve_consistent_linear(A_hat, rhs_uu, context="Order-3 shock quadratic term (ghuu)")

    W_vec = np.zeros(N)
    for i in range(N):
        W_vec[i] = np.trace(g_u.T @ H_f[i, 0:N, 0:N] @ g_u @ sigma_u)

    vec_sigma = sigma_u.flatten()
    rhs_sig = -(A_plus @ g_uu @ vec_sigma + W_vec)
    sys_sig = A_hat + A_plus
    g_ss = _solve_consistent_linear(sys_sig, rhs_sig, context="Order-3 volatility correction (ghs2)")

    h_xx = P_s @ g_xx
    h_xu = P_s @ g_xu
    h_uu = P_s @ g_uu
    h_ss = P_s @ g_ss

    # 4. Third-order systems
    from puremacro.dsge._symbolic import SparseDynamicTensor3D
    if compiled is not None and hasattr(compiled, "eval_third_order"):
        T_f = compiled.eval_third_order(
            lead=ss_arr,
            curr=ss_arr,
            lag=ss_arr,
            shocks=e0_arr,
            params=par_dict,
        )
    else:
        # Numerical third derivatives for callable models. Parsed models use
        # symbolic derivatives; the callable path has finite-difference accuracy.
        T_entries: dict[tuple[int, int, int, int], float] = {}
        hd3 = 1e-4 if method == "complex" else 1e-3
        for q in range(K_vars):
            hq = hd3 * max(1.0, abs(u0[q]))
            for r in range(q, K_vars):
                hr = hd3 * max(1.0, abs(u0[r]))
                deriv = np.zeros((N, K_vars))
                for sq in (-1.0, 1.0):
                    for sr in (-1.0, 1.0):
                        point = u0.copy()
                        point[q] += sq * hq
                        point[r] += sr * hr
                        deriv += sq * sr * grad_f(point)
                deriv /= 4.0 * hq * hr
                for p in range(q + 1):
                    for i in range(N):
                        val = float(deriv[i, p])
                        if abs(val) > 1e-9:
                            T_entries[(i, p, q, r)] = val
        T_f = SparseDynamicTensor3D(shape=(N, K_vars, K_vars, K_vars), entries=T_entries)

    # 4a. Solve g_xxx
    T_xxx = T_f.contract(M_x, M_x, M_x)  # (N, n_x**3)
    hx_hx = np.kron(h_x, h_x)
    N_xx = np.vstack([g_xx @ hx_hx + g_x @ h_xx, g_xx, np.zeros((N, n_x**2)), np.zeros((n_e, n_x**2))])

    S_xxx = np.zeros((N, n_x**3), dtype=float)
    cross_chain = np.zeros((N, n_x**3), dtype=float)
    if n_x > 0:
        for i in range(N):
            V_i = (N_xx.T @ H_f[i] @ M_x).reshape(n_x, n_x, n_x)
            sym_Vi = V_i + V_i.transpose(0, 2, 1) + V_i.transpose(2, 1, 0)
            S_xxx[i] = sym_Vi.reshape(-1)

        gxx_3d = g_xx.reshape(N, n_x, n_x)
        hxx_3d = h_xx.reshape(n_x, n_x, n_x)
        C1 = np.einsum("ijk,jab,kc->iabc", gxx_3d, hxx_3d, h_x)
        sym_C = C1 + C1.transpose(0, 1, 3, 2) + C1.transpose(0, 3, 2, 1)
        cross_chain = A_plus @ sym_C.reshape(N, n_x**3)

    K_xxx = T_xxx + S_xxx + cross_chain
    try:
        g_xxx_res = solve_order3_sylvester_kronecker(
            A_hat, A_plus, h_x, K_xxx, return_work_counts=True,
        )
        assert isinstance(g_xxx_res, tuple)
        g_xxx, sylvester_work_3[3] = g_xxx_res
    except np.linalg.LinAlgError as exc:
        if "inconsistent" in str(exc).lower():
            raise
        g_xxx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xxx, order=3, cause=exc,
        )
    except Exception as exc:
        g_xxx = solve_dense_sylvester_fallback(
            A_hat, A_plus, h_x, K_xxx, order=3, cause=exc,
        )

    # 4b. Solve g_xxu
    T_xxu = T_f.contract(M_x, M_x, M_u)
    N_xu = np.vstack([g_xx @ hx_hu + g_x @ h_xu, g_xu, np.zeros((N, n_x * n_e)), np.zeros((n_e, n_x * n_e))])
    S_xxu = np.zeros((N, (n_x**2) * n_e), dtype=float)
    cross_xxu = np.zeros((N, (n_x**2) * n_e), dtype=float)
    A_g_xxx_h = np.zeros((N, (n_x**2) * n_e), dtype=float)

    if n_x > 0 and n_e > 0:
        for i in range(N):
            V_xx_u = (N_xx.T @ H_f[i] @ M_u).reshape(n_x, n_x, n_e)
            V_xu_x = (N_xu.T @ H_f[i] @ M_x).reshape(n_x, n_e, n_x).transpose(0, 2, 1)
            V_ux_x = (N_xu.T @ H_f[i] @ M_x).reshape(n_x, n_e, n_x).transpose(2, 0, 1)
            S_xxu[i] = (V_xx_u + V_xu_x + V_ux_x).reshape(-1)

        gxxx_3d = g_xxx.reshape(N, n_x, n_x, n_x)
        A_g_xxx_h = A_plus @ np.einsum("iabc,ad,be,cf->idef", gxxx_3d, h_x, h_x, h_u).reshape(N, (n_x**2) * n_e)
        C_xu_x = np.einsum("ijk,jac,kb->iabc", gxx_3d, h_xu.reshape(n_x, n_x, n_e), h_x)
        # The two state derivatives occupy distinct tensor axes. Doubling one
        # placement gives the same x⊗x contraction but incorrect mixed entries.
        C_xxu = (np.einsum("ijk,jab,kc->iabc", gxx_3d, hxx_3d, h_u)
                 + C_xu_x + C_xu_x.transpose(0, 2, 1, 3))
        cross_xxu = A_plus @ C_xxu.reshape(N, (n_x**2) * n_e)

    rhs_xxu = -(A_g_xxx_h + T_xxu + S_xxu + cross_xxu)
    g_xxu = _solve_consistent_linear(A_hat, rhs_xxu, context="Order-3 state-state-shock term (ghxxu)")

    # 4c. Solve g_xuu
    T_xuu = T_f.contract(M_x, M_u, M_u)
    N_uu = np.vstack([g_xx @ hu_hu + g_x @ h_uu, g_uu, np.zeros((N, n_e**2)), np.zeros((n_e, n_e**2))])
    S_xuu = np.zeros((N, n_x * (n_e**2)), dtype=float)
    cross_xuu = np.zeros((N, n_x * (n_e**2)), dtype=float)
    A_g_xxx_hu = np.zeros((N, n_x * (n_e**2)), dtype=float)

    if n_x > 0 and n_e > 0:
        for i in range(N):
            V_uu_x = (N_uu.T @ H_f[i] @ M_x).reshape(n_e, n_e, n_x).transpose(2, 0, 1)
            V_xu_u = (N_xu.T @ H_f[i] @ M_u).reshape(n_x, n_e, n_e)
            S_xuu[i] = (V_uu_x + V_xu_u + V_xu_u.transpose(0, 2, 1)).reshape(-1)

        A_g_xxx_hu = A_plus @ np.einsum("iabc,ad,be,cf->idef", gxxx_3d, h_x, h_u, h_u).reshape(N, n_x * (n_e**2))
        C_xu_u = np.einsum("ijk,jab,kc->iabc", gxx_3d, h_xu.reshape(n_x, n_x, n_e), h_u)
        C_xuu = (np.einsum("ijk,ja,kbc->iabc", gxx_3d, h_x, h_uu.reshape(n_x, n_e, n_e))
                 + C_xu_u + C_xu_u.transpose(0, 1, 3, 2))
        cross_xuu = A_plus @ C_xuu.reshape(N, n_x * (n_e**2))

    rhs_xuu = -(A_g_xxx_hu + T_xuu + S_xuu + cross_xuu)
    g_xuu = _solve_consistent_linear(A_hat, rhs_xuu, context="Order-3 state-shock-shock term (ghxuu)")

    # 4d. Solve g_uuu
    T_uuu = T_f.contract(M_u, M_u, M_u)
    S_uuu = np.zeros((N, n_e**3), dtype=float)
    A_g_uuu = np.zeros((N, n_e**3), dtype=float)
    cross_uuu = np.zeros((N, n_e**3), dtype=float)

    if n_e > 0:
        for i in range(N):
            V_uu_u = (N_uu.T @ H_f[i] @ M_u).reshape(n_e, n_e, n_e)
            sym_Vu = V_uu_u + V_uu_u.transpose(0, 2, 1) + V_uu_u.transpose(2, 1, 0)
            S_uuu[i] = sym_Vu.reshape(-1)

        if n_x > 0:
            A_g_uuu = A_plus @ np.einsum("iabc,ad,be,cf->idef", gxxx_3d, h_u, h_u, h_u).reshape(N, n_e**3)
            C_uuu = np.einsum("ijk,jab,kc->iabc", gxx_3d, h_uu.reshape(n_x, n_e, n_e), h_u)
            sym_Cu = C_uuu + C_uuu.transpose(0, 1, 3, 2) + C_uuu.transpose(0, 3, 2, 1)
            cross_uuu = A_plus @ sym_Cu.reshape(N, n_e**3)

    rhs_uuu = -(A_g_uuu + T_uuu + S_uuu + cross_uuu)
    g_uuu = _solve_consistent_linear(A_hat, rhs_uuu, context="Order-3 shock cubic term (ghuuu)")

    # Differentiate E[f(U(q, sigma, e_next))] with respect to q and twice
    # with respect to the perturbation scale sigma. At zero scale:
    # F_qss = f_U U_qss + f_UU[U_q, E U_ss]
    #         + 2 E f_UU[U_s, U_qs] + E f_UUU[U_q, U_s, U_s].
    # Future innovations enter only the lead block. Current q is a lagged
    # state or a realized innovation; its next-state derivative is h_q.
    V_future = np.vstack([g_u, np.zeros((2 * N + n_e, n_e))])
    mean_U_ss = np.concatenate([
        g_x @ h_ss + g_uu @ vec_sigma + g_ss,
        g_ss, np.zeros(N + n_e),
    ])
    gxuu_cov = np.einsum("ijab,ab->ij", g_xuu.reshape(N, n_x, n_e, n_e), sigma_u)
    gxx_tensor = g_xx.reshape(N, n_x, n_x)
    gxu_tensor = g_xu.reshape(N, n_x, n_e)

    def risk_rhs(M_q, h_q):
        n_q = h_q.shape[1]
        lead_qss = np.einsum("ijk,ja,k->ia", gxx_tensor, h_q, h_ss) + gxuu_cov @ h_q
        K_q = A_plus @ lead_qss
        U_qs = np.zeros((K_vars, n_q, n_e))
        U_qs[:N] = np.einsum("ije,ja->iae", gxu_tensor, h_q)
        K_q += np.einsum("iab,aq,b->iq", H_f, M_q, mean_U_ss)
        K_q += 2.0 * np.einsum("iab,ae,bqf,ef->iq", H_f, V_future, U_qs, sigma_u)
        third = T_f.contract(M_q, V_future, V_future).reshape(N, n_q, n_e, n_e)
        K_q += np.einsum("iqef,ef->iq", third, sigma_u)
        return K_q

    K_x_ss = risk_rhs(M_x, h_x)
    if n_x:
        g_x_ss_res = solve_order1_sylvester(
            A_hat, A_plus, h_x, K_x_ss, return_work_counts=True,
        )
        assert isinstance(g_x_ss_res, tuple)
        g_x_ss, sylvester_work_3[1] = g_x_ss_res
    else:
        g_x_ss = np.zeros((N, 0))
    rhs_uss = np.zeros((N, 0))
    if n_e:
        rhs_uss = -(risk_rhs(M_u, h_u) + A_plus @ g_x_ss @ h_u)
        g_u_ss = _solve_consistent_linear(A_hat, rhs_uss, context="Order-3 shock risk slope (ghuss)")
    else:
        g_u_ss = np.zeros((N, 0))

    sol = Order3PrunedSolution(
        G=h_x,
        N=h_u,
        F=P_c @ g_x,
        L=P_c @ g_u,
        H_xx=h_xx,
        H_sigmasigma=h_ss,
        G_xx=P_c @ g_xx,
        G_sigmasigma=P_c @ g_ss,
        H_xxx=P_s @ g_xxx,
        H_xxu=P_s @ g_xxu,
        H_xuu=P_s @ g_xuu,
        H_uuu=P_s @ g_uuu,
        H_x_sigmasigma=P_s @ g_x_ss,
        H_u_sigmasigma=P_s @ g_u_ss,
        G_xxx=P_c @ g_xxx,
        G_xxu=P_c @ g_xxu,
        G_xuu=P_c @ g_xuu,
        G_uuu=P_c @ g_uuu,
        G_x_sigmasigma=P_c @ g_x_ss,
        G_u_sigmasigma=P_c @ g_u_ss,
        state_names=tuple(states_list),
        control_names=tuple(controls_list),
        shock_names=tuple(shocks_list),
        H_xu=h_xu,
        H_uu=h_uu,
        G_xu=P_c @ g_xu,
        G_uu=P_c @ g_uu,
        steady_state=m.steady_state,
        variable_names=tuple(vars_list),
        ghx=g_x,
        ghu=g_u,
        ghxx=g_xx,
        ghxu=g_xu,
        ghuu=g_uu,
        ghs2=g_ss,
        ghxxx=g_xxx,
        ghxxu=g_xxu,
        ghxuu=g_xuu,
        ghuuu=g_uuu,
        ghxss=g_x_ss,
        ghuss=g_u_ss,
        params=par_dict,
        shock_cov=sigma_u,
        first_order=m,
    )
    if dag is not None:
        object.__setattr__(sol, "_dag", dag)
    if compiled is not None:
        object.__setattr__(sol, "_compiled", compiled)
    object.__setattr__(sol, "_is_linear", False)
    object.__setattr__(sol, "_sylvester_work", sylvester_work_3)
    object.__setattr__(sol, "_A_hat", A_hat)
    object.__setattr__(sol, "_A_plus", A_plus)
    object.__setattr__(sol, "_K_xx", K_xx_tensor)
    object.__setattr__(sol, "_K_xxx", K_xxx)
    object.__setattr__(sol, "_K_x_ss", K_x_ss)
    object.__setattr__(sol, "_rhs_sig", rhs_sig)
    object.__setattr__(sol, "_rhs_uss", rhs_uss)
    # Where the second and third derivatives are not zero: a product moves if all its factors do,
    # and has the rounding error of each factor times the size of the others.
    third = np.array([place for place, value in T_f.entries.items() if value], dtype=int).reshape(-1, 4)
    third_sizes = np.abs(np.array([value for value in T_f.entries.values() if value], dtype=float))
    object.__setattr__(sol, "_curved", (np.argwhere(H_f), third))
    object.__setattr__(sol, "_curved_sizes", (np.abs(H_f[np.nonzero(H_f)]), third_sizes))
    if not isinstance(steady_state, _MovedSteadyState):
        _warn_third_order_rounding(sol, lambda levels: solve_dynare_3rd_order(
            equations, variables=variables, shocks=shocks, params=params,
            steady_state=_MovedSteadyState(levels), states=states_list, shock_cov=sigma_u, tol=tol,
            method=method, verify_derivatives=False, check_steady_state=False,
            allow_singular=allow_singular, qz_criterium=qz_criterium,
        ))
    return sol


def _extract_ids(raw_str: str) -> list[str]:
    """Extract valid identifier names from declaration string, stripping TeX and attributes."""
    s = re.sub(r"\$[^$]*\$", " ", raw_str)
    s = re.sub(r"\([^)]*\)", " ", s)
    tokens = [t.strip() for t in s.replace(",", " ").split()]
    return [t for t in tokens if t and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", t)]


# ---------------------------------------------------------------------------
# Helpers of the legacy regex .mod reader (used only when the AST parser fails)
# ---------------------------------------------------------------------------

# Statements the legacy reader reads elsewhere, or that change nothing it loads.
_LEGACY_STATEMENTS = _INERT_STATEMENTS | {
    "var", "varexo", "varexo_det", "parameters", "varobs", "steady", "stoch_simul", "osr", "osr_params",
    "calib_smoother", "shock_decomposition", "perfect_foresight_setup", "perfect_foresight_solver", "simul",
}

# An identifier with an optional Dynare time index: ``x``, ``x(+1)``, ``x(-2)``.
_MOD_IDENT_WITH_LEAD = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\b(\s*\(\s*([+-]?)\s*(\d+)\s*\))?"
)


def _format_mod_lead(name: str, lead: int) -> str:
    """Dynare spelling of ``name`` at time offset ``lead``: ``x``, ``x(+1)``, ``x(-2)``."""
    if lead == 0:
        return name
    return f"{name}({lead:+d})"


def _shift_mod_expr(
    expr: str, offset: int, variables: Sequence[str], shocks: Sequence[str]
) -> str:
    """Shift every endogenous variable and exogenous shock in ``expr`` by ``offset``.

    This is how Dynare treats a model-local variable used with a lead or lag
    (Reference Manual 4.5: "if the model-local variable appears with a lead
    or a lag ... shifting the expression accordingly"). Parameters and
    numbers are left alone; ``|lead| >= 2`` endogenous variables and dated
    exogenous shocks are expanded into auxiliary variables later.
    """
    if offset == 0:
        return expr
    vset, sset = set(variables), set(shocks)

    def repl(m: re.Match) -> str:
        name = m.group(1)
        if name in vset or name in sset:
            lead = int(m.group(3) + m.group(4)) if m.group(2) else 0
            return _format_mod_lead(name, lead + offset)
        return m.group(0)

    return _MOD_IDENT_WITH_LEAD.sub(repl, expr)


_shift_mod_expr_leads = _shift_mod_expr


def _inline_mod_locals_text(
    equations: Sequence[str],
    local_defs: Mapping[str, str],
    variables: Sequence[str],
    shocks: Sequence[str],
) -> list[str]:
    """Substitute model-local ``#`` variables into .mod equation text.

    Each reference ``name`` / ``name(k)`` is replaced by the parenthesised
    defining expression (itself with earlier locals inlined), shifted by
    ``k`` periods. Nothing is evaluated: the equations keep the parameters,
    so the compiled callable reads their current values on every call, as
    Dynare's substitution semantics require.

    Raises
    ------
    ModelError
        The locals reference each other circularly.
    """
    resolved: dict[str, str] = {}

    def resolve(name: str, stack: list[str]) -> str:
        if name in resolved:
            return resolved[name]
        if name in stack:
            cycle = stack[stack.index(name):] + [name]
            raise ModelError(
                f"circular dependency in model-local variables: {' -> '.join(cycle)}"
            )
        body = subst(local_defs[name], stack + [name])
        resolved[name] = body
        return body

    def subst(text: str, stack: list[str]) -> str:
        def repl(m: re.Match) -> str:
            name = m.group(1)
            if name not in local_defs:
                return m.group(0)
            lead = int(m.group(3) + m.group(4)) if m.group(2) else 0
            body = resolve(name, stack)
            return "(" + _shift_mod_expr(body, lead, variables, shocks) + ")"

        return _MOD_IDENT_WITH_LEAD.sub(repl, text)

    for name in local_defs:
        resolve(name, [])
    return [subst(eq, []) for eq in equations]


def _mod_steady_state_at(model: Any, params: Mapping[str, float]) -> dict[str, float] | None:
    """Steady state from a ``.mod`` model's own ``steady_state_model`` at ``params``.

    For re-solving a loaded model at new parameter values: Dynare re-runs
    ``steady_state_model`` at every parameter vector, so the steady state of
    a model like SW07 (``robs`` depends on ``csigma``, ``constebeta``, ...)
    must be recomputed rather than carried over. ``model`` is a solved model
    returned by :func:`load_mod` / :func:`build_dynare` (or its
    ``_dynare_equations`` callable).

    Returns
    -------
    dict[str, float] or None
        The re-evaluated steady state, or ``None`` when the model did not
        come from a ``.mod`` file with a ``steady_state_model`` block (the
        caller then solves for the steady state numerically).
    """
    eqs = model if callable(model) else getattr(model, "_dynare_equations", None)
    ss_at = getattr(eqs, "_steady_state_at", None)
    if ss_at is None:
        dag = getattr(model, "_dag", None)
        ss_at = getattr(dag, "evaluate_steady_state", None)
    if ss_at is None:
        return None
    return ss_at(params)


# ---------------------------------------------------------------------------
# Re-solving a build_dynare / load_mod model at other parameter values
# ---------------------------------------------------------------------------


def _live_lag_columns(a_minus: np.ndarray, variables: Sequence[str]) -> set[str]:
    """Variables whose column of ``A_-`` (``df/dy_{t-1}``) is finite and not zero.

    A residual that does not use a lag returns the same value whatever that
    lag is, so its derivative is zero exactly, by complex step and by central
    differences alike.
    """
    a_minus = np.asarray(a_minus, dtype=float)
    if a_minus.ndim != 2 or a_minus.shape[1] != len(variables):
        return set()
    with np.errstate(all="ignore"):
        col = np.linalg.norm(a_minus, axis=0)
    return {v for j, v in enumerate(variables) if np.isfinite(col[j]) and col[j] > 0.0}


def _generic_lag_incidence(model: Any) -> set[str]:
    """Lag incidence of a callable model, read at a generic parameter point.

    A callable carries no symbolic incidence, so ``A_-`` is evaluated at the
    model's steady state with every parameter moved by a small deterministic
    amount (``p + 0.01 * u * max(1, |p|)`` with ``u`` in ``[0.5, 1]``). A lag
    whose coefficient is 0 only at the calibration (``rho = 0`` in
    ``x = rho*x(-1) + e``) is non-zero there. If the residual is not finite
    at the moved point the opposite direction is tried; if neither works the
    set is empty and the post-solve check of :func:`_resolve_dynare_model`
    remains the safeguard.
    """
    eqs = getattr(model, "_dynare_equations", None)
    params = dict(getattr(model, "_params", None) or {})
    if eqs is None:
        return set()
    variables = list(model.variables)
    shocks = list(model.shocks)
    ss_arr = np.asarray(model.steady_state.reindex(variables), dtype=float)
    if not np.all(np.isfinite(ss_arr)):
        return set()
    names = list(params)
    u = 0.5 + 0.5 * np.random.default_rng(20260930).random(len(names))
    e_zero = np.zeros(len(shocks))
    for sign in (1.0, -1.0):
        moved = [
            float(params[k]) + sign * 0.01 * u[i] * max(1.0, abs(float(params[k])))
            for i, k in enumerate(names)
        ]
        par_vec = _Vec(names, moved, what="parameter")

        def f_lag(v, par_vec=par_vec):
            d = np.asarray(v).dtype
            return eqs(_Vec(variables, ss_arr.astype(d)), _Vec(variables, ss_arr.astype(d)),
                       _Vec(variables, v), _Vec(shocks, e_zero.astype(d)), par_vec)

        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a_minus = _jacobian(f_lag, ss_arr, len(variables), model.method)
        except Exception:
            continue
        if np.all(np.isfinite(a_minus)):
            return _live_lag_columns(a_minus, variables)
    return set()


def _resolve_states(model: Any) -> tuple[str, ...]:
    """Predetermined set for re-solving a ``build_dynare`` / ``load_mod`` model.

    ``build_dynare`` detects the states of a callable as the variables whose
    column of ``A_-`` is non-zero at the parameter vector it is solved at, so
    ``model.states`` is the set at the model's own calibration, and a list the
    caller passed may be shorter still. Re-solving at another vector with it
    drops every lag whose coefficient is 0 at the calibration. Detecting the
    states afresh at each vector would be correct for that vector but would
    change the dimension of the state vector from one solve to the next, which
    the finite-difference and Kalman consumers cannot absorb.

    The set returned is fixed for the model: ``model.states`` together with
    every variable that enters some equation with a lag,

    - for a ``.mod`` model, from the symbolic lead-lag incidence of its
      compiled derivatives (Dynare's ``M_.state_var``: a variable is a state
      when it appears at ``t-1``, whatever its coefficient's value);
    - for a callable, from the columns of ``A_-`` that are non-zero at a
      generic perturbation of the parameters (:func:`_generic_lag_incidence`).

    It is ``model.states`` itself, in the same order, when nothing is added,
    and is ordered as ``model.variables`` otherwise, as automatic detection
    orders it. A state whose lag coefficient is 0 at some parameter vector
    only adds a zero column to the transition there (a zero eigenvalue), so
    decision rules, moments, IRFs and the likelihood at that vector are those
    of the smaller set.
    """
    cached = getattr(model, "_resolve_states_cache", None)
    if cached is not None:
        return _InferredStates(cached)
    base = tuple(getattr(model, "states", ()) or ())
    variables = list(model.variables)
    active = set(base)
    eqs = getattr(model, "_dynare_equations", None)
    compiled = getattr(model, "_compiled", None) or getattr(eqs, "_compiled", None)
    symbolic = _symbolic_lags(eqs, compiled, variables)
    if symbolic is not None:
        active.update(symbolic)
    else:
        a_minus = getattr(model, "_A_minus", None)
        if a_minus is not None:
            active.update(_live_lag_columns(a_minus, variables))
        active.update(_generic_lag_incidence(model))
    result = _InferredStates(
        base if active == set(base) else (v for v in variables if v in active)
    )
    try:
        object.__setattr__(model, "_resolve_states_cache", result)
    except Exception:
        pass
    return result


def _static_residuals(model: Any, params: Mapping[str, float]) -> Callable[[np.ndarray], np.ndarray]:
    """``y -> f(y, y, y, 0; params)`` of a ``build_dynare`` or ``build`` model, on arrays."""
    variables, shocks = list(model.variables), list(model.shocks)
    equations = getattr(model, "_dynare_equations", None)
    static = getattr(equations, "_static_equations", equations)
    par_vec = _Vec(list(params), [float(p) for p in params.values()], what="parameter")
    rest = _Vec(shocks, np.zeros(len(shocks)), what="shock")

    def residuals(y: np.ndarray) -> np.ndarray:
        y_v = _Vec(variables, y, what="variable")
        dates = (y_v, y_v) if static is None else (y_v, y_v, y_v)
        with np.errstate(all="ignore"):
            return np.asarray((static or model._equations)(*dates, rest, par_vec),
                              dtype=np.result_type(y, float))

    return residuals


def _reads_steady_state(compiled: CompiledDerivatives) -> bool:
    """Whether some equation contains ``STEADY_STATE()``."""
    cached = getattr(compiled, "_steady_state_terms", None)
    if cached is None:
        found: list[Any] = []

        def look(node: Any) -> None:
            if getattr(node, "func", "") == "STEADY_STATE":
                found.append(node)

        for equation in compiled.model_dag.equations:
            _substitute_node(equation, look)
        cached = bool(found)
        setattr(compiled, "_steady_state_terms", cached)
    return cached


def _static_jacobian(model: Any, params: Mapping[str, float]) -> Callable[[np.ndarray], np.ndarray]:
    """``y -> df(y, y, y, 0; params)/dy``, the derivative of :func:`_static_residuals`."""
    equations = getattr(model, "_dynare_equations", None)
    compiled = getattr(equations, "_compiled", None)
    method = str(getattr(model, "method", "complex"))
    if isinstance(compiled, CompiledDerivatives):
        if getattr(equations, "_static_equations", None) is None and not _reads_steady_state(compiled):
            calm = np.zeros(len(compiled.shocks))

            def jacobian(y: np.ndarray) -> np.ndarray:
                lead, now, lag, _ = compiled.eval_first_order(
                    lead=y, curr=y, lag=y, shocks=calm, params=dict(params))
                return np.asarray(lead + now + lag, dtype=float)

            return jacobian
        # The three dates leave out what a level does through STEADY_STATE().
        method = "central" if compiled._piecewise_equations else method
    residuals = _static_residuals(model, params)
    return lambda y: _jacobian(residuals, y, len(y), method)


def _next_and_current_jacobians(model: Any, levels: np.ndarray) -> list[np.ndarray]:
    """Derivatives of a ``build`` model with respect to next-period and current variables."""
    variables, params = list(model.variables), dict(model._params or {})
    par_vec = _Vec(list(params), [float(p) for p in params.values()], what="parameter")
    calm = _Vec(list(model.shocks), np.zeros(len(model.shocks)), what="shock")
    still = _Vec(variables, levels, what="variable")

    def at(date: int) -> Callable[[np.ndarray], np.ndarray]:
        def residuals(y: np.ndarray) -> np.ndarray:
            moved = _Vec(variables, y, what="variable")
            with np.errstate(all="ignore"):
                return np.asarray(model._equations(
                    *((moved, still) if date == 0 else (still, moved)), calm, par_vec),
                    dtype=np.result_type(y, float))
        return residuals

    method = str(getattr(model, "method", "complex"))
    return [_jacobian(at(date), levels, len(variables), method) for date in (0, 1)]


def _steady_reference(model: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]] | None:
    """What fixes the steady state of ``model`` at other parameters where its equations do not.

    ``(levels, rows, cols, order)``: the calibrated steady state, the factors that bring the
    coefficients of the model close to one, and the variables in the order in which they keep
    their calibrated level when a unit root leaves it free
    (:func:`puremacro.dsge.steady._level_order`). A model solved again at other parameters
    carries the reference of the one it came from. ``None`` for a model that has not been
    solved.
    """
    cached = getattr(model, "_steady_reference_cache", None)
    if cached is not None:
        return cached
    if getattr(model, "solution", None) is None:
        return None
    variables = list(model.variables)
    levels = np.array([float(model.steady_state[v]) for v in variables])
    stored = [getattr(model, name, None) for name in ("_A_plus", "_A_0", "_A_minus")]
    blocks = dated = [np.asarray(block, dtype=float) for block in stored if block is not None]
    if len(dated) < 3:
        dated = _next_and_current_jacobians(model, levels)
        blocks = [_static_jacobian(model, dict(model._params or {}))(levels)]
    rows, cols = _equilibration(*blocks, ratio=1.0)
    ones = np.ones(len(variables))
    order = _level_order(dated, [variables.index(v) for v in model.states], variables)
    reference = (levels, ones if rows is None else rows, ones if cols is None else cols, order)
    object.__setattr__(model, "_steady_reference_cache", reference)
    return reference


def _follow_steady_state(
    model: Any, params: Mapping[str, float], start: Mapping[str, float], tol: float = 1e-8,
    *, regular: bool = False,
) -> dict[str, float] | None:
    """The steady state at ``params`` by Newton steps from ``start``, or ``None``.

    The solver of :mod:`puremacro.dsge.steady` leaves every equation alone whose residual is
    within its tolerance of 1e-8. A difference step of 1e-8 in a parameter stays inside it, so
    the steady state did not follow and the derivative of the likelihood with respect to an
    intercept was zero, or half of it: a mode search left the parameter where it started.
    Newton steps in the units of the model reach the rounding of the levels. Where a unit root
    leaves a level free, the variable that carries it keeps its calibrated value, so the
    steady state depends on ``params`` alone. ``None`` when the steps do not reach a steady
    state, or, with
    ``regular=True``, when there is such a level; the caller then uses the solver.
    """
    variables = list(model.variables)
    try:
        reference = _steady_reference(model)
        if reference is None:
            return None
        levels, rows, cols, order = reference
        found = _newton_in_own_units(
            _static_residuals(model, params), _static_jacobian(model, params),
            np.array([float(start[v]) for v in variables]), (rows, cols), tol, levels=(levels, order),
            regular=regular)
    except Exception:
        return None
    return None if found is None else dict(zip(variables, found.tolist()))


def _walk_steady_state(
    model: Any, params: Mapping[str, float], tol: float = 1e-8, *, regular: bool = False,
) -> dict[str, float] | None:
    """The steady state at ``params`` by way of parameters in between, or ``None``.

    For a change that is too large for :func:`_follow_steady_state`: the parameters go from
    those of ``model`` to ``params`` in steps that shrink where one fails, each from the steady
    state of the last. The path starts at the model whatever was solved before.
    """
    own = dict(getattr(model, "_params", None) or {})
    moved = {k: (float(own[k]), float(v)) for k, v in params.items() if k in own and own[k] != v}
    levels = {str(k): float(v) for k, v in model.steady_state.items()}
    done, step = 0.0, 0.5
    while moved and done < 1.0:
        share = min(1.0, done + step)
        found = _follow_steady_state(
            model, {**params, **{k: a + share * (b - a) for k, (a, b) in moved.items()}} if share < 1.0
            else params, levels, tol, regular=regular)
        if found is not None:
            levels, done, step = found, share, 2.0 * step
        elif step <= 1.0 / 32.0:
            return None
        else:
            step *= 0.5
    return levels if moved else None


def _followed_steady_state_info(model: Any, params: Mapping[str, float], levels: np.ndarray) -> dict[str, Any]:
    """:attr:`LinearModel.steady_state_info` of a steady state that ``model`` was followed to.

    Warns when a unit root leaves a level free, and names the variables that keep theirs.
    Raises :class:`~puremacro.dsge.steady.StructuralSingularityError` where the solver of
    :mod:`puremacro.dsge.steady` would.
    """
    variables = list(model.variables)
    static = _static_residuals(model, params)
    info: dict[str, Any] = {
        "solve_algo": "newton", "converged": True, "structurally_singular": False,
        "max_residual": float(np.max(np.abs(static(levels)), initial=0.0)),
    }
    reference = _steady_reference(model)
    if reference is None:
        return info
    _, rows, cols, order = reference
    held = _held_levels(_static_jacobian(model, params)(levels), (rows, cols), order)
    if not held:
        return info
    structure = _structure_at(static, levels, len(variables))
    if structure[3] == len(variables):
        return info
    equations = getattr(model, "_dynare_equations", None) or model._equations
    evaluate, mode = _create_residual_evaluator(equations, variables, list(model.shocks), params)
    kind, report, diagnosis = _singularity_kind(
        structure, levels, variables, [f"eq_{i + 1}" for i in range(len(variables))],
        (lambda z: evaluate(z, params, dated=True), 3 if mode == 5 else 2))
    info.update(_accepted_singularity(
        kind, report, diagnosis, _singular_policy(getattr(model, "_allow_singular", None)), levels,
        info["max_residual"], "the level of the model it was solved from", [variables[j] for j in held]))
    _warn_if_singular(info)
    return info


def _resolve_steady_state(
    model: Any,
    params: Mapping[str, float],
    *,
    previous: Mapping[str, float] | None = None,
    tol: float = 1e-8,
    regular: bool = False,
) -> tuple[dict[str, float], bool]:
    """Steady state for re-solving ``model`` at the full parameter vector ``params``.

    Returns ``(values, exact)``. The values are those of the ``steady_state_model``
    block re-evaluated at ``params`` when the model came from a ``.mod`` file
    that has one and they solve it there (Dynare re-runs the block at every
    parameter vector). Otherwise :func:`_follow_steady_state` starts from what
    the block gives, or from ``previous`` (default: the model's own steady
    state), and then :func:`_walk_steady_state` starts from the model's own. ``exact`` is True when the values solve
    the static model at ``params`` as ``build_dynare`` requires of a given
    steady state; the caller then passes them as ``steady_state=``. Otherwise the
    caller passes them as ``guess=`` and the steady state is solved for, so the
    Jacobians are never taken at the calibration's steady state when the
    parameters moved it (SW07's ``robs`` depends on ``csigma`` and
    ``constebeta``).
    """
    variables = list(model.variables)
    cand = dict(previous) if previous is not None else {
        str(k): float(v) for k, v in model.steady_state.items()
    }
    try:
        block = _mod_steady_state_at(model, params)
    except Exception:
        # A block that cannot be evaluated at these parameters leaves the
        # numerical solve from the previous steady state.
        block = None
    if block:
        cand.update({k: float(v) for k, v in block.items() if k in variables})
    cand = {v: float(cand.get(v, 0.0)) for v in variables}

    def holds() -> bool:
        x, residuals = np.array([cand[v] for v in variables]), _static_residuals(model, params)
        try:
            res = residuals(x)
        except Exception:
            return False
        return res.shape == x.shape and bool(
            np.max(_steady_violation(residuals, x, res, tol), initial=0.0) <= tol)

    if block and holds():
        return cand, True
    # A block that does not solve the model at these parameters (top-level
    # assignments are not re-run) is still the best starting point.
    followed = _follow_steady_state(model, params, cand, tol, regular=regular)
    if followed is None:
        followed = _walk_steady_state(model, params, tol, regular=regular)
    if followed is not None:
        return followed, True
    return cand, not block and holds()


def _resolve_dynare_model(
    model: Any,
    params: Mapping[str, float],
    *,
    strict: bool = True,
    qz_criterium: float | None = None,
    shock_cov: np.ndarray | None = None,
    keep_shocks: bool = False,
    previous_ss: Mapping[str, float] | None = None,
    tol: float = 1e-8,
    states: Sequence[str] | None = None,
    allow_singular: bool | None = None,
) -> LinearModel:
    """Re-solve a ``build_dynare`` / ``load_mod`` model (first order) at new parameters.

    The one re-solve every consumer (``osr``, widgets, prior/posterior IRFs,
    SMC, analytic gradients, OccBin estimation) goes through, so that each of
    them sees the same model a fresh load at those parameters would give:

    - ``params`` override the model's calibration (``model._params``);
      model-local ``#`` variables of a ``.mod`` follow them because they are
      symbolic in the compiled equations;
    - the steady state is recomputed when the parameters move it
      (:func:`_resolve_steady_state`), instead of carrying the calibration's;
    - the shock covariance and the measurement errors are the declared ones,
      with the ``shocks`` block evaluated again where ``params`` changes a
      parameter it uses (:func:`_shock_moments_at`) unless ``keep_shocks``;
      ``shock_cov`` replaces the covariance;
    - the predetermined set is :func:`_resolve_states` (plus any variable
      whose lag is live at this vector although no earlier check caught it,
      which then joins the set for later re-solves), never the calibration's
      frozen ``model.states``;
    - the differentiation method and QZ criterium are the model's own unless
      ``qz_criterium`` is given. Derivatives are not re-verified: the
      equations are the ones the model was built and verified with;
    - the structural-singularity opt-in the model was built with
      (``build_dynare(..., allow_singular=)`` / ``load_mod``) is forwarded to
      the steady-state solve unless ``allow_singular`` is given.

    ``previous_ss`` replaces the model's own steady state as the starting
    point when the file has no ``steady_state_model`` block.
    """
    if getattr(model, "_dynare_equations", None) is None:
        raise ModelError(
            "_resolve_dynare_model needs a model built with build_dynare or load_mod."
        )
    merged = dict(getattr(model, "_params", None) or {})
    merged.update({k: float(v) for k, v in dict(params).items()})
    dag = getattr(model, "_dag", None)
    overridden = shock_cov is not None or getattr(model, "_shock_cov_overridden", False)
    cov, errors, shock_values = _shock_moments_at(model, {} if keep_shocks else merged)
    cov = cov if shock_cov is None else shock_cov
    if getattr(dag, "calibrated_parameters", ()):
        from .model import _calibration_snapshot
        dag = _calibration_snapshot(dag, merged, cov)
        merged = dag.parameter_values
    st = _resolve_states(model) if states is None else tuple(states)
    qz = qz_criterium
    if qz is None:
        qz = solver_threshold(model)
    singular = getattr(model, "_allow_singular", None) if allow_singular is None else allow_singular
    regular = _singular_policy(singular) is False
    ss, exact = _resolve_steady_state(model, merged, previous=previous_ss, tol=tol, regular=regular)

    def _solve(state_set):
        kw: dict[str, Any] = {"steady_state": ss} if exact else {"guess": ss}
        return build_dynare(
            model._dynare_equations,
            variables=list(model.variables),
            shocks=list(model.shocks),
            params=merged,
            states=state_set,
            order=1,
            shock_cov=cov,
            tol=tol,
            method=getattr(model, "method", "complex"),
            verify_derivatives=False,
            check_steady_state=exact,
            strict=strict,
            qz_criterium=qz,
            allow_singular=singular,
            **kw,
        )

    solved = _solve(st)
    if not exact:
        # The solver stops within its tolerance, and a unit root ends where its steps took it.
        polished = _follow_steady_state(model, merged, solved.steady_state, tol, regular=regular)
        if polished is not None and not np.allclose(
                list(polished.values()), solved.steady_state.to_numpy(), rtol=1e-12, atol=0.0):
            ss, exact = polished, True
            solved = _solve(st)
    a_minus = getattr(solved, "_A_minus", None)
    if a_minus is not None:
        missed = _live_lag_columns(a_minus, list(model.variables)) - set(st)
        if missed:
            grown = set(st) | missed
            st = _InferredStates(v for v in model.variables if v in grown)
            if states is None:
                try:
                    object.__setattr__(model, "_resolve_states_cache", st)
                except Exception:
                    pass
            solved = _solve(st)
    try:
        object.__setattr__(solved, "_resolve_states_cache", _InferredStates(st))
        object.__setattr__(solved, "_steady_reference_cache", _steady_reference(model))
    except Exception:
        pass
    if errors:
        object.__setattr__(solved, "_measurement_error", dict(errors))
    object.__setattr__(solved, "_shock_values", shock_values)
    object.__setattr__(solved, "_shock_cov_overridden", overridden)
    if getattr(model, "_varobs", None):
        object.__setattr__(solved, "_varobs", tuple(model._varobs))
    for attr in (
        "_steady_state_model_fn",
        "_dag",
        "_compiled",
        "_histval",
        "_endval",
        "_varexo_det",
        "_det_shocks",
        "_shock_groups",
        "_named_shock_groups",
    ):
        if hasattr(model, attr) and not hasattr(solved, attr):
            try:
                object.__setattr__(solved, attr, getattr(model, attr))
            except Exception:
                pass
    if dag is not None and dag.calibrated_parameters:
        object.__setattr__(solved, "_dag", dag)
        object.__setattr__(solved, "_steady_state_model_fn", dag._steady_state_model_fn)
        object.__setattr__(solved, "_histval", dag.histval_values)
        object.__setattr__(solved, "_endval", dag.endval_values)
    return solved


def _dag_equations(dag: Any) -> Callable:
    """The compiled ``eqs(lead, curr, lag, shocks, params)`` of a parsed DAG.

    Carries the ``_dag`` and ``_steady_state_at`` attributes :func:`parse_mod`
    attaches, so :func:`_resolve_steady_state` re-evaluates the file's
    ``steady_state_model`` block through it. Nothing is cached on the DAG
    (a compiled function stored there would make it unpicklable); compiling
    is one ``exec`` of the rendered equations.
    """
    eq_fn = dag.compile_equations()
    if any(prepare_equation(eq)[1] for eq in dag.equations):
        # A symmetric finite difference could cross the switching surface,
        # even at a regular expansion point close to the boundary.
        object.__setattr__(eq_fn, "_compiled", compile_derivatives(dag))
    for attr, val in (
        ("_dag", dag),
        ("_steady_state_at", getattr(dag, "evaluate_steady_state", None)),
        ("_steady_state_model_fn", getattr(dag, "_steady_state_model_fn", None)),
    ):
        if val is not None:
            try:
                object.__setattr__(eq_fn, attr, val)
            except Exception:
                pass
    return eq_fn


def _resolve_parsed_dag_model(
    dag: Any,
    params: Mapping[str, float],
    *,
    strict: bool = True,
    qz_criterium: float | None = None,
    shock_cov: np.ndarray | None = None,
    tol: float = 1e-8,
    allow_singular: bool | None = None,
) -> LinearModel:
    """Solve a :class:`~puremacro.dsge._parser.ParsedModelDAG` (first order) at ``params``.

    The DAG counterpart of :func:`_resolve_dynare_model`, for consumers that
    take a parsed model rather than a solved one (``bayesian_irf``,
    ``prior_predictive``, widgets):

    - ``params`` override the file's calibration (``dag.parameter_values``);
      they are merged with it, never used alone;
    - the steady state is the ``steady_state_model`` block re-evaluated at the
      merged values when it solves the model there; otherwise it is solved for,
      starting from that block, the ``initval`` block at the merged values, or
      the calibration's steady state (``dag.steady_state`` holds the block at
      the calibration and is never reused as exact at other values);
    - the shock covariance is the file's ``shocks;`` block at the merged
      values unless ``shock_cov`` is given;
    - states are detected from the normalized equations at ``params``, as
      :func:`load_mod` does.
    """
    from types import SimpleNamespace

    variables = list(dag.variables)
    shocks = list(dag.shocks)
    merged = {str(k): float(v) for k, v in dict(getattr(dag, "parameter_values", None) or {}).items()}
    merged.update({str(k): float(v) for k, v in dict(params).items()})
    if getattr(dag, "calibrated_parameters", ()):
        from .model import _calibration_snapshot
        dag = _calibration_snapshot(dag, merged, shock_cov)
        merged = dag.parameter_values
    eq_fn = _dag_equations(dag)

    start: dict[str, float] = {}
    for source in (getattr(dag, "steady_state", None), getattr(dag, "guess", None)):
        if source:
            start = {str(k): float(v) for k, v in dict(source).items()}
            break
    try:
        initval = dag.evaluate_initval(merged) if hasattr(dag, "evaluate_initval") else None
    except Exception:
        initval = None
    if initval:
        start.update({str(k): float(v) for k, v in initval.items()})
    start = {v: float(start.get(v, 0.0)) for v in variables}

    proxy = SimpleNamespace(
        variables=variables,
        shocks=shocks,
        _dynare_equations=eq_fn,
        _dag=dag,
        steady_state=pd.Series(start, dtype=float),
    )
    ss, exact = _resolve_steady_state(proxy, merged, previous=start, tol=tol)
    cov = shock_cov if shock_cov is not None else _shock_moments_at(dag, merged)[0]
    kw: dict[str, Any] = {"steady_state": ss} if exact else {"guess": ss}
    model = build_dynare(
        eq_fn,
        variables=variables,
        shocks=shocks,
        params=merged,
        order=1,
        shock_cov=None if cov is None else np.asarray(cov, dtype=float),
        tol=tol,
        verify_derivatives=False,
        check_steady_state=exact,
        strict=strict,
        qz_criterium=qz_criterium if qz_criterium is not None else 1.0 + 1e-8,
        allow_singular=allow_singular,
        **kw,
    )
    assert isinstance(model, LinearModel)
    return model


def _estimated_kind(model: Any, name: str) -> tuple[str, tuple[str, ...]] | None:
    """``(kind, target)`` of the ``EstimatedParamSpec`` an estimated name stands for.

    The model's own ``estimated_params`` block says so; for other names a model parameter,
    ``SE_<shock>``, ``CORR_<s1>_<s2>`` or ``ME_<variable>``, in that order. ``None`` when the
    model has nothing of that name.
    """
    block = getattr(model, "_estimated_params", None)
    if block is None:
        block = getattr(model, "estimated_params", None)
    for spec in getattr(block, "specs", ()) or ():
        if spec.name == name:
            return str(spec.kind), tuple(spec.target)
    if name in (getattr(model, "_params", None) or getattr(model, "parameter_values", None) or {}):
        return "param", (name,)
    shocks = list(getattr(model, "shocks", ()) or ())
    prefix, _, target = name.partition("_")
    if prefix == "SE" and target in shocks:
        return "stderr_shock", (target,)
    if prefix == "ME" and target in (getattr(model, "variables", ()) or ()):
        return "stderr_obs", (target,)
    if prefix == "CORR":
        for one in shocks:
            two = target[len(one) + 1:]
            if target.startswith(one + "_") and two in shocks:
                return "corr_shock", (one, two)
    return None


def _declared_dag(model: Any) -> Any:
    """The parsed file behind ``model`` (itself, for a parsed model), or ``None``."""
    if hasattr(model, "shocks_config"):
        return model
    return getattr(model, "_dag", None) or getattr(getattr(model, "_dynare_equations", None), "_dag", None)


def _shock_moments_at(
    model: Any, params: Mapping[str, float], names: Sequence[str] = (),
) -> tuple[np.ndarray | None, dict[str, float] | None, dict[str, float] | None]:
    """``(covariance, measurement errors, values)`` of the shocks of ``model`` at ``params``.

    The ``shocks`` block is evaluated again when it uses a parameter whose value in ``params`` is
    not the model's own, or that ``names`` lists; otherwise the model's moments are returned as
    they are. A covariance given in Python stays, and so do measurement errors that the caller
    removed. ``values`` are those of the parameters of the block at which the moments were
    evaluated: the file's calibration for a model that kept its covariance (``load_mod(params=)``,
    ``solve(params=)``).
    """
    cov = getattr(model, "_shock_cov", None)
    cov = getattr(model, "shock_cov", None) if cov is None else cov
    errors = getattr(model, "_measurement_error", None)
    dag = _declared_dag(model)
    used = _shock_block_parameters(dag)
    if not used:
        return cov, errors, None
    at = getattr(model, "_shock_values", None)
    if at is None:
        at = {name: float(dag.parameter_values[name]) for name in used}
    own = getattr(model, "_params", None) or dag.parameter_values
    if getattr(dag, "calibrated_parameters", ()):
        params = dag.evaluate_calibration({**own, **params})[0]
    now = {name: float(params[name])
           if name in params and (name in names or float(params[name]) != own.get(name)) else value
           for name, value in at.items()}
    if now == at:
        return cov, errors, at
    from .model import _evaluate_covariance

    config, shocks = dag.shocks_config, list(model.shocks)
    if cov is not None and not getattr(model, "_shock_cov_overridden", False):
        # One that is not the block's was given in Python by a route that does not say so.
        if np.allclose(cov, _evaluate_covariance(config, shocks, at, cov), rtol=1e-9, atol=0.0):
            cov = _evaluate_covariance(config, shocks, now, cov)
    if errors:
        errors = _declared_measurement_error(
            config, [*shocks, *dag.det_shocks], dag.varobs or [], dag.variables, now)
    return cov, errors, now


def _with_shocks_at_own(model: Any, names: Sequence[str]) -> Any:
    """``model``, its ``shocks`` block evaluated at its own values of ``names``.

    A model that kept the covariance of the file while ``params=`` changed a parameter of the
    block is the only one that this changes. Estimating that parameter needs one covariance for
    every value, the model's own included.
    """
    own = getattr(model, "_params", None) or {}
    cov, errors, values = _shock_moments_at(model, own, names)
    if values is None or values == _shock_moments_at(model, own)[2]:
        return model
    out = copy.copy(model)
    for name, value in (("_shock_cov", cov), ("_measurement_error", errors), ("_shock_values", values)):
        object.__setattr__(out, name, value)
    return out


def _shock_scale_overrides(
    model: Any, params: Mapping[str, float]
) -> tuple[dict[str, float], np.ndarray | None]:
    """Split ``params`` into model parameters and a shock covariance.

    The ``stderr`` and ``corr`` entries of an ``estimated_params`` block
    (reported as ``SE_<shock>`` and ``CORR_<s1>_<s2>``) are not parameters of
    the equations, which never read them: handed to the solver as parameters
    they change nothing (a prior predictive over ``SE_e`` gave the same
    moments at every draw). :func:`_estimated_kind` recognises them, and they
    are written into the shock covariance declared at ``params`` (identity
    when there is none) by :func:`_draw_shock_cov`. Measurement-error entries
    (``kind == 'stderr_obs'``) have no model object to change and are dropped.

    Returns
    -------
    (dict, ndarray or None)
        The remaining (structural) parameters, and the covariance, or
        ``None`` when ``params`` held no shock-scale entry (the re-solve then
        evaluates the declared one).
    """
    structural: dict[str, float] = {}
    se: dict[str, float] = {}
    corr: dict[tuple[str, str], float] = {}
    for name, value in dict(params).items():
        kind, target = _estimated_kind(model, str(name)) or ("param", ())
        if kind == "stderr_shock":
            se[target[0]] = float(value)
        elif kind == "corr_shock":
            corr[target[0], target[1]] = float(value)
        elif kind == "param":
            structural[name] = value
    base = _shock_moments_at(model, structural)[0]
    if not se and not corr:
        if base is not None:
            _require_covariance(np.asarray(base, dtype=float))
        return structural, None
    base = np.eye(len(model.shocks)) if base is None else np.asarray(base, dtype=float)
    return structural, _require_covariance(_draw_shock_cov(model, base, se, corr))


def _require_covariance(cov: np.ndarray) -> np.ndarray:
    """``cov``, or ``ValueError`` when its correlations and variances exclude each other."""
    if np.count_nonzero(cov) > np.count_nonzero(np.diag(cov)):
        smallest = float(np.linalg.eigvalsh(cov)[0])
        if smallest < -1e-12 * float(np.trace(cov)):
            raise ValueError(
                "the standard deviations, correlations and covariances of the shocks at these "
                f"parameter values are not a covariance matrix (smallest eigenvalue {smallest:.3g}).")
    return cov


def _draw_shock_cov(
    model: Any,
    base: np.ndarray,
    se: Mapping[str, float],
    corr: Mapping[tuple[str, str], float],
) -> np.ndarray:
    """The declared shock covariance ``base`` with estimated standard deviations and correlations.

    What the ``shocks`` block declares between two shocks stays: the correlation of
    ``corr a, b = c;`` and the covariance of ``var a, b = c;``. When a correlation is
    estimated too, the covariances of all other pairs stay. That is Dynare 7.2
    (``set_all_parameters`` rebuilds ``Sigma_e`` from the correlations, and
    ``check_for_calibrated_covariances`` writes the covariances back when some ``corr`` is
    estimated), except that Dynare drops a covariance declared with ``var a, b = c;`` when no
    correlation is estimated. A matrix given in Python (``shock_cov=``) declares its
    correlations.
    """
    at = {str(name): i for i, name in enumerate(model.shocks)}
    cov = 0.5 * (base + base.T)
    held = np.zeros(cov.shape, dtype=bool)
    config = getattr(_declared_dag(model), "shocks_config", None)
    if config and not getattr(model, "_shock_cov_overridden", False):
        held[:] = bool(corr)
        for one, two in config.get("covariances", {}):
            if one in at and two in at:
                held[at[one], at[two]] = held[at[two], at[one]] = True
    scale = np.ones(len(at))
    for name, value in se.items():
        variance = cov[at[name], at[name]]
        scale[at[name]] = abs(value) / np.sqrt(variance) if variance > 0.0 else 1.0
    cov = np.where(held, cov, cov * np.outer(scale, scale))
    for name, value in se.items():
        cov[at[name], at[name]] = float(value) ** 2
    for (one, two), value in corr.items():
        i, j = at[one], at[two]
        cov[i, j] = cov[j, i] = float(value) * np.sqrt(max(cov[i, i], 0.0) * max(cov[j, j], 0.0))
    return cov


def _expand_multiperiod_leads_lags(
    raw_eqs: list[str],
    variables: list[str],
    steady_state: dict[str, float] | None = None,
    guess: dict[str, float] | None = None,
    shocks: Sequence[str] = (),
) -> tuple[list[str], list[str], dict[str, float] | None, dict[str, float] | None]:
    """Expand leads and lags with |offset| >= 2 and dated exogenous shocks into first-order auxiliary variables."""
    lag_leads_needed = set()
    exo_lag_leads_needed = set()
    for eq in raw_eqs:
        for v in variables:
            matches = re.findall(rf"\b{v}\s*\(\s*([+-]?\d+)\s*\)", eq)
            for m in matches:
                offset = int(m)
                if abs(offset) >= 2:
                    lag_leads_needed.add((v, offset))
        for s in shocks:
            matches = re.findall(rf"\b{s}\s*\(\s*([+-]?\d+)\s*\)", eq)
            for m in matches:
                offset = int(m)
                if offset != 0:
                    exo_lag_leads_needed.add((s, offset))

    if not lag_leads_needed and not exo_lag_leads_needed:
        return raw_eqs, list(variables), steady_state, guess

    aux_vars: list[str] = []
    aux_eqs: list[str] = []
    replacements: dict[str, str] = {}

    for v, offset in sorted(lag_leads_needed, key=lambda x: (x[0], abs(x[1]))):
        if offset <= -2:
            k = abs(offset)
            for step in range(1, k):
                aux_name = f"AUX_LAG_{v}_{step}"
                if aux_name not in aux_vars:
                    aux_vars.append(aux_name)
                    prev = f"{v}(-1)" if step == 1 else f"AUX_LAG_{v}_{step-1}(-1)"
                    aux_eqs.append(f"{aux_name} = {prev}")
            replacements[rf"\b{v}\s*\(\s*{offset}\s*\)"] = f"AUX_LAG_{v}_{k-1}(-1)"
        elif offset >= 2:
            k = offset
            for step in range(1, k):
                aux_name = f"AUX_LEAD_{v}_{step}"
                if aux_name not in aux_vars:
                    aux_vars.append(aux_name)
                    prev = f"{v}(+1)" if step == 1 else f"AUX_LEAD_{v}_{step-1}(+1)"
                    aux_eqs.append(f"{aux_name} = {prev}")
            replacements[rf"\b{v}\s*\(\s*\+?{offset}\s*\)"] = f"AUX_LEAD_{v}_{k-1}(+1)"

    for s, offset in sorted(exo_lag_leads_needed, key=lambda x: (x[0], abs(x[1]))):
        if offset <= -1:
            k = abs(offset)
            for step in range(1, k + 1):
                aux_name = f"AUX_EXO_LAG_{s}_{step}"
                if aux_name not in aux_vars:
                    aux_vars.append(aux_name)
                    prev = f"{s}" if step == 1 else f"AUX_EXO_LAG_{s}_{step-1}(-1)"
                    aux_eqs.append(f"{aux_name} = {prev}")
            replacements[rf"\b{s}\s*\(\s*{offset}\s*\)"] = f"AUX_EXO_LAG_{s}_{k}(-1)"
        elif offset >= 1:
            k = offset
            for step in range(1, k + 1):
                aux_name = f"AUX_EXO_LEAD_{s}_{step}"
                if aux_name not in aux_vars:
                    aux_vars.append(aux_name)
                    prev = f"{s}" if step == 1 else f"AUX_EXO_LEAD_{s}_{step-1}(+1)"
                    aux_eqs.append(f"{aux_name} = {prev}")
            replacements[rf"\b{s}\s*\(\s*\+?{offset}\s*\)"] = f"AUX_EXO_LEAD_{s}_{k}(+1)"

    new_eqs = []
    for eq in raw_eqs:
        mod_eq = eq
        for pat, rep in replacements.items():
            mod_eq = re.sub(pat, rep, mod_eq)
        new_eqs.append(mod_eq)

    updated_eqs = new_eqs + aux_eqs
    updated_vars = list(variables) + aux_vars

    updated_ss = dict(steady_state) if steady_state is not None else None
    if updated_ss is not None:
        for aux in aux_vars:
            if aux.startswith("AUX_EXO_"):
                updated_ss[aux] = 0.0
            else:
                root_var = aux.split("_")[2]
                updated_ss[aux] = updated_ss.get(root_var, 0.0)

    updated_guess = dict(guess) if guess is not None else None
    if updated_guess is not None:
        for aux in aux_vars:
            if aux.startswith("AUX_EXO_"):
                updated_guess[aux] = 0.0
            else:
                root_var = aux.split("_")[2]
                updated_guess[aux] = updated_guess.get(root_var, 1.0)

    return updated_eqs, updated_vars, updated_ss, updated_guess


def parse_mod(mod_text: str, base_dir: Path | str | None = None) -> dict:
    """Parse a Dynare .mod file string into structured declarations and Python equations.

    Parameters
    ----------
    mod_text : str
        The raw text of a Dynare .mod file.
    base_dir : Path or str, optional
        Base directory for macro processor file inclusion resolution.

    Returns
    -------
    dict
        Parsed dictionary with keys:
        - ``variables``: list of endogenous variable names
        - ``shocks``: list of exogenous innovation names
        - ``params``: dict of parameter name -> float value, from the top-level
          assignments evaluated in file order
        - ``predetermined_variables``: source beginning-of-period stocks, if declared.
          The compiled equations already use end-of-period timing.
        - ``guess``: dict of variable name -> initial steady-state guess
        - ``steady_state``: dict of variable name -> exact steady-state value (if declared)
        - ``equations``: compiled callable ``eqs(lead, curr, lag, shocks, params)``
        - ``shock_cov``: covariance matrix of structural innovations, the
          identity when the file has no ``shocks;`` block
        - ``shock_cov_declared``: whether the file has one
        - ``measurement_error``: calibrated measurement-error standard
          deviations of observed variables
        - ``options``: dict of parsed stoch_simul options (e.g. order, pruning, irf)
        - ``varobs``: list of observable variables (if declared)
        - ``estimated_params``: :class:`~puremacro.dsge._estimated_params.EstimatedParams`
          parsed from the ``estimated_params;`` block, or ``None`` when the
          file has none
        - ``estimated_params_init``: ``{name: value}`` from
          ``estimated_params_init;``, or ``None``
        - ``estimated_params_bounds``: ``{name: (lb, ub)}`` from
          ``estimated_params_bounds;``, or ``None``

    Raises
    ------
    DynareFeatureError
        The file uses an unsupported Dynare macro directive.
    DynareMacroError
        The file has a macro preprocessor syntax or evaluation error.
    ValueError
        The file has no ``var`` declaration or no ``model;`` block. A purely
        deterministic model may omit ``varexo``.
    """
    # 0. Dynare macro processor pre-pass
    if _MACRO_DIRECTIVE.search(mod_text) or _MACRO_INTERPOLATION.search(mod_text):
        mod_text = preprocess_macro(mod_text, base_dir=base_dir)

    clean_text = _remove_comments(mod_text)
    _check_no_macro_directives(clean_text)

    # 1. First attempt AST DAG parsing via puremacro.dsge._parser
    try:
        dag = parse_mod_to_dag(clean_text, base_dir=base_dir)
        if not dag.variables:
            raise ValueError("could not find 'var ...;' declaration in .mod content")
        if not dag.equations:
            raise ValueError("could not find 'model; ... end;' block in .mod content")
        compiled = compile_derivatives(dag)
        res = dag.to_dynare_dict()
        res["_dag"] = dag
        res["_compiled"] = compiled
        res["is_linear"] = dag.is_linear or compiled.is_linear
        # steady_state_model / initval are functions of the parameters:
        # load_mod(params=) and re-solves re-run them at the new values.
        res["_steady_state_at"] = dag.evaluate_steady_state
        res["_steady_state_model_fn"] = dag._steady_state_model_fn
        res["_guess_at"] = dag.evaluate_initval
        eq_callable = res["equations"]
        try:
            object.__setattr__(eq_callable, "_dag", dag)
            object.__setattr__(eq_callable, "_compiled", compiled)
            object.__setattr__(eq_callable, "_steady_state_at", dag.evaluate_steady_state)
            if dag._steady_state_model_fn is not None:
                object.__setattr__(eq_callable, "_steady_state_model_fn", dag._steady_state_model_fn)
        except Exception:
            pass
        return res
    except (ValueError, DynareMacroError, DynareFeatureError):
        raise
    except Exception as exc:
        # The legacy expression parser cannot normalize stock timing. Never
        # return unshifted equations for a file that requests this convention.
        if re.search(r"\bpredetermined_variables\b", clean_text, re.IGNORECASE):
            raise ModelError(
                f"predetermined_variables requires the structured model parser: {exc}"
            ) from exc
        # Fall back to the legacy regex parser for other files, and say so
        # below: what that reader does not recognise it leaves out.
        parser_error = f"{type(exc).__name__}: {exc}"

    # Remove known blocks to isolate top-level declarations and parameters
    block_pattern = r"\b(model|initval|steady_state_model|shocks|estimated_params|histval|endval|shock_groups)\b(?:\([^)]*\))?\s*;.*?\bend\s*;"
    non_block_text = re.sub(block_pattern, "", clean_text, flags=re.DOTALL)

    # 1. Parse var
    var_match = re.search(r"\bvar\b\s+([^;]+);", non_block_text)
    if not var_match:
        raise ValueError("could not find 'var ...;' declaration in .mod content")
    variables = _extract_ids(var_match.group(1))

    # 2. Parse varexo
    varexo_match = re.search(r"\bvarexo\b\s+([^;]+);", non_block_text)
    shocks = _extract_ids(varexo_match.group(1)) if varexo_match else []

    # 2b. Parse varexo_det (deterministic exogenous variables)
    varexo_det_match = re.search(r"\bvarexo_det\b\s+([^;]+);", non_block_text)
    varexo_det = _extract_ids(varexo_det_match.group(1)) if varexo_det_match else []

    # 4. Parse varobs (if declared)
    varobs_match = re.search(r"\bvarobs\b\s+([^;]+);", non_block_text)
    varobs = _extract_ids(varobs_match.group(1)) if varobs_match else []


    # 5. Parse parameters and sequential definitions outside blocks
    param_decl_matches = re.findall(r"\bparameters\b\s+([^;]+);", non_block_text)
    declared_params = set()
    for decl in param_decl_matches:
        declared_params.update(_extract_ids(decl))

    # Top-level statements this reader has no meaning for, or cannot evaluate.
    ignored: list[str] = []
    var_declarations = re.findall(r"\bvar\b\s+[^;]+;", non_block_text)
    ignored += [" ".join(d.split()) for d in var_declarations[1:]]

    def _run_assignments(source: str, skipped: list[str]) -> dict[str, float]:
        """Parameter values after the top-level statements of ``source``."""
        values: dict[str, float] = {}
        for stmt in source.split(";"):
            stmt = " ".join(stmt.split())
            head = re.match(r"[A-Za-z_][A-Za-z0-9_]*", stmt)
            if not stmt or (head and head.group(0) in _LEGACY_STATEMENTS):
                continue
            assigned = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(.*)$", stmt)
            if assigned is None or assigned.group(1) not in declared_params:
                skipped.append(f"{stmt};")
                continue
            # In file order, as in Dynare. A failed update leaves no value.
            pname = assigned.group(1)
            try:
                values[pname] = _evaluate_text(assigned.group(2), values)
            except Exception as exc:
                values.pop(pname, None)
                skipped.append(f"{stmt}; ({type(exc).__name__}: {exc})")
        return values

    params = _run_assignments(non_block_text, ignored)

    # Numbers the assignment blocks may use: the parameters, and the steady
    # state once its block is read.
    known: dict[str, float] = dict(params)

    # 6. Parse model block and local parameters (#name = expr;)
    model_match = re.search(r"\bmodel\s*(?:\([^)]*\))?\s*;\s*(.*?)\bend\s*;", clean_text, re.DOTALL)
    if not model_match:
        raise ValueError("could not find 'model; ... end;' block in .mod content")

    raw_lines = model_match.group(1).split(";")
    clean_eqs = []
    # Model-local '#' variables are substituted symbolically into the equation
    # text below. They are never evaluated to numbers and never stored in
    # `params`: a folded local keeps its load-time value when the model is
    # re-solved at other parameter values (estimation, load_mod(params=)).
    local_defs: dict[str, str] = {}
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        # Strip equation tags e.g. [name='...']
        line = re.sub(r"\[.*?\]", "", line).strip()
        if not line:
            continue
        if line.startswith("#"):
            m_local = re.match(r"#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line, re.DOTALL)
            if not m_local:
                raise DynareFeatureError(
                    f"could not read the model-local variable definition {line!r}; "
                    "expected '#name = expression;'"
                )
            loc_name = m_local.group(1)
            if loc_name in variables or loc_name in shocks:
                raise ModelError(
                    f"Model-local variable '{loc_name}' collides with a declared "
                    "endogenous or exogenous variable"
                )
            local_defs[loc_name] = m_local.group(2).strip()
        else:
            clean_eqs.append(line)
    if local_defs:
        clean_eqs = _inline_mod_locals_text(clean_eqs, local_defs, variables, shocks)

    def _eval_assignment_block(
        body: str,
        block_name: str,
        overrides: Mapping[str, float] | None = None,
        base: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Evaluate ``name = expr;`` lines in order, keeping temporaries in scope.

        Dynare lets ``steady_state_model`` / ``initval`` blocks define helper
        quantities (``rk = 1/beta - 1 + delta;``) that later lines use;
        those must be evaluated, not discarded. An assignment that cannot
        be evaluated is a hard error naming the line, not a silent zero.
        ``overrides`` replaces parameter values (re-evaluation at new
        parameters, as Dynare does for ``steady_state_model``).
        """
        scope = {**(known if base is None else base), **params}
        if overrides:
            scope.update({k: float(v) for k, v in overrides.items()})
        for raw in body.split(";"):
            stmt = raw.strip()
            if not stmt or "=" not in stmt:
                continue
            name, expr = (part.strip() for part in stmt.split("=", 1))
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
                continue
            try:
                scope[name] = _evaluate_text(expr, scope)
            except Exception as exc:
                raise ValueError(
                    f"could not evaluate '{name} = {expr};' in the {block_name} block: "
                    f"{type(exc).__name__}: {exc}"
                ) from None
        return scope

    # 7. Parse initval block
    guess_init: dict[str, float] = {}
    initval_match = re.search(r"\binitval\s*;\s*(.*?)\bend\s*;", clean_text, re.DOTALL)
    if initval_match:
        init_scope = _eval_assignment_block(initval_match.group(1), "initval")
        guess_init = {v: init_scope[v] for v in variables if v in init_scope}

    # 8. Parse steady_state_model block (if present)
    steady_state: dict[str, float] | None = None
    ss_match = re.search(r"\bsteady_state_model\s*;\s*(.*?)\bend\s*;", clean_text, re.DOTALL)
    # The scope the block is evaluated in, kept for re-evaluation at new
    # parameter values (below, `_steady_state_at`).
    ss_base = dict(known)
    if ss_match:
        ss_scope = _eval_assignment_block(ss_match.group(1), "steady_state_model")
        steady_state = {v: ss_scope.get(v, 0.0) for v in variables}
        for v in variables:
            if v in ss_scope:
                known[v] = ss_scope[v]

    # 8b. Parse histval block (if present)
    histval: dict[str, float] = {}
    histval_match = re.search(r"\bhistval\s*;\s*(.*?)\bend\s*;", clean_text, re.DOTALL)
    if histval_match:
        hist_scope = _eval_assignment_block(histval_match.group(1), "histval")
        histval = {v: hist_scope[v] for v in hist_scope}

    # 8c. Parse endval block (if present)
    endval: dict[str, float] = {}
    endval_match = re.search(r"\bendval\s*;\s*(.*?)\bend\s*;", clean_text, re.DOTALL)
    if endval_match:
        end_scope = _eval_assignment_block(endval_match.group(1), "endval")
        endval = {v: end_scope[v] for v in end_scope}

    # 9. Parse the shocks blocks.
    #
    #    Dynare initialises M_.Sigma_e to zeros: an exogenous variable that no
    #    shocks; block mentions has variance 0 and is inert. Only when the file
    #    has no shocks; block at all is nothing declared. Each block is read by
    #    the structured parser at the parameter values of its own position.
    from .model import _evaluate_covariance

    shock_cov: np.ndarray | None = None
    measurement_error: dict[str, float] = {}
    moments = Parser([])
    for block in re.finditer(r"\bshocks\b\s*(?:\(([^)]*)\))?\s*;.*?\bend\s*;", clean_text, re.DOTALL):
        option = (block.group(1) or "").strip()
        if option not in ("", "overwrite"):
            ignored.append(f"shocks({option}); ... end;")
            continue
        here = _run_assignments(re.sub(block_pattern, "", clean_text[:block.start()], flags=re.DOTALL), [])
        reader = Parser(Tokenizer(block.group(0)).tokenize(), raw_text=block.group(0))
        reader.variables, reader.shocks, reader.parameters = variables, shocks, sorted(here)
        reader.param_values = here
        if option != "overwrite":
            reader.shocks_config["anticipated"] = dict(moments.shocks_config["anticipated"])
        try:
            reader._parse_shocks_block()
            declared = [
                (kind, key, Const(float(expression.eval({}, here))))
                for kind, key, expression in reader.shock_blocks[-1][2]
            ]
        except Exception as exc:
            raise ModelError(f"could not read the shocks block of the file: {exc}") from exc
        if option == "overwrite":
            moments = Parser([])
        moments.shocks_config["anticipated"] = reader.shocks_config["anticipated"]
        moments._declare_shock_moments(declared)
        shock_cov = np.zeros((len(shocks), len(shocks)))
    if shock_cov is not None:
        config = moments.shocks_config
        measurement_error = _declared_measurement_error(
            config, shocks + varexo_det, varobs, variables, {})
        shock_cov = _evaluate_covariance(config, shocks, {}, default=shock_cov)
        undeclared = [sh for sh in shocks if sh not in config["stderrs"] and sh not in config["variances"]]
        if undeclared:
            warnings.warn(
                f"parse_mod: the shocks; block declares no variance for "
                f"{undeclared} — following Dynare (M_.Sigma_e starts at zero), "
                "their innovation variance is 0, so they are inert in the "
                "moments, the IRFs and the second-order risk correction ghs2. "
                "Add 'var <name>; stderr <value>;' to the shocks; block if that "
                "is not what you meant.",
                UserWarning,
                stacklevel=2,
            )

    # 10. Parse stoch_simul options
    options: dict[str, Any] = {}
    # Dynare allows a variable list after the option parentheses:
    # ``stoch_simul(order=2, irf=20) y c k;`` — the options still count.
    stoch_match = re.search(r"\bstoch_simul\s*(?:\(([^)]*)\))?[^;]*;", clean_text)
    if stoch_match:
        opts_str = stoch_match.group(1) or ""
        ord_m = re.search(r"\border\s*=\s*(\d+)", opts_str)
        if ord_m:
            options["order"] = int(ord_m.group(1))
        if "pruning" in opts_str:
            options["pruning"] = True
        irf_m = re.search(r"\birf\s*=\s*(\d+)", opts_str)
        if irf_m:
            options["irf"] = int(irf_m.group(1))
        per_m = re.search(r"\bperiods\s*=\s*(\d+)", opts_str)
        if per_m:
            options["periods"] = int(per_m.group(1))
    if moments.shocks_config["anticipated"]:
        options["anticipated_shocks"] = moments.shocks_config["anticipated"]

    # 10b. Parse estimated_params / _init / _bounds.
    #
    # The blocks are stripped from `non_block_text` above so they cannot
    # pollute the top-level parameter scan; they are read here from
    # `clean_text` instead. `\b...\b` keeps `estimated_params` from matching
    # `estimated_params_init`.
    _has = lambda blk: re.search(  # noqa: E731
        rf"\b{blk}\s*(?:\([^)]*\))?\s*;", clean_text) is not None
    estimated_params = parse_estimated_params(
        clean_text, shocks=shocks, varobs=varobs,
        params=sorted(declared_params), variables=variables,
    ) if _has("estimated_params") else None
    estimated_params_init = parse_estimated_params_init(
        clean_text, shocks=shocks, varobs=varobs,
    ) if _has("estimated_params_init") else None
    estimated_params_bounds = parse_estimated_params_bounds(
        clean_text, shocks=shocks, varobs=varobs,
    ) if _has("estimated_params_bounds") else None

    # 11. Multi-period lead and lag expansion
    base_eqs, base_variables = list(clean_eqs), list(variables)
    clean_eqs, variables, steady_state, guess = _expand_multiperiod_leads_lags(
        clean_eqs,
        variables,
        steady_state=steady_state,
        guess=guess_init if guess_init else None,
        shocks=shocks,
    )

    # 11b. steady_state_model / initval as functions of the parameters, for
    # load_mod(params=) and re-solves (Dynare re-runs steady_state_model at
    # every parameter vector).
    def _steady_state_at(new_params: Mapping[str, float] | None = None) -> dict[str, float] | None:
        if not ss_match:
            return None
        scope = _eval_assignment_block(
            ss_match.group(1), "steady_state_model", new_params, ss_base
        )
        ss_new = {v: scope.get(v, 0.0) for v in base_variables}
        return _expand_multiperiod_leads_lags(base_eqs, base_variables, steady_state=ss_new, shocks=shocks)[2]

    def _guess_at(new_params: Mapping[str, float] | None = None) -> dict[str, float] | None:
        if not initval_match:
            return None
        scope = _eval_assignment_block(
            initval_match.group(1), "initval", new_params, ss_base
        )
        g_new = {v: scope[v] for v in base_variables if v in scope}
        if not g_new:
            return None
        return _expand_multiperiod_leads_lags(base_eqs, base_variables, guess=g_new, shocks=shocks)[3]

    # 12. Compile equations to Python callable, through the syntax tree: the
    # generated code contains only what an expression can express.
    symbols = dict(variables=variables, shocks=shocks, parameters=list(params))
    nodes = []
    for eq in clean_eqs:
        lhs, _, rhs = eq.partition("=")
        node = _read_expression(lhs, **symbols)
        nodes.append(BinOp("-", node, _read_expression(rhs, **symbols)) if rhs else node)
    code_body = "def _generated_equations(lead, curr, lag, shocks, params, steady_state=None):\n"
    code_body += "    if steady_state is None:\n        steady_state = curr\n    return [\n"
    for node in nodes:
        code_body += f"        {node.to_python(shock_names=set(shocks))},\n"
    code_body += "    ]\n"

    scope: dict[str, Any] = {
        "np": np, "scipy": scipy, "__builtins__": dict(GENERATED_CODE_BUILTINS),
    }
    exec(code_body, scope)
    eq_callable = scope["_generated_equations"]
    setattr(eq_callable, "_steady_state_at", _steady_state_at)

    warnings.warn(
        f"parse_mod: the structured .mod parser could not read this file ({parser_error}). It "
        "was read by the simpler legacy reader, which skips what it does not recognise"
        + (": " + "; ".join(ignored[:8]) if ignored else "")
        + ". Correct the file: inspect_mod() shows where the structured parser stopped.",
        UserWarning,
        stacklevel=2,
    )

    return {
        "variables": variables,
        "shocks": shocks,
        "params": params,
        "predetermined_variables": None,
        "guess": guess if guess else None,
        "steady_state": steady_state if steady_state else None,
        "equations": eq_callable,
        "shock_cov": shock_cov,
        "shock_cov_declared": shock_cov is not None,
        "measurement_error": measurement_error,
        "options": options,
        "varobs": varobs if varobs else None,
        "estimated_params": estimated_params,
        "estimated_params_init": estimated_params_init,
        "estimated_params_bounds": estimated_params_bounds,
        "varexo_det": varexo_det,
        "det_shocks": [],
        "histval": histval,
        "endval": endval,
        "_steady_state_at": _steady_state_at,
        "_guess_at": _guess_at,
        "_declared_params": sorted(declared_params),
        "_used_params": sorted(set().union(*(node.parameters() for node in nodes))),
    }



def load_mod(
    path_or_text: str | Path,
    *,
    params: Mapping[str, float] | None = None,
    steady_state: Mapping[str, float] | Sequence[float] | None = None,
    guess: Mapping[str, float] | Sequence[float] | None = None,
    solve_algo: str = "block",
    homotopy: Mapping[str, tuple[float, float]] | None = None,
    homotopy_steps: int = 10,
    states: Sequence[str] | None = None,
    order: int | None = None,
    shock_cov: np.ndarray | None = None,
    tol: float = 1e-8,
    method: str = "complex",
    verify_derivatives: bool = True,
    strict: bool = True,
    qz_criterium: float = 1.0 + 1e-8,
    allow_singular: bool | None = None,
    command_mode: str = "legacy",
) -> LinearModel | PrunedDSGESolution:
    """Load and solve a Dynare .mod file directly in puremacro.

    Parameters
    ----------
    path_or_text : str or Path
        Either a file path to a .mod file, or a raw string containing the
        .mod contents. A :class:`~pathlib.Path`, or a string without any
        ``;`` / newline (which cannot be .mod source), is treated as a path
        and must exist.
    params : Mapping[str, float], optional
        Optional parameter overrides. They reach everything that is a
        function of the parameters in Dynare: the model equations, the
        model-local ``#`` variables built from them (substituted
        symbolically, never frozen at the file's calibration), and the
        ``steady_state_model`` and ``initval`` blocks, which are re-evaluated
        at the merged values. A name the file does not declare raises
        :class:`ModelError`. Top-level parameter assignments run once, in file
        order, as in Dynare: those that depend on other parameters
        (``beta = 1/(1+r);``) are not re-run after an override, so override the
        dependent parameter explicitly or use a ``#`` local.
        The ``shocks;`` block keeps the values it had at the file's
        calibration (a ``UserWarning`` says so when an override concerns one
        of its parameters); pass ``shock_cov=`` to change it.
    steady_state : Mapping[str, float] | Sequence[float], optional
        Optional exact steady state override.
    guess : Mapping[str, float] | Sequence[float], optional
        Optional initial guess override.
    states : Sequence[str], optional
        Explicit state ordering in end-of-period coordinates. List every
        variable that enters with a lag: one left out loses its lag, with a
        ``UserWarning``. The default infers the complete list from the parsed
        equations after the timing change requested by
        ``predetermined_variables``.
    order : {1, 2, 3}, optional
        Approximation order:
        - 1: First-order linear approximation (returns LinearModel).
        - 2: Second-order SGU (2004) perturbation with Kim et al. (2008) pruning
             (returns PrunedDSGESolution).
        - 3: Third-order perturbation with Andreasen et al. (2018) pruning
             (returns Order3PrunedSolution).
        If None, uses order specified in stoch_simul block if present, else 1.
    shock_cov : np.ndarray, optional
        Covariance matrix of innovations. Defaults to the ``shocks;`` block
        when the file has one. A file without one gives first-order responses
        to unit innovations; moments, simulations and orders 2 and 3 then use
        an identity covariance and warn, and ``execute_mod_commands`` uses zero
        variances as Dynare does.
        Inside a ``shocks;`` block the Dynare convention applies: a ``varexo``
        the block never gives a ``stderr``/``var`` gets variance **0**, not 1,
        and :func:`parse_mod` warns naming it.
    tol : float, default 1e-8
        Steady-state solver and verification tolerance.
    method : {'complex', 'central'}, default 'complex'
        Differentiation method for Jacobians (and Hessians at order 2).
    verify_derivatives : bool, default True
        Cross-check complex-step Jacobians against finite differences and
        raise :class:`ModelError` on disagreement (non-analytic equations).
    strict : bool, default True
        Raise :class:`~puremacro.dsge.klein.BlanchardKahnError` when the
        Blanchard-Kahn condition fails instead of returning zero decision
        rules.
    qz_criterium : float, default 1.0 + 1e-8
        Eigenvalue modulus above which a root counts as explosive.
    allow_singular : bool or None, default None
        Forwarded to the steady-state solve when the file gives no
        ``steady_state_model`` (see :func:`build_dynare`). ``None`` uses the
        ambient :func:`~puremacro.dsge.steady.allow_structural_singularity`
        setting.

    command_mode : {"legacy", "ordered"}, default "legacy"
        ``ordered`` runs read-only compatibility preflight before loading and
        rejects unsupported state-changing command sequences before any solve.
        Then call ``model.execute_mod_commands(ordered=True, data=...)``.
        Missing data may be supplied at execution. Ordered loading returns a
        first-order model; each invocation chooses its own perturbation order.

    Returns
    -------
    LinearModel | PrunedDSGESolution | Order3PrunedSolution
        Solved model equipped with `.decision_rules()`, `.theoretical_moments()`,
        and `.irf()` (if order=1), or the pruned solution with `.simulate()`,
        `.girf()` and `.decision_rules()` (if order=2 or 3). The pruned
        solution's steady-state summaries are `.ergodic_mean()` (alias
        `.stochastic_steady_state()`), the unconditional mean;
        `.risky_steady_state()`, the zero-shock fixed point where only the
        risk term acts; and `.risk_decomposition()`, which splits the mean
        into the risk and curvature terms. The steady-state solver's ``info``
        is kept as ``LinearModel.steady_state_info`` (on ``.first_order`` of a
        pruned solution).

    Warns
    -----
    UserWarning
        The file contains statements this loader does not execute and that
        could change the model (host-language statements, misspelled keywords,
        unknown ``stoch_simul`` options), a block it does not use
        (``markov_switching``, ``hetagent_block``), assignments it cannot
        evaluate, an ``estimated_params``, ``estimated_params_init`` or
        ``estimated_params_bounds`` block it cannot read, or a
        ``steady_state_model`` block that does not solve the model.
        :func:`inspect_mod` reports the statements before loading.

    Raises
    ------
    FileNotFoundError
        ``path_or_text`` looks like a path but no such file exists.
    ModelError
        The equations use a name with no value, ``params`` names a parameter
        the file does not declare, or the ``shocks`` block sets a moment of a
        variable that is neither a shock nor an observable.
    BlanchardKahnError
        No unique stable solution (when ``strict``).
    """
    if command_mode not in {"legacy", "ordered"}:
        raise ValueError("command_mode must be 'legacy' or 'ordered'")
    ordered_report = None
    if command_mode == "ordered":
        from .inspection import inspect_mod
        from ._mod_execution import _require_supported
        ordered_report = inspect_mod(path_or_text, ordered=True)
        _require_supported(ordered_report, loading=True)
        # A first-order model exposes the adapter; individual commands request
        # their own higher-order solution through the existing numerical API.
        if order is None:
            order = 1
        elif order != 1:
            raise ValueError("Load ordered programs at order=1; set higher orders on stoch_simul commands")

    text_str = str(path_or_text)
    looks_like_path = isinstance(path_or_text, Path) or (
        "\n" not in text_str and ";" not in text_str
    )
    if looks_like_path:
        p = Path(path_or_text)
        if not p.is_file():
            raise FileNotFoundError(
                f"no .mod file at {p!s} (resolved from {Path.cwd()!s}); pass a path "
                "to an existing file or the .mod source text itself"
            )
        base_dir = p.parent
        text = p.read_text(encoding="utf-8")
    else:
        base_dir = Path.cwd()
        text = text_str

    if ordered_report is not None:
        text = getattr(ordered_report, "_expanded_source")

    parsed = parse_mod(text, base_dir=base_dir)

    # Merge parameters
    dag = parsed.get("_dag", getattr(parsed.get("equations"), "_dag", None))
    if dag is not None:
        dag.validate_overrides(params)
    merged_params = dict(parsed["params"])
    read_dag = parsed.get("_dag")
    if params:
        known = set(merged_params) | set(parsed.get("_declared_params", ()))
        _check_parameter_names(
            params, known | set(read_dag.parameters if read_dag is not None else ()), "load_mod",
        )
        merged_params.update(params)
        if shock_cov is None and read_dag is not None and not read_dag.calibrated_parameters:
            _warn_kept_shock_scale(read_dag, params, "load_mod")
    if read_dag is not None:
        _warn_unused_statements(read_dag, "load_mod", values=merged_params)
        _warn_constant_regime(read_dag, "load_mod")
        # The steady-state block assigns its own parameters below.
        _require_calibrated(read_dag, {**merged_params, **dict.fromkeys(read_dag.calibrated_parameters, 0.0)})
    else:
        no_value = sorted(set(parsed.get("_used_params", ())) - set(merged_params))
        if no_value:
            raise ModelError(
                f"The model equations use {', '.join(no_value)}, which the file does not declare "
                "as parameters with a value it can evaluate. Assign each in the file or pass it "
                "in params=."
            )

    # The file's steady_state_model / initval blocks are functions of the
    # parameters. With overrides they are re-run at the merged values, as
    # Dynare does at every parameter vector; the parse-time values belong to
    # the file's calibration and would fail the residual check (or mislead the
    # solver) at the new one.
    file_ss = parsed.get("steady_state")
    file_guess = parsed.get("guess")
    if params and dag is not None and dag.calibrated_parameters:
        from .model import _calibration_snapshot
        dag = _calibration_snapshot(dag, merged_params, shock_cov)
        merged_params = dag.parameter_values
        file_ss, file_guess = dag.steady_state, dag.guess
        parsed.update(histval=dag.histval_values, endval=dag.endval_values, shock_cov=dag.shock_cov,
                      measurement_error=dag.measurement_error)
    elif params:
        ss_at = parsed.get("_steady_state_at")
        if steady_state is None and file_ss is not None and ss_at is not None:
            file_ss = ss_at(merged_params)
        guess_at = parsed.get("_guess_at")
        if not guess and file_guess is not None and guess_at is not None:
            file_guess = guess_at(merged_params) or file_guess

    # Merge steady state: if steady_state_model block was provided (and no
    # explicit steady_state= override), verify whether the analytic steady state
    # solves the dynamic equations within tol; if not, fall back to using it as
    # the initial guess for the nonlinear root-finding / homotopy solver.
    compiled = parsed.get("_compiled", getattr(parsed.get("equations"), "_compiled", None))
    is_linear = parsed.get("is_linear", False)
    ss_fn = getattr(dag, "_steady_state_model_fn", parsed.get("_steady_state_model_fn"))

    final_ss = steady_state if steady_state is not None else file_ss
    final_guess = guess or file_guess
    rejected_ss: dict[str, Any] | None = None
    if (
        steady_state is None
        and file_ss is not None
        and (dag is None or len(dag.equations) == len(parsed["variables"]))
    ):
        variables_list = list(parsed["variables"])
        shocks_list = list(parsed["shocks"])
        e_zero = _Vec(shocks_list, np.zeros(len(shocks_list)), what="shock")
        par_vec = _Vec(
            list(merged_params.keys()), [float(v) for v in merged_params.values()], what="parameter",
        )

        def static_residual(values: np.ndarray) -> np.ndarray:
            y_cand = _Vec(variables_list, values, what="variable")
            return np.asarray(
                parsed["equations"](y_cand, y_cand, y_cand, e_zero, par_vec), dtype=float)

        res_cand: np.ndarray | None = None
        try:
            level = np.array([float(file_ss.get(v, 0.0)) for v in variables_list])
            with np.errstate(all="ignore"):
                res_cand = static_residual(level)
            off_by = res_cand
            if res_cand.shape == (len(variables_list),):
                res_cand = _steady_violation(static_residual, level, res_cand, tol)
        except Exception:
            res_cand = None
        if (
            res_cand is None
            or res_cand.shape != (len(variables_list),)
            or float(np.max(res_cand, initial=0.0)) > tol
        ):
            final_ss = None
            if not guess:
                final_guess = dict(file_ss)
            if res_cand is not None and res_cand.shape == (len(variables_list),):
                tags = dag.equation_tags if dag is not None else {}
                block = (dag.steady_state_model or {}) if dag is not None else file_ss
                rejected_ss = _warn_rejected_steady_state(
                    file_ss, res_cand,
                    [str(tags.get(i, {}).get("name", f"equation {i + 1}")) for i in range(len(res_cand))],
                    [v for v in variables_list if v not in block and not v.startswith("AUX_")],
                    absolute=off_by,
                )

    from_zero = final_ss is None and final_guess is None
    if from_zero:
        final_guess = {v: 0.0 for v in parsed["variables"]}

    # Determine effective order
    if order is None:
        eff_order = parsed.get("options", {}).get("order", 1)
    else:
        eff_order = int(order)

    # Determine effective shock_cov: None when the file declares nothing.
    eff_shock_cov = shock_cov
    if shock_cov is None and parsed.get("shock_cov_declared"):
        eff_shock_cov = parsed.get("shock_cov")

    # If the .mod file declares a Ramsey problem with fewer equations than
    # endogenous variables (omitting the policy rule), solve via ramsey_model.
    ramsey_res = None
    if (
        dag is not None
        and getattr(dag, "planner_objective", None) is not None
        and len(dag.equations) < len(dag.variables)
    ):
        ramsey_opts = dict(getattr(dag, "ramsey_policy_options", {}) or {})
        eff_beta = _planner_discount(ramsey_opts.get("planner_discount", 0.99), merged_params)
        eff_inst = ramsey_opts.get("instruments")
        dag_eff = dataclasses.replace(
            dag,
            parameter_values=merged_params,
            steady_state=final_ss if isinstance(final_ss, Mapping) else dag.steady_state,
            guess=file_guess,
            shock_cov=eff_shock_cov if eff_shock_cov is not None else dag.shock_cov,
        )
        ramsey_res = ramsey_model(
            dag_eff,
            objective=dag_eff.planner_objective,
            planner_discount=eff_beta,
            instruments=eff_inst,
            strict=strict,
            guess=guess if isinstance(guess, Mapping) else None,
        )
        model: Any = ramsey_res.augmented_model
    else:
        model = _searching_from_zero(from_zero and not is_linear, build_dynare)(
            parsed["equations"],
            variables=parsed["variables"],
            shocks=parsed["shocks"],
            params=merged_params,
            steady_state=final_ss,
            guess=final_guess,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            states=states,
            order=eff_order,
            shock_cov=eff_shock_cov,
            tol=tol,
            method=method,
            verify_derivatives=verify_derivatives,
            strict=strict,
            qz_criterium=qz_criterium,
            allow_singular=allow_singular,
        )

    # Carry the file's own declarations onto the solved model so
    # ``model.estimate(data)`` needs no second copy of them. LinearModel is a
    # frozen dataclass, so this is ``replace``, never assignment.
    estimation = parsed["estimated_params"] if dag is None else declared_estimation(dag, "load_mod")
    if isinstance(model, LinearModel):
        solved = model
        model = dataclasses.replace(
            model,
            _varobs=tuple(parsed["varobs"]) if parsed["varobs"] else None,
            _estimated_params=estimation,
            _mod_options=dict(parsed["options"]) if parsed["options"] else None,
            _measurement_error=parsed.get("measurement_error") or None,
        )
        # `replace` builds a new instance from the dataclass fields only; the
        # attributes build_dynare attached are carried over by hand.
        for attr in ("_qz_criterium", "_steady_state_info", "_allow_singular"):
            if hasattr(solved, attr):
                object.__setattr__(model, attr, getattr(solved, attr))
        if rejected_ss is not None:
            info = dict(getattr(model, "_steady_state_info", None) or {})
            object.__setattr__(
                model, "_steady_state_info", {**info, "rejected_steady_state_model": rejected_ss})
        if dag is not None:
            object.__setattr__(model, "_dag", dag)
        if compiled is not None:
            object.__setattr__(model, "_compiled", compiled)
        if ss_fn is not None:
            object.__setattr__(model, "_steady_state_model_fn", ss_fn)
        if ramsey_res is not None:
            object.__setattr__(model, "_ramsey_result", ramsey_res)
        object.__setattr__(model, "_is_linear", is_linear)
        if parsed.get("histval"):
            object.__setattr__(model, "_histval", parsed["histval"])
        if parsed.get("endval"):
            object.__setattr__(model, "_endval", parsed["endval"])
        if parsed.get("varexo_det"):
            object.__setattr__(model, "_varexo_det", parsed["varexo_det"])
        if parsed.get("det_shocks"):
            object.__setattr__(model, "_det_shocks", parsed["det_shocks"])
        if parsed.get("shock_groups"):
            object.__setattr__(model, "_shock_groups", parsed["shock_groups"])
        if parsed.get("named_shock_groups"):
            object.__setattr__(model, "_named_shock_groups", parsed["named_shock_groups"])
    elif isinstance(model, (PrunedDSGESolution, Order3PrunedSolution)):
        if dag is not None:
            object.__setattr__(model, "_dag", dag)
        if compiled is not None:
            object.__setattr__(model, "_compiled", compiled)
        if parsed.get("measurement_error"):
            object.__setattr__(model, "_measurement_error", dict(parsed["measurement_error"]))
        for part in (model, model.first_order):
            if part is not None:
                object.__setattr__(part, "_estimated_params", estimation)
        if ss_fn is not None:
            object.__setattr__(model, "_steady_state_model_fn", ss_fn)
            if getattr(model, "first_order", None) is not None:
                try:
                    object.__setattr__(model.first_order, "_steady_state_model_fn", ss_fn)
                except Exception:
                    pass
        object.__setattr__(model, "_is_linear", is_linear)
        if parsed.get("histval"):
            object.__setattr__(model, "_histval", parsed["histval"])
        if parsed.get("endval"):
            object.__setattr__(model, "_endval", parsed["endval"])
        if parsed.get("varexo_det"):
            object.__setattr__(model, "_varexo_det", parsed["varexo_det"])
        if parsed.get("det_shocks"):
            object.__setattr__(model, "_det_shocks", parsed["det_shocks"])

    first_order = getattr(model, "first_order", model)
    if getattr(dag, "calibrated_parameters", ()):
        object.__setattr__(first_order, "_dag", dag)
    object.__setattr__(first_order, "_shock_cov_overridden", shock_cov is not None)
    object.__setattr__(model, "_mod_source_text", text)
    object.__setattr__(model, "_mod_base_dir", str(base_dir))
    if ordered_report is not None:
        object.__setattr__(model, "_ordered_inspection", ordered_report)

    return model


# Backwards compatibility alias
load_dynare_mod = load_mod

# Module-level backwards-compatibility aliases to native LinearModel methods
# (puremacro/dsge/__init__.py imports _orig_stoch_simul and _linear_model_stoch_simul).
_linear_model_model_info = LinearModel.model_info
_linear_model_write_latex = LinearModel.write_latex_dynamic_model
_linear_model_solve_third_order = LinearModel.solve_third_order
_orig_solve = LinearModel.solve
_linear_model_solve = LinearModel.solve
_orig_stoch_simul = LinearModel.stoch_simul
_linear_model_stoch_simul = LinearModel.stoch_simul
_linear_model_perfect_foresight = LinearModel.perfect_foresight
_linear_model_simulate_surprise_shocks = LinearModel.simulate_surprise_shocks

from puremacro.dsge.perfect_foresight import (
    MCPResult,
    find_steady_state,
    simulate_surprise_shocks,
    solve_perfect_foresight,
)
from puremacro.dsge.pruning import PrunedSimulationResult

PrunedSimulationResult.__len__ = lambda self: len(self.states)  # type: ignore[method-assign,attr-defined]
PrunedSimulationResult.to_numpy = lambda self, *args, **kwargs: self.to_frame().to_numpy(*args, **kwargs)  # type: ignore[attr-defined]
PrunedSimulationResult.columns = property(lambda self: self.to_frame().columns)  # type: ignore[assignment]
PrunedSimulationResult.__getitem__ = lambda self, key: self.to_frame()[key]  # type: ignore[method-assign,attr-defined]
PrunedSimulationResult.__getattr__ = lambda self, name: getattr(self.to_frame(), name)  # type: ignore[attr-defined]


__all__ = [
    "build_dynare",
    "parse_mod",
    "load_mod",
    "load_dynare_mod",
    "solve_dynare_2nd_order",
    "solve_dynare_3rd_order",
    "DynareFeatureError",
    "DynareMacroError",
    "DynareParseError",
    "model_info",
    "write_latex_dynamic_model",
    "detect_linear_model",
    "find_steady_state",
    "MCPResult",
    "simulate_surprise_shocks",
    "solve_perfect_foresight",
    "SMCSampler",
    "SMCResult",
    "bootstrap_particle_filter",
    "smc_estimate",
    "ramsey_model",
    "RamseyResult",
    "detrend_bgp",
    "detrend_model",
]

import sys

if "puremacro.dsge" in sys.modules:
    _dsge_mod = sys.modules["puremacro.dsge"]
    setattr(_dsge_mod, "model_info", model_info)
    setattr(_dsge_mod, "write_latex_dynamic_model", write_latex_dynamic_model)
    setattr(_dsge_mod, "detect_linear_model", detect_linear_model)
    setattr(_dsge_mod, "DynareMacroError", DynareMacroError)
    setattr(_dsge_mod, "DynareParseError", DynareParseError)
    setattr(_dsge_mod, "find_steady_state", find_steady_state)
    setattr(_dsge_mod, "MCPResult", MCPResult)
    setattr(_dsge_mod, "simulate_surprise_shocks", simulate_surprise_shocks)
    setattr(_dsge_mod, "solve_perfect_foresight", solve_perfect_foresight)
    setattr(_dsge_mod, "SMCSampler", SMCSampler)
    setattr(_dsge_mod, "SMCResult", SMCResult)
    setattr(_dsge_mod, "bootstrap_particle_filter", bootstrap_particle_filter)
    setattr(_dsge_mod, "smc_estimate", smc_estimate)
    setattr(_dsge_mod, "ramsey_model", ramsey_model)
    setattr(_dsge_mod, "RamseyResult", RamseyResult)
    setattr(_dsge_mod, "detrend_bgp", detrend_bgp)
    setattr(_dsge_mod, "detrend_model", detrend_model)

