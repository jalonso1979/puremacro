"""Fair & Taylor (1983) Extended Path stochastic simulation for DSGE models.

Simulates non-linear dynamic macroeconomic models under rational expectations
without local perturbation or dynamic programming curse-of-dimensionality by
replacing future stochastic innovations with their conditional expectation
(u_{t+s}^e = 0 for s >= 1), solving the rolling forward deterministic boundary
problem over anticipation horizon T_H at each date t via the SuperLU sparse
stacked Newton-Raphson engine.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import numpy as np
import pandas as pd

from ._equations import _steady_state_adapter
from ._path_inputs import (
    align_shocks,
    align_vector,
    model_auxiliaries,
    normalize_mcp_bounds,
    resolve_mcp_equations,
    simulated_dates,
    unpaired_mcp_bounds,
    warn_if_not_at_rest,
)
from ._results import ExtendedPathResult
from .build import _Vec
from .perfect_foresight import (
    _NOTHING_TO_ENFORCE,
    _declared_exogenous,
    _mcp_from_tags,
    _mcp_tag_rows,
    _rolling_boundaries,
    _static_residual,
    _validate_linear_solver,
    solve_perfect_foresight,
)

__all__ = ["extended_path", "ExtendedPathResult"]


def extended_path(
    model_or_equations: Any,
    periods: int = 100,
    horizon: int = 100,
    *,
    shocks: np.ndarray | Sequence[Any] | None = None,
    sigma: float | Mapping[str, float] | np.ndarray | None = None,
    seed: int = 0,
    burn: int = 0,
    y_init: np.ndarray | Mapping[str, float] | None = None,
    y_ss: np.ndarray | Mapping[str, float] | None = None,
    tol: float = 1e-8,
    max_iter: int = 50,
    dampening: float = 1.0,
    order: int = 0,
    variable_names: Sequence[str] | None = None,
    shock_names: Sequence[str] | None = None,
    mcp: bool = False,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
    strict: bool = False,
    linear_solver: str = "direct",
    krylov_options: Mapping[str, Any] | None = None,
    reuse_preconditioner: bool = True,
    **kwargs,
) -> ExtendedPathResult:
    r"""Simulate non-linear DSGE model using Fair & Taylor (1983) extended path.

    At each simulation date :math:`t \in \{0, \dots, T-1\}`:
    1. Draw or supply contemporaneous innovation :math:`u_t`.
    2. Formulate the forward deterministic boundary problem over horizon :math:`T_H`,
       setting expected future innovations to zero: :math:`\mathbb{E}_t[u_{t+s}] = 0`
       for :math:`s \ge 1`, and terminal boundary :math:`y_{t+T_H|t} = y_{ss}`.
    3. Solve the stacked system via the selected stacked Newton engine in
       :func:`solve_perfect_foresight`.
    4. Extract contemporaneous endogenous state :math:`y_t = y_{t|t}`, advance
       historical state :math:`y_{t-1} \leftarrow y_t`, and warm-start date :math:`t+1`.

    Parameters
    ----------
    model_or_equations : LinearModel | ParsedModelDAG | Callable
        Solved DSGE model instance or callable residual function
        ``f(y_plus, y_curr, y_lag, shock) -> array_like``.
    periods : int, default 100
        Number of realized simulation periods to return (after ``burn``).
    horizon : int, default 100
        Forward anticipation horizon :math:`T_H` at each simulation date.
    shocks : np.ndarray | pd.DataFrame | Mapping[str, Sequence[float]], optional
        Pre-specified structural shock innovations of shape ``(periods, n_shocks)``
        or ``(periods + burn, n_shocks)``; row 0 is the first simulated date. If
        provided, random generation is bypassed. ``burn`` dates are discarded only
        when the path covers them. Rows after the last simulated date are ignored,
        with a warning when they are not zero. A DataFrame with text columns or a
        mapping is read by shock name, and unknown names raise. The paths of a
        mapping are completed with zeros: up to ``periods`` when none is longer,
        and otherwise up to ``periods + burn``.
    sigma : float | Mapping[str, float] | np.ndarray, optional
        Standard deviation(s) of structural shocks. Scalar applies to all shocks;
        a mapping sets them by shock name, with 0 for omitted shocks and an error for
        unknown names; a vector gives one per shock and a matrix is their covariance.
        Default: 1.0 or model's declared shock covariance.
    seed : int, default 0
        Seed for ``numpy.random.default_rng``.
    burn : int, default 0
        Number of discarded initial burn-in periods.
    y_init : np.ndarray | Mapping[str, float], optional
        Initial predetermined state vector :math:`y_{-1}` at :math:`t=0`.
        Defaults to ``y_ss`` when it is given, and otherwise to the model's steady state.
    y_ss : np.ndarray | Mapping[str, float], optional
        Terminal steady state vector :math:`y_{ss}`. If None, the model's steady
        state is used after checking it against the equations with every exogenous
        variable at zero; a model that only declares starting values is solved for
        it, and the call raises when no steady state is found. An exogenous
        variable with another level at rest, such as productivity equal to 1,
        warns, because every plan expects it to be zero after the current date. A residual function needs ``y_ss`` unless zero is
        its steady state. A vector passed here that is not a rest point at zero
        innovations warns (``check_terminal=False`` silences it).
    tol : float, default 1e-8
        Convergence tolerance for stacked Newton-Raphson residual infinity-norm.
    max_iter : int, default 50
        Maximum Newton-Raphson iterations allowed per simulation date.
    dampening : float, default 1.0
        Initial Newton step dampening factor in :math:`(0, 1]`.
    order : int, default 0
        Only 0 is available: the standard Fair-Taylor method, which sets future
        innovations to their mean of zero. Any other value raises
        ``NotImplementedError``; integration over future innovations (the
        stochastic extended path) is not implemented.
    variable_names : Sequence[str], optional
        Names of endogenous variables. Inferred from model when omitted.
    shock_names : Sequence[str], optional
        Names of structural shocks. Inferred from model when omitted.
    mcp : bool, default False
        Whether to enforce mixed complementarity conditions (e.g. ZLB): the
        ``[mcp='...']`` tags of the model, or ``mcp_bounds`` when given. Raises
        when there is nothing to enforce.
    mcp_bounds : Mapping[str | int, tuple[float | None, float | None]], optional
        Bounds for complementarity constraints. Each is paired with its equation
        as in :func:`solve_perfect_foresight`; pass ``mcp_equations`` to state it.
    strict : bool, default False
        If True, raises ``RuntimeError`` if the Newton solver fails to converge
        at any period. If False, marks ``converged=False`` and returns trajectory.
    linear_solver : {"direct", "krylov"}, default "direct"
        Perfect-foresight backend used at every rolling date. Terminal boundaries
        and shock expectations do not depend on it.
    krylov_options : mapping, optional
        Controls forwarded to :func:`solve_perfect_foresight`.
    reuse_preconditioner : bool, default True
        For the default Krylov preconditioner, reuse a factorization only when
        its numerical terminal Jacobian blocks and horizon are exactly equal.
        Explicit preconditioner/time_block options take precedence. Build/reuse
        counts and rolling solve diagnostics are retained in the result.
    **kwargs
        Additional keyword arguments forwarded to :func:`solve_perfect_foresight`.

    Returns
    -------
    ExtendedPathResult
        Container holding simulated trajectories, realized shocks, iteration counts,
        residual norms, and presentation export methods.
    """
    # 1. Parameter Validation
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order != 0:
        raise NotImplementedError(
            f"extended_path supports order=0 only, got {order!r}: future innovations are set to zero and are "
            "not integrated over. Use a second- or third-order perturbation when risk matters")
    _validate_linear_solver(linear_solver, krylov_options, mcp, mcp_bounds)
    periods = int(periods)
    horizon = int(horizon)
    burn = int(burn)
    max_iter = int(max_iter)
    tol = float(tol)

    if periods < 1:
        raise ValueError(f"periods must be at least 1, got {periods}")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    if burn < 0:
        raise ValueError(f"burn must be non-negative, got {burn}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter}")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be a positive finite number, got {tol}")

    # 2. Model & Names Resolution
    model = None
    if (
        hasattr(model_or_equations, "_dynare_equations")
        or hasattr(model_or_equations, "compile_equations")
        or hasattr(model_or_equations, "variables")
    ):
        model = model_or_equations

    if variable_names is not None:
        v_names = tuple(str(v) for v in variable_names)
    elif model is not None and hasattr(model, "variables") and model.variables:
        v_names = tuple(str(v) for v in model.variables)
    elif isinstance(y_ss, Mapping):
        v_names = tuple(str(k) for k in y_ss.keys())
    elif isinstance(y_init, Mapping):
        v_names = tuple(str(k) for k in y_init.keys())
    elif y_ss is not None:
        v_names = tuple(f"y_{i}" for i in range(len(np.asarray(y_ss).ravel())))
    elif y_init is not None:
        v_names = tuple(f"y_{i}" for i in range(len(np.asarray(y_init).ravel())))
    else:
        v_names = ()

    if shock_names is not None:
        s_names = tuple(str(s) for s in shock_names)
    elif model is not None and hasattr(model, "shocks") and model.shocks:
        s_names = tuple(str(s) for s in model.shocks)
    elif shocks is not None:
        sh_arr_tmp = np.asarray(shocks)
        n_s = sh_arr_tmp.shape[1] if sh_arr_tmp.ndim > 1 else 1
        s_names = tuple(f"e_{i+1}" for i in range(n_s))
    else:
        s_names = ("e_1",)

    n_shocks = len(s_names)
    y_ss_arr: np.ndarray | None = None
    check_terminal = bool(kwargs.pop("check_terminal", True))

    # 3. Pre-Compile Equations Function (one-time compilation)
    if model is not None and hasattr(model, "compile_equations") and hasattr(model, "variables"):
        compiled_raw = model.compile_equations()
        evaluate_model = _steady_state_adapter(compiled_raw)
        p_dict = dict(getattr(model, "parameter_values", {}) or getattr(model, "_params", {}) or {})
        p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), what="parameter")
        v_list = list(v_names)
        s_list = list(s_names)

        def precompiled_eq_ast(yp, yc, yl, eps):
            yp_v = _Vec(v_list, yp, what="variable")
            yc_v = _Vec(v_list, yc, what="variable")
            yl_v = _Vec(v_list, yl, what="variable")
            eps_v = _Vec(s_list, np.atleast_1d(eps), what="shock")
            ss_v = _Vec(v_list, y_ss_arr, what="variable") if y_ss_arr is not None else None
            return evaluate_model(yp_v, yc_v, yl_v, eps_v, p_vec, steady_state=ss_v)

        eq_fn = precompiled_eq_ast

    elif model is not None and getattr(model, "_dynare_equations", None) is not None:
        dyn_eqs = model._dynare_equations
        evaluate_model = _steady_state_adapter(dyn_eqs)
        p_dict = dict(getattr(model, "_params", {}) or {})
        p_vec = _Vec(list(p_dict.keys()), list(p_dict.values()), what="parameter")
        v_list = list(v_names)
        s_list = list(s_names)

        def precompiled_eq_dyn(yp, yc, yl, eps):
            yp_v = _Vec(v_list, yp, what="variable")
            yc_v = _Vec(v_list, yc, what="variable")
            yl_v = _Vec(v_list, yl, what="variable")
            eps_v = _Vec(s_list, np.atleast_1d(eps), what="shock")
            ss_v = _Vec(v_list, y_ss_arr, what="variable") if y_ss_arr is not None else None
            return evaluate_model(yp_v, yc_v, yl_v, eps_v, p_vec, steady_state=ss_v)

        eq_fn = precompiled_eq_dyn

    elif model is not None and getattr(model, "_A_plus", None) is not None:
        A_plus = model._A_plus
        A_0 = model._A_0
        A_minus = model._A_minus
        B_u = model._B_u

        def precompiled_eq_linear(yp, yc, yl, eps):
            eps_arr = np.atleast_1d(eps)
            return A_plus @ yp + A_0 @ yc + A_minus @ yl + B_u @ eps_arr

        eq_fn = precompiled_eq_linear

    elif callable(model_or_equations):
        evaluate_callable = _steady_state_adapter(model_or_equations)

        def precompiled_eq_callable(yp, yc, yl, eps):
            return evaluate_callable(yp, yc, yl, eps, steady_state=y_ss_arr)

        eq_fn = precompiled_eq_callable
    else:
        raise ValueError("model_or_equations must be a DSGE model or callable residual function")

    # 4. Steady State & Log-Linear Resolution
    zero_shocks = np.zeros(n_shocks, dtype=float)
    default_init: np.ndarray | None = None
    if y_ss is not None:
        y_ss_arr = align_vector(y_ss, v_names or None, "y_ss", model_auxiliaries(model))
    elif model is not None:
        def linear_residual(values: np.ndarray) -> np.ndarray:
            return np.asarray(eq_fn(values, values, values, zero_shocks), dtype=float)

        nonlinear = getattr(model, "_dynare_equations", None) is not None or hasattr(model, "compile_equations")
        default_init, y_ss_arr = _rolling_boundaries(
            model, v_names, zero_shocks,
            lambda exogenous: _static_residual(model, v_names, exogenous) if nonlinear else linear_residual,
            remedy="extended_path expects each exogenous variable at zero after the current date; write one with "
                   "another level at rest as a parameter plus an innovation.")
    else:
        y_ss_arr = np.zeros(len(v_names) if v_names else 1, dtype=float)
        with np.errstate(all="ignore"):
            gap = np.max(np.abs(np.asarray(eq_fn(y_ss_arr, y_ss_arr, y_ss_arr, zero_shocks), dtype=float)))
        if not gap <= 1e-6:
            raise ValueError("extended_path needs y_ss for this residual function: zero is not a steady state "
                             f"(static residual {gap:.3g})")

    n_vars = len(y_ss_arr)
    if not v_names:
        v_names = tuple(f"y_{i}" for i in range(n_vars))

    # 5. Initial State Resolution
    if y_init is not None:
        if isinstance(y_init, Mapping):
            # Variables left out of a mapping start at their steady state.
            given = align_vector({**dict(zip(v_names, y_ss_arr)), **y_init}, v_names, "y_init")
            # The auxiliary of a longer lead or lag follows its variable.
            for name, info in model_auxiliaries(model).items():
                root = str(info.get("root"))
                if info.get("kind") in ("lag", "lead") and name not in y_init and root in y_init:
                    given[v_names.index(name)] = float(y_init[root])
            y_init_arr = given
        else:
            y_init_arr = align_vector(y_init, v_names, "y_init", model_auxiliaries(model))
        if len(y_init_arr) != n_vars:
            raise ValueError(f"y_init dimension ({len(y_init_arr)}) does not match n_vars ({n_vars})")
    else:
        y_init_arr = y_ss_arr.copy() if default_init is None else default_init

    # 6. Exogenous Shocks Resolution
    if shocks is not None:
        named = s_names if shock_names is not None or model is not None else None
        shocks_in = align_shocks(shocks, named, "shocks", dates=simulated_dates(shocks, periods, burn),
                                 reference=_declared_exogenous(model, None))
        if shocks_in.ndim == 1:
            if n_shocks == 1:
                shocks_in = shocks_in.reshape(-1, 1)
            elif len(shocks_in) == n_shocks:
                shocks_in = shocks_in.reshape(1, n_shocks)
            else:
                shocks_in = shocks_in.reshape(-1, 1)

        if shocks_in.shape[1] != n_shocks:
            raise ValueError(
                f"shocks column dimension ({shocks_in.shape[1]}) does not match "
                f"model shock dimension ({n_shocks})"
            )

        if shocks_in.shape[0] == periods + burn:
            total_periods = periods + burn
            actual_burn = burn
        elif shocks_in.shape[0] == periods:
            total_periods = periods
            actual_burn = 0
        elif shocks_in.shape[0] > periods + burn:
            # Future innovations are never expected, so later rows cannot move
            # the dates returned here.
            total_periods = periods + burn
            actual_burn = burn
            if np.any(shocks_in[total_periods:] != 0.0):
                warnings.warn(
                    f"shocks has {shocks_in.shape[0]} rows for {total_periods} simulated dates: rows "
                    f"{total_periods} to {shocks_in.shape[0] - 1} are ignored. Raise periods to include them.",
                    UserWarning, stacklevel=2)
            shocks_in = shocks_in[:total_periods]
        elif shocks_in.shape[0] > periods:
            raise ValueError(
                f"shocks has {shocks_in.shape[0]} rows, but periods={periods} and burn={burn} need "
                f"{periods} rows (no burn-in) or {periods + burn} rows")
        else:
            raise ValueError(
                f"shocks row count ({shocks_in.shape[0]}) is less than periods ({periods})"
            )
        all_shocks = shocks_in
    else:
        total_periods = periods + burn
        actual_burn = burn
        rng = np.random.default_rng(seed)

        if isinstance(sigma, (int, float, np.number)) and sigma == 0:
            all_shocks = np.zeros((total_periods, n_shocks), dtype=float)
        elif sigma is None:
            if (
                model is not None and n_shocks and getattr(model, "timing", None) != "klein"
                and getattr(model, "_shock_cov", None) is None
                and getattr(model, "shock_cov", None) is None
            ):
                from .build import _warn_undeclared_variance

                _warn_undeclared_variance("extended_path()", list(s_names), stacklevel=3)
            if model is not None and hasattr(model, "_shock_cov") and model._shock_cov is not None:
                cov = model._shock_covariance(None) if hasattr(model, "_shock_covariance") else model._shock_cov
                all_shocks = (
                    rng.multivariate_normal(np.zeros(n_shocks), cov, size=total_periods, method="cholesky")
                    if n_shocks
                    else np.zeros((total_periods, 0))
                )
            elif model is not None and hasattr(model, "_shock_sd"):
                sd = model._shock_sd(None, missing=1.0)
                all_shocks = rng.standard_normal((total_periods, n_shocks)) * sd
            else:
                all_shocks = rng.standard_normal((total_periods, n_shocks))
        elif isinstance(sigma, (int, float, np.floating)):
            all_shocks = rng.standard_normal((total_periods, n_shocks)) * float(sigma)
        elif isinstance(sigma, Mapping):
            unknown = [str(name) for name in sigma if name not in s_names]
            if unknown:
                raise ValueError(f"sigma names {unknown}, which the model does not declare; "
                                 f"declared shocks: {list(s_names)}")
            sd = np.array([float(sigma.get(s, 0.0)) for s in s_names], dtype=float)
            all_shocks = rng.standard_normal((total_periods, n_shocks)) * sd
        elif isinstance(sigma, np.ndarray):
            if sigma.ndim == 1:
                all_shocks = rng.standard_normal((total_periods, n_shocks)) * sigma
            elif sigma.ndim == 2:
                all_shocks = rng.multivariate_normal(np.zeros(n_shocks), sigma, size=total_periods, method="cholesky")
            else:
                raise ValueError(f"Invalid sigma shape: {sigma.shape}")
        else:
            all_shocks = rng.standard_normal((total_periods, n_shocks))

    # 7. Rolling Stacked Newton Simulation Loop
    realized_path = np.zeros((total_periods, n_vars), dtype=float)
    iterations_list: list[int] = []
    max_res_norm = 0.0
    max_term_err = 0.0
    overall_converged = True

    current_state = y_init_arr.copy()
    warm_guess = np.tile(y_ss_arr, (horizon, 1))

    kwargs_pf = kwargs.copy()
    user_y_end = kwargs_pf.pop("y_end", None)
    mcp_equations = kwargs_pf.pop("mcp_equations", None)
    is_mcp = bool(mcp or mcp_bounds)
    if mcp and mcp_bounds is None:
        mcp_bounds, tag_equations = _mcp_from_tags(model) if model is not None else ({}, {})
        mcp_equations = tag_equations if mcp_equations is None else mcp_equations
    if mcp and not mcp_bounds:
        raise ValueError(_NOTHING_TO_ENFORCE)
    if mcp_bounds:
        # The rolling solves see a bare residual function, so tags and equation
        # texts are used here.
        mcp_bounds = normalize_mcp_bounds(mcp_bounds)
        if unpaired_mcp_bounds(mcp_bounds, mcp_equations):
            mcp_equations = resolve_mcp_equations(
                model, eq_fn, v_names, y_ss_arr, zero_shocks, mcp_bounds,
                tagged=_mcp_tag_rows(model), stated=mcp_equations, start=y_init_arr)
    if check_terminal and y_ss is not None and user_y_end is None and not is_mcp:
        warn_if_not_at_rest(eq_fn, y_ss_arr, np.zeros((2, n_shocks)), v_names, label="y_ss",
                            hint="Omit y_ss to use the model's own steady state, or pass model.steady(). ")
    if kwargs_pf.get("jacobian_fn") is None and kwargs_pf.get("method", "auto") in ("auto", "analytic"):
        dag = getattr(model, "_dag", model)
        if dag is not None and hasattr(dag, "equations") and tuple(dag.variables) == tuple(v_names):
            from ._transition_derivatives import TrajectoryJacobian
            trajectory_jacobian = TrajectoryJacobian(dag, dict(p_dict), y_ss_arr)
            kwargs_pf["jacobian_fn"] = trajectory_jacobian.blocks
    from .transitions import _SteadyPreconditionerCache
    cache = _SteadyPreconditionerCache()
    rolling_diagnostics = []
    reuse_active = bool(reuse_preconditioner and linear_solver == "krylov"
                        and "preconditioner" not in (krylov_options or {})
                        and "time_block" not in (krylov_options or {}))

    companion_m = None
    if (
        user_y_end is None
        and model is not None
        and hasattr(model, "solution")
        and hasattr(model, "_reported_loadings")
        and np.allclose(y_ss_arr, 0.0)
    ):
        try:
            G_ep = model.solution.G
            N_ep = model.solution.N
            Mx_ep, Mu_ep = model._reported_loadings()
            order_vars_ep = list(model.states) + list(model.controls)
            v_idx_ep = [order_vars_ep.index(v) for v in model.variables]
            if y_init is not None:
                x_ep = np.array([y_init_arr[list(model.variables).index(s)] for s in model.states], dtype=float)
            else:
                x_ep = np.zeros(model.n_states, dtype=float)
            companion_m = (G_ep, N_ep, Mx_ep, v_idx_ep)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            companion_m = None

    for t in range(total_periods):
        u_t = all_shocks[t]
        forward_exo = np.zeros((horizon, n_shocks), dtype=float)
        forward_exo[0] = u_t

        if user_y_end is not None:
            y_end_t = user_y_end
        elif companion_m is not None:
            try:
                G_ep, N_ep, Mx_ep, v_idx_ep = companion_m
                x_ep_next = G_ep @ x_ep + N_ep @ u_t
                if horizon > 1:
                    x_term = np.linalg.matrix_power(G_ep, horizon - 1) @ x_ep_next
                else:
                    x_term = x_ep_next
                y_end_t = (Mx_ep @ x_term)[v_idx_ep]
                x_ep = x_ep_next
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                y_end_t = None
        else:
            y_end_t = None

        rolling_krylov_options = krylov_options
        if reuse_active:
            from .stacked_newton import StackedProblem
            cache_problem = StackedProblem(
                eq_fn, current_state, y_ss_arr if y_end_t is None else y_end_t, forward_exo,
                blocks_fn=kwargs_pf.get("jacobian_fn"),
                jvp_method="complex" if kwargs_pf.get("method") == "complex" else "central",
            )
            def cached_preconditioner(path, problem=cache_problem):
                return cache.get(problem)
            rolling_krylov_options = dict(krylov_options or {}, preconditioner=cached_preconditioner)

        def solve_date(start: np.ndarray | None, state=current_state, exogenous=forward_exo,
                       y_end=y_end_t, options=rolling_krylov_options):
            return solve_perfect_foresight(
                model_or_equations=None,
                y_init=state,
                y_ss=y_ss_arr,
                y_end=y_end,
                exogenous_path=exogenous,
                periods=horizon,
                initial_path=start,
                tol=tol,
                max_iter=max_iter,
                dampening=dampening,
                mcp=mcp,
                mcp_bounds=mcp_bounds,
                mcp_equations=mcp_equations,
                variable_names=v_names,
                equations_fn=eq_fn,
                linear_solver=linear_solver,
                krylov_options=options,
                check_terminal=False,
                **kwargs_pf,
            )

        if is_mcp:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                res_t = solve_date(warm_guess)
            if not res_t.converged:
                res_t = solve_date(None)
        else:
            res_t = solve_date(warm_guess)
        rolling_diagnostics.append(dict(getattr(res_t, "solver_diagnostics", {})))

        y_t = res_t.path.iloc[0].to_numpy()
        realized_path[t] = y_t
        current_state = y_t.copy()

        # Warm-start next step by shifting solved path forward by 1 period
        if horizon > 1:
            warm_guess = np.empty((horizon, n_vars), dtype=float)
            warm_guess[:-1] = res_t.path.to_numpy()[1:]
            warm_guess[-1] = y_ss_arr
        else:
            warm_guess = np.tile(y_ss_arr, (1, 1))

        iter_t = int(res_t.iterations)
        iterations_list.append(iter_t)
        max_res_norm = max(max_res_norm, float(res_t.residual_norm))

        # Terminal boundary error of the stacked system at horizon T_H
        lead_val = y_end_t if y_end_t is not None else y_ss_arr
        if horizon > 1:
            yl_bnd = res_t.path.iloc[-2].to_numpy()
            yc_bnd = res_t.path.iloc[-1].to_numpy()
            bnd_res = float(np.max(np.abs(eq_fn(lead_val, yc_bnd, yl_bnd, np.zeros(n_shocks)))))
        else:
            bnd_res = float(np.max(np.abs(eq_fn(lead_val, res_t.path.iloc[0].to_numpy(), current_state, u_t))))
        max_term_err = max(max_term_err, bnd_res)

        if not res_t.converged:
            overall_converged = False
            if strict:
                raise RuntimeError(
                    f"Extended path solver failed to converge at period {t+1} "
                    f"(iterations={iter_t}, residual_norm={res_t.residual_norm:.4e})"
                )

    # 8. Post-Burn Slicing & Result Formulation
    path_out = realized_path[actual_burn : actual_burn + periods]
    shocks_out = all_shocks[actual_burn : actual_burn + periods]
    iterations_out = iterations_list[actual_burn : actual_burn + periods]

    path_df = pd.DataFrame(
        path_out,
        index=pd.RangeIndex(1, periods + 1, name="t"),
        columns=list(v_names),
    )
    shocks_df = pd.DataFrame(
        shocks_out,
        index=pd.RangeIndex(1, periods + 1, name="t"),
        columns=list(s_names),
    )

    return ExtendedPathResult(
        path=path_df,
        shocks=shocks_df,
        converged=overall_converged,
        iterations=iterations_out,
        residual_norm=max_res_norm,
        terminal_error=max_term_err,
        variable_names=v_names,
        shock_names=s_names,
        horizon=horizon,
        solver_diagnostics={"linear_solver": linear_solver, "preconditioner_reuse": reuse_active,
                            "preconditioner_builds": cache.builds, "preconditioner_reuses": cache.reuses,
                            "rolling_solves": tuple(rolling_diagnostics)},
    )
