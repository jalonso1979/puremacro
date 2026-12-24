"""Optimal Simple Rules (OSR) and Policy Regimes (Discretion & Commitment).

This module implements:
1. ``osr()``: Optimal Simple Rules minimizing a quadratic variance loss
   L(gamma) = sum_i w_i Var(y_i; gamma) subject to Blanchard-Kahn determinacy,
   with a continuous numerical penalty surface when determinacy fails.
2. ``discretionary_policy()``: Markov-perfect time-consistent discretionary
   policy equilibrium using Dennis (2007) policy function iteration.
3. ``lq_commitment()``: Linear-quadratic optimal commitment policy, augmenting
   the first-order system with forward-looking Lagrange multipliers and solving
   via Klein QZ. The solved law of motion is the timeless-perspective rule;
   impulse responses and the conditional loss start from the steady state with
   lambda_{-1} = 0, where the Ramsey plan chosen at t0 and the timeless rule
   coincide, and the unconditional loss averages over the stationary
   distribution of (z_t, lambda_t).

References
----------
Jensen, C., and McCallum, B. T. (2002). The non-optimality of proposed monetary
    policy rules under timeless-perspective commitment. Economics Letters,
    77(2), 163-168 (NBER Working Paper 8882).
Sauer, S. (2010). Discretion rather than rules? When is discretionary
    policymaking better than the timeless perspective? International Journal of
    Central Banking, 6(2), 1-29.
"""
from __future__ import annotations

import dataclasses
import re
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize

from puremacro.dsge.klein import BlanchardKahnError, KleinSolution, klein_solve
from puremacro.dsge.dynare import _solve_lead_lag_system
from puremacro.dsge._moments import _lyapunov_series, _state_covariance, first_order_moments
from puremacro.dsge._policy_rule import identify_policy_equations
from puremacro.dsge._ramsey_system import REPEATED_UNIT_ROOT_SPREAD, repeated_unit_root_threshold
from puremacro.dsge._results import OSRResult, PolicyResult, DiscretionaryPolicyResult
from puremacro.dsge.build import LinearModel, ModelError, _refuse_computed_parameters

__all__ = ["osr", "discretionary_policy", "lq_commitment", "optimal_policy"]


# ==============================================================================
# Helper: Re-solving LinearModel with Perturbed Parameters
# ==============================================================================

def _solve_with_params(model: LinearModel, new_params: dict[str, float]) -> LinearModel:
    """Re-solve model with updated parameters, preserving declarations.

    ``build_dynare`` / ``load_mod`` models go through
    :func:`puremacro.dsge.dynare._resolve_dynare_model`: the steady state is
    re-evaluated (``steady_state_model``) or re-solved when the parameters
    move it, the declared shock covariance is kept, and the predetermined set
    includes every lagged variable, so a lag calibrated to 0 is not lost when
    a rule parameter makes it live. ``build`` models go through
    :func:`puremacro.dsge.build._resolve_build_model`, which keeps the
    model's linearisation. Both return ``strict=False`` solutions: an
    indeterminate rule is flagged in ``solution.eu`` for the caller's penalty.
    """
    if getattr(model, "_dynare_equations", None) is not None:
        from puremacro.dsge.dynare import _resolve_dynare_model

        m_new = _resolve_dynare_model(model, new_params, strict=False)
    elif getattr(model, "_equations", None) is not None:
        from puremacro.dsge.build import _resolve_build_model

        m_new = _resolve_build_model(model, new_params, strict=False)
    else:
        raise ValueError(
            "Model carries neither _dynare_equations nor _equations; cannot re-solve parameters."
        )

    # Preserve metadata annotations if present
    replacements = {}
    for attr in ("_varobs", "_estimated_params", "_mod_options", "_equation_tags"):
        val = getattr(model, attr, None)
        if val is not None:
            replacements[attr] = val
    if replacements:
        # `replace` keeps only dataclass fields; carry the attributes the
        # builders attach by hand.
        attached = {
            a: getattr(m_new, a)
            for a in ("_dag", "_compiled", "_is_linear", "_qz_criterium",
                      "_steady_state_info", "_linearize", "_resolve_states_cache",
                      "_allow_singular")
            if hasattr(m_new, a)
        }
        m_new = dataclasses.replace(m_new, **replacements)
        for a, v in attached.items():
            object.__setattr__(m_new, a, v)

    return m_new


# ==============================================================================
# Helper: Second moments when part of the model has a unit root
# ==============================================================================

# Roots at least this close to the unit circle are treated as non-stationary when
# the stationary part of a model is separated from the rest (the threshold that
# LinearModel.theoretical_moments() applies to the whole model).
_NONSTATIONARY_ROOT = 1.0 - 1e-7

def _split_stationary(G: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separate x_{t+1} = G x_t + v_t into a stationary part a and the rest b, x = Z_1 a + U b.

    Returns (T_11, Z_1, U, to_a, to_b): a = to_a x follows a_{t+1} = T_11 a_t + to_a v_t,
    b = to_b x carries the roots on or outside the unit circle, and U spans their
    invariant subspace, so that whatever does not load on U is stationary.
    """
    moduli = np.abs(np.linalg.eigvals(G))
    repeated = np.count_nonzero(np.abs(moduli - 1.0) < REPEATED_UNIT_ROOT_SPREAD) > 1
    limit = 1.0 - REPEATED_UNIT_ROOT_SPREAD if repeated else _NONSTATIONARY_ROOT
    T, Z, k = scipy.linalg.schur(G, output="real", sort=lambda re, im: np.hypot(re, im) < limit)
    Y = scipy.linalg.solve_sylvester(T[:k, :k], -T[k:, k:], -T[:k, k:]) if k else np.zeros((0, G.shape[0]))
    to_b = Z[:, k:].T
    return T[:k, :k], Z[:, :k], Z[:, :k] @ Y + Z[:, k:], Z[:, :k].T - Y @ to_b, to_b


def _loads_on(M: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Rows of M that depend on the directions in the columns of U."""
    if U.shape[1] == 0:
        return np.zeros(M.shape[0], dtype=bool)
    loading = np.max(np.abs(M @ (U / np.linalg.norm(U, axis=0))), axis=1)
    return loading > 1e-9 * np.maximum(1.0, np.max(np.abs(M), axis=1, initial=0.0))


def _stationary_covariance(
    G: np.ndarray, N: np.ndarray, M_x: np.ndarray, M_u: np.ndarray, sigma_u: np.ndarray
) -> np.ndarray:
    """Covariance of v_t = M_x x_t + M_u u_t with x_{t+1} = G x_t + N u_t, NaN where it does not exist.

    With every root of G inside the unit circle this is the usual Lyapunov
    solution. Otherwise only the stationary part of x is used: elements of v that
    do not load on the rest (inflation, say, in a model that also tracks the price
    level) have an ordinary variance.
    """
    G, N = np.asarray(G, dtype=float), np.asarray(N, dtype=float)
    M_x, M_u = np.asarray(M_x, dtype=float), np.asarray(M_u, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    if _spectral_radius(G) < _NONSTATIONARY_ROOT:
        return first_order_moments(G, N, M_x, M_u, sigma_u, 0)[1]

    T_11, Z_1, U, to_a, to_b = _split_stationary(G)
    cov = first_order_moments(T_11, to_a @ N, M_x @ Z_1, M_u, sigma_u, 0)[1]
    if np.any(np.abs(to_b @ N @ sigma_u) > 1e-12 * max(1.0, float(np.max(np.abs(N), initial=0.0)))):
        loads = _loads_on(M_x, U)
        cov[loads, :] = np.nan
        cov[:, loads] = np.nan
    return cov


def _model_variances(model: LinearModel) -> dict[str, float]:
    """Unconditional variance of each variable, NaN for those that follow a unit root."""
    M_x, M_u = model._reported_loadings()
    cov = _stationary_covariance(model.solution.G, model.solution.N, M_x, M_u, model._shock_covariance(None))
    return dict(zip([*model.states, *model.controls], (float(v) for v in np.diag(cov))))


# ==============================================================================
# 1. Optimal Simple Rules (OSR)
# ==============================================================================

def _target_variances(model: LinearModel, targets: Sequence[str]) -> dict[str, float]:
    try:
        cov = model.theoretical_moments().covariance
    except ValueError:
        # Some variable has a unit root; the targets may still be stationary.
        if _spectral_radius(model.solution.G) < _NONSTATIONARY_ROOT:
            raise
        variances = _model_variances(model)
        return {v: variances[v] for v in targets}
    return {v: float(cov.loc[v, v]) for v in targets}


def _format_params(params: Mapping[str, float]) -> str:
    return ", ".join(f"{k} = {v:.6g}" for k, v in params.items())


def osr(
    model: LinearModel,
    rule_params: Sequence[str] | str,
    weights: Mapping[str, float],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    target_vars: Sequence[str] | None = None,
    optimizer: str = "Nelder-Mead",
    maxiter: int = 1000,
    penalty: float = 1e6,
    xatol: float = 1e-8,
    fatol: float | None = None,
    options: Mapping[str, Any] | None = None,
) -> OSRResult:
    """Optimize policy rule parameters against theoretical variance loss.

    Minimizes the quadratic variance loss:
        L(gamma) = sum_{i in targets} w_i * Var(y_i; gamma)
    subject to Blanchard-Kahn saddle-path determinacy. Var is the unconditional
    (stationary) variance of the first-order solution, in the model's units
    (squared deviations from steady state; the shock covariance is the
    model's). When determinacy fails or an evaluation error occurs, returns a
    continuous quadratic penalty:
        L_penalty(gamma) = 10^8 + 10^4 * ||gamma - gamma_0||^2
    preventing simplex collapse and allowing gradient-free optimizers
    (Nelder-Mead, Powell) to contract cleanly away from unstable regions.

    Achievable accuracy. The loss is quadratic at its minimum,
    L(gamma) ~ L* (1 + c/2 * ((gamma - gamma*)/gamma*)^2) with normalised
    curvature c = gamma*^2 L''(gamma*) / L*, so a search that only compares loss
    values locates the minimizing coefficients, and the allocation they imply,
    to a relative error of about sqrt(2 eps / c), where eps is the relative
    precision of the loss (at best machine epsilon, 2.2e-16). For a well-scaled
    problem (c of order one) this is roughly 1e-8, whatever the tolerances; a
    flat or badly scaled loss is located less precisely: for the targeting
    rule x = -phi*pi under the Phillips curve pi = beta*pi(+1) + kappa*x + u
    with AR(1) cost push, where phi* = kappa / (alpha (1 - beta rho)) = 500
    and c = 0.02, osr stops at a relative error of 1e-7 under both the new and
    the old tolerances. The loss itself is then accurate to about 1e-15 relative.
    With the default Nelder-Mead tolerances (``xatol=1e-8``, ``fatol`` scaled
    to 1e-12 of the initial loss), at 25 random calibrations of the Clarida,
    Gali and Gertler (1999) economy with the rule
    ``i = g/phi + phi_pi*pi + phi_x*x`` (bounds phi_pi in [1, 10],
    phi_x in [0, 10]), the implied output-gap response to a cost-push shock
    matches the closed-form optimal simple rule with a relative error of
    9e-9 (median) and 7e-8 (worst), and the loss to within 4e-15. SciPy's own
    Nelder-Mead defaults (xatol = fatol = 1e-4, used before this option
    existed) left errors up to 2.7e-5 when the optimum lies on a bound,
    for about 1.8 times fewer loss evaluations. When the optimum is a ridge
    (a continuum of rules implementing the same allocation), the allocation
    is determined to this accuracy but the coefficients are not: the
    returned point is one point of the ridge.

    Parameters
    ----------
    model : LinearModel
        The solved linear DSGE model.
    rule_params : Sequence[str] or str
        Names of policy rule parameters to optimize (e.g. ["phi_pi", "phi_y"]).
    weights : Mapping[str, float]
        Weights on target variable variances (e.g. {"pi": 1.0, "y": 0.5}).
    bounds : Mapping[str, tuple[float, float]], optional
        Lower and upper bounds per rule parameter: {param: (low, high)}.
    target_vars : Sequence[str], optional
        Target variable names. Defaults to keys of weights.
    optimizer : str, default "Nelder-Mead"
        Optimization algorithm supported by scipy.optimize.minimize ("Nelder-Mead", "Powell").
    maxiter : int, default 1000
        Maximum optimizer iterations.
    penalty : float, default 1e6
        Unused; kept for backward compatibility. It used to be stored as
        ``loss_initial`` when the baseline moments could not be evaluated,
        which is now NaN with a RuntimeWarning. The penalty surface above does
        not depend on it.
    xatol : float, default 1e-8
        Nelder-Mead only: absolute tolerance on the rule coefficients (the
        largest distance of the simplex vertices from the best vertex), in the
        coefficients' own units. Being absolute, it should scale with the
        coefficients: about 1e-8 times their magnitude. Much smaller values fall
        under the precision floor described above and mostly add evaluations;
        for coefficients much smaller than one, 1e-8 is a loose relative
        tolerance and a smaller value is needed.
    fatol : float, optional
        Nelder-Mead only: absolute tolerance on the spread of the loss across
        the simplex. Default ``1e-12 * max(1, |initial loss|)`` when the
        initial loss is finite, else 1e-12. Nelder-Mead stops when both
        ``xatol`` and ``fatol`` are met.
    options : Mapping[str, Any], optional
        Passed to ``scipy.optimize.minimize(options=...)`` and applied last, so
        it overrides ``maxiter``, ``xatol`` and ``fatol``; use it to set the
        tolerances of other optimizers (e.g. ``{"xtol": ..., "ftol": ...}``
        for Powell).

    Returns
    -------
    OSRResult
        Frozen dataclass containing optimal coefficients, initial and optimal loss,
        variance breakdown table, and standard presentation methods.
        ``converged`` is the optimizer's own success flag, except that it is
        False when the loss has no finite minimiser (see Warns). When a search
        runs out of iterations it is False and ``message`` is the optimizer's
        own; raise ``maxiter``.

    Warns
    -----
    RuntimeWarning
        When the baseline loss at the initial coefficients cannot be computed
        (``loss_initial`` is NaN), or when re-solving the model at the returned
        coefficients fails or gives an indeterminate rule (``loss_opt`` is NaN
        and ``optimal_model`` is None), or when the loss does not rise however far
        the coefficients move from their initial values, so that the best rule is
        a limit and no finite coefficients attain it. The optimizer's own objective value is
        never reported as the loss, because it may be the penalty. The
        ``variance_reduction_pct`` column is NaN wherever a variance is missing
        or the initial variance is zero.
    """
    if isinstance(rule_params, str):
        rule_params = [rule_params]
    rule_params = list(rule_params)

    weights_dict = {str(k): float(v) for k, v in weights.items()}
    if target_vars is None:
        targets = list(weights_dict.keys())
    else:
        targets = list(target_vars)

    # Initial parameter vector
    model_params = getattr(model, "_params", None)
    if model_params is None:
        raise ValueError("Model has no stored parameters in _params; cannot optimize rule parameters.")

    missing_params = [p for p in rule_params if p not in model_params]
    if missing_params:
        raise ValueError(f"Rule parameters {missing_params} not found in model._params.")
    _refuse_computed_parameters(model, rule_params)

    unknown = [v for v in dict.fromkeys([*weights_dict, *targets]) if v not in model.variables]
    if unknown:
        raise ValueError(
            f"loss variable(s) {unknown} are not in the model. Model variables: {list(model.variables)}."
        )

    gamma_0 = np.array([float(model_params[p]) for p in rule_params], dtype=float)

    # Evaluate baseline loss and variances. A baseline that cannot be computed is
    # NaN (with a warning), never a placeholder number.
    try:
        var_init = _target_variances(model, targets)
        loss_initial = float(sum(weights_dict.get(v, 0.0) * var_init[v] for v in targets))
    except Exception as exc:
        warnings.warn(
            f"osr(): failed to evaluate initial baseline moments ({type(exc).__name__}: {exc}); "
            "loss_initial is NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        var_init = {v: np.nan for v in targets}
        loss_initial = float("nan")
    else:
        if not np.isfinite(loss_initial):
            missing = [v for v in targets if not np.isfinite(var_init[v])]
            warnings.warn(
                "osr(): the baseline loss at the initial rule is not finite"
                + (f" (no finite variance for {missing})" if missing else "")
                + "; loss_initial is NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            loss_initial = float("nan")
    initial_loss_ok = bool(np.isfinite(loss_initial))

    # Define continuous BK failure penalty function
    def _penalty(gamma: np.ndarray, extra_dist: float = 0.0) -> float:
        d2 = float(np.sum((gamma - gamma_0) ** 2)) + extra_dist**2
        return 1e8 + 1e4 * d2

    # Objective function
    eval_counter = [0]

    def _objective(gamma: np.ndarray) -> float:
        eval_counter[0] += 1
        # Check bounds if supplied
        extra_bnd_dist = 0.0
        if bounds is not None:
            for idx, p in enumerate(rule_params):
                if p in bounds:
                    low, high = bounds[p]
                    val = gamma[idx]
                    if low is not None and val < low:
                        extra_bnd_dist += (low - val)
                    if high is not None and val > high:
                        extra_bnd_dist += (val - high)
        if extra_bnd_dist > 0:
            return _penalty(gamma, extra_dist=extra_bnd_dist * 1e3)

        trial_params = {p: float(gamma[idx]) for idx, p in enumerate(rule_params)}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_trial = _solve_with_params(model, trial_params)
                if not m_trial.is_determinate:
                    return _penalty(gamma)
                # Only the variances: the tables of theoretical_moments() cost
                # several times the re-solve.
                variances = _model_variances(m_trial)
                loss = 0.0
                for v in targets:
                    v_var = variances[v]
                    if np.isnan(v_var) or np.isinf(v_var) or v_var < 0:
                        return _penalty(gamma)
                    loss += weights_dict.get(v, 0.0) * v_var
                return float(loss)
        except (BlanchardKahnError, ModelError, ValueError, Exception):
            return _penalty(gamma)

    # Bounds for minimize
    scipy_bounds = None
    if bounds is not None:
        scipy_bounds = [bounds.get(p, (None, None)) for p in rule_params]

    # Optimizer options: SciPy's Nelder-Mead defaults (xatol = fatol = 1e-4) stop
    # far above the attainable precision, so tighter defaults are set here.
    opt_options: dict[str, Any] = {"maxiter": maxiter}
    if str(optimizer).strip().lower().replace("_", "-") == "nelder-mead":
        if fatol is None:
            scale = abs(loss_initial) if initial_loss_ok else 1.0
            fatol = 1e-12 * max(1.0, scale)
        opt_options["xatol"] = float(xatol)
        opt_options["fatol"] = float(fatol)
    if options:
        opt_options.update(dict(options))

    # Run optimizer
    def _search(start: np.ndarray) -> Any:
        return scipy.optimize.minimize(
            _objective,
            start,
            method=optimizer,
            bounds=scipy_bounds if optimizer in ("Nelder-Mead", "Powell", "L-BFGS-B") else None,
            options=opt_options,
        )

    opt_res = _search(gamma_0)
    n_evals = int(getattr(opt_res, "nfev", eval_counter[0]))
    if scipy_bounds is not None and str(optimizer).strip().lower().replace("_", "-") == "nelder-mead":
        # Trial points beyond a bound are moved onto it, which can flatten the
        # simplex against a corner that is not a minimum. A new simplex started
        # there finds the way out; keep going while the loss improves.
        for _ in range(5):
            at_bound = any(
                (low is not None and x <= low) or (high is not None and x >= high)
                for x, (low, high) in zip(opt_res.x, scipy_bounds)
            )
            if not (opt_res.success and at_bound):
                break
            again = _search(np.asarray(opt_res.x, dtype=float))
            n_evals += int(again.nfev)
            if not again.fun < opt_res.fun - 1e-10 * abs(opt_res.fun):
                break
            opt_res = again

    opt_gamma = np.asarray(opt_res.x, dtype=float)
    converged = bool(opt_res.success)
    message = str(opt_res.message)

    opt_params = {p: float(opt_gamma[idx]) for idx, p in enumerate(rule_params)}
    initial_params = {p: float(gamma_0[idx]) for idx, p in enumerate(rule_params)}

    # Re-solve at optimum to obtain optimal model and exact variances. When that
    # fails, or the rule found is not determinate, loss_opt is NaN with a warning:
    # the optimizer's last objective value may be a penalty (>= 1e8), not a loss.
    try:
        m_opt = _solve_with_params(model, opt_params)
        if not m_opt.is_determinate:
            raise RuntimeError(
                f"the rule at the returned coefficients is not determinate (eu = {tuple(m_opt.solution.eu)})"
            )
        var_optimal = _target_variances(m_opt, targets)
        loss_opt = float(sum(weights_dict.get(v, 0.0) * var_optimal[v] for v in targets))
    except Exception as exc:
        m_opt = None
        var_optimal = {v: np.nan for v in targets}
        loss_opt = float("nan")
        warnings.warn(
            f"osr(): re-solving the model at the returned coefficients failed ({type(exc).__name__}: "
            f"{exc}); loss_opt is NaN and optimal_model is None (the optimizer's last objective "
            f"value was {float(opt_res.fun):.6g}, which is a penalty when >= 1e8).",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if not np.isfinite(loss_opt):
            warnings.warn(
                "osr(): the loss at the returned coefficients is not finite; loss_opt is NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            loss_opt = float("nan")

    # A loss that keeps falling, or is flat, however far the coefficients are
    # pushed has no minimiser: the best rule is a limit (typically a targeting
    # rule), and the coefficients returned only say where the search stopped. A
    # search that ran out of iterations is evidence of this only if it had already
    # reached the plateau, and one whose coefficients are all bounded in the
    # direction they moved never is.
    step = opt_gamma - gamma_0
    limits = scipy_bounds if scipy_bounds is not None else [(None, None)] * len(step)
    can_diverge = any(d != 0.0 and (low if d < 0.0 else high) is None for d, (low, high) in zip(step, limits))
    if can_diverge and np.isfinite(loss_opt):
        distance = float(np.max(np.abs(step), initial=0.0))
        far = 1e3 * max(1.0, float(np.max(np.abs(gamma_0))))
        noise = 1e-12 * abs(loss_initial) if initial_loss_ok else 0.0
        flat = 1e-6 * abs(loss_opt) + noise

        def _loss_at(multiple: float) -> float:
            point = gamma_0 + multiple * step
            return _objective(np.array([
                np.clip(x, -np.inf if low is None else low, np.inf if high is None else high)
                for x, (low, high) in zip(point, limits)
            ]))

        previous = _loss_at(2.0)
        no_minimum = converged and previous < loss_opt * (1.0 - 1e-10) - noise
        if distance > far:
            no_minimum = no_minimum or max(abs(previous - loss_opt), abs(_loss_at(0.5) - loss_opt)) <= flat
        multiple = 4.0
        while no_minimum and 0.5 * multiple * distance < far:
            # An early stop on the way to an interior optimum also has a lower loss further out.
            current = _loss_at(multiple)
            no_minimum = current <= previous + flat
            previous, multiple = current, 2.0 * multiple
        if no_minimum:
            converged = False
            message = (
                "No finite optimum: the loss does not rise as the coefficients move away from their "
                f"initial values. Optimizer: {message}"
            )
            warnings.warn(
                f"osr(): no finite optimum. The search stopped at {_format_params(opt_params)} with loss "
                f"{loss_opt:.6g}, but the loss does not rise as the coefficients move further from their initial "
                "values, so these coefficients only mark where it stopped. The best rule of this form is a "
                "limiting case (a targeting rule). Set bounds= for the range that can be implemented.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Construct variance table (NaN wherever a variance, or the reduction, is undefined)
    rows = []
    for v in targets:
        w = weights_dict.get(v, 0.0)
        vi = var_init.get(v, np.nan)
        vo = var_optimal.get(v, np.nan)
        li = w * vi if np.isfinite(vi) else np.nan
        lo = w * vo if np.isfinite(vo) else np.nan
        red_pct = 100.0 * (vi - vo) / vi if (np.isfinite(vi) and np.isfinite(vo) and vi > 0) else np.nan
        rows.append({
            "weight": w,
            "var_initial": vi,
            "var_optimal": vo,
            "loss_initial": li,
            "loss_optimal": lo,
            "variance_reduction_pct": red_pct,
        })

    var_table = pd.DataFrame(rows, index=targets)

    return OSRResult(
        optimal_params=opt_params,
        initial_params=initial_params,
        loss_opt=loss_opt,
        loss_initial=loss_initial,
        rule_params=tuple(rule_params),
        target_vars=tuple(targets),
        weights=weights_dict,
        variance_table=var_table,
        converged=converged,
        message=message,
        n_evaluations=n_evals,
        optimal_model=m_opt,
    )


# ==============================================================================
# Helper: Policy Equation Identification
# ==============================================================================

def _identify_policy_equations(
    model: LinearModel,
    instruments: Sequence[str],
    policy_eq: int | str | Sequence[int | str] | None = None,
) -> list[int]:
    """Row index of each instrument's policy rule; see :mod:`puremacro.dsge._policy_rule`."""
    return identify_policy_equations(model, instruments, policy_eq)


# ==============================================================================
# 2. Discretionary Policy (Dennis 2007)
# ==============================================================================

_LOSS_CRITERIA = ("unconditional", "conditional")

# A closed-loop transition with a root this close to (or beyond) the unit circle
# has no stationary distribution, so its unconditional loss does not exist.
_UNIT_ROOT_TOL = 1e-10


def _loss_weights(
    model: LinearModel,
    target_vars: Sequence[str],
    weights: Mapping[str, float] | Sequence[float] | pd.Series,
) -> dict[str, float]:
    """Weight of each loss variable; every name has to be a model variable."""
    if isinstance(weights, (Mapping, pd.Series)):
        out = {str(k): float(v) for k, v in weights.items()}
    else:
        values = [float(w) for w in weights]
        if len(values) != len(target_vars):
            raise ValueError(
                f"weights has {len(values)} entries for {len(target_vars)} target variable(s) {list(target_vars)}."
            )
        out = dict(zip(target_vars, values))
    unknown = [v for v in dict.fromkeys([*out, *target_vars]) if v not in model.variables]
    if unknown:
        raise ValueError(
            f"loss variable(s) {unknown} are not in the model, so their weight would be ignored. "
            f"Model variables: {list(model.variables)}."
        )
    return out


def _spectral_radius(transition: np.ndarray) -> float:
    A = np.asarray(transition, dtype=float)
    if A.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def _nonstationary_loss(W: np.ndarray, cov: np.ndarray) -> float:
    """trace(W cov) over the variables with a weight, NaN if one of them has no variance."""
    weighted = np.flatnonzero(np.any(W != 0.0, axis=1))
    return float(np.sum(W[np.ix_(weighted, weighted)] * cov[np.ix_(weighted, weighted)]))


def _nonstationary_warning(caller: str, radius: float) -> None:
    warnings.warn(
        f"{caller}: the closed-loop transition has spectral radius {radius:.10g} >= 1 and the loss "
        "variables depend on that root, so their variances do not exist and the unconditional loss is NaN.",
        RuntimeWarning,
        stacklevel=3,
    )


def _discounted_second_moment(
    transition: np.ndarray, impact_cov: np.ndarray, beta: float
) -> np.ndarray | None:
    """Return X = sum_j beta^j G^j S G'^j, i.e. the solution of X = beta G X G' + S.

    With S = N Sigma N', X is (1 - beta) E_0 sum_t beta^t x_t x_t' for
    x_t = G x_{t-1} + N u_t started from x_{-1} = 0. Returns None when the
    discounted sum diverges (sqrt(beta) times the spectral radius of G >= 1).
    """
    A = np.sqrt(beta) * np.asarray(transition, dtype=float)
    if A.size and float(np.max(np.abs(np.linalg.eigvals(A)))) >= 1.0:
        return None
    return _state_covariance(A, np.eye(A.shape[0]), np.asarray(impact_cov, dtype=float))


_INFLATION_NAMES = ("pi", "inflation", "infl", "pfe")
_OUTPUT_GAP_NAMES = ("y", "y_gap", "output", "x", "gap")


def _bias_variables(
    variables: Sequence[str],
    weights: Mapping[str, float],
    instruments: Sequence[str],
    A_plus: np.ndarray,
    A_0: np.ndarray,
    inflation_var: str | None,
    output_var: str | None,
) -> tuple[str | None, str | None]:
    """Inflation and output-gap variables of the inflation bias, None for what the model does not settle.

    Names come from the caller, then from the conventional ones, then from the
    only private-sector equation shaped like a Phillips curve (inflation with its
    own expected value and the output gap of the same date) between two variables
    of the loss.
    """
    def pick(given: str | None, conventional: Sequence[str]) -> str | None:
        if given is not None:
            return given
        return next((n for pool in (weights, variables) for n in conventional if n in pool), None)

    pi_name, gap_name = pick(inflation_var, _INFLATION_NAMES), pick(output_var, _OUTPUT_GAP_NAMES)
    if pi_name is not None and gap_name is not None:
        return pi_name, gap_name
    now, ahead = np.abs(A_0) > 1e-12, np.abs(A_plus) > 1e-12
    weighted = [v for v, w in weights.items() if w != 0.0 and v not in instruments]
    pairs = []
    for a in [pi_name] if pi_name else weighted:
        for b in [gap_name] if gap_name else weighted:
            i, j = variables.index(a), variables.index(b)
            if a != b and np.any(now[:, i] & ahead[:, i] & now[:, j] & ~ahead[:, j]):
                pairs.append((a, b))
    return pairs[0] if len(pairs) == 1 else (pi_name, gap_name)


def _average_under_discretion(
    transition: np.ndarray, value: np.ndarray, weights: np.ndarray, targets: np.ndarray, beta: float,
    lead_inverse: np.ndarray, lead_loading: np.ndarray, instrument_effect: np.ndarray,
) -> np.ndarray:
    """Average of each variable when the policy maker aims at ``targets``, NaN if it has none.

    The state s = (y, i) follows s_t = M s_{t-1} + m + shocks. The targets change
    only the constant m = (d, f) and the linear term of the value function,
    s'Vs + 2 v's, so both solve a linear system given the converged M and V.
    Expected constants shift the private sector's y by h = lead_inverse
    lead_loading m for a given instrument, and J = (instrument_effect, I) is the
    effect of the instrument on s. The first-order condition and the envelope
    condition are, with W_c = W + beta V,

        J' [W_c ((h, 0) + J f) - W t + beta v] = 0,
        v = M' [W_c m - W t + beta v].

    The policy is the limit of a finite horizon that grows. If repeating these
    conditions backwards diverges, their solution is not that limit and every
    average is NaN.
    """
    n_x, n_i = transition.shape[0], instrument_effect.shape[1]
    effect = np.vstack([instrument_effect, np.eye(n_i)])
    continuation = weights + beta * value
    shift = np.vstack([lead_inverse @ lead_loading, np.zeros((n_i, n_x))])
    react = effect @ np.linalg.solve(effect.T @ continuation @ effect, effect.T)
    identity, aim = np.eye(n_x), weights @ targets
    # (m, v) one period earlier, given (m, v): m from the first-order condition, then v.
    step = np.block([[shift - react @ continuation @ shift, -beta * react]])
    backwards = np.vstack([
        step, transition.T @ (continuation @ step + np.hstack([np.zeros((n_x, n_x)), beta * identity]))
    ])
    if _spectral_radius(backwards) >= 1.0:
        return np.full(n_x, np.nan)
    first = react @ aim
    source = np.concatenate([first, transition.T @ (continuation @ first - aim)])
    constant = np.linalg.solve(np.eye(2 * n_x) - backwards, source)[:n_x]

    if _spectral_radius(transition) < _NONSTATIONARY_ROOT:
        return np.linalg.solve(identity - transition, constant)
    T_11, Z_1, U, to_a, to_b = _split_stationary(transition)
    average = Z_1 @ np.linalg.solve(np.eye(T_11.shape[0]) - T_11, to_a @ constant)
    drift = to_b @ constant
    if np.any(np.abs(drift) > 1e-9 * max(1.0, float(np.max(np.abs(constant))))):
        average[_loads_on(identity, U)] = np.nan
    return average


def discretionary_policy(
    model: LinearModel,
    target_vars: Sequence[str],
    weights: Mapping[str, float] | Sequence[float] | pd.Series,
    instruments: Sequence[str] | str,
    *,
    beta: float = 0.99,
    max_iter: int = 2000,
    tol: float = 1e-9,
    policy_eq: int | str | Sequence[int | str] | None = None,
    targets: Mapping[str, float] | None = None,
    y_star: float | None = None,
    target_output: float | None = None,
    compare_commitment: bool = True,
    kappa: float | None = None,
    slope_pc: float | None = None,
    loss_criterion: str = "unconditional",
    inflation_var: str | None = None,
    output_var: str | None = None,
    **kwargs: Any,
) -> DiscretionaryPolicyResult:
    """Solve optimal discretionary policy using Dennis (2007) policy iteration.

    Computes the Markov-perfect time-consistent discretionary policy equilibrium
    by iterating on central bank and private sector feedback matrices under
    quadratic intertemporal loss:
        min_{i_t} E_t sum_{tau=0}^infty beta^tau [ y_{t+tau}^T Q y_{t+tau} + i_{t+tau}^T R i_{t+tau} ]
    subject to the private sector rational expectations system with the
    endogenous policy rule removed:
        A_0 y_t = A_1 y_{t-1} + B_1 i_{t-1} + A_2 E_t y_{t+1} + B_2 E_t i_{t+1} + B_0 i_t + A_3 u_t

    Parameters
    ----------
    model : LinearModel
        The baseline linear DSGE model with lead-lag companion matrices.
    target_vars : Sequence[str]
        Variables entering the policymaker's loss function.
    weights : Mapping[str, float], Sequence[float], or pd.Series
        Quadratic loss weights. If a sequence is given, matches target_vars.
    instruments : Sequence[str] or str
        Policy instrument variable name(s).
    beta : float, default 0.99
        Policymaker discount factor.
    max_iter : int, default 2000
        Maximum fixed-point policy iterations.
    tol : float, default 1e-9
        Convergence tolerance on feedback matrices ||F_{k+1} - F_k||_infty.
    policy_eq : int, str, or sequence, optional
        The policy rule equation(s) to replace: a 0-based row number, the
        ``[name='...']`` tag of an equation in the .mod file, or an instrument
        name (the equation that sets it). By default the rule is identified
        from its tag (``Taylor rule``, ``Monetary policy``), from the left-hand
        side in the .mod file (``i = ...``) and from timing. When these
        disagree, or fit another equation as well, a ``ValueError`` lists the
        candidates. That is the usual outcome when a model built from Python
        functions, which have neither tags nor left-hand sides, contains an
        identity such as ``rl = i``. Pass ``policy_eq`` whenever such an
        identity coexists with a rule that reacts to expected variables: not
        every such case can be detected.
    targets : Mapping[str, float], optional
        Target values for loss variables (e.g. {"y": 0.05}).
    y_star : float, optional
        Target output gap y*, measured from the model's steady state. It is
        used for ``inflation_bias``, the average of inflation (also from the
        steady state) under the solved discretionary policy when the output-gap
        term of the loss is ``w_y (y - y*)^2``. With the Phillips curve
        ``pi = beta E pi(+1) + kappa y`` and nothing else in the loss this is
        ``kappa w_y / (w_y (1 - beta) + kappa^2 w_pi) y*``. The target changes
        only averages; it does not enter the solved dynamics or the losses.
    target_output : float, optional
        Alias for y_star.
    compare_commitment : bool, default True
        Whether to run lq_commitment to quantify stabilization bias. With False,
        ``stabilization_bias`` is NaN (not computed) and ``commitment_result``
        is None.
    kappa : float, optional
        Phillips curve slope. If given, ``inflation_bias`` is the closed form
        above evaluated at this slope instead of the average of the solved
        policy; parameters of the model are not looked up by name.
    slope_pc : float, optional
        Alias for kappa.
    loss_criterion : {"unconditional", "conditional"}, default "unconditional"
        Loss that ``stabilization_bias`` compares. "unconditional" uses the
        average loss over the stationary distribution (the ``loss`` field of
        each regime), which evaluates the timeless-perspective rule on average.
        Its sign depends on the calibration: for a small enough discount
        factor, discretion beats the timeless rule under this criterion
        whenever the output gap has some weight and prices are not flexible
        (Sauer 2010, Prop. 2). In Sauer's benchmark (Calvo parameter 0.8722,
        i.e. slope 0.02 at beta = 0.99, output weight 0.0625, serially
        uncorrelated shocks) discretion wins for beta < 0.839. Nor is the
        timeless rule the best rule of its own form under this criterion
        (Jensen and McCallum 2002).
        "conditional" uses (1 - beta) E_0 sum_t beta^t loss_t from the steady
        state (the ``conditional_loss`` field), the planner's own criterion,
        under which commitment is the Ramsey optimum and the bias is
        non-negative.
    inflation_var, output_var : str, optional
        Variables that play the roles of inflation and the output gap in the
        inflation bias. By default those with a conventional name (pi,
        inflation, infl, pfe; y, y_gap, output, x, gap), else the two loss
        variables that the Phillips curve relates.
    **kwargs : Any
        Additional options passed to solver or parameter overrides.

    Returns
    -------
    DiscretionaryPolicyResult
        Frozen dataclass carrying optimal reaction functions, Riccati value matrix V,
        policy feedback matrix F, closed-loop transition matrices, unconditional and
        conditional losses, inflation bias, stabilization bias, and solved
        LinearModel under discretion.

    Warns
    -----
    RuntimeWarning
        When ``y_star`` is given but the model does not identify the inflation
        or output-gap variable, or inflation has no finite average
        (``inflation_bias`` is then NaN), and
        when the commitment comparison cannot be computed: ``lq_commitment``
        raises (``commitment_result`` is then None), or the discretion or
        commitment loss under ``loss_criterion`` is NaN (for instance when the
        closed-loop transition has a unit root, so the unconditional loss does
        not exist). ``stabilization_bias`` is NaN in both cases.
    """
    loss_criterion = str(loss_criterion).strip().lower()
    if loss_criterion not in _LOSS_CRITERIA:
        raise ValueError(
            f"loss_criterion must be 'unconditional' or 'conditional', got {loss_criterion!r}."
        )
    if isinstance(instruments, str):
        instruments = [instruments]
    instruments = list(instruments)
    target_vars = list(target_vars)

    weights_dict = _loss_weights(model, target_vars, weights)

    # Extract first-order companion matrices
    A_plus = getattr(model, "A_plus", None)
    if A_plus is None:
        A_plus = getattr(model, "_A_plus", None)
    A_0 = getattr(model, "A_0", None)
    if A_0 is None:
        A_0 = getattr(model, "_A_0", None)
    A_minus = getattr(model, "A_minus", None)
    if A_minus is None:
        A_minus = getattr(model, "_A_minus", None)
    B_u = getattr(model, "B_u", None)
    if B_u is None:
        B_u = getattr(model, "_B_u", None)

    if A_0 is None or A_plus is None or A_minus is None or B_u is None:
        raise ValueError(
            "discretionary_policy requires model to carry lead-lag companion matrices "
            "(A_plus, A_0, A_minus, B_u), typically from build_dynare() or load_mod()."
        )

    variables = list(model.variables)
    N = len(variables)
    n_i = len(instruments)

    # Identify and remove policy equation(s)
    pol_eq_indices = _identify_policy_equations(model, instruments, policy_eq=policy_eq)
    if len(pol_eq_indices) != n_i:
        raise ValueError(
            f"discretionary_policy() replaces one equation per instrument, but policy_eq names "
            f"{len(pol_eq_indices)} equation(s) for {n_i} instrument(s)."
        )
    priv_eq_indices = [r for r in range(N) if r not in pol_eq_indices]

    # Partition variables into non-instruments (y) and instruments (i)
    inst_indices = [variables.index(inst) for inst in instruments]
    y_indices = [j for j in range(N) if j not in inst_indices]
    y_names = [variables[j] for j in y_indices]
    n_y = len(y_indices)

    # Private sector equations: A_+ E_t z_{t+1} + A_0 z_t + A_- z_{t-1} + B_u u_t = 0
    A_plus_priv = A_plus[priv_eq_indices, :]
    A_0_priv = A_0[priv_eq_indices, :]
    A_minus_priv = A_minus[priv_eq_indices, :]
    B_u_priv = B_u[priv_eq_indices, :]

    # Convert to Dennis (2007) canonical form:
    # A_0_dennis * y_t = A_1 * y_{t-1} + B_1 * i_{t-1} + A_2 * E_t y_{t+1} + B_2 * E_t i_{t+1} + B_0 * i_t + A_3 * u_t
    A_0_dennis = - A_0_priv[:, y_indices]
    A_1_dennis = A_minus_priv[:, y_indices]
    B_1_dennis = A_minus_priv[:, inst_indices]
    A_2_dennis = A_plus_priv[:, y_indices]
    B_2_dennis = A_plus_priv[:, inst_indices]
    B_0_dennis = A_0_priv[:, inst_indices]
    A_3_dennis = B_u_priv

    # Build loss matrices Q, U, R
    W_full = np.zeros((N, N))
    for v, w in weights_dict.items():
        if v in variables:
            idx = variables.index(v)
            W_full[idx, idx] = float(w)

    Q = W_full[y_indices, :][:, y_indices]
    U = W_full[y_indices, :][:, inst_indices]
    R = W_full[inst_indices, :][:, inst_indices]

    # State vector in Dennis: x_{t-1} = [y_{t-1}; i_{t-1}] of size n_x = n_y + n_i = N
    n_x = n_y + n_i
    n_u = B_u.shape[1]

    D = np.zeros((n_y, n_x))
    F = np.zeros((n_i, n_x))
    V = np.zeros((n_x, n_x))

    converged = False
    diff_F = float("inf")
    iterations = max_iter
    for it in range(max_iter):
        D1 = D[:, :n_y]
        D2 = D[:, n_y:]
        F1 = F[:, :n_y]
        F2 = F[:, n_y:]

        # Lead matrix inverse: H = (A_0 - A_2 D1 - B_2 F1)^{-1}
        M_lead = A_0_dennis - A_2_dennis @ D1 - B_2_dennis @ F1
        try:
            H = np.linalg.inv(M_lead)
        except np.linalg.LinAlgError:
            H = np.linalg.pinv(M_lead)

        A_stacked = np.hstack([A_1_dennis, B_1_dennis])
        A_tilde = H @ A_stacked
        B_tilde = H @ (B_0_dennis + A_2_dennis @ D2 + B_2_dennis @ F2)
        C_tilde = H @ A_3_dennis

        # Continuation value blocks
        V_yy = V[:n_y, :n_y]
        V_yi = V[:n_y, n_y:]
        V_ii = V[n_y:, n_y:]

        Omega_yy = Q + beta * V_yy
        Omega_yi = U + beta * V_yi
        Omega_ii = R + beta * V_ii

        # Reaction function update
        Psi = B_tilde.T @ Omega_yy @ B_tilde + B_tilde.T @ Omega_yi + Omega_yi.T @ B_tilde + Omega_ii
        Theta = B_tilde.T @ Omega_yy @ A_tilde + Omega_yi.T @ A_tilde

        try:
            F_new = - np.linalg.solve(Psi, Theta)
        except np.linalg.LinAlgError:
            F_new = - np.linalg.pinv(Psi) @ Theta

        D_new = A_tilde + B_tilde @ F_new

        # Shock response
        try:
            f_u = - np.linalg.solve(Psi, (B_tilde.T @ Omega_yy + Omega_yi.T) @ C_tilde)
        except np.linalg.LinAlgError:
            f_u = - np.linalg.pinv(Psi) @ ((B_tilde.T @ Omega_yy + Omega_yi.T) @ C_tilde)
        d_u = B_tilde @ f_u + C_tilde

        # Riccati update
        M_x = np.vstack([D_new, F_new])
        W_perm = np.block([[Q, U], [U.T, R]])
        V_new = M_x.T @ W_perm @ M_x + beta * M_x.T @ V @ M_x

        diff_F = float(np.max(np.abs(F_new - F)))
        diff_D = float(np.max(np.abs(D_new - D)))
        diff = max(diff_D, diff_F)
        D, F, V = D_new, F_new, V_new

        if diff_F < tol:
            converged = True
            iterations = it + 1
            break
    else:
        iterations = max_iter

    if not converged:
        warnings.warn(
            f"discretionary_policy(): Dennis (2007) iteration did not converge within {max_iter} steps (final diff={diff_F:.2e})."
        )

    # Polish and symmetrize Riccati continuation value
    M_x = np.vstack([D, F])
    W_perm = np.block([[Q, U], [U.T, R]])
    V = M_x.T @ W_perm @ M_x + beta * M_x.T @ V @ M_x
    V = 0.5 * (V + V.T)

    # Map state transition back to original model variable ordering
    perm = y_indices + inst_indices
    inv_perm = np.argsort(perm)

    G_perm = np.vstack([D, F])
    N_perm = np.vstack([d_u, f_u])

    G = G_perm[inv_perm, :][:, inv_perm]
    N_mat = N_perm[inv_perm, :]

    V_model = V[inv_perm, :][:, inv_perm]
    V_model = 0.5 * (V_model + V_model.T)
    # Exact discrete Lyapunov solution for Riccati continuation value V in model ordering
    # Bellman equation: V = G.T @ W_full @ G + beta * G.T @ V @ G
    # Discrete Lyapunov form: A_lyap @ V @ A_lyap.T - V + Q_lyap = 0
    # where A_lyap = sqrt(beta) * G.T and Q_lyap = G.T @ W_full @ G
    try:
        A_lyap = np.sqrt(beta) * G.T
        Q_lyap = G.T @ W_full @ G
        V_series = _lyapunov_series(A_lyap, Q_lyap)
        if not np.all(np.isfinite(V_series)):
            raise np.linalg.LinAlgError("the discounted loss does not converge")
        V_model = 0.5 * (V_series + V_series.T)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        for _ in range(100):
            V_next = G.T @ W_full @ G + beta * G.T @ V_model @ G
            V_next = 0.5 * (V_next + V_next.T)
            if np.max(np.abs(V_next - V_model)) < 1e-12:
                V_model = V_next
                break
            V_model = V_next

    # Ensure eigenvalues of V_model are non-negative (PSD clamp np.maximum(w, 0.0))
    w_v, v_v = np.linalg.eigh(V_model)
    w_v = np.maximum(w_v, 0.0)
    V_model = v_v @ np.diag(w_v) @ v_v.T
    V_model = 0.5 * (V_model + V_model.T)

    # Shock covariance and unconditional loss
    sigma_u = getattr(model, "_shock_cov", None)
    if sigma_u is None:
        sigma_u = np.eye(n_u)
    else:
        sigma_u = np.asarray(sigma_u, dtype=float)

    radius_G = _spectral_radius(G)
    if radius_G >= 1.0 - _UNIT_ROOT_TOL:
        # A unit root confined to variables outside the loss, such as the price
        # level, leaves the variances that enter the loss well defined.
        loss = _nonstationary_loss(W_full, _stationary_covariance(G, N_mat, G, N_mat, sigma_u))
        if np.isnan(loss):
            _nonstationary_warning("discretionary_policy()", radius_G)
    else:
        try:
            loss = float(np.trace(W_full @ _state_covariance(G, N_mat, sigma_u)))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            warnings.warn(
                f"discretionary_policy(): the unconditional loss is NaN because the Lyapunov "
                f"solve failed ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            loss = np.nan

    # Conditional loss from the steady state: trace(W X), X = beta G X G' + N Sigma N'
    try:
        X_cond = _discounted_second_moment(G, N_mat @ sigma_u @ N_mat.T, beta)
        conditional_loss = np.nan if X_cond is None else float(np.trace(W_full @ X_cond))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        conditional_loss = np.nan

    # Policy reaction function table
    # Columns are variables in perm order [y_names + instruments]
    col_names = [variables[j] for j in perm]
    df_policy_rules = pd.DataFrame(F, index=instruments, columns=col_names)
    df_F = pd.DataFrame(F, index=instruments, columns=col_names)
    df_transition = pd.DataFrame(G, index=variables, columns=variables)
    df_impact = pd.DataFrame(N_mat, index=variables, columns=list(model.shocks))
    weights_series = pd.Series(weights_dict, name="weight")

    # Inflation bias: average inflation when the policy maker aims at the target gap.
    for role, name in (("inflation_var", inflation_var), ("output_var", output_var)):
        if name is not None and name not in variables:
            raise ValueError(f"{role}={name!r} is not a model variable: {variables}")
    pi_name, gap_name = _bias_variables(
        variables, weights_dict, instruments, A_plus_priv, A_0_priv, inflation_var, output_var
    )
    y_star_val = 0.0
    if y_star is not None:
        y_star_val = float(y_star)
    elif target_output is not None:
        y_star_val = float(target_output)
    elif targets:
        gap_targets = [k for k in targets if k == gap_name] or [
            k for k in targets if k != pi_name and k not in _INFLATION_NAMES and k not in instruments
        ]
        if gap_targets:
            y_star_val = float(targets[gap_targets[0]])
    slope = next(
        (float(v) for v in (kappa, slope_pc, kwargs.get("kap"), kwargs.get("pc_slope")) if v is not None), None
    )

    inflation_bias = 0.0
    if y_star_val != 0.0:
        reason = ""
        if pi_name is None or gap_name is None:
            inflation_bias = float("nan")
            missing = [what for what, value in (
                ("the inflation variable (inflation_var=)", pi_name), ("the output-gap variable (output_var=)", gap_name)
            ) if value is None]
            reason = f"the model does not identify {' or '.join(missing)}. Pass the argument in parentheses."
        elif slope is not None:
            w_pi, w_y = weights_dict.get(pi_name, 0.0), weights_dict.get(gap_name, 0.0)
            denom = w_y * (1.0 - beta) + slope**2 * w_pi
            inflation_bias = float(slope * w_y / denom * y_star_val) if denom != 0.0 else float("nan")
            reason = "neither inflation nor the output gap has a weight."
        elif weights_dict.get(gap_name, 0.0) != 0.0:  # a target without a weight changes nothing
            H = np.linalg.pinv(A_0_dennis - A_2_dennis @ D[:, :n_y] - B_2_dennis @ F[:, :n_y])
            aims = np.zeros(N)
            aims[perm.index(variables.index(gap_name))] = y_star_val
            try:
                average = _average_under_discretion(
                    G_perm, V_model[np.ix_(perm, perm)], W_perm, aims, beta, H,
                    np.hstack([A_2_dennis, B_2_dennis]),
                    H @ (B_0_dennis + A_2_dennis @ D[:, n_y:] + B_2_dennis @ F[:, n_y:]),
                )
                inflation_bias = float(average[perm.index(variables.index(pi_name))])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                inflation_bias = float("nan")
            reason = f"'{pi_name}' has no finite average under this policy."
        if not np.isfinite(inflation_bias):
            inflation_bias = float("nan")
            warnings.warn(
                f"discretionary_policy(): inflation_bias is NaN because {reason}", RuntimeWarning, stacklevel=2
            )

    # Stabilization bias: NaN whenever it is not computed (compare_commitment=False)
    # or cannot be computed (the commitment solve fails, or either loss is NaN);
    # the last two cases also warn. It is never reported as a silent 0.0.
    commitment_res = None
    stabilization_bias = float("nan")
    if compare_commitment:
        try:
            commitment_res = lq_commitment(
                model=model,
                target_vars=target_vars,
                weights=weights_dict,
                instruments=instruments,
                beta=beta,
                policy_eq=policy_eq,
            )
        except Exception as exc:  # the comparison must not abort the discretion solve
            commitment_res = None
            warnings.warn(
                f"discretionary_policy(): the commitment solve failed ({type(exc).__name__}: {exc}); "
                "stabilization_bias is NaN and commitment_result is None.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            if loss_criterion == "conditional":
                disc_loss, comm_loss = conditional_loss, commitment_res.conditional_loss
            else:
                disc_loss, comm_loss = loss, commitment_res.loss
            unavailable = [
                f"the {name} {loss_criterion} loss is {'NaN' if np.isnan(value) else 'infinite'}"
                for name, value in (("discretion", disc_loss), ("commitment", comm_loss))
                if not np.isfinite(value)
            ]
            if unavailable:
                warnings.warn(
                    f"discretionary_policy(): {'; '.join(unavailable)}; stabilization_bias is NaN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                stabilization_bias = float(disc_loss - comm_loss)

    # Wrap into LinearModel for seamless .irf(), .fevd(), .simulate()
    sol_discretion = KleinSolution(
        G=G,
        F=np.zeros((0, N)),
        N=N_mat,
        L=np.zeros((0, n_u)),
        eigenvalues=np.sort(np.abs(scipy.linalg.eigvals(G))),
        eu=(1, 1),
    )

    m_discretion = LinearModel(
        variables=tuple(variables),
        states=tuple(variables),
        controls=(),
        shocks=model.shocks,
        steady_state=model.steady_state.copy(),
        units=dict(model.units),
        solution=sol_discretion,
        A=np.eye(N),
        B=G,
        C=N_mat,
        method=model.method,
        residual_norm=0.0,
        _A_plus=None,
        _A_0=np.eye(N),
        _A_minus=-G,
        _B_u=-N_mat,
        _shock_cov=sigma_u,
        timing="dynare",
    )

    return DiscretionaryPolicyResult(
        regime="discretion",
        target_vars=tuple(target_vars),
        weights=weights_series,
        instruments=tuple(instruments),
        beta=float(beta),
        loss=loss,
        conditional_loss=conditional_loss,
        policy_rules=df_policy_rules,
        F=df_F,
        V=V_model,
        transition_matrix=df_transition,
        impact_matrix=df_impact,
        inflation_bias=inflation_bias,
        stabilization_bias=stabilization_bias,
        converged=converged,
        iterations=iterations,
        diff=diff_F,
        multipliers=(),
        linear_model=m_discretion,
        commitment_result=commitment_res,
        loss_criterion=loss_criterion,
    )


# ==============================================================================
# 3. Linear-Quadratic Commitment (Ramsey / Timeless Perspective)
# ==============================================================================

def lq_commitment(
    model: LinearModel,
    target_vars: Sequence[str],
    weights: Mapping[str, float] | Sequence[float],
    instruments: Sequence[str] | str,
    *,
    beta: float = 0.99,
    discount: float | None = None,
    timeless: bool | None = None,
    policy_eq: int | str | Sequence[int | str] | None = None,
    **kwargs: Any,
) -> PolicyResult:
    """Solve optimal linear-quadratic commitment policy.

    Forms the social planner's Lagrangian over the linear rational-expectations
    constraints and quadratic loss:
        min_{z_t} 1/2 E_0 sum_{t=0}^infty beta^t z_t^T W z_t,  W = diag(weights),
    subject to the M private sector equilibrium conditions left after removing
    the instrument's policy rule:
        A_+ E_t z_{t+1} + A_0 z_t + A_- z_{t-1} + B_u u_t = 0
    yielding the augmented (N + M)-dimensional saddle-path system in
    X_t = (z_t, lambda_t):
        cal_A_+ E_t X_{t+1} + cal_A_0 X_t + cal_A_- X_{t-1} + cal_B_u u_t = 0
    with planner rows W z_t + A_0' lambda_t + beta^{-1} A_+' lambda_{t-1}
    + beta A_-' E_t lambda_{t+1} = 0, solved by klein_solve. Policy multipliers
    are exposed as model variables (states when they enter with a lag).

    Ramsey versus timeless perspective. The solved law of motion, with lagged
    multipliers as states, is the same under both; they differ only in the
    initial multiplier. The Ramsey plan chosen at t0 sets lambda_{-1} = 0
    whatever the history; the timeless perspective applies the t >= 1
    condition at t0 as well, i.e. uses the multiplier implied by past policy
    (Jensen and McCallum 2002, eqs. 4a-4c and 5). The outputs are evaluated as
    follows:

    * the linear model's impulse responses and ``conditional_loss`` start from
      the steady state with lagged variables and multipliers at zero
      (lambda_{-1} = 0). From the steady state the multiplier implied by past
      policy is also zero, so the Ramsey plan and the timeless rule coincide
      there (JM 2002, fn. 12: rule (5) is optimal if y_0 = 0);
    * ``loss`` is the unconditional expectation over the stationary
      distribution of (z_t, lambda_t): the timeless rule evaluated on average,
      the criterion of the literature reviewed by Jensen and McCallum (2002).
      It is NaN, with a RuntimeWarning, when a variable with a weight depends
      on a root of the closed-loop transition on or outside the unit circle.
      Both losses are NaN, with a RuntimeWarning, when the planner's
      conditions have no unique stable solution.

    Parameters
    ----------
    model : LinearModel
        The baseline linear DSGE model.
    target_vars : Sequence[str]
        Variables entering the policymaker's loss function.
    weights : Mapping[str, float] or Sequence[float]
        Quadratic loss weights.
    instruments : Sequence[str] or str
        Policy instrument variable name(s).
    beta : float, default 0.99
        Policymaker discount factor.
    discount : float, optional
        Alias for beta.
    timeless : bool, optional
        Deprecated; it never changed the result and passing it (either value)
        emits a FutureWarning. See "Ramsey versus timeless perspective" above
        for what the outputs are.
    policy_eq : int, str, or sequence, optional
        The policy rule equation(s) to replace: a 0-based row number, the
        ``[name='...']`` tag of an equation in the .mod file, or an instrument
        name (the equation that sets it). By default the rule is identified
        from its tag (``Taylor rule``, ``Monetary policy``), from the left-hand
        side in the .mod file (``i = ...``) and from timing. When these
        disagree, or fit another equation as well, a ``ValueError`` lists the
        candidates. That is the usual outcome when a model built from Python
        functions, which have neither tags nor left-hand sides, contains an
        identity such as ``rl = i``. Pass ``policy_eq`` whenever such an
        identity coexists with a rule that reacts to expected variables: not
        every such case can be detected.

    Returns
    -------
    PolicyResult
        Frozen dataclass carrying augmented LinearModel where Lagrange multipliers
        (mult_*) are accessible as model variables for IRFs, FEVD, and moments.

    References
    ----------
    Jensen, C., and McCallum, B. T. (2002). The non-optimality of proposed
        monetary policy rules under timeless-perspective commitment. Economics
        Letters, 77(2), 163-168 (NBER Working Paper 8882).
    """
    if timeless is not None:
        warnings.warn(
            "lq_commitment(timeless=...) is deprecated and has no effect: the solved law of "
            "motion is the same for the Ramsey plan and the timeless-perspective rule, impulse "
            "responses and conditional_loss start from the steady state (lambda_{-1} = 0), where "
            "the two coincide, and loss averages over the stationary distribution. Omit the "
            "argument.",
            FutureWarning,
            stacklevel=2,
        )
    if discount is not None:
        beta = float(discount)
    beta = float(beta)

    if isinstance(instruments, str):
        instruments = [instruments]
    instruments = list(instruments)
    target_vars = list(target_vars)

    weights_dict = _loss_weights(model, target_vars, weights)

    # Extract first-order companion matrices
    A_plus = getattr(model, "A_plus", None)
    if A_plus is None:
        A_plus = getattr(model, "_A_plus", None)
    A_0 = getattr(model, "A_0", None)
    if A_0 is None:
        A_0 = getattr(model, "_A_0", None)
    A_minus = getattr(model, "A_minus", None)
    if A_minus is None:
        A_minus = getattr(model, "_A_minus", None)
    B_u = getattr(model, "B_u", None)
    if B_u is None:
        B_u = getattr(model, "_B_u", None)

    if A_0 is None or A_plus is None or A_minus is None or B_u is None:
        raise ValueError(
            "lq_commitment requires model to carry lead-lag companion matrices "
            "(A_plus, A_0, A_minus, B_u), typically from build_dynare() or load_mod()."
        )

    variables = list(model.variables)
    N = len(variables)
    tags = getattr(model, "_equation_tags", None)

    # Identify and remove policy equation(s)
    pol_eq_indices = _identify_policy_equations(model, instruments, policy_eq=policy_eq)
    priv_eq_indices = [r for r in range(N) if r not in pol_eq_indices]
    M = len(priv_eq_indices)  # number of private sector constraints

    A_plus_priv = A_plus[priv_eq_indices, :]
    A_0_priv = A_0[priv_eq_indices, :]
    A_minus_priv = A_minus[priv_eq_indices, :]
    B_u_priv = B_u[priv_eq_indices, :]

    # Quadratic weight matrix W (N x N)
    W = np.zeros((N, N))
    for v, w in weights_dict.items():
        if v in variables:
            idx = variables.index(v)
            W[idx, idx] = float(w)

    # Multiplier names
    mult_names: list[str] = []
    for r in priv_eq_indices:
        if tags and r < len(tags):
            tag_name = str(tags[r]).replace(" ", "_")
            mult_names.append(f"mult_{tag_name}")
        else:
            mult_names.append(f"mult_{variables[r]}")

    aug_variables = variables + mult_names
    total_vars = N + M
    n_u = B_u.shape[1]

    # Form augmented Lagrangian system block matrices:
    # cal_A_+ E_t X_{t+1} + cal_A_0 X_t + cal_A_- X_{t-1} + cal_B_u u_t = 0
    # X_t = [z_t; lambda_t]
    # Block 1 (M constraints): A_+ E_t z_{t+1} + A_0 z_t + A_- z_{t-1} + B_u u_t = 0
    # Block 2 (N planner FOCs): W z_t + A_0^T lambda_t + beta^{-1} A_+^T lambda_{t-1} + beta A_-^T E_t lambda_{t+1} = 0
    cal_A_plus = np.zeros((total_vars, total_vars))
    cal_A_0 = np.zeros((total_vars, total_vars))
    cal_A_minus = np.zeros((total_vars, total_vars))
    cal_B_u = np.zeros((total_vars, n_u))

    # Constraints block (rows 0 to M-1)
    cal_A_plus[:M, :N] = A_plus_priv
    cal_A_0[:M, :N] = A_0_priv
    cal_A_minus[:M, :N] = A_minus_priv
    cal_B_u[:M, :] = B_u_priv

    # Planner FOCs block (rows M to total_vars-1)
    cal_A_plus[M:, N:] = beta * A_minus_priv.T
    cal_A_0[M:, :N] = W
    cal_A_0[M:, N:] = A_0_priv.T
    cal_A_minus[M:, N:] = (1.0 / beta) * A_plus_priv.T

    # Identify state variables (those entering with a lag in cal_A_minus)
    state_idx = [
        j for j in range(total_vars)
        if float(np.linalg.norm(cal_A_minus[:, j])) > 1e-10
    ]

    if len(state_idx) == 0:
        # Fallback: if no lags, pick multipliers that have lead terms
        state_idx = list(range(N, total_vars))

    state_names = [aug_variables[j] for j in state_idx]
    control_names = [aug_variables[j] for j in range(total_vars) if j not in state_idx]

    # Solve lead-lag system via Klein QZ
    A_klein, B_klein, C_klein, sol_full, F_full, L_full = _solve_lead_lag_system(
        cal_A_plus,
        cal_A_0,
        cal_A_minus,
        cal_B_u,
        state_idx,
        strict=False,
    )
    threshold = repeated_unit_root_threshold(sol_full)
    if threshold is not None:
        A_klein, B_klein, C_klein, sol_full, F_full, L_full = _solve_lead_lag_system(
            cal_A_plus, cal_A_0, cal_A_minus, cal_B_u, state_idx, strict=False, qz_criterium=threshold,
        )

    ctrl_idx = [j for j in range(total_vars) if j not in state_idx]
    n_s = len(state_idx)
    G = F_full[state_idx, :]
    N_state = L_full[state_idx, :]
    F_ctrl = F_full[ctrl_idx, :]
    L_ctrl = L_full[ctrl_idx, :]

    # Policy reaction functions: instruments as linear combination of predetermined states
    inst_indices = [variables.index(inst) for inst in instruments]
    df_policy_rules = pd.DataFrame(
        F_full[inst_indices, :],
        index=instruments,
        columns=state_names,
    )

    # Theoretical moments & loss
    sigma_u = getattr(model, "_shock_cov", None)
    if sigma_u is None:
        sigma_u = np.eye(n_u)
    else:
        sigma_u = np.asarray(sigma_u, dtype=float)

    radius_G = _spectral_radius(G)
    if radius_G >= 1.0 - _UNIT_ROOT_TOL:
        loss = _nonstationary_loss(W, _stationary_covariance(G, N_state, F_full[:N, :], L_full[:N, :], sigma_u))
        if np.isnan(loss):
            _nonstationary_warning("lq_commitment()", radius_G)
    else:
        try:
            sigma_s = _state_covariance(G, N_state, sigma_u)
            cov_X = F_full @ sigma_s @ F_full.T + L_full @ sigma_u @ L_full.T
            loss = float(np.trace(W @ cov_X[:N, :N]))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            warnings.warn(
                f"lq_commitment(): the unconditional loss is NaN because the Lyapunov solve "
                f"failed ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            loss = np.nan

    # Conditional loss from the steady state (zero lagged multipliers, so the
    # Ramsey plan): z_t = F s_{t-1} + L u_t gives L Sigma L' + beta F X_s F'.
    try:
        X_s = _discounted_second_moment(G, N_state @ sigma_u @ N_state.T, beta)
        if X_s is None:
            conditional_loss = np.nan
        else:
            cov_cond = beta * F_full @ X_s @ F_full.T + L_full @ sigma_u @ L_full.T
            conditional_loss = float(np.trace(W @ cov_cond[:N, :N]))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        conditional_loss = np.nan

    if tuple(sol_full.eu) != (1, 1):
        # klein_solve returns zero rules here; they are not a policy, so they have no loss.
        loss = conditional_loss = np.nan
        warnings.warn(
            f"lq_commitment(): the planner's first-order conditions have no unique stable solution "
            f"(eu = {tuple(sol_full.eu)}), so no policy rule is returned and the losses are NaN. This happens "
            "when the loss leaves part of the economy undetermined, for example when it only weights the "
            "instrument.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Build steady state series (original model steady state for z, 0.0 for multipliers)
    ss_dict = {v: float(model.steady_state[v]) for v in variables if v in model.steady_state.index}
    for m in mult_names:
        ss_dict[m] = 0.0
    ss_series = pd.Series(ss_dict)[aug_variables]

    units_dict = {v: "level" for v in aug_variables}

    solution_comm = KleinSolution(
        G=G,
        F=F_ctrl,
        N=N_state,
        L=L_ctrl,
        eu=tuple(sol_full.eu),
        eigenvalues=sol_full.eigenvalues,
        residual=sol_full.residual,
        div=sol_full.div,
    )

    m_commitment = LinearModel(
        variables=tuple(aug_variables),
        states=tuple(state_names),
        controls=tuple(control_names),
        shocks=model.shocks,
        steady_state=ss_series,
        units=units_dict,
        solution=solution_comm,
        A=A_klein,
        B=B_klein,
        C=C_klein,
        method=model.method,
        residual_norm=0.0,
        _A_plus=cal_A_plus,
        _A_0=cal_A_0,
        _A_minus=cal_A_minus,
        _B_u=cal_B_u,
        _shock_cov=sigma_u,
        timing="dynare",
    )

    return PolicyResult(
        regime="commitment",
        target_vars=tuple(target_vars),
        weights=weights_dict,
        instruments=tuple(instruments),
        beta=float(beta),
        loss=loss,
        policy_rules=df_policy_rules,
        transition_matrix=G,
        impact_matrix=N_state,
        multipliers=tuple(mult_names),
        linear_model=m_commitment,
        conditional_loss=conditional_loss,
    )


# ==============================================================================
# 4. Optimal Policy Top-Level Dispatch
# ==============================================================================

# ``0.25x^2`` and ``2(x - 1)^2``, which the .mod syntax does not allow. The atomic group keeps
# the exponent of ``2.5e-1*x`` with its number.
_FACTOR_WITHOUT_ASTERISK = re.compile(
    r"(?<![\w.])((?>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))\s*(?=[A-Za-z_(])"
)


def _quadratic_loss_weights(
    expression: str, model: LinearModel
) -> tuple[dict[str, float], dict[str, float]]:
    """Weights and targets of a loss written as text, ``sum_i w_i (y_i - t_i)^2``.

    The text goes through the .mod expression parser, so parameters of the model,
    scientific notation, ``^`` or ``**``, common factors and divisions mean what
    they mean in a model file. The coefficients are read off exactly from the
    second and first derivatives; anything that is not a weighted sum of squared
    deviations of current variables raises instead of being dropped.
    """
    from puremacro.dsge._parser import DynareParseError, Parser, Tokenizer

    variables = list(model.variables)
    params = {str(k): float(v) for k, v in (getattr(model, "_params", None) or {}).items()}
    source = _FACTOR_WITHOUT_ASTERISK.sub(r"\1*", expression.strip().rstrip(";").replace("**", "^")) + ";"
    try:
        parser = Parser(Tokenizer(source).tokenize(), source)
        parser.variables, parser.parameters = variables, list(params)
        node = parser.parse_expression()
        parser._expect("SEMI")
    except DynareParseError as exc:
        raise ValueError(f"Could not parse quadratic loss from expression: '{expression}' ({exc})") from exc

    coords = sorted(node.variables())
    unknown = sorted({n for n, _ in coords if n not in variables} | (node.parameters() - set(params)))
    if unknown:
        raise ValueError(
            f"loss '{expression}' uses {unknown}, which is neither a variable nor a parameter of the "
            f"model. Variables: {variables}; parameters: {sorted(params)}."
        )
    dated = [f"{n}({lead:+d})" for n, lead in coords if lead != 0]
    if dated:
        raise ValueError(
            f"loss '{expression}' contains {dated}: only variables dated t can be weighted. For a "
            "smoothing term, define the change as a model variable (for example 'di = i - i(-1);') and "
            "weight that, or use ramsey_model(), whose objective accepts leads and lags."
        )
    names = [n for n, _ in coords]
    if not names:
        raise ValueError(f"loss '{expression}' contains no model variable.")

    def value(point: Mapping[str, float]) -> float:
        return float(node.eval({n: float(point.get(n, 0.0)) for n in names}, params))

    try:
        first = {n: node.diff(n, 0) for n in names}
        zero: dict[tuple[str, int] | str, float] = dict.fromkeys(names, 0.0)
        hessian = np.array([[float(first[a].diff(b, 0).eval(zero, params)) for b in names] for a in names])
        gradient = np.array([float(first[a].eval(zero, params)) for a in names])
        level = value({})
        rng = np.random.default_rng(0)
        for _ in range(4):
            x = rng.uniform(-2.0, 2.0, len(names))
            terms = np.array([level, gradient @ x, 0.5 * x @ hessian @ x])
            if not abs(value(dict(zip(names, x))) - terms.sum()) <= 1e-9 * max(1e-300, float(np.abs(terms).sum())):
                raise ValueError("it is not quadratic")
        if not np.all(np.isfinite(hessian)):
            raise ValueError("a coefficient is not finite")
    except (ArithmeticError, KeyError, NotImplementedError, TypeError, ValueError) as exc:
        raise ValueError(
            f"loss '{expression}' is not a weighted sum of squares of model variables ({exc}). "
            "ramsey_model() accepts general objectives."
        ) from exc

    scale = float(np.max(np.abs(hessian)))
    off_diagonal = np.abs(np.triu(hessian, 1)) > 1e-12 * scale
    if np.any(off_diagonal):
        i, j = np.argwhere(off_diagonal)[0]
        raise ValueError(
            f"loss '{expression}' has a cross term in {names[i]} and {names[j]}; only squares can be "
            "weighted here. ramsey_model() accepts cross terms under commitment."
        )
    weights: dict[str, float] = {}
    targets: dict[str, float] = {}
    for k, name in enumerate(names):
        weight = 0.5 * float(hessian[k, k])
        if weight < 0.0:
            raise ValueError(
                f"loss '{expression}' gives {name}^2 the weight {weight:g}; the loss is minimised, so "
                "weights cannot be negative."
            )
        if weight == 0.0 and gradient[k] != 0.0:
            raise ValueError(f"loss '{expression}' is linear in {name}; only squared terms can be weighted.")
        weights[name] = weight
        if gradient[k] != 0.0:
            targets[name] = -float(gradient[k]) / (2.0 * weight)
    # Keep the order in which the variables appear in the text.
    order = sorted(names, key=lambda n: re.search(rf"\b{re.escape(n)}\b", source).start())  # type: ignore[union-attr]
    return {n: weights[n] for n in order}, {n: targets[n] for n in order if n in targets}


def optimal_policy(
    model: LinearModel,
    loss: Mapping[str, Any] | Sequence[float] | str,
    rule: str = "discretion",
    *,
    instruments: Sequence[str] | str | None = None,
    target_vars: Sequence[str] | None = None,
    beta: float = 0.99,
    targets: Mapping[str, float] | None = None,
    y_star: float | None = None,
    target_output: float | None = None,
    max_iter: int = 2000,
    tol: float = 1e-9,
    policy_eq: int | str | Sequence[int | str] | None = None,
    compare_commitment: bool = True,
    loss_criterion: str = "unconditional",
    **kwargs: Any,
) -> DiscretionaryPolicyResult | PolicyResult:
    """Solve optimal monetary and macroeconomic policy under discretion or commitment.

    Dispatches to Dennis (2007) Markov-perfect discretionary policy or
    timeless-perspective linear-quadratic commitment policy.

    Parameters
    ----------
    model : LinearModel
        The baseline structural linear DSGE model.
    loss : dict, sequence, or str
        Loss specification:
        - dict: e.g. ``{"pi": 1.0, "y": 0.25}``, or with keys
          ``"weights"``, ``"targets"``, ``"instruments"``, ``"target_vars"``.
        - str: a sum of squares like ``"pi^2 + 0.25 * y^2"`` or
          ``"pi^2 + lam * (y - 0.05)^2"``, read by the .mod expression parser:
          parameters of the model, common factors, ``2.5e-1``, ``^`` or ``**``
          and ``0.25x^2`` without the asterisk are understood. A ``ValueError`` is raised for unknown names,
          leads and lags, cross products and terms that are not quadratic.
        - sequence: loss weights matching ``target_vars``.
    rule : {"discretion", "commitment"}, default "discretion"
        Policy regime to solve. "ramsey" and "timeless" are accepted aliases of
        "commitment" and return the same :func:`lq_commitment` result: its law
        of motion is common to both, and its responses and conditional loss
        start from the steady state, where they coincide.
    instruments : Sequence[str] or str, optional
        Policy instrument(s). If omitted, inferred from model variables (e.g. "r", "i").
    target_vars : Sequence[str], optional
        Target variables. If omitted, inferred from loss keys or expression.
    beta : float, default 0.99
        Policymaker discount factor.
    targets : Mapping[str, float], optional
        Target values (e.g. {"y": 0.05} for target output gap).
    y_star : float, optional
        Target output gap y* > 0 to quantify inflation bias.
    target_output : float, optional
        Alias for y_star.
    max_iter : int, default 2000
        Maximum iterations for policy function iteration.
    tol : float, default 1e-9
        Convergence tolerance on policy feedback matrix F.
    policy_eq : int, str, or sequence, optional
        The policy rule equation(s) to replace, by row number or equation tag;
        see :func:`lq_commitment`. Needed only when the rule cannot be identified.
    compare_commitment : bool, default True
        Under discretion, whether to solve commitment and compute stabilization bias.
    loss_criterion : {"unconditional", "conditional"}, default "unconditional"
        Under discretion, the loss that ``stabilization_bias`` compares; see
        :func:`discretionary_policy`. Both results always carry ``loss`` and
        ``conditional_loss``.
    **kwargs : Any
        Additional keyword arguments forwarded to the solver.

    Returns
    -------
    DiscretionaryPolicyResult or PolicyResult
        Solved policy result container.
    """
    weights: Any = None
    extracted_targets: dict[str, float] = {}

    if isinstance(loss, str):
        weights, extracted_targets = _quadratic_loss_weights(loss, model)
        if target_vars is None:
            target_vars = list(weights.keys())

    elif isinstance(loss, Mapping):
        if "weights" in loss:
            weights = loss["weights"]
            if "targets" in loss and targets is None:
                targets = loss["targets"]
            if "target_vars" in loss and target_vars is None:
                target_vars = loss["target_vars"]
            if "instruments" in loss and instruments is None:
                instruments = loss["instruments"]
            if "beta" in loss and beta == 0.99:
                beta = float(loss["beta"])
            if "y_star" in loss and y_star is None:
                y_star = float(loss["y_star"])
            elif "target_output" in loss and target_output is None:
                target_output = float(loss["target_output"])
        else:
            weights = loss
            if target_vars is None:
                target_vars = list(loss.keys())
    else:
        weights = loss

    if targets is None and extracted_targets:
        targets = extracted_targets

    if target_vars is None:
        if isinstance(weights, Mapping):
            target_vars = list(weights.keys())
        elif isinstance(weights, pd.Series):
            target_vars = list(weights.index)
        else:
            raise ValueError("target_vars must be specified when weights is a sequence.")

    if instruments is None:
        for cand in ("r", "i", "R", "interest", "i_t", "r_t"):
            if cand in model.variables:
                instruments = cand
                break
        if instruments is None:
            raise ValueError(
                "Policy instrument(s) must be specified via instruments=... "
                f"Available model variables: {model.variables}"
            )

    rule_lower = rule.strip().lower()
    if rule_lower in ("discretion", "discretionary", "disc", "markov_perfect"):
        return discretionary_policy(
            model=model,
            target_vars=target_vars,
            weights=weights,
            instruments=instruments,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            policy_eq=policy_eq,
            targets=targets,
            y_star=y_star,
            target_output=target_output,
            compare_commitment=compare_commitment,
            loss_criterion=loss_criterion,
            **kwargs,
        )
    elif rule_lower in ("commitment", "comm", "ramsey", "timeless"):
        return lq_commitment(
            model=model,
            target_vars=target_vars,
            weights=weights,
            instruments=instruments,
            beta=beta,
            policy_eq=policy_eq,
            **kwargs,
        )
    else:
        raise ValueError(
            f"Unknown policy rule '{rule}'. Supported regimes are 'discretion' and 'commitment'."
        )

