"""Generic Bayesian DSGE estimator via Random-Walk Metropolis-Hastings.

Model-agnostic. Mode refinement (scipy.optimize.minimize, L-BFGS-B) →
numerical Hessian → proposal cov c²·H⁻¹ (fallback diag(prior_stds²) if
H not PD) → multi-chain RW-MH via puremacro.mcmc.random_walk_metropolis.

Kalman initialisation
---------------------
A solved linear DSGE is stationary by construction, so the state vector
has a well-defined unconditional distribution and the Kalman recursion
must start from it: ``P0`` solves the discrete Lyapunov equation
``P = T P T' + R Q R'`` and ``a0`` solves ``(I - T) a0 = c``.  This module
computes that per parameter draw and passes it to
:func:`puremacro.state_space.kalman_filter` explicitly.

This matters for the *level* of the likelihood, not just its precision.
``kalman_filter``'s own default is the approximately-diffuse
``P0 = 1e6 * I``, which makes ``loglik`` a function of an arbitrary tuning
constant: on Smets-Wouters (2007) the log-likelihood moves by roughly
-47 points for every factor of 100 in that constant and never converges.
Marginal likelihoods, Bayes factors and any model comparison built on
such a number are meaningless.  ``kalman_filter``'s default is unchanged
(nowcast/forecast callers rely on it); only this driver overrides it.

If a draw's transition matrix has a (near-)unit root the Lyapunov solve
has no bounded solution; the driver then falls back to ``kalman_filter``'s
diffuse default and says so once, by name, in a ``UserWarning``.

This module hosts the helpers that were previously inlined in
``puremacro.dsge.sw07_estimate`` but contained nothing SW07-specific:
``_vec_to_dict``, ``_make_neg_log_posterior``, ``_initial_vec_from_dict``,
``_nearest_pd``, ``_find_finite_start``.
"""
from __future__ import annotations

import copy
import functools
import math
import warnings
from dataclasses import is_dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning

from puremacro._warnings import _caller_stacklevel
from puremacro.dsge.mode import find_mode as _find_mode

from puremacro.dsge._moments import _state_covariance
from puremacro.dsge._results import DSGEPosteriorResult
if TYPE_CHECKING:
    from puremacro.dsge._results import NUTSResult
    from puremacro.dsge.smc import SMCResult
from puremacro.dsge.priors import (
    log_prior, prior_stds, param_bounds, param_names, _validate_priors,
)
from puremacro.dsge.build import LinearModel, ModelError, SteadyStateError
from puremacro.dsge.klein import BlanchardKahnError, KleinResidualError
from puremacro.dsge.occbin import (
    OccBinConstraint,
    PiecewiseKalmanResult,
    piecewise_kalman_filter,
    DifferentiableOccBinResult,
    solve_differentiable_occbin,
    # Every constrained regime at the reference's steady state; shared with
    # solve_differentiable_occbin's finite-difference gradient.
    _constrained_regime_at,
    _RegimeWarning,
    _SetupWarning,
    _agrees_with_peg,
    _extract_model_matrices,
    _follow_peg,
    _peg_threshold,
    _side,
    _resolve_user_constraints,
    _warn_deviations_for_levels,
    _warn_threshold_off_peg,
)
from puremacro.dsge.observation import (
    _measurement_constants, _measurement_covariance, _unknown_observables, declared_measurement_error,
)
from puremacro.mcmc import _chain_streams, random_walk_metropolis
from puremacro.numerics import _curvature_steps, numerical_hessian
from puremacro.state_space import (
    StateSpaceModel, _covariance_rank, _kalman_filter, _singular_innovation_message,
)



# Finite stand-in for +inf handed to the mode optimiser (Dynare's
# ``objective_function_penalty_base`` pattern).  L-BFGS-B cannot
# finite-difference a gradient across an infinite value: when a trial step
# leaves the feasible region the objective is +inf, the difference quotient
# is inf/nan, and scipy stops at iteration 1 reporting ``success=True`` at
# the caller's own starting point.  A large finite value keeps the
# quasi-Newton step arithmetic well defined and, where it cannot rescue the
# step, turns that false "success" into an honest abnormal termination.
#
# Measured on Smets-Wouters (2007): with the stationary P0 in place the
# search runs its full 100 iterations either way, so the penalty is not
# what unblocks that model -- the initialisation is.  The penalty is kept
# because it is strictly more honest, and it is confined to the optimiser:
# the MCMC target keeps +inf/-inf so an infeasible draw is still rejected
# outright, and a penalised point is never accepted as the mode because it
# cannot improve on a finite starting value.
_OPT_PENALTY = 1e10

# Below this spectral radius the Lyapunov solve for P0 is trusted.
_STATIONARITY_TOL = 1e-8

# Exceptions that mean "this parameter draw has no likelihood" in the
# particle-SMC route: no unique stable solution (BlanchardKahnError,
# KleinResidualError), a steady state that cannot be found
# (SteadyStateError, including StructuralSingularityError), a singular or
# non-finite linear-algebra step (LinAlgError, ArithmeticError:
# FloatingPointError, OverflowError, ZeroDivisionError). Such a draw scores
# -inf; any other exception is a defect, not a draw (see estimate_dsge).
_PF_DRAW_FAILURES: tuple[type[BaseException], ...] = (
    np.linalg.LinAlgError,
    ArithmeticError,
    BlanchardKahnError,
    KleinResidualError,
    SteadyStateError,
    ModelError,
)


def _stationary_init(model: StateSpaceModel) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Unconditional ``(a0, P0)`` of a stable linear state-space model.

    Solves ``P = T P T' + R Q R'`` and ``(I - T) a0 = c``.  Returns
    ``(None, None)`` — never a silently wrong matrix — when the transition
    matrix is not comfortably inside the unit circle, when the Lyapunov
    solve fails or returns a non-finite/non-residual-checked answer, or
    when ``(I - T)`` is singular.  Callers must treat ``(None, None)`` as
    "no unconditional distribution exists" and say so.
    """
    T = np.asarray(model.T, dtype=float)
    m = T.shape[0]
    if not np.all(np.isfinite(T)):
        return None, None
    try:
        rho = float(np.max(np.abs(np.linalg.eigvals(T))))
    except np.linalg.LinAlgError:
        return None, None
    if not np.isfinite(rho) or rho > 1.0 - _STATIONARITY_TOL:
        return None, None

    R = np.eye(m) if model.R is None else np.asarray(model.R, dtype=float)
    try:
        P0 = _state_covariance(T, R, np.asarray(model.Q, dtype=float))
    except (np.linalg.LinAlgError, ValueError):
        return None, None

    c = np.asarray(model.c, dtype=float).ravel()
    if np.any(c != 0.0):
        try:
            a0 = np.linalg.solve(np.eye(m) - T, c)
        except np.linalg.LinAlgError:
            return None, None
        if not np.all(np.isfinite(a0)):
            return None, None
    else:
        a0 = np.zeros(m)
    return a0, P0


def _vec_to_dict(
    vec: np.ndarray,
    names: Sequence[str],
    fixed_params: dict | None = None,
) -> dict:
    """Combine an estimated-param vector with fixed params into a single dict."""
    if len(vec) != len(names):
        raise ValueError(f"vec length {len(vec)} doesn't match {len(names)} names")
    out = dict(fixed_params or {})
    for nm, val in zip(names, vec):
        out[nm] = float(val)
    return out


class _LikelihoodFailure:
    """Records what happened to infeasible parameter draws, for diagnostics.

    ``_make_neg_log_posterior`` has to turn every failed draw into a
    non-finite objective value, which throws away the filter's own
    diagnosis.  Keeping the last exception lets the driver re-raise it
    (chained) instead of telling the user to "pick a better starting
    point" for a model that is, say, stochastically singular.

    It also counts the evaluations: ``outside`` are those with zero prior
    density, ``invalid`` those with positive prior density and no
    likelihood (indeterminacy, no steady state, a singular filter step).
    The second kind truncates the prior, so its share is reported.
    """

    __slots__ = ("exc", "vec", "evaluations", "outside", "invalid")

    def __init__(self) -> None:
        self.exc: BaseException | None = None
        self.vec: np.ndarray | None = None
        self.reset_counts()

    def reset_counts(self) -> None:
        self.evaluations = 0
        self.outside = 0
        self.invalid = 0

    def record(self, exc: BaseException, vec: np.ndarray) -> None:
        self.exc = exc
        self.vec = np.array(vec, dtype=float, copy=True)

    def count(self, target: Callable[[np.ndarray], float], priors: dict,
              names: Sequence[str]) -> Callable[[np.ndarray], float]:
        """``target`` with every evaluation classified; its value is unchanged."""
        def counted(vec: np.ndarray) -> float:
            value = target(vec)
            self.note(value, vec, priors, names)
            return value
        return counted

    def note(self, value: float, vec: np.ndarray, priors: dict, names: Sequence[str]) -> None:
        self.evaluations += 1
        if np.isfinite(value):
            return
        if np.isfinite(log_prior(_vec_to_dict(vec, names), priors)):
            self.invalid += 1
        else:
            self.outside += 1


#: Share of proposals with positive prior density but no likelihood above
#: which ``estimate_dsge`` warns.
_INVALID_SHARE_WARN = 0.05


def _warn_invalid_share(failure: _LikelihoodFailure) -> None:
    """Say how much of the prior the model could not be solved on, if it matters."""
    inside = failure.evaluations - failure.outside
    if inside <= 0 or failure.invalid < _INVALID_SHARE_WARN * inside:
        return
    last = (f" The last failure was {type(failure.exc).__name__}: {failure.exc}"
            if failure.exc is not None else "")
    warnings.warn(
        f"estimate_dsge: {failure.invalid} of {inside} proposals inside the prior "
        f"support ({failure.invalid / inside:.0%}) had no likelihood and were rejected: "
        "the model has no unique stable solution, no steady state or a singular filter "
        "step there. The posterior is the one under a prior truncated to the solvable "
        "region, and a marginal likelihood counts the rest of the prior mass as zero "
        "likelihood. If that is not intended, move the prior or its bounds into the "
        "solvable region. Counts are in res.invalid_evaluations and res.n_evaluations."
        + last,
        UserWarning,
        stacklevel=3,
    )


#: What the warning of ``klein_solve`` about a unit root always says.
_UNIT_ROOT_TEXT = "were admitted to the stable block"


class _OncePerEstimation:
    """Shows the warning of ``klein_solve`` about a unit root once for a whole estimation.

    The model is solved again at every trial point and every draw, and each solution of a
    model with a unit root repeats that warning: hundreds of copies in one estimation, among
    which the other warnings are lost. Only that message is held back, by its text, and only
    where it is about to be shown, so every filter of the user applies as it did.
    """

    def __init__(self) -> None:
        self.given = False

    def __call__(self, f: Callable[..., Any]) -> Callable[..., Any]:
        """``f`` with the copies after the first one, in any function wrapped here, not shown."""
        @functools.wraps(f)
        def solved(*args: Any, **kwargs: Any) -> Any:
            show = warnings.showwarning
            if getattr(show, "once", None) is self:        # called from another of them
                return f(*args, **kwargs)

            def first(message: Any, category: Any, filename: Any, lineno: Any,
                      file: Any = None, line: Any = None) -> None:
                if _UNIT_ROOT_TEXT in str(message):
                    if self.given:
                        return
                    self.given = True
                show(message, category, filename, lineno, file, line)

            setattr(first, "once", self)
            warnings.showwarning = first
            try:
                return f(*args, **kwargs)
            finally:
                warnings.showwarning = show
        return solved


def _filter_or_refuse(
    y: np.ndarray, ssm: StateSpaceModel, a0: np.ndarray | None, P0: np.ndarray | None,
    caller: str,
) -> dict:
    """The Kalman filter, raising where the model itself has no likelihood for the data.

    An innovation covariance that is singular through the sample (a shock standard
    deviation of exactly zero, say) gives data off the exact relation it implies zero
    density. The regularised number the filter goes on with is not a likelihood, and its
    size depends on the units of the data. Singular periods at the start only are a matter
    of the initial distribution (an approximately diffuse one is large enough to drown a
    small measurement error in rounding) and are reported as ``kalman_filter`` does.
    """
    out = _kalman_filter(y, ssm, a0, P0, 1e6, None)
    periods = out["singular_periods"]
    if len(periods):
        message = _singular_innovation_message(caller, periods, len(y))
        if 2 * len(periods) > len(y):
            raise np.linalg.LinAlgError(message)
        warnings.warn(message, UserWarning, stacklevel=3)
    return out


def _make_neg_log_posterior(
    y: np.ndarray,
    observation_eq: Callable[[dict], StateSpaceModel],
    priors: dict,
    names: Sequence[str],
    fixed_params: dict | None,
    *,
    penalty: float = np.inf,
    failure: "_LikelihoodFailure | None" = None,
    caller: str = "estimate_dsge",
    presample: int = 0,
    lik_init: str = "stationary",
    diffuse_scale: float = 10.0,
):
    """Closure returning -log_posterior(vec).

    With ``lik_init="stationary"`` (default) the Kalman recursion is started
    from the model's **unconditional** state distribution
    (:func:`_stationary_init`), not from ``kalman_filter``'s
    approximately-diffuse ``P0 = 1e6 * I``; see the module docstring for why
    the likelihood level depends on that choice. A draw whose transition
    matrix has a (near-)unit root has no unconditional distribution — the
    diffuse default is used for it and a ``UserWarning`` naming ``caller`` is
    emitted once per closure. ``lik_init="diffuse"`` starts every draw from
    ``P0 = diffuse_scale * I`` (Dynare's ``lik_init=2`` with its default
    ``Harvey_scale_factor = 10``) and ``a0`` at the state steady state.

    ``presample`` (Dynare's option of the same name) runs the filter through
    the first ``presample`` rows of ``y`` from that initialisation and drops
    their likelihood contributions: the likelihood is that of
    ``y[presample:]`` conditional on ``y[:presample]``. New in 4.6.0.

    ``penalty`` is the value returned when a draw is infeasible.  It is
    ``+inf`` for the MCMC target (an infeasible draw must be rejected) and
    a large finite number for the mode optimiser (L-BFGS-B cannot
    finite-difference across ``inf`` and would stop at iteration 1).
    """
    if lik_init not in ("stationary", "diffuse"):
        raise ValueError(f"{caller}: lik_init must be 'stationary' or 'diffuse', got {lik_init!r}")
    presample = int(presample)
    if presample < 0 or presample >= len(y):
        raise ValueError(f"{caller}: presample must lie in [0, {len(y) - 1}], got {presample}")
    warned = [False]

    def neg_log_post(vec: np.ndarray) -> float:
        try:
            params = _vec_to_dict(vec, names, fixed_params)
        except ValueError:
            return penalty
        lp = log_prior(params, priors)
        if not np.isfinite(lp):
            return penalty
        try:
            ssm = observation_eq(params)
            a0, P0 = _stationary_init(ssm)
            if lik_init == "diffuse":
                m_states = ssm.T.shape[0]
                a0 = np.zeros(m_states) if a0 is None else a0
                P0 = float(diffuse_scale) * np.eye(m_states)
            elif P0 is None and not warned[0]:
                warned[0] = True
                warnings.warn(
                    f"{caller}: the transition matrix at some parameter "
                    "draws has a (near-)unit root, so the state has no "
                    "unconditional covariance; kalman_filter's diffuse "
                    "P0 = 1e6*I is used for those draws instead. The "
                    "log-likelihood LEVEL of such draws depends on that "
                    "arbitrary constant and is not comparable across "
                    "models -- treat any marginal likelihood built on it "
                    "as invalid.",
                    UserWarning,
                    stacklevel=2,
                )
            if presample > 0:
                pre = _filter_or_refuse(y[:presample], ssm, a0, P0, caller)
                # One-step-ahead state after the last presample observation.
                a0, P0 = pre["a_pred"][-1], pre["P_pred"][-1]
                out = _filter_or_refuse(y[presample:], ssm, a0, P0, caller)
            else:
                out = _filter_or_refuse(y, ssm, a0, P0, caller)
            ll = out["loglik"]
        except (np.linalg.LinAlgError, ValueError, RuntimeError,
                ZeroDivisionError, FloatingPointError) as exc:
            if failure is not None:
                failure.record(exc, vec)
            return penalty
        if not np.isfinite(ll):
            return penalty
        return -(ll + lp)
    return neg_log_post


def _regime_models(regimes: Any) -> list[Any]:
    """The constrained models of an estimation, given alone, in a sequence or in a mapping."""
    models = list(regimes.values()) if isinstance(regimes, Mapping) else regimes
    return list(models) if isinstance(models, (list, tuple)) else [models]


def _regime_parameters(regimes: Any) -> set[str]:
    """The parameters that the constrained model or models of an estimation declare.

    A bound may be declared, and estimated, in the model that uses it alone.
    Models that cannot be solved again at other values count for nothing.
    """
    return {str(k) for m in _regime_models(regimes) if getattr(m, "_dynare_equations", None) is not None
            for k in (getattr(m, "_params", None) or {})}


def _occbin_noise(
    model: Any, regimes: Any, names: Sequence[str], fixed: Mapping[str, float],
    observed_vars: Sequence[str], measurement_error: Mapping[str, float] | None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Measurement-error standard deviations and the estimated names that replace them.

    ``measurement_error`` or, when it is ``None``, what the model declares, as
    in ``method="kalman"``; ``{"ME_y": "y"}`` for each ``stderr`` of an
    observable among the names. A name that neither the model nor the constrained
    ones in ``regimes`` have is an error: its posterior would be its prior. So is a
    name that the ``steady_state_model`` block of one of them computes, as in
    ``method="kalman"``: the block would replace every value given for it.
    """
    from puremacro.dsge.dynare import _declared_dag, _estimated_kind

    kinds = {str(nm): _estimated_kind(model, str(nm)) for nm in [*names, *fixed]}
    own = _regime_parameters(regimes)
    unknown = [nm for nm in names if kinds[str(nm)] is None and str(nm) not in own]
    if unknown:
        raise ModelError(
            f"estimate_dsge: priors are given for {unknown}, which are neither parameters of the "
            f"reference or the constrained model nor SE_<shock>, CORR_<shock>_<shock> or "
            f"ME_<variable>, so they could not change the likelihood. Model parameters: "
            f"{sorted(own | set(getattr(model, '_params', None) or {}))}."
        )
    for dag in map(_declared_dag, [model, *_regime_models(regimes)]):
        if getattr(dag, "calibrated_parameters", ()):
            dag.validate_overrides({nm: 0.0 for nm in kinds if nm in dag.parameters})
    noise = _errors_of(model, observed_vars, measurement_error)
    estimated = {nm: kind[1][0] for nm, kind in kinds.items() if kind and kind[0] == "stderr_obs"}
    _measurement_covariance(observed_vars, {**noise, **dict.fromkeys(estimated.values(), 0.0)},
                            "estimate_dsge")
    return noise, estimated


def _errors_of(
    model: Any, observed_vars: Sequence[str], measurement_error: Mapping[str, float] | None,
) -> dict[str, float]:
    """Measurement errors given in the call or, when there are none, those ``model`` declares.

    ``var y; stderr sy;`` moves with ``sy``, so ``model`` is the one solved at the draw.
    """
    return dict(declared_measurement_error(model, observed_vars) if measurement_error is None
                else measurement_error)


def _parameters_of_the_shocks_block(models: Sequence[Any]) -> tuple[set[str], set[str]]:
    """Parameters that only the ``shocks`` block uses: those of the shocks, those of measurement errors.

    No equation and no steady state of ``models`` has them. A parameter whose only use is to
    compute such a parameter in a ``steady_state_model`` block is one of them. The block is that
    of the first model.
    """
    from puremacro.dsge.dynare import _declared_dag

    dags = [dag for dag in map(_declared_dag, models) if dag is not None]
    if not dags:
        return set(), set()
    config, variables = dags[0].shocks_config, set(dags[0].variables)
    elsewhere: set[str] = set()
    computed: dict[str, set[str]] = {}      # a parameter that a block computes: what it is computed from
    for dag in dags:
        for expression in dag.equations:
            elsewhere |= expression.parameters()
        for target, expression in (dag.steady_state_model or {}).items():
            if target in getattr(dag, "calibrated_parameters", ()):
                computed.setdefault(target, set()).update(expression.parameters())
            else:
                elsewhere |= expression.parameters()
    of_errors = {name for kind in ("stderrs", "variances") for target, e in config.get(kind, {}).items()
                 if target in variables for name in e.parameters()}
    of_shocks = {name for kind in ("stderrs", "variances", "covariances", "correlations")
                 for target, e in config.get(kind, {}).items()
                 if target not in variables for name in e.parameters()}

    def moved_by(name: str, seen: frozenset[str] = frozenset()) -> set[str]:
        """``name`` and the computed parameters that follow it."""
        follow = {target for target, inputs in computed.items() if name in inputs and target not in seen}
        return {name}.union(*(moved_by(target, seen | {name}) for target in follow))

    reach = {name: moved_by(name) for name in of_errors | of_shocks | set().union(*computed.values())}
    only = {name for name, moved in reach.items() if not moved & elsewhere}
    return ({name for name in only if reach[name] & of_shocks},
            {name for name in only if reach[name] & of_errors})


def _warn_replaced_moments(
    caller: str, model: Any, names: Sequence[str], measurement_error: Any, regimes: Any = None,
) -> None:
    """Name the estimated parameters whose only role something else takes away.

    ``shock_cov=`` replaces the covariance of the ``shocks`` block and ``measurement_error=`` its
    measurement errors, and an estimated ``SE_``, ``CORR_`` or ``ME_`` name replaces the entry of
    the block that it names. A parameter that nothing but the block uses may then move nothing.
    The equations of the constrained models in ``regimes`` count as a use.
    """
    from puremacro.dsge.dynare import _declared_dag, _draw_shock_cov, _estimated_kind, _shock_moments_at

    if _declared_dag(model) is None:
        return
    in_the_block = set().union(*_parameters_of_the_shocks_block([model, *_regime_models(regimes)]))
    own = getattr(model, "_params", None) or {}
    kinds = {str(nm): _estimated_kind(model, str(nm)) for nm in names}
    others = [nm for nm, kind in kinds.items() if kind is not None and kind[0] != "param"]
    # Any value shows whether an estimated standard deviation or correlation hides the block's.
    se = {kind[1][0]: 1.0 for kind in kinds.values() if kind is not None and kind[0] == "stderr_shock"}
    corr = {(kind[1][0], kind[1][1]): 0.5 for kind in kinds.values()
            if kind is not None and kind[0] == "corr_shock"}
    measured = {kind[1][0] for kind in kinds.values() if kind is not None and kind[0] == "stderr_obs"}
    given, drawn = [], []
    for name in (str(nm) for nm in names if str(nm) in in_the_block and str(nm) in own):
        value = float(own[name])
        moved = {**own, name: 0.999 * value if value else 1e-3}
        (cov, errors, _), (cov_moved, errors_moved, _) = (
            _shock_moments_at(model, at, [name]) for at in (own, moved))
        same_cov = cov is cov_moved or (
            cov is not None and cov_moved is not None and np.array_equal(cov, cov_moved))
        if same_cov and (measurement_error is not None or errors == errors_moved):
            given.append(name)
            continue
        if not same_cov and (se or corr) and cov is not None and cov_moved is not None:
            one, two = (_draw_shock_cov(model, np.asarray(c, dtype=float), se, corr)
                        for c in (cov, cov_moved))
            same_cov = bool(np.allclose(one, two, rtol=1e-9, atol=0.0))
        left, left_moved = ({v: sd for v, sd in (e or {}).items() if v not in measured}
                            for e in (errors, errors_moved))
        if same_cov and (measurement_error is not None or left == left_moved):
            drawn.append(name)
    for idle, cause, remedy in (
        (given, "a value given in Python (shock_cov= or measurement_error=) replaces",
         "Leave the value given in Python out, or do not estimate them: leave them out of priors= "
         "or of the estimated_params block."),
        (drawn, f"the estimated {others} replace",
         "Estimate one or the other: leave these parameters or those names out of priors= or of "
         "the estimated_params block."),
    ):
        if idle:
            warnings.warn(
                f"{caller}: {idle} appear only in the shocks block, and {cause} what the block "
                "declares there. The likelihood does not depend on them and their posterior is "
                f"their prior. {remedy}",
                UserWarning,
                stacklevel=4,
            )


def _require_resolvable(model: Any, names: Sequence[str]) -> None:
    """Refuse a model whose equations are not there to be solved at other parameter values."""
    structural = [nm for nm in names if nm in (getattr(model, "_params", None) or {})]
    if structural and getattr(model, "_dynare_equations", None) is None:
        raise ModelError(
            f"estimate_dsge: estimating {structural} with an occasionally binding constraint needs "
            "a reference model from load_mod or build_dynare, which can be solved again at each "
            "draw. This one cannot, and its likelihood would not depend on those parameters."
        )


def _threshold_follows_peg(constraint: OccBinConstraint, ref_model: Any, cons_model: Any) -> bool:
    """Whether the threshold is, at the calibration, the bound the constrained model sets."""
    ref_mats = _extract_model_matrices(ref_model)
    cons_mats = tuple(_extract_model_matrices(cons_model, ref_model=ref_model)[:5])
    variables = list(ref_mats[6])
    return constraint.variable in variables and _agrees_with_peg(
        constraint, _peg_threshold(ref_mats, cons_mats, variables.index(constraint.variable)))


def _make_piecewise_neg_log_posterior(
    data: pd.DataFrame,
    m_unconstrained: Any,
    m_constrained_dict: Any,
    constraints: Any,
    priors: dict,
    names: Sequence[str],
    fixed_params: dict | None,
    observed_vars: Sequence[str],
    horizon: int = 30,
    penalty: float = np.inf,
    failure: _LikelihoodFailure | None = None,
    measurement_error: Mapping[str, float] | None = None,
    prefilter: bool = False,
    ridge: float = 0.0,
    max_regime_iter: int = 20,
):
    from puremacro.dsge.dynare import (
        _resolve_dynare_model, _shock_scale_overrides, _with_shocks_at_own,
    )

    m_unconstrained = _with_shocks_at_own(m_unconstrained, names)
    base_params = dict(getattr(m_unconstrained, "_params", None) or getattr(m_unconstrained, "params", None) or {})
    if fixed_params:
        base_params.update({k: float(v) for k, v in fixed_params.items()})

    if isinstance(m_constrained_dict, Mapping):
        regimes = dict(m_constrained_dict)
    elif isinstance(m_constrained_dict, (list, tuple)):
        regimes = {f"c_{i}": m_k for i, m_k in enumerate(m_constrained_dict)}
    else:
        regimes = {"c_0": m_constrained_dict}
    given = _resolve_user_constraints(list(regimes.items()), constraints, "estimate_dsge")
    follow = {k for k, c in given.items() if _threshold_follows_peg(c, m_unconstrained, regimes[k])}
    _require_resolvable(m_unconstrained, names)
    _, noise_names = _occbin_noise(
        m_unconstrained, regimes, names, fixed_params or {}, observed_vars, measurement_error)

    def filter_at(par_dict: Mapping[str, float]) -> PiecewiseKalmanResult:
        """The filter at these values of the estimated and the fixed parameters."""
        curr_params = dict(base_params)
        curr_params.update(par_dict)

        # SE_<shock> / CORR_<s1>_<s2> draws are not parameters of the
        # equations: they set the shock covariance, the declared
        # correlations kept (Dynare's rule). Handed to the re-solve as
        # parameters they changed nothing, and Q stayed the declared
        # covariance at every draw.
        structural, cov = _shock_scale_overrides(m_unconstrained, curr_params)
        draw = {k: v for k, v in par_dict.items() if k in structural}
        if getattr(m_unconstrained, "_dynare_equations", None) is not None:
            # The shared re-solve: the reference steady state follows the
            # parameters, the draw's (else the declared) shock covariance
            # is carried and a lag calibrated to 0 stays a state.
            ref_m = _resolve_dynare_model(m_unconstrained, structural, strict=False,
                                          shock_cov=cov)
        else:
            ref_m = m_unconstrained

        # Every constrained regime is linearised at the reference's steady
        # state at this draw (OccBin's single linearisation point), never
        # at the calibration's.
        cons_dict = {
            k: _constrained_regime_at(m_k, ref_m, draw, base_params)
            for k, m_k in regimes.items()
        }
        # A threshold that is the bound of the constrained model at the
        # calibration is its bound at every draw.
        bounds = {
            k: _follow_peg(c, ref_m, cons_dict[k]) if k in follow else c
            for k, c in given.items()
        }
        sd = {**_errors_of(ref_m, observed_vars, measurement_error),
              **{v: float(par_dict[nm]) for nm, v in noise_names.items()}}

        # The draw's shock covariance, else the declared one (a .mod
        # ``shocks;`` block), never piecewise_kalman_filter's identity
        # default.
        q_cov = cov if cov is not None else getattr(ref_m, "_shock_cov", None)
        return piecewise_kalman_filter(
            ref_m,
            cons_dict,
            data,
            varobs=observed_vars,
            constraints=bounds or None,
            horizon=horizon,
            max_regime_iter=max_regime_iter,
            H=_measurement_covariance(observed_vars, sd, "estimate_dsge")
            + float(ridge) * np.eye(len(observed_vars)),
            Q=None if q_cov is None else np.asarray(q_cov, dtype=float),
            prefilter=prefilter,
        )

    def neg_log_post(vec: np.ndarray) -> float:
        for nm, val in zip(names, vec):
            pr = priors[nm]
            if val < pr.lb or val > pr.ub:
                return penalty
        par_dict = _vec_to_dict(vec, names, fixed_params)
        lp = log_prior(par_dict, priors)
        if not np.isfinite(lp):
            return penalty

        try:
            with warnings.catch_warnings():
                # Reported once by estimate_dsge, not at every draw.
                warnings.simplefilter("ignore", _RegimeWarning)
                warnings.simplefilter("ignore", _SetupWarning)
                pkf_res = filter_at(par_dict)
            ll = pkf_res.log_likelihood
        except Exception as exc:
            if failure is not None:
                failure.record(exc, vec)
            return penalty

        if not np.isfinite(ll):
            if failure is not None:
                failure.record(ValueError(
                    "the model cannot produce the observed values at some date (a variable away "
                    "from the bound it is held at, or more observables than shocks without "
                    "measurement error)"), vec)
            return penalty
        return -(ll + lp)

    setattr(neg_log_post, "filter_at", filter_at)
    return neg_log_post


def _report_filter(neg_log_post: Any, par_dict: Mapping[str, float], ignore: type[Warning]) -> None:
    """Let the filter say at one point what the likelihood keeps quiet at every draw."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ignore)
        try:
            neg_log_post.filter_at(par_dict)
        except Exception:                # the draw has no likelihood: counted and reported elsewhere
            return


def _auto_build_pegged_model(ref_model: Any, constraint: OccBinConstraint) -> Any:
    """The regime in which ``constraint.variable`` stays at its threshold.

    The threshold is a deviation from the steady state, as everywhere in
    OccBin, so the peg is at the steady state plus the threshold. It replaces
    the equation that sets the variable in the reference model: the only one
    it appears in at date t or, among several, the only one without
    expectations, such as the policy rule next to an Euler equation. When the
    model does not single one out, ``ValueError``.
    """
    from puremacro.dsge.dynare import build_dynare

    if getattr(ref_model, "_dynare_equations", None) is None:
        return ref_model

    var_name = constraint.variable
    thresh = float(constraint.threshold)
    variables = list(ref_model.variables)
    if var_name not in variables:
        return ref_model
    idx_var = variables.index(var_name)

    A_p_0, A_0_0, _, _, _, ss_0, _, _ = _extract_model_matrices(ref_model)
    cand_rows = [int(r) for r in np.flatnonzero(np.abs(A_0_0[:, idx_var]) > 1e-12)]
    if len(cand_rows) > 1:
        cand_rows = [r for r in cand_rows if not np.any(np.abs(A_p_0[r]) > 1e-12)]
    if len(cand_rows) != 1:
        raise ValueError(
            f"estimate_dsge: it is not clear which equation of the model stops holding when "
            f"{var_name} is at its bound. Pass the constrained model, the same model with "
            f"{var_name} at its bound in place of that equation, as m_constrained_dict="
            "{'bound': model}."
        )
    eq_row = cand_rows[0]
    peg = float(ss_0[idx_var]) + thresh

    orig_eqs = ref_model._dynare_equations

    def constrained_eqs(lead, curr, lag, shocks, params):
        res = list(orig_eqs(lead, curr, lag, shocks, params))
        val = getattr(curr, var_name) if hasattr(curr, var_name) else curr[var_name]
        res[eq_row] = val - peg
        return res

    # Linearised at the reference's steady state, OccBin's single
    # linearisation point: the peg enters through the constant
    # ``var_ss - peg`` evaluated there. Moving ``var_name`` to the peg
    # in the linearisation point (as up to 4.3.0) changed the Jacobian of
    # every other row in which it enters nonlinearly, and those rows were
    # then spliced into the binding regime as if the peg had rewritten them.
    ss = {str(k): float(v) for k, v in ref_model.steady_state.items()}
    return build_dynare(
        constrained_eqs,
        variables=ref_model.variables,
        shocks=ref_model.shocks,
        params=ref_model._params or {},
        steady_state=ss,
        check_steady_state=False,
        method=getattr(ref_model, "method", "complex"),
        strict=False,
    )


def _make_differentiable_occbin_neg_log_posterior(
    data: pd.DataFrame,
    m_unconstrained: Any,
    constraint: OccBinConstraint,
    constrained_model: Any | None,
    priors: dict,
    names: Sequence[str],
    fixed_params: dict | None,
    observed_vars: Sequence[str],
    tau: float = 0.01,
    horizon: int | None = None,
    penalty: float = np.inf,
    failure: _LikelihoodFailure | None = None,
    sigma_meas: float = 0.05,
    shock_sequence: np.ndarray | None = None,
    measurement_error: Mapping[str, float] | None = None,
    prefilter: bool = False,
    ridge: float = 0.0,
    **kwargs: Any,
):
    from puremacro.dsge.dynare import (
        _resolve_dynare_model, _shock_scale_overrides, _with_shocks_at_own,
    )

    m_unconstrained = _with_shocks_at_own(m_unconstrained, names)
    base_params = dict(getattr(m_unconstrained, "_params", None) or getattr(m_unconstrained, "params", None) or {})
    if fixed_params:
        base_params.update({k: float(v) for k, v in fixed_params.items()})

    _require_resolvable(m_unconstrained, names)
    obs_list = list(observed_vars)
    noise, noise_names = _occbin_noise(
        m_unconstrained, constrained_model, names, fixed_params or {}, obs_list, measurement_error)

    # This likelihood conditions on the shock sequence (Gaussian measurement
    # error around the path it produces), so the shock covariance does not
    # enter it: an estimated SE_/CORR_ has its prior as its posterior. Said
    # once, by name, rather than left to look estimated.
    probe = {str(nm): 1.0 for nm in names}
    probe_structural, _ = _shock_scale_overrides(m_unconstrained, probe)
    # The same holds for a parameter that only scales shocks (`var e; stderr se;`), and not for one
    # that sets a measurement error.
    scales, of_errors = _parameters_of_the_shocks_block(
        [m_unconstrained, *_regime_models(constrained_model)])
    if measurement_error is None:
        scales -= of_errors
    unused = [str(nm) for nm in names
              if str(nm) in scales or (str(nm) not in probe_structural and str(nm) not in noise_names)]
    if unused:
        warnings.warn(
            f"estimate_dsge: {unused} scale the shocks, but the differentiable OccBin likelihood "
            "(NUTS with constraint=) conditions on the shock sequence, so it does not "
            "depend on them and their posterior is their prior. Do not estimate them (leave "
            "them out of priors= or of the estimated_params block), or use "
            "method='piecewise_kalman', whose likelihood takes the shock covariance from each draw.",
            UserWarning,
            stacklevel=3,
        )

    # estimate_dsge hands over ``m_constrained_dict or occbin_regimes``; the
    # smooth relaxation takes one constrained regime, so a one-entry mapping
    # or sequence is unwrapped rather than passed on as a container.
    if isinstance(constrained_model, Mapping) and len(constrained_model) == 1:
        constrained_model = next(iter(constrained_model.values()))
    elif isinstance(constrained_model, (list, tuple)) and len(constrained_model) == 1:
        constrained_model = constrained_model[0]

    y_target = data[obs_list].to_numpy(dtype=float)
    if constrained_model is None:
        _auto_build_pegged_model(m_unconstrained, constraint)   # refuses an ambiguous model here
        follow = False
    else:
        follow = _threshold_follows_peg(constraint, m_unconstrained, constrained_model)
        ref_mats = _extract_model_matrices(m_unconstrained)
        _warn_threshold_off_peg(
            constraint, ref_mats,
            tuple(_extract_model_matrices(constrained_model, ref_model=m_unconstrained)[:5]),
            "estimate_dsge")
    if not prefilter:
        levels = [float(m_unconstrained.steady_state[v]) for v in obs_list]
        _warn_deviations_for_levels(
            "estimate_dsge", obs_list, y_target,
            _measurement_constants(m_unconstrained, obs_list, levels, "estimate_dsge"),
            np.array([{**dict.fromkeys(obs_list, sigma_meas), **noise}[v] for v in obs_list]),
            {constraint.variable}, [(constraint.variable, float(constraint.threshold), _side(constraint))])
    observed = ~np.isnan(y_target)
    T_data = len(data)
    H = horizon if horizon is not None else max(T_data, 20)

    n_shocks = len(m_unconstrained.shocks)
    if shock_sequence is not None:
        # Names are read, and rows after the horizon reported, once and not at every draw.
        from puremacro.dsge.occbin import _shock_matrix
        sh_seq = _shock_matrix(shock_sequence, list(m_unconstrained.shocks), int(H))
    else:
        sh_cols = [s for s in m_unconstrained.shocks if s in data.columns]
        if len(sh_cols) == n_shocks:
            sh_seq = data[list(m_unconstrained.shocks)].to_numpy(dtype=float)
        else:
            sh_seq = np.zeros((H, n_shocks))
            warnings.warn(
                "estimate_dsge: NUTS with constraint= takes the shocks as given and none were: data has "
                f"no columns {list(m_unconstrained.shocks)} and there is no shock_sequence=. The model "
                "then stays at its steady state, the constraint never binds and the data say next to "
                "nothing about the parameters. Pass the shocks, or use method='piecewise_kalman', "
                "which estimates them.",
                UserWarning,
                stacklevel=3,
            )

    def neg_log_post(vec: np.ndarray) -> float:
        for nm, val in zip(names, vec):
            pr = priors[nm]
            if val < pr.lb or val > pr.ub:
                return penalty
        par_dict = _vec_to_dict(vec, names, fixed_params)
        lp = log_prior(par_dict, priors)
        if not np.isfinite(lp):
            return penalty

        curr_params = dict(base_params)
        curr_params.update(par_dict)

        try:
            # SE_/CORR_ draws set the shock covariance the re-solved reference
            # carries (as in the piecewise likelihood); they are kept out of
            # the parameters the equations see.
            structural, cov = _shock_scale_overrides(m_unconstrained, curr_params)
            draw = {k: v for k, v in par_dict.items() if k in structural}
            if getattr(m_unconstrained, "_dynare_equations", None) is not None:
                # The shared re-solve: the reference steady state follows the
                # parameters, the draw's (else the declared) shock covariance
                # is carried and a lag calibrated to 0 stays a state.
                ref_m = _resolve_dynare_model(m_unconstrained, structural, strict=False,
                                              shock_cov=cov)
            else:
                ref_m = m_unconstrained

            if constrained_model is not None:
                # Linearised at the reference's steady state at this draw,
                # OccBin's single linearisation point (the calibration's
                # steady state used to be kept here).
                cons_m = _constrained_regime_at(constrained_model, ref_m, draw, base_params)
            else:
                cons_m = _auto_build_pegged_model(ref_m, constraint)

            bound = _follow_peg(constraint, ref_m, cons_m) if follow else constraint
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", _SetupWarning)
                # A sample that ends at the bound needs the dates at which the spell ends.
                for periods in (H, H + 40):
                    occ_res = solve_differentiable_occbin(
                        ref_m, cons_m, bound, shock_sequence=sh_seq, tau=tau, horizon=periods, max_iter=100)
                    if occ_res.weights[-1] < 0.5:
                        break
            if not occ_res.converged:
                raise ModelError(
                    "the smooth path did not converge, so it does not solve the model. This "
                    "likelihood knows every shock from the first date, and with shocks at many "
                    "dates such a path may not exist. Use method='piecewise_kalman', in which "
                    "each shock is a surprise and is estimated, or a shorter sample")
            sim_df = occ_res.simulated_path
            sim_mat = sim_df[obs_list].iloc[:T_data].to_numpy(dtype=float)
            if not prefilter:
                # The path is in deviations from the steady state, the data are not.
                sim_mat = sim_mat + _measurement_constants(
                    ref_m, obs_list, [float(ref_m.steady_state[v]) for v in obs_list], "estimate_dsge")

            sd = {**dict.fromkeys(obs_list, sigma_meas),
                  **_errors_of(ref_m, obs_list, measurement_error),
                  **{v: float(par_dict[nm]) for nm, v in noise_names.items()}}
            var_meas = np.array([max(1e-6, sd[v] ** 2 + float(ridge)) for v in obs_list])
            # Independent errors: a missing entry is a factor left out.
            terms = np.log(2.0 * np.pi * var_meas) + (y_target - sim_mat) ** 2 / var_meas
            ll = -0.5 * float(np.sum(terms[observed]))
        except Exception as exc:
            if failure is not None:
                failure.record(exc, vec)
            return penalty

        if not np.isfinite(ll):
            return penalty
        return -(ll + lp)

    return neg_log_post



def _interior_point(value: float, spec, *, margin: float = 1e-3) -> float:
    """Clip ``value`` strictly inside ``[lb, ub]``, never returning +-inf.

    The margin shrinks with the width of a narrow support, and an infinite
    bound is simply not clipped against — which is what the old
    ``lb + 1e-3`` rule got wrong: for ``lb = -inf`` it returned ``-inf``,
    which then reached ``rng.uniform`` and raised ``OverflowError``.
    """
    lb = float(spec["lb"])
    ub = float(spec["ub"])
    width = ub - lb
    eps = margin if not np.isfinite(width) else min(margin, 0.01 * width)
    lo = lb + eps if np.isfinite(lb) else -np.inf
    hi = ub - eps if np.isfinite(ub) else np.inf
    if not np.isfinite(value):
        # Fall back to something finite and inside the box.
        if np.isfinite(lo) and np.isfinite(hi):
            value = 0.5 * (lo + hi)
        elif np.isfinite(lo):
            value = lo
        elif np.isfinite(hi):
            value = hi
        else:
            value = 0.0
    return float(np.clip(value, lo, hi))


def _initial_vec_from_dict(
    initial_params: dict,
    priors: dict,
    *,
    caller: str = "estimate_dsge",
) -> np.ndarray:
    """Build the initial parameter vector from a dict.

    A value outside its prior's ``[lb, ub]`` support, or a value the caller
    did not supply at all, is replaced by a point strictly inside the
    support **and a ``UserWarning`` naming the parameter, the value it was
    given and the value used instead** is emitted.  The old behaviour
    snapped silently to ``lb + 1e-3``, so the substituted number was
    reported back to the user as "the posterior mode" with nothing to say
    it had been changed — and for an unbounded prior it substituted
    ``-inf``.
    """
    vec = []
    for name, spec in priors.items():
        lb = float(spec["lb"])
        ub = float(spec["ub"])
        if not (lb < ub):
            raise ValueError(
                f"{caller}: prior {name!r} has lb={lb!r} >= ub={ub!r}; "
                "the support is empty."
            )
        val = initial_params.get(name)
        if val is None:
            fallback = _interior_point(float(spec["mean"]), spec)
            warnings.warn(
                f"{caller}: initial_params has no entry for {name!r}; "
                f"starting the mode search from {fallback!r} (the prior "
                "mean, clipped into the support).",
                UserWarning,
                stacklevel=2,
            )
            val = fallback
        else:
            val = float(val)
            if not (lb <= val <= ub):
                fallback = _interior_point(val, spec)
                warnings.warn(
                    f"{caller}: initial_params[{name!r}] = {val!r} is "
                    f"outside the prior support [{lb!r}, {ub!r}]; using "
                    f"{fallback!r} instead. The value you supplied has "
                    "zero prior density, so it cannot be a mode.",
                    UserWarning,
                    stacklevel=2,
                )
                val = fallback
        vec.append(float(val))
    return np.array(vec, dtype=float)


def _nearest_pd(
    A: np.ndarray,
    *,
    floor_rel: float = 1e-10,
    floor_abs: float | None = None,
) -> np.ndarray:
    """Nearest symmetric positive-definite matrix by an eigenvalue floor.

    Symmetrise, then clip the eigenvalues at
    ``max(floor_rel, floor_rel * lambda_max)``, raised to ``floor_abs``
    when one is given, and rebuild.  ``floor_abs`` is what keeps the
    *inverse* bounded: without it a flat or negative curvature direction
    becomes a proposal variance of order ``1/floor_rel``.  The result is
    verified positive definite before it is returned; a ``RuntimeError`` is
    raised if it is not.

    The previous Higham-style loop returned matrices whose minimum
    eigenvalue was **negative** — ``np.linalg.cholesky`` can succeed on a
    matrix with an ``O(-1e-9)`` eigenvalue, and the loop exited on that
    success — so the advertised "positive definite" contract was violated
    without any signal.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"_nearest_pd expects a square matrix, got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError(
            "_nearest_pd: matrix contains non-finite entries; it cannot be "
            "repaired into a positive-definite one."
        )
    B = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(B)
    floor = max(floor_rel, floor_rel * float(np.max(w)) if np.max(w) > 0 else floor_rel)
    if floor_abs is not None and np.isfinite(floor_abs) and floor_abs > 0.0:
        floor = max(floor, float(floor_abs))
    out = V @ np.diag(np.maximum(w, floor)) @ V.T
    out = 0.5 * (out + out.T)
    min_eig = float(np.min(np.linalg.eigvalsh(out)))
    if not (min_eig > 0.0):
        raise RuntimeError(
            f"_nearest_pd failed: repaired matrix still has minimum "
            f"eigenvalue {min_eig:.3e} <= 0."
        )
    return out


def _find_finite_start(
    neg_log_post,
    rng: np.random.Generator,
    priors: dict,
    max_tries: int = 200,
    *,
    failure: "_LikelihoodFailure | None" = None,
    caller: str = "estimate_dsge",
) -> np.ndarray:
    """Random points inside the prior box until neg_log_post is finite.

    Infinite prior bounds are replaced by ``mean +- 5*std`` (or the finite
    bound offset by ``10*std``) before sampling; handing ``rng.uniform``
    an infinite range raises ``OverflowError: high - low range exceeds
    valid bounds``, which is exactly what the default ``NormalPrior``
    bounds used to produce.

    Raises ``ValueError`` — chained to the last likelihood exception, when
    one was recorded — if no feasible point is found, instead of returning
    an infeasible fallback for the sampler to choke on downstream.
    """
    sample_box = []
    for spec in priors.values():
        lb = float(spec["lb"])
        ub = float(spec["ub"])
        mean = float(spec["mean"])
        std = float(spec["std"])
        if not np.isfinite(std) or std <= 0.0:
            std = 1.0
        if not np.isfinite(mean):
            mean = 0.0
        lo = lb if np.isfinite(lb) else (ub - 10.0 * std if np.isfinite(ub)
                                         else mean - 5.0 * std)
        hi = ub if np.isfinite(ub) else (lb + 10.0 * std if np.isfinite(lb)
                                         else mean + 5.0 * std)
        if not (lo < hi):
            lo, hi = mean - 5.0 * std, mean + 5.0 * std
        sample_box.append((float(lo), float(hi)))

    for _ in range(max_tries):
        vec = np.array([rng.uniform(lo, hi) for (lo, hi) in sample_box])
        if np.isfinite(neg_log_post(vec)):
            return vec
    # Hard fallback: prior means clipped to the interior of the support.
    vec = np.array([_interior_point(float(spec["mean"]), spec, margin=1e-6)
                    for spec in priors.values()])
    if np.isfinite(neg_log_post(vec)):
        return vec
    msg = (
        f"{caller}: no parameter vector with a finite log-posterior was "
        f"found in {max_tries} draws from the prior box, nor at the prior "
        "means. The log-posterior is -inf everywhere tried, so the model "
        "cannot be estimated as specified."
    )
    if failure is not None and failure.exc is not None:
        raise ValueError(
            msg + " The last failure from the state-space/Kalman step was: "
            f"{type(failure.exc).__name__}: {failure.exc}"
        ) from failure.exc
    raise ValueError(msg)


def _log_post_at(
    neg_log_post: Callable[[np.ndarray], float], x: np.ndarray,
) -> float | None:
    """The log posterior at the reported mode, for the Laplace marginal likelihood.

    Pass the ``+inf`` target, not the penalised one the optimiser sees: a finite
    penalty is a device for the search, not a value.
    """
    value = -float(neg_log_post(x))
    return value if np.isfinite(value) else None


#: Newton gain (log points) below which a point the search did not move from is
#: accepted as a mode. It bounds the error of a Laplace value taken there.
_STATIONARY_GAIN = 0.01
#: The same for the piecewise filter, whose likelihood jumps where a date changes regime.
_JUMP_GAIN = 0.5

def _search_mode(
    f: Callable[[np.ndarray], float], start: np.ndarray, method: str, priors: dict,
) -> Any:
    """One search for the minimum of ``f`` from ``start``, with the bounds of the priors.

    ``csminwel`` takes a unit matrix for the first curvature, so it searches in prior
    standard deviations from ``start``: a parameter of order 1e-4 next to one of order 1
    stopped it far from the mode. The other methods search in the parameters themselves.
    """
    bounds = param_bounds(priors)
    options: dict[str, Any] = {"maxiter": 100, "maxfun": 500 * len(start)}
    if method != "csminwel":
        return _find_mode(f, start, method=method, bounds=bounds, options=options)
    scale = np.array(list(prior_stds(priors).values()), dtype=float)
    scale[~(np.isfinite(scale) & (scale > 0.0))] = 1.0
    lower, upper = np.array(bounds, dtype=float).T

    def at(z: np.ndarray) -> np.ndarray:
        return np.clip(start + scale * z, lower, upper)

    found = _find_mode(lambda z: f(at(z)), np.zeros(len(start)), method=method, options=options,
                       bounds=list(zip((lower - start) / scale, (upper - start) / scale)))
    found.x = at(found.x)
    return found


#: How much worse than its start, in log points, a renewed search takes a point without a
#: likelihood to be.
_RENEWED_PENALTY = 1e3


def _renew_search(
    f: Callable[[np.ndarray], float], start: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    scale: np.ndarray, steps: np.ndarray,
) -> Any:
    """L-BFGS-B from ``start`` in units of ``scale``, a standard deviation for each parameter.

    The first move of L-BFGS-B has length one. In the units of the parameters that can be
    many standard deviations, to where the model has no likelihood, and the way back from
    a penalty of 1e10 ends within rounding of the start: the search reports convergence
    where it began. Here a point without a likelihood is ``_RENEWED_PENALTY`` worse than the
    start, and the slope is taken over ``steps``, in the units of the parameters, which
    :func:`_curvature_steps` made long enough for the rounding error of ``f``.
    """
    ceiling = float(f(start)) + _RENEWED_PENALTY

    def at(z: np.ndarray) -> np.ndarray:
        return np.clip(start + scale * z, lower, upper)

    def value(x: np.ndarray) -> float:
        out = float(f(x))
        return out if out < ceiling else ceiling

    def slope(z: np.ndarray) -> np.ndarray:
        """Central differences, one-sided next to a point without a likelihood."""
        x, here = at(z), None
        out = np.zeros(len(x))
        for i in range(len(x)):
            up, down = x.copy(), x.copy()
            up[i], down[i] = min(x[i] + steps[i], upper[i]), max(x[i] - steps[i], lower[i])
            high, low = value(up), value(down)
            if (high == ceiling) != (low == ceiling):
                here = value(x) if here is None else here
                if high == ceiling:
                    up, high = x, here
                else:
                    down, low = x, here
            if up[i] > down[i]:
                out[i] = scale[i] * (high - low) / (up[i] - down[i])
        return out

    found = _find_mode(lambda z: value(at(z)), np.zeros(len(start)), method="lbfgs", jac=slope,
                       options={"maxiter": 100, "maxfun": 500 * len(start)},
                       bounds=list(zip((lower - start) / scale, (upper - start) / scale)))
    found.x = at(np.asarray(found.x, dtype=float))
    # After a line search that fails, scipy can return the value of a trial point with the
    # point before it.
    found.fun = value(found.x)
    return found


#: The default mode search starts again from where its first round ended, and then from where
#: it ran out of iterations, from where a step along one parameter still gains more than
#: ``_STATIONARY_GAIN`` and from where the log posterior is not concave along one, up to this
#: many rounds in all, until one of them gains no more than ``_MODE_SEARCH_GAIN`` log points.
_MODE_SEARCH_ROUNDS = 5
_MODE_SEARCH_GAIN = 1e-3

#: Newton gain above which the curvature at such a point is not used at all: it
#: describes a slope, not the neighbourhood of a mode.
_NEAR_MODE_GAIN = 1.0


def _coordinate_newton_gains(
    neg_log_post: Callable[[np.ndarray], float],
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradient at ``x``, gain of a Newton step along each coordinate, and the steps used.

    The gain ``0.5 g_i^2 / H_ii`` is ``inf`` where the curvature is not positive or the
    stencil leaves the feasible region. It never exceeds the full Newton gain
    ``0.5 g' H^{-1} g``, and it costs ``2 n`` evaluations against the ``2 n (n + 1)`` of a
    full Hessian, so it decides first whether the point is worth one.
    """
    steps, grad, curvature = _curvature_steps(neg_log_post, x)
    gains = np.full(len(steps), np.inf)
    up = curvature > 0.0
    gains[up] = 0.5 * grad[up] ** 2 / curvature[up]
    return grad, gains, steps


def _regime_newton_gains(
    neg_log_post: Callable[[np.ndarray], float],
    x: np.ndarray,
    longest: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_coordinate_newton_gains` for the piecewise filter, with long steps.

    A date that enters or leaves the bound as a parameter moves makes the
    likelihood jump, by some tenths of a log point, and the mode is often on
    the edge of such a jump. A short step across it reads as an enormous
    curvature, and a proposal built on it does not leave the place. The step
    is therefore the longest, halved from ``longest``, over which the log
    posterior falls by one point at most: the curvature that matters for the
    chain, in which a jump weighs little.
    """
    steps, grad, curvature = _curvature_steps(neg_log_post, x)
    f0 = float(neg_log_post(x))
    for i in range(len(x)):
        move = np.zeros(len(x))
        move[i] = longest[i]
        while move[i] > steps[i]:
            up, down = float(neg_log_post(x + move)), float(neg_log_post(x - move))
            rise = 0.5 * (up + down) - f0
            if np.isfinite(rise) and rise <= 1.0:
                steps[i] = move[i]
                grad[i] = (up - down) / (2.0 * move[i])
                curvature[i] = 2.0 * rise / move[i] ** 2
                break
            move[i] *= 0.5
    gains = np.full(len(steps), np.inf)
    up_ = curvature > 0.0
    gains[up_] = 0.5 * grad[up_] ** 2 / curvature[up_]
    return grad, gains, steps


def _check_stochastic_singularity(
    y: np.ndarray,
    observation_eq: Callable[[dict], StateSpaceModel],
    params: dict,
    *,
    caller: str = "estimate_dsge",
) -> None:
    """Raise a named error when the model cannot generate the observables.

    With ``n`` observables the one-step-ahead innovation covariance is
    ``F = Z P Z' + H``; if the model's shocks plus measurement error span
    fewer than ``n`` dimensions of observable space then ``F`` is singular
    at *every* parameter vector, the likelihood is -inf everywhere, and
    the driver would otherwise report "no finite starting point" — a
    statement about the starting values for what is a structural property
    of the model.  ``rank(Z R Q R' Z' + H) < n`` is exactly that condition.

    Silent on anything it cannot evaluate: this is a diagnostic, never a
    gate.
    """
    n_obs = int(np.asarray(y).reshape(len(y), -1).shape[1])
    try:
        ssm = observation_eq(params)
        Z = np.asarray(ssm.Z, dtype=float)
        rqr_mat = ssm.Q if ssm.R is None else ssm.R @ ssm.Q @ ssm.R.T
        RQR = np.asarray(rqr_mat, dtype=float)
        H = np.asarray(ssm.H, dtype=float)
        F_gen = Z @ RQR @ Z.T + H
        if not np.all(np.isfinite(F_gen)):
            return
        rank = _covariance_rank(F_gen)
    except Exception:
        return
    if rank < n_obs:
        n_shocks = int(np.asarray(ssm.Q, dtype=float).shape[0])
        raise ValueError(
            f"{caller}: the model is stochastically singular -- "
            f"{n_obs} observed series are driven by a shock/measurement-"
            f"error covariance of rank {rank} (Q is {n_shocks}x{n_shocks}, "
            f"H has rank {_covariance_rank(H)}). The Kalman "
            "innovation covariance F is singular at every parameter "
            "vector, so the likelihood is -inf everywhere and no starting "
            "point can help. Add measurement error (a positive-definite "
            "H), add structural shocks, or drop observables until their "
            f"number is at most {rank}."
        )


#: Keyword options of the piecewise filter that estimate_dsge passes on.
_PIECEWISE_OPTIONS = ("measurement_error", "prefilter", "ridge", "horizon", "max_regime_iter")
# The options that the other methods read, besides the arguments that the call names.
_SMOOTH_OCCBIN_OPTIONS = ("measurement_error", "prefilter", "ridge", "horizon", "sigma_meas", "shock_sequence")
_NUTS_OPTIONS = ("target_accept", "max_tree_depth", "step_size", "adapt_step_size", "adapt_mass_matrix",
                 "record_warmup", "grad_method", "grad_eps", "grad_log_post_fn")
_PARTICLE_OPTIONS = ("n_particles_pf", "pf_method", "resampling_method", "stochastic_volatility",
                     "measurement_error", "n_particles_smc", "n_stages", "adaptive_tempering", "target_ess",
                     "lambda_tempering", "n_steps", "c_init", "ridge", "prefilter")
_OPTIONS_BY_METHOD: dict[str, tuple[str, ...]] = {
    "method='kalman'": (),
    "method='nuts'": _NUTS_OPTIONS,
    "method='nuts' with constraint=": _NUTS_OPTIONS + _SMOOTH_OCCBIN_OPTIONS,
    "method='piecewise_kalman'": _PIECEWISE_OPTIONS,
    "method='particle_smc'": _PARTICLE_OPTIONS,
}
# Names of other samplers, which puremacro.dsge.estimate() reads too.
_SAMPLER_NAMES = {"n_samples": "n_draws", "n_warmup": "burn_in", "warmup": "burn_in", "chains": "n_chains",
                  "random_seed": "seed"}


def _named_arguments(*functions: Callable) -> set[str]:
    """The arguments that ``functions`` name."""
    import inspect

    return {name for function in functions for name, parameter in inspect.signature(function).parameters.items()
            if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)}


def _options_with_effect(caller: str, method: str, constrained: bool, options: dict[str, Any],
                         arguments: set[str]) -> dict[str, Any]:
    """``options`` without the names that ``method`` does not read, which a warning gives.

    A misspelled option used to be dropped without a word, and the call estimated another
    model. ``arguments`` are the names that the caller reads itself. ``"particle_smc"``
    raised ``TypeError`` for such a name and still does. ``"piecewise_kalman"`` and an
    unknown method are refused in :func:`estimate_dsge`.
    """
    import difflib

    label = f"method={method!r}" + (" with constraint=" if method == "nuts" and constrained else "")
    if method == "piecewise_kalman":
        return options
    accepted = arguments.union(_OPTIONS_BY_METHOD.get(label, options))
    unused = [name for name in options if name not in accepted]
    if not unused:
        return options
    said = []
    for name in unused:
        owners = [other for other, names in _OPTIONS_BY_METHOD.items() if name in names]
        if len(owners) > 1 and owners[0] == "method='nuts'":
            del owners[1]               # With and without a constraint.
        close = [_SAMPLER_NAMES[name]] if name in _SAMPLER_NAMES else difflib.get_close_matches(
            name, sorted(accepted), n=1, cutoff=0.7)
        if caller == "estimate_dsge" and name in ("measurement_error", "prefilter", "ridge"):
            advice = "Put it in the state space that observation_eq returns."
        elif owners:
            advice = f"It belongs to {' and '.join(owners)}."
        elif close:
            advice = f"Did you mean {close[0]!r}?"
        elif _OPTIONS_BY_METHOD[label]:
            advice = f"The method takes {', '.join(_OPTIONS_BY_METHOD[label])}."
        else:
            advice = "Correct the name or remove it."
        said.append(f"{name!r} is not an option of {label} and has no effect. {advice}")
    text = f"{caller}: {' '.join(said)}"
    if method == "particle_smc":
        raise TypeError(text)
    # puremacro.dsge.estimate() comes here through model.estimate().
    warnings.warn(text, UserWarning, stacklevel=_caller_stacklevel())
    return {name: value for name, value in options.items() if name not in unused}


def _constraint_arguments(
    method: str, constraint: Any, constraints: Any, m_constrained_dict: Any, occbin_regimes: Any,
) -> tuple[OccBinConstraint | None, Any]:
    """``(constraint of the smooth likelihood, constraints of the piecewise filter)``.

    ``method="piecewise_kalman"`` takes one constraint or several from either
    argument, ``method="nuts"`` one; the other methods have a linear or a
    higher-order likelihood without constraints, and leaving them out unsaid
    would estimate another model.
    """
    regimes = m_constrained_dict or occbin_regimes
    if constraint is not None and constraints is not None and constraint is not constraints:
        raise ValueError("estimate_dsge: pass the constraint in constraint= or in constraints=, not in both.")
    given = constraint if constraint is not None else constraints
    if method == "piecewise_kalman":
        models = list(regimes.values()) if isinstance(regimes, Mapping) else regimes
        models = models if isinstance(models, (list, tuple)) else [models]
        if not models or any(m is None or isinstance(m, OccBinConstraint) for m in models):
            raise ValueError(
                "estimate_dsge: method='piecewise_kalman' needs the constrained model of each "
                "constraint, m_constrained_dict={'zlb': model}, where model is the reference model "
                "with the equation that stops holding replaced by the bound; the thresholds go in "
                "constraints={'zlb': OccBinConstraint(...)}."
            )
        return None, given
    if method == "nuts":
        if isinstance(given, (Mapping, list, tuple)):
            entries = list(given.values()) if isinstance(given, Mapping) else list(given)
            if len(entries) != 1:
                raise ValueError(
                    f"estimate_dsge: method='nuts' takes one occasionally binding constraint, not "
                    f"{len(entries)}; use method='piecewise_kalman'."
                )
            given = entries[0]
        if given is None and regimes:
            raise ValueError("estimate_dsge: method='nuts' needs the constraint= of the constrained model.")
        return given, None
    if given is not None or regimes:
        raise ValueError(
            f"estimate_dsge: method={method!r} has no occasionally binding constraints; use "
            "method='piecewise_kalman', or method='nuts' with constraint=."
        )
    return None, None


def _solver_of_draws(
    target: Any, observation_eq: Callable[[dict], Any] | None, names: Sequence[str],
    observed_vars: Sequence[str], measurement_error: Any, fixed: Sequence[str] = (),
) -> Callable[[dict], Any]:
    """``params -> solved model`` for the particle filter, ``None`` without a unique stable solution.

    A model from ``load_mod``, ``build_dynare`` or ``build`` goes through the shared re-solves: the
    parameters reach the equations, the steady state and the ``shocks`` block follow them, and
    ``SE_``/``CORR_`` entries go into the shock covariance. A second- or third-order solution is
    solved again from its first-order model, at its own order. A value in ``names`` or ``fixed`` for
    a parameter that the ``steady_state_model`` block computes is an error: the block replaces it.
    """
    from puremacro.dsge.build import _refuse_computed_parameters, _resolve_build_model
    from puremacro.dsge.dynare import (
        _estimated_kind, _resolve_dynare_model, _shock_scale_overrides, _with_shocks_at_own,
    )
    from puremacro.dsge.pruning import Order3PrunedSolution, PrunedDSGESolution

    order, model = 1, target
    if observation_eq is None and isinstance(target, (PrunedDSGESolution, Order3PrunedSolution)):
        order, model = (2 if isinstance(target, PrunedDSGESolution) else 3), target.first_order
        if model is not None:
            # The solution has the moments of the shocks, its first-order model may not.
            model = copy.copy(model)
            for name, value in (("_shock_cov", target.shock_cov),
                                ("_measurement_error", getattr(target, "_measurement_error", None))):
                object.__setattr__(model, name, value)

    if isinstance(model, LinearModel) and (
            model._dynare_equations is not None or (order == 1 and model._equations is not None)):
        kinds = {str(nm): _estimated_kind(model, str(nm)) for nm in names}
        unknown = [nm for nm, kind in kinds.items() if kind is None]
        if unknown:
            raise ModelError(
                f"estimate_dsge: priors are given for {unknown}, which are neither parameters of the "
                "model nor SE_<shock>, CORR_<shock>_<shock> or ME_<variable>, so they could not "
                f"change the likelihood. Model parameters: {sorted(model._params or {})}."
            )
        _refuse_computed_parameters(model, [*names, *fixed])
        _measurement_covariance(
            observed_vars, {kind[1][0]: 0.0 for kind in kinds.values() if kind and kind[0] == "stderr_obs"},
            "estimate_dsge")
        _warn_replaced_moments("estimate_dsge(method='particle_smc')", model, names, measurement_error)
        model = _with_shocks_at_own(model, names)
        resolve = _resolve_build_model if model._dynare_equations is None else _resolve_dynare_model

        def solve_at(params: dict) -> Any:
            structural, cov = _shock_scale_overrides(model, params)
            solved = resolve(model, structural, strict=False, shock_cov=cov)
            if not solved.is_determinate:
                return None
            return solved if order == 1 else solved.solve(order=order, shock_cov=solved._shock_cov)

        return solve_at
    if hasattr(target, "set_params"):
        return lambda params: target.set_params(params)
    if hasattr(target, "params") and hasattr(getattr(target, "first_order", None), "set_params"):
        return lambda params: target.first_order.set_params(params)
    if observation_eq is not None:
        return observation_eq
    fixed_solution = [str(nm) for nm in names if str(nm) not in {f"ME_{v}" for v in observed_vars}]
    if fixed_solution:
        raise ModelError(
            f"estimate_dsge(method='particle_smc'): this {type(target).__name__} cannot be solved again "
            f"at other parameter values, so its likelihood would not depend on {fixed_solution} and "
            "their posterior would be their prior. Pass a model from load_mod, build_dynare or "
            "build. Or leave m_unconstrained out and pass observation_eq=, a function that takes "
            "the parameters as a dictionary and returns the solved model."
        )
    return lambda params: target


def estimate_dsge(
    data: pd.DataFrame,
    *,
    observation_eq: Callable[[dict], StateSpaceModel] | None = None,
    priors: dict,
    observed_vars: Sequence[str],
    initial_params: dict,
    fixed_params: dict | None = None,
    method: str = "kalman",
    m_unconstrained: Any = None,
    m_constrained_dict: Any = None,
    constraints: Any = None,
    constraint: Any = None,
    tau: float = 0.01,
    occbin_regimes: Any = None,
    model_template: Any = None,
    model_name: str = "unknown",
    mode_compute: str = "lbfgs",
    n_draws: int = 10_000,
    n_chains: int = 2,
    burn_in: int = 2_000,
    seed: int = 0,
    presample: int = 0,
    lik_init: str = "stationary",
    chain_seeds: Sequence[int] | None = None,
    **kwargs,
) -> DSGEPosteriorResult | NUTSResult | SMCResult:
    """Bayesian DSGE estimation via Random-Walk Metropolis-Hastings or NUTS.

    ``presample`` and ``lik_init`` (``"stationary"`` or ``"diffuse"``) are
    Dynare's options of the same names and apply to ``method="kalman"``
    only: the filter runs through the first ``presample`` observations from
    the chosen initialisation and the likelihood is that of the remaining
    observations conditional on them. ``data_n_obs`` of the result counts
    the rows of ``data`` after the presample, rows with missing entries
    included. New in 4.6.0.

    NaN in ``data`` marks a missing observation. The filter skips that entry,
    so the likelihood is the exact one of the observations there are; with
    missing data, ``method="nuts"`` differentiates it numerically.
    ``method="particle_smc"`` needs complete data and raises an error. A
    column without any observation is an error in every method.

    Supports standard linear Kalman filtering (method="kalman"),
    Piecewise Kalman Filtering (method="piecewise_kalman") for occasionally
    binding constraints (Giovannini, Pfeiffer & Ratto 2021), Sequential Monte
    Carlo with particle filtering (method="particle_smc"), and No-U-Turn
    Sampler Hamiltonian Monte Carlo (method="nuts") with exact analytic
    likelihood gradients or differentiable OccBin smooth relaxation.

    ``method="piecewise_kalman"`` takes the reference model in ``m_unconstrained``,
    the constrained ones in ``m_constrained_dict`` and their
    :class:`~puremacro.dsge.OccBinConstraint` in ``constraints``, with thresholds as
    deviations from the steady state: a floor of zero on ``i`` is ``-i_ss``. A
    threshold equal to the bound in the constrained model moves with it at each draw;
    any other stays as given. Data are in the units of the model, with the steady state
    in them, as with ``method="kalman"``. ``measurement_error={name: sd}`` (by default
    what the model declares), ``ME_<variable>`` among the priors, ``prefilter=True``
    (data as deviations from the steady state), ``ridge``, ``horizon`` and
    ``max_regime_iter`` are passed to :func:`piecewise_kalman_filter`; other options
    raise ``TypeError``. A parameter that only the constrained model declares, such as the
    bound itself, can be estimated or fixed like any other.

    ``method="particle_smc"`` takes the model in ``m_unconstrained``: one from ``load_mod``,
    ``build_dynare`` or ``build``, or a second- or third-order solution, which is solved again
    at its own order at every particle. ``measurement_error``, ``ME_<variable>`` among the
    priors, ``prefilter`` and ``ridge`` are those of ``method="piecewise_kalman"``, but the
    filter needs some error on every observable: one that has none in the call, in the model
    or among the estimated ones gets 15% of its sample standard deviation, with a warning.
    A model that cannot be solved again is refused; for that case ``observation_eq`` is a
    function that takes the parameters as a dictionary and returns the solved model.

    ``method="nuts"`` with ``constraint=`` conditions on the shocks, given as columns of
    ``data`` or in ``shock_sequence=``, and its path knows all of them from the first date.
    That suits an episode set off by the shocks of its first date, not a sample of
    surprises. Parameter values at which the path does not converge have no likelihood.

    The Metropolis proposal and the Laplace marginal likelihood are built from the
    inverse Hessian at the posterior mode. When the search does not move from
    ``initial_params`` (``mode_compute="none"``, or a start already at the mode) the
    Hessian is taken there if one Newton step from it would gain less than one log point,
    with a warning above 0.01: the Laplace value is low by about that gain. Farther from
    the mode the proposal falls back to the prior variances, a warning says so, the result
    records ``mode_hessian_kind="prior"`` and ``log_mdd("laplace")`` raises.

    The chains use independent random streams spawned from ``seed``. ``chain_seeds``
    gives the seed of each chain instead; ``chain_seeds=[seed + c for c in
    range(n_chains)]`` is the rule of 7.1.1 and earlier, under which chain 1 of one
    master seed was chain 0 of the next.
    """
    if method not in ("kalman", "nuts", "piecewise_kalman", "particle_smc"):
        raise ValueError(
            f"estimate: method={method!r} is not one of 'kalman' (random-walk Metropolis), 'nuts', "
            "'piecewise_kalman' or 'particle_smc'."
        )
    kwargs = _options_with_effect(
        "estimate_dsge", method, constraint is not None or constraints is not None, kwargs,
        _named_arguments(estimate_dsge))
    # 1. Validate data.
    missing = set(observed_vars) - set(data.columns)
    if missing:
        raise ValueError(f"data missing columns: {sorted(missing)}")
    if len(data) < 10:
        raise ValueError(f"data has only {len(data)} obs; need >= 10")
    if chain_seeds is not None and method == "particle_smc":
        raise ValueError(
            "estimate_dsge: chain_seeds applies to the Markov chain methods; "
            "method='particle_smc' has no chains, use seed"
        )
    unobserved = [v for v in observed_vars if data[v].isna().all()]
    if unobserved:
        raise ValueError(
            f"data has no observation at all for {unobserved}; drop them from the "
            "observables or check how the data were merged."
        )
    y = data[list(observed_vars)].to_numpy()
    presample = int(presample)
    if (presample != 0 or lik_init != "stationary") and method != "kalman":
        raise ValueError("estimate_dsge: presample and lik_init are supported for method='kalman' only")
    if presample < 0 or len(data) - presample < 10:
        raise ValueError(
            f"estimate_dsge: presample={presample} leaves {len(data) - presample} observations "
            "for the likelihood; need >= 10"
        )

    _validate_priors(priors, caller="estimate_dsge")

    # 2. Build neg_log_post + initial vec.
    names = param_names(priors)
    fixed = dict(fixed_params or {})
    failure = _LikelihoodFailure()
    once = _OncePerEstimation()
    if observation_eq is not None:
        observation_eq = once(observation_eq)
    init_vec = _initial_vec_from_dict(initial_params, priors,
                                      caller="estimate_dsge")

    active_constraint, constraints = _constraint_arguments(
        method, constraint, constraints, m_constrained_dict, occbin_regimes)
    if active_constraint is not None or method == "piecewise_kalman":
        _warn_replaced_moments("estimate_dsge", m_unconstrained or model_template, names,
                               kwargs.get("measurement_error"), m_constrained_dict or occbin_regimes)

    if active_constraint is not None:
        cons_dict = m_constrained_dict or occbin_regimes
        neg_log_post = _make_differentiable_occbin_neg_log_posterior(
            data, m_unconstrained or model_template, active_constraint, cons_dict,
            priors, names, fixed, observed_vars, tau=tau, failure=failure,
            **kwargs,
        )
        neg_log_post_opt = _make_differentiable_occbin_neg_log_posterior(
            data, m_unconstrained or model_template, active_constraint, cons_dict,
            priors, names, fixed, observed_vars, tau=tau,
            penalty=_OPT_PENALTY, failure=failure,
            **kwargs,
        )
        model_template = None  # Force smooth gradient evaluation via differentiable OccBin
    elif method == "piecewise_kalman":
        options = {k: kwargs.pop(k) for k in _PIECEWISE_OPTIONS if k in kwargs}
        if kwargs:
            raise TypeError(
                f"estimate_dsge: method='piecewise_kalman' has no options {sorted(kwargs)}; it takes "
                f"{', '.join(_PIECEWISE_OPTIONS)}."
            )
        cons_dict = m_constrained_dict or occbin_regimes
        reference = m_unconstrained if m_unconstrained is not None else model_template
        neg_log_post = _make_piecewise_neg_log_posterior(
            data, reference, cons_dict, constraints,
            priors, names, fixed, observed_vars, failure=failure, **options,
        )
        neg_log_post_opt = _make_piecewise_neg_log_posterior(
            data, reference, cons_dict, constraints,
            priors, names, fixed, observed_vars,
            penalty=_OPT_PENALTY, failure=failure, **options,
        )
        _report_filter(neg_log_post, _vec_to_dict(init_vec, names, fixed), _RegimeWarning)
    elif method == "particle_smc":
        from .particle_filter import (
            CappedLikelihoodWarning, _measurement_error_covariance, particle_filter,
        )
        from .smc import smc_estimate

        target_model = m_unconstrained or model_template
        if target_model is None and observation_eq is None:
            raise ValueError(
                "estimate_dsge: target model or observation_eq is required for method='particle_smc'."
            )

        n_particles_pf = int(kwargs.pop("n_particles_pf", 1000))
        pf_method = kwargs.pop("pf_method", "bootstrap")
        pf_resampling = kwargs.pop("resampling_method", "systematic")
        stoch_vol = kwargs.pop("stochastic_volatility", None)
        pf_prefilter = bool(kwargs.pop("prefilter", False))
        pf_ridge = float(kwargs.pop("ridge", 0.0))
        # Measurement-error standard deviations by observable: those of the call or, as in
        # every other method, those the model declares (`var y; stderr sy;`), at each
        # particle. An estimated one (`stderr y` in estimated_params) replaces its entry.
        given_error = kwargs.pop("measurement_error", None)
        solve_at = _solver_of_draws(target_model, observation_eq, names, observed_vars, given_error, list(fixed))
        known = getattr(target_model, "_params", None) or {}
        pf_noise = {f"ME_{v}": i for i, v in enumerate(observed_vars)
                    if (f"ME_{v}" in names or f"ME_{v}" in fixed) and f"ME_{v}" not in known}
        pf_declared: dict[str, int] = {}
        if given_error is None:
            try:
                start = solve_at(_vec_to_dict(init_vec, names, fixed))
            except _PF_DRAW_FAILURES:
                start = None
            own = declared_measurement_error(target_model if start is None else start, observed_vars)
            pf_declared = {v: i for i, v in enumerate(observed_vars)
                           if own.get(v, 0.0) > 0.0 and f"ME_{v}" not in pf_noise}
        # The default of ``particle_filter`` (15% of the standard deviation of the series) fills
        # in the rest here, so that the warning about it comes once and not at every particle.
        pf_measurement_error = _measurement_error_covariance(
            "estimate_dsge(method='particle_smc')", given_error, list(observed_vars), y,
            covered=[v for v in observed_vars if v in pf_declared or f"ME_{v}" in pf_noise],
        )
        # Every filter run has its own random numbers, all of them set by ``seed``. They used
        # to come from the system, and the same call gave another result each time.
        pf_seeds = None if seed is None else np.random.default_rng([abs(int(seed)), 1])
        n_particles_smc = int(kwargs.pop("n_particles_smc", min(n_draws, 200)))
        n_stages = int(kwargs.pop("n_stages", 15))

        # This closure used to catch every exception and return -1e10: a model
        # the filter could not read (every covariance of two or more shocks,
        # before the particle_filter fix) scored the same at every particle,
        # and the "posterior" was the prior. Only draw-level
        # failures -- no unique stable solution, a steady state that cannot be
        # found, a singular or overflowing linear-algebra step -- now score
        # -inf silently. Anything else is evaluated once at initial_params
        # outside smc_estimate (so it raises), and counted and reported in a
        # warning when it happens at later draws.
        pf_stats: dict[str, Any] = {
            "calls": 0, "finite": 0, "other": 0,
            "first_other": None, "last_failure": None, "capped": 0, "capped_at": {},
        }

        def _pf_log_lik_at(theta_vec_or_dict):
            if isinstance(theta_vec_or_dict, (list, np.ndarray)):
                theta_d = _vec_to_dict(theta_vec_or_dict, names, fixed)
            else:
                theta_d = dict(theta_vec_or_dict)
                theta_d.update(fixed)

            solved_m = solve_at(theta_d)
            if solved_m is None:
                # No unique stable solution at this draw.
                return -np.inf

            noise = pf_measurement_error.copy()
            own = declared_measurement_error(solved_m, observed_vars)
            errors = {i: own.get(v, 0.0) for v, i in pf_declared.items()}
            errors.update({i: float(theta_d[name]) for name, i in pf_noise.items()})
            for i, sd in errors.items():
                noise[i, :] = noise[:, i] = 0.0
                noise[i, i] = sd ** 2
            noise += pf_ridge * np.eye(len(noise))
            res = particle_filter(
                solved_m,
                data,
                observed_vars,
                n_particles=n_particles_pf,
                method=pf_method,
                resampling_method=pf_resampling,
                stochastic_volatility=stoch_vol,
                measurement_error=noise,
                prefilter=pf_prefilter,
                seed=None if pf_seeds is None else int(pf_seeds.integers(2 ** 63)),
            )
            capped = getattr(res, "capped_periods", ())
            if capped:
                pf_stats["capped"] += 1
                for t in capped:
                    pf_stats["capped_at"][t] = pf_stats["capped_at"].get(t, 0) + 1
            return float(res.log_likelihood)

        def pf_log_lik(theta_vec_or_dict, _raise_other: bool = False):
            pf_stats["calls"] += 1
            try:
                val = _pf_log_lik_at(theta_vec_or_dict)
            except _PF_DRAW_FAILURES as exc:
                pf_stats["last_failure"] = exc
                return -np.inf
            except Exception as exc:
                if _raise_other:
                    raise
                pf_stats["other"] += 1
                if pf_stats["first_other"] is None:
                    pf_stats["first_other"] = exc
                pf_stats["last_failure"] = exc
                return -np.inf
            if not np.isfinite(val):
                return -np.inf
            pf_stats["finite"] += 1
            return val

        pf_log_lik = once(pf_log_lik)

        # Outside smc_estimate: an error that is not a draw-level failure
        # (a model the filter cannot read, an observable the model does not
        # have, a covariance of the wrong shape) raises here instead of
        # flattening the likelihood.
        try:
            with warnings.catch_warnings():
                # Counted in pf_stats and reported once below, not at every particle.
                warnings.simplefilter("ignore", CappedLikelihoodWarning)
                pf_log_lik(init_vec, _raise_other=True)
                smc_res = smc_estimate(
                    pf_log_lik,
                    priors,
                    n_particles=n_particles_smc,
                    n_stages=n_stages,
                    seed=seed,
                    model_name=model_name or "dsge_particle_smc",
                    data_n_obs=len(data),
                    **kwargs,
                )
        except RuntimeError as smc_error:
            if pf_stats["last_failure"] is None:
                raise
            # smc_estimate only saw -inf; the cause is what pf_log_lik caught.
            last = pf_stats["last_failure"]
            raise RuntimeError(
                f"estimate_dsge(method='particle_smc'): {smc_error} The last failure of the "
                f"{pf_stats['calls']} particle-filter evaluations was "
                f"{type(last).__name__}: {last}"
            ) from last
        if pf_stats["other"]:
            exc = pf_stats["first_other"]
            warnings.warn(
                f"estimate_dsge(method='particle_smc'): {pf_stats['other']} of "
                f"{pf_stats['calls']} particle-filter likelihood evaluations "
                f"raised an error that is not a draw-level failure (no stable "
                f"solution, no steady state, a singular or overflowing linear "
                f"algebra step) and were scored -inf. The first was "
                f"{type(exc).__name__}: {exc}",
                UserWarning,
                stacklevel=2,
            )
        if pf_stats["capped"]:
            worst_t = max(pf_stats["capped_at"], key=lambda t: pf_stats["capped_at"][t])
            warnings.warn(
                f"estimate_dsge(method='particle_smc'): in {pf_stats['capped']} of "
                f"{pf_stats['calls']} particle-filter likelihood evaluations some observation, "
                f"most often the one at position {worst_t}, was so far from every particle "
                f"that its contribution was cut off at {-100.0 * len(observed_vars):g} log "
                "points. The likelihood of those parameter draws is too high, and so may be "
                "the evidence. Check the data for outliers, or use more particles "
                "(n_particles_pf) or more measurement error.",
                CappedLikelihoodWarning,
                stacklevel=2,
            )
        return smc_res

    else:
        if observation_eq is None:
            raise ValueError("estimate_dsge: observation_eq is required when method='kalman'.")
        neg_log_post = _make_neg_log_posterior(
            y, observation_eq, priors, names, fixed, failure=failure,
            presample=presample, lik_init=lik_init,
        )
        neg_log_post_opt = _make_neg_log_posterior(
            y, observation_eq, priors, names, fixed,
            penalty=_OPT_PENALTY, failure=failure,
            presample=presample, lik_init=lik_init,
        )
        _check_stochastic_singularity(
            y, observation_eq, _vec_to_dict(init_vec, names, fixed),
        )

    neg_log_post, neg_log_post_opt = once(neg_log_post), once(neg_log_post_opt)

    # 3. Mode refinement.
    mode_vec = init_vec.copy()
    converged_mle = False
    # What the search says of itself when it ends before converging. The user is told below,
    # in the one warning about a reported mode that is not one.
    stopped = ""
    # Why the search did not produce a better point than initial_params, if it did not.
    no_mode_reason = ""
    # Whether the search used all its rounds: only then can a new start from its result do more.
    out_of_rounds = False

    f_init = float(neg_log_post_opt(init_vec))
    try:
        # ``mode_compute="lbfgs"`` forwards to exactly this scipy call with
        # exactly these options, so the default path is bit-identical to what
        # it was before the menu existed — which is what keeps the frozen SW07
        # parity fixture valid. See puremacro/dsge/mode.py for the menu.
        # A search that runs out of iterations goes on from where it stopped,
        # and so does one that reports convergence on a slope: its first step,
        # of length one, left the support, or it took the rounding of the
        # likelihood for its derivatives. The next rounds work in units of the
        # standard deviation each parameter has there.
        with warnings.catch_warnings():
            # A trial point says nothing about the mode, which is evaluated
            # with every warning on below.
            warnings.simplefilter("ignore", LinAlgWarning)
            warnings.filterwarnings("ignore", message=".*innovation covariance F_t is singular")
            opt: Any = _search_mode(neg_log_post_opt, init_vec, mode_compute, priors)
            settled = bool(opt.success)
            here, reached = np.asarray(opt.x, dtype=float), float(opt.fun)
            lower, upper = np.array(param_bounds(priors), dtype=float).T
            wide = np.array([prior_stds(priors)[n] for n in names], dtype=float)
            wide[~(np.isfinite(wide) & (wide > 0.0))] = 1.0
            for round_ in range(_MODE_SEARCH_ROUNDS - 1 if mode_compute == "lbfgs" else 0):
                if not round_:
                    # After a line search that fails, scipy can return the value of a
                    # trial point with the point before it.
                    opt.fun = reached = float(neg_log_post(here))
                    if not reached <= f_init:
                        here, reached = init_vec, f_init
                if not reached < _OPT_PENALTY:
                    break
                steps, slope, curvature = _curvature_steps(neg_log_post, here)
                known = curvature > 0.0
                along = 0.5 * slope[known] ** 2 / curvature[known]
                at_rest = settled and not (np.any(along > _STATIONARY_GAIN) or np.any(curvature < 0.0))
                if at_rest and round_:
                    break
                # The first round can come to rest on a ridge between correlated parameters,
                # where no step along one of them gains anything and the mode is far along
                # it. Its point stands if a round in standard deviations gains no more than
                # ``_MODE_SEARCH_GAIN`` from there.
                units = np.where(known, 1.0 / np.sqrt(np.where(known, curvature, 1.0)), wide)
                last = _renew_search(neg_log_post, here, lower, upper, units, steps)
                gain = reached - float(last.fun)
                if not gain > (_MODE_SEARCH_GAIN if at_rest else 0.0):
                    break
                opt, here, reached = last, np.asarray(last.x, dtype=float), float(last.fun)
                settled = gain <= _MODE_SEARCH_GAIN
            else:
                out_of_rounds = True
        opt_x = np.asarray(opt.x, dtype=float)
        opt_f = float(opt.fun)
        moved = float(np.max(np.abs(opt_x - init_vec)))
        improved = f_init - opt_f
        message = str(getattr(opt, "message", ""))

        if np.isfinite(opt_f) and moved > 0.0 and improved > 0.0:
            # Keep the best point found, whether or not scipy calls it a
            # convergence. Hitting `maxiter` after climbing thousands of
            # log-posterior points still leaves a far better mode than the
            # starting values, and discarding it was worth ~2330 points on
            # Smets-Wouters (2007).
            mode_vec = opt_x
            converged_mle = True
            if not settled:
                stopped = (f"the mode search stopped before converging ({message!r}) after "
                           f"improving the log-posterior by {improved:.2f}")
        elif moved == 0.0:
            # scipy reports success at iteration 0/1 without taking a step
            # whenever the objective is flat or non-finite around the
            # start. Reporting the caller's own initial_params back as
            # "the posterior mode" is the single most misleading thing
            # this function can do, so it is called out explicitly below unless
            # the point turns out to be a local maximum.
            no_mode_reason = (
                "the mode search terminated at the starting point without "
                f"moving ({message!r})"
            )
        else:
            no_mode_reason = (
                "mode optimisation did not improve on initial_params "
                f"({message!r})"
            )
    except Exception as e:
        no_mode_reason = f"mode optimisation raised {type(e).__name__}"

    # 4. Hessian-based proposal cov, when the reported point is a mode or close to one.
    use_hessian = False
    hessian_kind = "prior"
    newton_gain: float | None = None
    inv_H: np.ndarray                     # scales the proposal
    mode_inv_H: np.ndarray                # reported as mode_hessian_inv
    if method == "piecewise_kalman":
        # Twice the step has to stay inside the support for the Hessian.
        room = np.array([min(v - lo, hi - v) for v, (lo, hi) in zip(mode_vec, param_bounds(priors))])
        longest = np.minimum([prior_stds(priors)[n] for n in names], 0.49 * room)
        grad_mode, coordinate_gains, steps = _regime_newton_gains(neg_log_post, mode_vec, longest)
        stationary_gain = _JUMP_GAIN
    else:
        grad_mode, coordinate_gains, steps = _coordinate_newton_gains(neg_log_post, mode_vec)
        stationary_gain = _STATIONARY_GAIN

    def not_a_mode(detail: str, consequence: str) -> None:
        warnings.warn(
            f"estimate_dsge: {no_mode_reason}; the bounds-corrected "
            "initial_params is being reported as the mode but is NOT one: "
            f"{detail}. {consequence} Supply a better initial_params or another "
            "mode_compute.",
            UserWarning,
            stacklevel=3,
        )

    no_hessian = ("No Hessian is used there: the proposal is built from the prior "
                  "variances and log_mdd('laplace') is not available.")
    if mode_compute == "none":
        remedy = ("Supply a better initial_params, or search for the mode with "
                  "mode_compute='lbfgs' or 'csminwel'.")
    else:
        # The default search that ended by itself would end at the same point from there.
        remedy = (f"Try mode_compute={'cmaes' if mode_compute == 'csminwel' else 'csminwel'!r}"
                  + (", or start again from it (initial_params=result.mode)." if out_of_rounds else "."))
    try_hessian = converged_mle
    if not converged_mle:
        # The user may have supplied the mode (Dynare's mode_compute=0) or
        # the search may have started on it. The curvature at a point within
        # a log point of the mode is used like any other mode's; farther
        # away a Hessian would describe a slope.
        worst = int(np.argmax(coordinate_gains))
        try_hessian = bool(coordinate_gains[worst] <= _NEAR_MODE_GAIN)
        if not try_hessian:
            not_a_mode(
                f"a step along {names[worst]!r} alone would raise the log-posterior by "
                f"about {coordinate_gains[worst]:.3g}"
                if np.isfinite(coordinate_gains[worst]) else
                f"the log-posterior is not concave and finite around it along "
                f"{names[worst]!r}",
                no_hessian,
            )
    if try_hessian:
        try:
            # numerical_hessian is inside the try: finite-differencing an
            # exploding posterior can raise OverflowError in plain-float
            # arithmetic on some platforms (not just LinAlgError later).
            H = numerical_hessian(neg_log_post, mode_vec, h=steps)
            if not np.all(np.isfinite(H)):
                # Almost always a mode sitting on a prior bound, where the
                # central-difference stencil steps outside the support.
                at_bound = [
                    nm for nm, v, (lo, hi), h in
                    zip(names, mode_vec, param_bounds(priors), steps)
                    if min(abs(v - lo), abs(hi - v)) <= h * max(abs(v), 1.0)
                ]
                raise np.linalg.LinAlgError(
                    "numerical Hessian is not finite at the reported mode"
                    + (f"; parameters on a prior bound: {at_bound}"
                       if at_bound else "")
                )
            eig_H = np.linalg.eigvalsh(0.5 * (H + H.T))
            n_bad = int(np.sum(eig_H <= 0.0))
            if not n_bad and np.all(np.isfinite(grad_mode)):
                # A coordinate step cannot see a ridge: with correlated parameters
                # the full Newton step can gain far more than any of them.
                newton_gain = float(0.5 * grad_mode @ np.linalg.solve(0.5 * (H + H.T), grad_mode))
            far = newton_gain is not None and newton_gain > _NEAR_MODE_GAIN
            if not converged_mle and newton_gain is not None and newton_gain > stationary_gain:
                not_a_mode(
                    "one Newton step from it would raise the log-posterior by about "
                    f"{newton_gain:.3g}",
                    no_hessian if far else
                    "The Hessian there is positive definite and scales the proposal, but a "
                    "Laplace marginal likelihood built on it is low by about as much.",
                )
            # Everything that says the reported point is not a maximum, in one warning.
            reasons = [stopped] if stopped else []
            if n_bad:
                reasons.append(f"the numerical Hessian there has {n_bad} of {len(eig_H)} "
                               f"non-positive eigenvalues (min {eig_H.min():.3e})")
            elif converged_mle and newton_gain is not None and newton_gain > stationary_gain:
                reasons.append("one Newton step from it would raise the log-posterior by about "
                               f"{newton_gain:.3g}")
            elif newton_gain is not None:
                reasons = []                # a maximum, however the search ended
            if reasons:
                stopped = ""
                warnings.warn(
                    "estimate_dsge: the reported mode is NOT a local maximum of the "
                    f"log-posterior: {'; '.join(reasons)}. {remedy} "
                    + ("The proposal covariance is built from an eigenvalue-floored repair of "
                       "the Hessian; mode_hessian_inv must not be read as a Laplace posterior "
                       "covariance." if n_bad else
                       "What is computed there, such as log_mdd('laplace'), is not computed at "
                       "the mode."),
                    UserWarning,
                    stacklevel=3,
                )
            if converged_mle or not far:
                # Floor the curvature at 1/max(prior variance) so that no
                # direction of the proposal is ever more diffuse than the
                # widest prior. Without it a repaired flat/negative direction
                # inverts to a variance of order 1e10 and the chain never
                # accepts anything.
                prior_var_max = float(np.max(
                    [max(prior_stds(priors)[n] ** 2, 1e-12) for n in names]
                ))
                H_pd = _nearest_pd(H, floor_abs=1.0 / prior_var_max)
                inv_H = np.linalg.inv(H_pd)
                inv_H = 0.5 * (inv_H + inv_H.T)
                np.linalg.cholesky(inv_H)
                mode_inv_H = inv_H
                if not n_bad and eig_H.min() < max(1.0 / prior_var_max, 1e-10 * eig_H.max(), 1e-10):
                    # The floors are a device for the proposal. The Laplace value
                    # needs the Hessian itself, which is positive definite here.
                    mode_inv_H = np.linalg.inv(0.5 * (H + H.T))
                    mode_inv_H = 0.5 * (mode_inv_H + mode_inv_H.T)
                use_hessian = True
                hessian_kind = "repaired" if n_bad else "hessian"
        except (np.linalg.LinAlgError, RuntimeError, ValueError,
                OverflowError, FloatingPointError) as e:
            warnings.warn(
                "estimate_dsge: " + (f"{stopped}. {remedy} " if stopped else "")
                + f"Hessian-based proposal failed ({type(e).__name__}: {e}); falling back to "
                "diag(prior_stds**2).",
                UserWarning,
            )
    if not use_hessian:
        stds = np.array([prior_stds(priors)[n] for n in names])
        inv_H = np.diag(stds ** 2)
        mode_inv_H = inv_H

    if method == "nuts":
        from puremacro.dsge.nuts import _numerical_gradient, nuts_sample

        custom_grad_fn = kwargs.get("grad_log_post_fn", None)
        grad_method = str(kwargs.get("grad_method", "central"))
        grad_eps = float(kwargs.get("grad_eps", 1e-5))
        bounds_list = param_bounds(priors)

        # Build target evaluator returning log posterior and analytical or fast numerical gradient
        if custom_grad_fn is not None:
            def target_fn(v):
                lp = float(-neg_log_post(v))
                if not np.isfinite(lp):
                    return -np.inf, np.zeros(len(v))
                return lp, np.asarray(custom_grad_fn(v), dtype=float)
        elif (model_template is not None
              # The analytic score needs a complete panel.
              and not np.isnan(np.asarray(y, dtype=float)).any()
              and all(name in (getattr(model_template, "_params", None) or {}) for name in names)):
            from puremacro.dsge._gradients import log_posterior_and_gradient

            def target_fn(v):
                return log_posterior_and_gradient(
                    v, names, model_template, y, observed_vars, priors, fixed,
                )
        else:
            def _pos_log_post(v_in: np.ndarray) -> float:
                return float(-neg_log_post(v_in))

            def target_fn(v):
                lp = _pos_log_post(v)
                if not np.isfinite(lp):
                    return -np.inf, np.zeros(len(v))
                g = _numerical_gradient(
                    _pos_log_post,
                    v,
                    eps=grad_eps,
                    fx=lp,
                    method=grad_method,
                    bounds=bounds_list,
                )
                return lp, g

        mode_dict = _vec_to_dict(mode_vec, names, fixed)
        stds = np.array([prior_stds(priors)[n] for n in names])
        init_M_inv = stds ** 2
        if use_hessian and "inv_H" in locals():
            init_M_inv = np.diag(inv_H).copy()

        log_post_mode = _log_post_at(neg_log_post, mode_vec)
        if log_post_mode is None and failure.vec is not None and np.array_equal(failure.vec, mode_vec):
            raise ValueError(
                f"estimate_dsge: there is no likelihood at the starting point {mode_dict}: {failure.exc}."
            ) from failure.exc
        failure.reset_counts()

        def counted_target(v):
            value, gradient = target_fn(v)
            failure.note(value, v, priors, names)
            return value, gradient

        nuts_res = nuts_sample(
            once(counted_target),
            init_params=mode_vec,
            n_draws=n_draws,
            n_chains=n_chains,
            warmup=burn_in,
            target_accept=kwargs.get("target_accept", 0.80),
            max_tree_depth=kwargs.get("max_tree_depth", 10),
            step_size=kwargs.get("step_size", None),
            adapt_step_size=kwargs.get("adapt_step_size", True),
            adapt_mass_matrix=kwargs.get("adapt_mass_matrix", True),
            mass_matrix_diag=init_M_inv,
            param_names=names,
            seed=seed,
            chain_seeds=chain_seeds,
            model_name=model_name,
            mode=mode_dict,
            mode_hessian_inv=mode_inv_H if use_hessian else None,
            mode_hessian_kind=hessian_kind,
            mode_newton_gain=newton_gain,
            log_post_mode=log_post_mode,
            data_n_obs=len(data),
            record_warmup=kwargs.get("record_warmup", False),
            bounds=bounds_list,
            priors=dict(priors),
        )
        _warn_invalid_share(failure)
        if is_dataclass(nuts_res):
            nuts_res = replace(
                nuts_res, n_evaluations=failure.evaluations,
                invalid_evaluations=failure.invalid, outside_support=failure.outside,
            )
        return nuts_res

    # 5. Proposal scaling.
    n_params = len(names)
    c0 = 2.38 / np.sqrt(n_params) if use_hessian else 0.01
    proposal_cov = c0 ** 2 * inv_H

    # 6. Run chains.
    chains_arr = np.empty((n_chains, n_draws, n_params))
    log_post_arr = np.empty((n_chains, n_draws))
    accept_rates = []

    failure.reset_counts()
    chain_target = failure.count(neg_log_post, priors, names)

    def log_post_fn(vec):
        return -chain_target(vec)

    for chain_idx, stream in enumerate(_chain_streams(seed, n_chains, chain_seeds)):
        rng = np.random.default_rng(stream)
        try:
            perturb = rng.multivariate_normal(np.zeros(n_params), 0.0025 * inv_H)
        except np.linalg.LinAlgError:
            perturb = 0.05 * rng.standard_normal(n_params)
        start = mode_vec + perturb
        if not np.isfinite(neg_log_post(start)):
            start = mode_vec.copy()
        if not np.isfinite(neg_log_post(start)):
            start = _find_finite_start(
                neg_log_post, rng, priors, failure=failure,
                caller="estimate_dsge",
            )

        out = random_walk_metropolis(
            log_post_fn, start, proposal_cov, n_draws=n_draws,
            # The proposals continue the chain's own stream. With explicit
            # chain_seeds they restart it, which is what 7.1.1 did.
            seed=rng if chain_seeds is None else stream,
            accept_target=0.25, adapt_burnin=burn_in,
        )
        chains_arr[chain_idx] = out["chain"]
        log_post_arr[chain_idx] = out["log_post"]
        accept_rates.append(out["accept_rate"])

        if not (0.10 <= out["accept_rate"] <= 0.50):
            warnings.warn(
                f"estimate_dsge: chain {chain_idx} accept_rate="
                f"{out['accept_rate']:.3f} outside [0.10, 0.50]; "
                f"mixing may be poor.",
                UserWarning,
            )

    n_evaluations, n_invalid, n_outside = failure.evaluations, failure.invalid, failure.outside
    _warn_invalid_share(failure)
    mode_dict = _vec_to_dict(mode_vec, names, fixed)
    if method == "piecewise_kalman":
        _report_filter(neg_log_post, mode_dict, _SetupWarning)

    return DSGEPosteriorResult(
        draws=chains_arr,
        param_names=names,
        log_posterior_trace=log_post_arr,
        accept_rates=tuple(accept_rates),
        mode=mode_dict,
        mode_hessian_inv=mode_inv_H,
        n_burn_in=burn_in,
        data_n_obs=len(data) - presample,
        seed=seed,
        model_name=model_name,
        log_post_mode=_log_post_at(neg_log_post, mode_vec),
        priors=dict(priors),
        mode_hessian_kind=hessian_kind,
        mode_newton_gain=newton_gain,
        n_evaluations=n_evaluations,
        invalid_evaluations=n_invalid,
        outside_support=n_outside,
    )


_orig_linear_model_estimate = LinearModel.estimate


def _linear_model_estimate_with_method(
    self,
    data,
    *,
    method: str = "kalman",
    m_constrained_dict=None,
    constraints=None,
    constraint=None,
    tau: float = 0.01,
    occbin_regimes=None,
    priors=None,
    initial_params=None,
    varobs=None,
    observed_vars=None,
    fixed_params=None,
    measurement_error=None,
    prefilter=False,
    observation_trends=None,
    ridge=0.0,
    mode_compute="lbfgs",
    n_draws: int = 10_000,
    n_chains: int = 2,
    burn_in: int = 2_000,
    seed: int = 0,
    model_name=None,
    check_identification: bool | str = False,
    **kwargs,
):
    """Bayesian estimation supporting method='kalman', 'piecewise_kalman', 'particle_smc', and 'nuts' with constraints.

    ``initial_params`` ({name: value}) says where the mode search starts or, with
    ``mode_compute="none"``, what the posterior mode is. Names left out start from their
    declared initial value, or the prior mean; the ``mode`` of an earlier result can be
    passed as it is; a name that is not estimated raises ``ValueError``. Up to 7.1.1 the
    argument was ignored with ``method="kalman"`` and with ``method="nuts"`` without
    constraints.

    With an occasionally binding constraint (``method="piecewise_kalman"``, or
    ``method="nuts"`` with ``constraint=``) and with ``method="particle_smc"``
    ``measurement_error``, ``prefilter``, ``observation_trends`` and ``ridge`` mean what
    they mean with ``method="kalman"``: see :func:`estimate_dsge`. With a constraint,
    ``prefilter=True`` says that the data are deviations from the steady state; the sample
    mean is not the steady state when the constraint binds in part of the sample.

    An option that ``method`` does not read has no effect, and a warning names it. Up to
    7.1.1 a misspelled option, such as ``measurment_error``, was dropped without a message.
    """
    kwargs = _options_with_effect(
        "estimate()", method, constraint is not None or constraints is not None, kwargs,
        _named_arguments(_linear_model_estimate_with_method, _orig_linear_model_estimate, estimate_dsge))

    # Checked here, before the method branch, so that every route rejects it
    # (the Kalman route used to be the only one): a fixed value for a name
    # the model does not have changes nothing the solver sees, and silently
    # ignoring it would estimate a different model from the one asked for.
    known = set(getattr(self, "_params", None) or {}) | _regime_parameters(
        m_constrained_dict or occbin_regimes)
    unknown_fixed = sorted(str(k) for k in (fixed_params or {}) if k not in known)
    if unknown_fixed:
        raise ValueError(
            f"estimate(): fixed_params names {unknown_fixed}, which are not "
            f"parameters of this model, so holding them fixed could not change "
            f"the model that is estimated. Model parameters: {sorted(known)}."
        )

    smooth_constraint = None
    if method != "piecewise_kalman":     # estimate_dsge reads its constraints
        smooth_constraint, constraints = _constraint_arguments(
            method, constraint, constraints, m_constrained_dict, occbin_regimes)
        constraint = smooth_constraint

    if method in ("piecewise_kalman", "particle_smc") or smooth_constraint is not None:
        from ._estimated_params import EstimatedParams, starting_values
        from .priors import ensure_prior

        spec_source = self._estimated_params if priors is None else priors
        if spec_source is None:
            raise ModelError("estimate() needs priors: pass priors=... explicitly.")

        if isinstance(spec_source, EstimatedParams):
            prior_dict = spec_source.priors()
            initial = spec_source.initial_params()
        else:
            prior_dict = {k: ensure_prior(v) for k, v in dict(spec_source).items()}
            initial = {
                k: float(
                    getattr(
                        pr,
                        "start",
                        getattr(
                            pr,
                            "mean",
                            (pr.lb + pr.ub) / 2.0
                            if math.isfinite(getattr(pr, "lb", -math.inf))
                            and math.isfinite(getattr(pr, "ub", math.inf))
                            else 0.0,
                        ),
                    )
                )
                for k, pr in prior_dict.items()
            }
        initial = starting_values(initial, initial_params, fixed_params)

        obs = list(varobs) if varobs is not None else (
            list(observed_vars) if observed_vars is not None else
            (list(self._varobs) if getattr(self, "_varobs", None) else list(data.columns))
        )
        named = varobs is not None or observed_vars is not None or bool(getattr(self, "_varobs", None))
        if named and (said := _unknown_observables(self.variables, obs)):
            # As LinearModel.estimate does, before the columns of the data are read.
            raise ModelError(f"estimate(): {said}")

        from .smoother import _trend_matrix, _warn_levels_for_logs, _warn_not_demeaned

        kwargs.update(measurement_error=measurement_error, prefilter=prefilter, ridge=ridge)
        if observation_trends:
            trend = _trend_matrix(observation_trends, obs, len(data))
            data = data.copy()
            data[obs] = data[obs].to_numpy(dtype=float) - trend
        if all(v in data.columns for v in obs):
            y_obs = data[obs].to_numpy(dtype=float)
            if method == "particle_smc":        # whose filter warns about levels itself
                _warn_not_demeaned("estimate", obs, y_obs, prefilter, observation_trends)
            else:
                _warn_levels_for_logs("estimate", self, obs, y_obs, prefilter)
        if check_identification:
            what, which = ("with method='particle_smc'", "the model") if method == "particle_smc" else (
                "with an occasionally binding constraint", "the reference model")
            warnings.warn(
                f"estimate(): check_identification is not run {what}. Call identification() on "
                f"{which}: it shows what its linear solution identifies.",
                UserWarning,
                stacklevel=2,
            )

        return estimate_dsge(
            data,
            method=method,
            m_unconstrained=self,
            m_constrained_dict=m_constrained_dict or occbin_regimes,
            constraints=constraints,
            constraint=constraint,
            tau=tau,
            priors=prior_dict,
            observed_vars=obs,
            initial_params=initial,
            fixed_params=fixed_params,
            model_name=model_name or "mod",
            mode_compute=mode_compute,
            n_draws=n_draws,
            n_chains=n_chains,
            burn_in=burn_in,
            seed=seed,
            **kwargs,
        )

    spec_source = self._estimated_params if priors is None else priors
    _warn_replaced_moments("estimate", self, [getattr(sp, "name", sp) for sp in spec_source or ()],
                           measurement_error)
    return _orig_linear_model_estimate(
        self,
        data,
        priors=priors,
        varobs=observed_vars if varobs is None else varobs,
        fixed_params=fixed_params,
        measurement_error=measurement_error,
        prefilter=prefilter,
        observation_trends=observation_trends,
        ridge=ridge,
        mode_compute=mode_compute,
        n_draws=n_draws,
        n_chains=n_chains,
        burn_in=burn_in,
        seed=seed,
        model_name=model_name,
        check_identification=check_identification,
        method=method,
        initial_params=initial_params,
        tau=tau,
        **kwargs,
    )


def estimate(
    model: Any,
    data: pd.DataFrame,
    observed_vars: Sequence[str] | None = None,
    priors: Any = None,
    *,
    method: str = "nuts",
    constraint: Any = None,
    constraints: Any = None,
    m_constrained_dict: Any = None,
    tau: float = 0.01,
    initial_params: dict | None = None,
    fixed_params: dict | None = None,
    n_draws: int = 1000,
    n_chains: int = 2,
    burn_in: int = 500,
    seed: int = 0,
    **kwargs,
) -> DSGEPosteriorResult | NUTSResult | SMCResult:
    """High-level DSGE estimation interface supporting NUTS with ZLB constraints.

    Parameters
    ----------
    model : LinearModel
        The DSGE model to estimate.
    data : pd.DataFrame
        Observed data series.
    observed_vars : Sequence[str], optional
        List of observed variable names.
    priors : EstimatedParams | dict, optional
        Prior specifications.
    method : {'nuts', 'kalman', 'piecewise_kalman', 'particle_smc'}, default 'nuts'
        Estimation method.
    constraint : OccBinConstraint, optional
        Occasionally binding constraint (e.g. ZLB on nominal rate).
    tau : float, default 0.01
        Temperature parameter for differentiable OccBin relaxation.
    initial_params : dict, optional
        Where the mode search starts or, with ``mode_compute="none"``, the posterior mode
        itself. Parameters left out start from their declared initial value, or the prior
        mean. The ``mode`` of an earlier result can be passed as it is.
    fixed_params : dict, optional
        Parameters held fixed during estimation.
    n_draws : int, default 1000
        Number of MCMC draws per chain.
    n_chains : int, default 2
        Number of parallel Markov chains.
    burn_in : int, default 500
        Number of warmup draws discarded.
    seed : int, default 0
        Random seed for reproducibility.

    Returns
    -------
    DSGEPosteriorResult | NUTSResult
    """
    if "n_samples" in kwargs and n_draws == 1000:
        n_draws = int(kwargs.pop("n_samples"))
    if "n_warmup" in kwargs and burn_in == 500:
        burn_in = int(kwargs.pop("n_warmup"))
    if "chains" in kwargs and n_chains == 2:
        n_chains = int(kwargs.pop("chains"))
    if "random_seed" in kwargs and seed == 0:
        seed = int(kwargs.pop("random_seed"))

    if hasattr(model, "estimate"):
        return model.estimate(
            data,
            priors=priors,
            varobs=observed_vars,
            observed_vars=observed_vars,
            method=method,
            constraint=constraint,
            constraints=constraints,
            m_constrained_dict=m_constrained_dict,
            tau=tau,
            initial_params=initial_params,
            fixed_params=fixed_params,
            n_draws=n_draws,
            n_chains=n_chains,
            burn_in=burn_in,
            seed=seed,
            **kwargs,
        )

    from .priors import ensure_prior

    prior_dict = {k: ensure_prior(v) for k, v in dict(priors).items()} if priors else {}
    init = initial_params or {
        k: float(getattr(pr, "start", getattr(pr, "mean", 0.0)))
        for k, pr in prior_dict.items()
    }
    obs = list(observed_vars) if observed_vars is not None else list(data.columns)

    return estimate_dsge(
        data,
        method=method,
        m_unconstrained=model,
        constraint=constraint,
        constraints=constraints,
        m_constrained_dict=m_constrained_dict,
        tau=tau,
        priors=prior_dict,
        observed_vars=obs,
        initial_params=init,
        fixed_params=fixed_params,
        n_draws=n_draws,
        n_chains=n_chains,
        burn_in=burn_in,
        seed=seed,
        **kwargs,
    )


setattr(LinearModel, "estimate", _linear_model_estimate_with_method)


__all__ = [
    "estimate_dsge",
    "piecewise_kalman_filter",
    "PiecewiseKalmanResult",
]


