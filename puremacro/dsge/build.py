"""Write a DSGE model as a Python function; get IRFs back.

:func:`puremacro.dsge.klein_solve` already solves linear rational-
expectations models on an iPad with no Dynare and no compiler — but it
takes the matrices ``A``, ``B``, ``C``, and getting those means
differentiating the equilibrium conditions by hand. That derivation is
the part people get wrong, and it is exactly the part a tablet is worst
at: no algebra software, no MATLAB, no patience.

This module removes it. Write the equilibrium conditions as they appear
in the paper, give a steady state (or a guess), and the Jacobians come
out by **complex-step differentiation** — machine-precision derivatives
from one function evaluation per argument, no step-size tuning, no
cancellation error::

    def eqs(xp, x, e, p):
        # xp = t+1, x = t, e = shocks, p = params
        return [
            x.c**-p.sigma - p.beta * xp.c**-p.sigma
                * (p.alpha * xp.z * xp.k**(p.alpha - 1) + 1 - p.delta),
            x.c + xp.k - x.z * x.k**p.alpha - (1 - p.delta) * x.k,
            xp.z - p.rho * x.z - e.eps,
        ]

    m = dsge.build(eqs, variables=["c", "k", "z"], states=["k", "z"],
                      shocks=["eps"], params=dict(alpha=.33, beta=.99,
                      delta=.025, sigma=1.0, rho=.95), guess=dict(c=1, k=10, z=1))
    m.irf("eps", horizon=20)      # DataFrame: horizons x variables

Pure numpy + scipy, so it runs wherever the rest of the estimator core
runs.

Complex-step: the restriction
-----------------------------
The derivative comes from ``Im f(x + ih) / h`` with ``h = 1e-20``, which
is exact to machine precision *provided the residual function is
analytic*. What actually breaks that, measured rather than assumed:

* **Silently wrong** — ``abs`` / ``np.abs`` (returns the modulus, whose
  imaginary part is zero), ``np.linalg.norm``, ``np.real`` / ``.real``
  and ``float()`` casts, and a fractional power of a base that goes
  negative (``(-2 + 1e-20j)**0.33`` is finite and meaningless where the
  real evaluation is ``nan``). These give a derivative with no error
  anywhere, which is what the cross-check below exists for.
* **Loud** — the builtin ``min`` / ``max`` and any explicit comparison,
  which raise ``TypeError: '>' not supported between instances of
  'float' and 'complex'``.
* **Safe** — ``np.maximum`` / ``np.minimum``, which order complex numbers
  lexicographically on the real part and so pick the same branch the
  real evaluation would, away from an exact tie. (At a tie they are as
  wrong as everything else at a kink.)

:func:`build` guards this two ways: a Jacobian block that comes out
identically zero is rejected outright, and every block is cross-checked
against a finite difference along two probe directions, per equation and
relative to that equation's own derivative. A confirmed disagreement is
a :class:`ModelError`; a check the finite difference is too
ill-conditioned to referee is a ``UserWarning`` saying so.

``method="central"`` is the escape hatch where the residual is genuinely
smooth at the steady state and only the *complex arithmetic* is broken —
``abs(x)`` evaluated far from ``x = 0``, say — and costs ~1e-8 accuracy
instead of ~1e-15. It is **not** a fix for a kink: at ``abs(x - x_ss)``
the central difference returns the average of the two one-sided slopes,
which is a different wrong answer rather than a right one. Models with
occasionally-binding constraints belong in
:mod:`puremacro.dsge.occbin`.

Terms outside ``t`` and ``t+1``
-------------------------------
The residual sees exactly two time slices. A ``t-1`` term or a ``t+2``
term is written with an auxiliary variable and an identity, as in a .mod
file: add ``k_lag`` to ``variables`` and to ``states``, add the equation
``xp.k_lag - x.k``, and use ``x.k_lag`` wherever ``k_{t-1}`` appears.

Timing convention
-----------------
Equations are ``E_t f(z_{t+1}, z_t, u_t) = 0``, matching
:func:`~puremacro.dsge.klein.klein_solve`. An exogenous process written
the usual way, ``z' = rho*z + eps``, has its innovation move the *state*
into the next period, so every state is still at zero in the ``h=0`` row
of an IRF and jumps at ``h=1``.

Forward-looking *controls* are a different matter: they can and usually
do move at ``h=0``, because the innovation is known at ``t`` and they
depend on expectations of ``t+1``. In the three-equation New Keynesian
model, a demand shock leaves the natural rate at zero on impact while
the output gap and inflation jump immediately — agents are reacting to
the higher natural rate they already know is coming. That jump is
Klein's ``L`` loading. Whether a control moves at ``h=0`` is therefore a
property of the model, not of the convention; only the states are
guaranteed to be zero there.

Shocks written directly into a control equation (an i.i.d. policy shock
in a Taylor rule) move that equation's variables at ``h=0`` too.
"""
from __future__ import annotations

from puremacro._quality import SolutionQuality

import copy
import dataclasses
import warnings
from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize

from puremacro.dsge.klein import KleinSolution, klein_solve
from puremacro.dsge._results import (
    DynareDR,
    TheoreticalMomentsResult,
    StochSimulResult,
    EigenvalueTable,
    ModelDiagnosticsResult,
    IdentificationResult,
    OSRResult,
    DynareCommandResults,
)
from puremacro.dsge._moments import (
    _ordered_impulses,
    check_moment_options,
    conditional_fevd,
    filter_label,
    filtered_variance_contributions,
    first_order_moments,
    roundoff_variance_floor,
    simulated_moments,
)
from puremacro.dsge._qz import UNIT_ROOT_TOL, solver_threshold

__all__ = [
    "ModelError",
    "SteadyStateError",
    "LinearModel",
    "build",
    "DynareDR",
    "TheoreticalMomentsResult",
    "StochSimulResult",
    "EigenvalueTable",
    "ModelDiagnosticsResult",
    "IdentificationResult",
    "OSRResult",
    "DynareCommandResults",
]

# Complex-step size. Any value small enough that h**2 underflows relative
# to the function value works identically — there is no truncation/
# cancellation trade-off to tune, which is the whole point.
_CSTEP = 1e-20

# Central-difference step, used only by method="central".
_FDSTEP = 1e-6


class ModelError(ValueError):
    """The model as declared is inconsistent (names, shapes, equation count)."""


class SteadyStateError(ValueError):
    """The steady state could not be found, or the one supplied is not one."""


class _Vec:
    """Named access to one time-slice of the state vector.

    Supports ``x.c``, ``x["c"]``, ``x[0]`` and tuple-unpacking, so a
    residual function can be written in whichever style reads best.
    """

    __slots__ = ("_names", "_values", "_index", "_what")

    def __init__(self, names: Sequence[str], values, what: str = "variable"):
        object.__setattr__(self, "_names", tuple(names))
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(names)})
        object.__setattr__(self, "_what", what)

    def __getattr__(self, name):
        try:
            return self._values[self._index[name]]
        except KeyError:
            raise AttributeError(
                f"no {self._what} named {name!r}; declared: "
                f"{list(self._names)}"
            ) from None

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return self._values[self._index[key]]
            except KeyError:
                raise KeyError(
                    f"no {self._what} named {key!r}; declared: "
                    f"{list(self._names)}"
                ) from None
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._names)

    def __repr__(self):
        body = ", ".join(f"{n}={v}" for n, v in zip(self._names, self._values))
        return f"<{self._what}s {body}>"


def _mapped_sigmas(
    sigma: Mapping[str, float], shocks: Sequence[str], others: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Standard deviations by shock: ``sigma`` where it names one, else ``others``."""
    unknown = [str(name) for name in sigma if name not in shocks]
    if unknown:
        raise ModelError(f"sigma= names {unknown}, which are not shocks of this model: {list(shocks)}")
    return np.array([float(sigma.get(s, other)) for s, other in zip(shocks, others)])


class _ResolvedSizes(dict):
    """Sizes of every shock that a public method already resolved from ``sigma``."""


def _warn_undeclared_variance(what: str, shocks: Sequence[str], *, stacklevel: int = 3) -> None:
    warnings.warn(
        f"{what}: the model declares no variance for its shocks {list(shocks)}, so each "
        "innovation is given a standard deviation of 1 (100 percent for a shock in logs). "
        "Second-order terms, means and moments rest on that arbitrary size. Declare it in a "
        "shocks; block or with shock_cov= (np.eye(n) for unit variances without this "
        "warning), or pass sigma=.",
        UserWarning,
        stacklevel=stacklevel,
    )


# Dynare's default solve_tolf, eps^(1/3): beyond it an analytical steady state
# is an error there, not rounding in a typed constant.
_DECLARED_STEADY_TOL = float(np.finfo(float).eps) ** (1.0 / 3.0)


def _refuse_computed_parameters(model: Any, names: Iterable[str]) -> None:
    """Refuse to vary those of ``names`` that the ``steady_state_model`` block of ``model`` computes.

    A re-solve takes them from the block, so a value, a draw or a search over one of them
    would change nothing.
    """
    computed = getattr(model, "calibrated_parameters", ())
    if computed:
        model._dag.validate_overrides({name: 0.0 for name in names if name in computed})


def _warn_rejected_steady_state(
    values: Mapping[str, float],
    residuals: np.ndarray,
    equation_names: Sequence[str],
    unassigned: Sequence[str] = (),
    *,
    absolute: np.ndarray | None = None,
    stacklevel: int = 3,
) -> dict[str, Any] | None:
    """Warn that a ``steady_state_model`` block is not a steady state of the model.

    ``residuals`` come from ``_steady_violation``, which discounts rounding in
    large levels and measures an equation with tiny terms relative to them. Dynare looks at the
    ``absolute`` residuals only. Returns what was rejected, or ``None`` when they
    are within Dynare's tolerance.
    """
    size = np.where(np.isfinite(residuals), np.abs(residuals), np.inf)
    if not size.size or float(np.max(size)) <= _DECLARED_STEADY_TOL:
        return None
    worst = int(np.argmax(size))
    shown = ", ".join(f"{k}={float(v):.6g}" for k, v in list(values.items())[:8])
    tiny = absolute is not None and abs(float(absolute[worst])) <= _DECLARED_STEADY_TOL
    warnings.warn(
        "The steady_state_model block does not solve the model: equation "
        f"{equation_names[worst]!r} is off by {float(size[worst]):.3g}"
        + (" of the size of its terms, which are tiny," if tiny else "") + f" at its values ({shown}"
        + (", ..." if len(values) > 8 else "") + "). "
        + (f"It assigns no value to {list(unassigned)}, taken as 0. " if unassigned else "")
        + ("" if tiny else "Dynare stops here. ")
        + "The steady state is found numerically instead, starting from "
        "those values: check the block, because a model with several steady states can end at "
        "another one.",
        UserWarning,
        stacklevel=stacklevel + 1,
    )
    return {
        "values": {str(k): float(v) for k, v in values.items()},
        "max_residual": float(size[worst]),
        "worst_equation": equation_names[worst],
    }


@dataclass(frozen=True)
class LinearModel(SolutionQuality):
    """A solved first-order approximation of a nonlinear model.

    Attributes
    ----------
    variables : tuple[str, ...]
        Variable names, in the order the residual function sees them.
    states : tuple[str, ...]
        Predetermined variables (Klein's ``x``).
    controls : tuple[str, ...]
        Forward-looking variables (Klein's ``y``).
    shocks : tuple[str, ...]
        Innovation names.
    steady_state : pandas.Series
        Deterministic steady state, indexed by variable name.
    units : dict[str, str]
        Per-variable ``"log"`` or ``"level"``: whether that variable's
        deviations are log deviations (interpretable as fractions of
        steady state) or level deviations. Variables with a non-positive
        steady state cannot be log-linearised and fall back to levels.
        Models built from Dynare lead-lag equations (``build_dynare``,
        ``load_mod``) are approximated in levels, so every entry is
        ``"level"`` there.
    solution : KleinSolution
        The underlying QZ solution: ``G`` (state transition), ``F``
        (policy), ``N`` / ``L`` (shock loadings).
    A, B, C : ndarray
        The Klein-form matrices the Jacobians produced, kept for
        inspection and for callers who want to re-solve by hand.
    method : str
        ``"complex"`` or ``"central"`` — how the Jacobians were taken.
    residual_norm : float
        ``max |f(ss, ss, 0)|``; how exactly the steady state solves the
        model.
    timing : {"klein", "dynare"}
        How the Klein state vector relates to the reported variables.
        ``"klein"`` (``build``): the state vector *is* the reported state
        at ``t`` and moves at ``t+1``, so states are zero in the ``h=0``
        row of an IRF. ``"dynare"`` (``build_dynare`` / ``load_mod``): the
        Klein state is the *lagged* state ``s_{t-1}`` and the reported
        state ``s_t = G s_{t-1} + N u_t`` responds on impact, exactly as
        in Dynare. In both cases ``y_t = F x_t + L u_t`` with ``x_t`` the
        predetermined vector at the start of ``t``.
    """

    variables: tuple
    states: tuple
    controls: tuple
    shocks: tuple
    steady_state: pd.Series
    units: dict
    solution: KleinSolution
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    method: str
    residual_norm: float
    _equations: Callable | None = None
    _dynare_equations: Callable | None = None
    _params: dict | None = None
    _A_plus: np.ndarray | None = None
    _A_0: np.ndarray | None = None
    _A_minus: np.ndarray | None = None
    _B_u: np.ndarray | None = None
    _shock_cov: np.ndarray | None = None
    timing: str = "klein"
    # Declarations carried over from a .mod file, when the model came from one.
    # ``None`` on every model built through ``build()``. The dataclass is
    # frozen, so ``load_mod`` attaches these with ``dataclasses.replace``.
    _varobs: tuple | None = None
    _estimated_params: Any | None = None
    _mod_options: dict | None = None
    _equation_tags: tuple | None = None
    anticipated_shocks: dict | None = None
    # Calibrated measurement-error standard deviations of the observables
    # (``var y; stderr s;`` for an observed y), the default wherever
    # ``measurement_error=`` is accepted.
    _measurement_error: dict | None = None

    def __post_init__(self):
        if self.timing not in ("klein", "dynare"):
            raise ValueError(
                f"timing must be 'klein' or 'dynare', got {self.timing!r}"
            )
        if (
            self.anticipated_shocks is None
            and self._mod_options
            and "anticipated_shocks" in self._mod_options
        ):
            object.__setattr__(
                self, "anticipated_shocks", self._mod_options["anticipated_shocks"]
            )

    # -- inspection ----------------------------------------------------

    @property
    def calibrated_parameters(self) -> tuple[str, ...]:
        """Parameters computed from the model's steady-state block, in source order."""
        return getattr(getattr(self, "_dag", None), "calibrated_parameters", ())

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_controls(self) -> int:
        return len(self.controls)

    @property
    def eigenvalues(self) -> np.ndarray:
        """Generalised eigenvalues, sorted by modulus (Blanchard-Kahn check)."""
        return self.solution.eigenvalues

    @property
    def is_determinate(self) -> bool:
        """True when the QZ solve found a unique stable solution (``eu == (1, 1)``)."""
        return tuple(self.solution.eu) == (1, 1)

    @property
    def A_plus(self) -> np.ndarray | None:
        """Lead variable Jacobian matrix E_t y_{t+1}, or None if not lead-lag solved."""
        return self._A_plus

    @property
    def A_0(self) -> np.ndarray | None:
        """Current variable Jacobian matrix y_t, or None if not lead-lag solved."""
        return self._A_0

    @property
    def A_minus(self) -> np.ndarray | None:
        """Lagged variable Jacobian matrix y_{t-1}, or None if not lead-lag solved."""
        return self._A_minus

    @property
    def B_u(self) -> np.ndarray | None:
        """Shock loading Jacobian matrix u_t, or None if not lead-lag solved."""
        return self._B_u

    @property
    def steady_state_info(self) -> dict | None:
        """The ``info`` dict of the steady-state solve this model was built from.

        What :func:`~puremacro.dsge.steady.steady` reported when ``build``,
        ``build_dynare`` or ``load_mod`` solved for the steady state from a
        guess: ``solve_algo``, ``converged``, ``max_residual`` and, for the
        block solver, ``structurally_singular``, ``fallback_from_block``,
        ``full_system_polish`` and the singularity diagnosis when there is
        one. ``solve(params=...)`` gives the same for the steady state it
        finds from this model's own, with ``solve_algo`` ``"newton"``. ``None``
        when the steady state was supplied (``steady_state=`` or a
        ``steady_state_model`` block) rather than solved for. When a
        ``steady_state_model`` block was tried and does not solve the model,
        ``rejected_steady_state_model`` keeps its values, its largest residual
        and the equation concerned.
        """
        return getattr(self, "_steady_state_info", None)

    def check(self, *, qz_criterium: float | None = None) -> EigenvalueTable:
        """Evaluate Blanchard-Kahn determinacy and generalized eigenvalue spectrum.

        Computes generalized eigenvalues, classifies roots into stable, explosive,
        and unit roots, and extracts variable loadings on offending eigenvectors
        if determinacy fails.

        Parameters
        ----------
        qz_criterium : float, optional
            Threshold modulus above which a root is considered explosive.
            Default: the threshold the model was solved with, so that the
            verdict matches the solver's. Dynare's default is 1.000001.

        Returns
        -------
        EigenvalueTable
            Structured result table with .summary(), .plot(), and export methods.
        """
        from puremacro.dsge.diagnostics import check as _check

        return _check(self, qz_criterium=qz_criterium)

    def resid(self) -> pd.Series:
        """Compute deterministic steady-state equation residuals.

        Evaluates the model's dynamic equilibrium equations at steady state
        f(ss, ss, ss, 0) and returns residuals sorted by absolute magnitude.

        Returns
        -------
        pandas.Series
            Residuals indexed by equation tags or labels, sorted descending by |resid|.
        """
        from puremacro.dsge.diagnostics import resid as _resid

        return _resid(self)

    def model_diagnostics(
        self,
        *,
        tol: float = 1e-8,
        n_eval_points: int = 5,
    ) -> ModelDiagnosticsResult:
        """Perform comprehensive structural and numerical diagnostics on the DSGE model.

        Performs static Jacobian rank analysis, union numeric incidence evaluation
        across neighbourhood perturbations, dynamic pencil regularity check,
        stochastic singularity check, and unit root detection.

        Parameters
        ----------
        tol : float, default 1e-8
            Tolerance for rank deficiency and residual checks.
        n_eval_points : int, default 5
            Number of points for numeric incidence evaluation.

        Returns
        -------
        ModelDiagnosticsResult
            Structured diagnostics result with .summary(), .plot(), and findings.
        """
        from puremacro.dsge.diagnostics import model_diagnostics as _model_diagnostics

        return _model_diagnostics(self, tol=tol, n_eval_points=n_eval_points)

    def identification(
        self,
        *,
        varobs: Sequence[str] | None = None,
        params: Sequence[str] | Mapping[str, float] | Any | None = None,
        lags: int = 1,
        tol: float = 1e-8,
        prior_mc: int = 0,
        seed: int = 0,
        fixed_params: Mapping[str, float] | None = None,
        measurement_error: Mapping[str, float] | None = None,
        n_freq: int = 16,
        frequencies: Sequence[float] | None = None,
        freq_type: str = "uniform",
    ) -> IdentificationResult:
        """Perform Iskrev (2010) and Ratto (2011) parameter identification analysis.

        A thin wrapper around :func:`puremacro.dsge.identification.identification`;
        every argument is forwarded unchanged, and that function documents
        the evaluation point theta_0 and the Jacobians in full.

        Parameters
        ----------
        varobs : Sequence[str], optional
            Observable variable names. Defaults to model._varobs or all model variables.
        params : Sequence[str] | Mapping[str, float] | EstimatedParams, optional
            Parameters to analyse; a Mapping (or EstimatedParams starts) also
            sets their values at the single evaluation point theta_0 -- see
            :func:`puremacro.dsge.identification.identification`. Defaults to
            model._estimated_params or the calibrated parameters.
        lags : int, default 1
            Autocovariance lags included in moment Jacobian J2.
        tol : float, default 1e-8
            Relative SVD tolerance for rank determination.
        prior_mc : int, default 0
            Number of prior Monte Carlo draws to evaluate.
        seed : int, default 0
            Random seed for prior Monte Carlo.
        fixed_params : Mapping[str, float], optional
            Structural values held fixed at theta_0 (not differentiated),
            applied on top of the calibration.
        measurement_error : Mapping[str, float], optional
            Measurement-error standard deviations by observable at theta_0.
        n_freq : int, default 16
            Number of frequency grid points in (0, pi) for the Komunjer-Ng
            criteria (JH, JS).
        frequencies : Sequence[float], optional
            Custom grid of evaluation frequencies in (0, pi); overrides ``n_freq``.
        freq_type : {"uniform", "gauss_legendre"}, default "uniform"
            Type of automatic frequency grid in (0, pi).

        Returns
        -------
        IdentificationResult
            Frozen dataclass with rank, null spaces, collinearity, and presentation methods.
        """
        from puremacro.dsge.identification import identification as _identification

        return _identification(
            self,
            varobs=varobs,
            params=params,
            lags=lags,
            tol=tol,
            prior_mc=prior_mc,
            seed=seed,
            fixed_params=fixed_params,
            measurement_error=measurement_error,
            n_freq=n_freq,
            frequencies=frequencies,
            freq_type=freq_type,
        )

    def osr(
        self,
        rule_params: Sequence[str],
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

        Minimizes quadratic loss L(gamma) = sum_i w_i Var(y_i; gamma) subject to
        Blanchard-Kahn determinacy, penalizing determinacy failures with a continuous
        numerical penalty surface. Forwards every argument to
        :func:`puremacro.dsge.policy.osr`, which documents the achievable
        accuracy and the failure behaviour.

        Parameters
        ----------
        rule_params : Sequence[str]
            Names of policy rule parameters to optimize (e.g. ["phi_pi", "phi_y"]).
        weights : Mapping[str, float]
            Quadratic loss weights per target variable (e.g. {"pi": 1.0, "y": 0.5}).
        bounds : Mapping[str, tuple[float, float]], optional
            Lower and upper bounds per rule parameter.
        target_vars : Sequence[str], optional
            Target variables (defaults to keys of weights).
        optimizer : str, default "Nelder-Mead"
            Optimization algorithm ("Nelder-Mead" or "Powell").
        maxiter : int, default 1000
            Maximum optimizer iterations.
        penalty : float, default 1e6
            Unused; kept for backward compatibility (see
            :func:`puremacro.dsge.policy.osr`).
        xatol : float, default 1e-8
            Nelder-Mead only: absolute tolerance on the rule coefficients, in
            their own units, so it should scale with them.
        fatol : float, optional
            Nelder-Mead only: absolute tolerance on the spread of the loss
            across the simplex. Default ``1e-12 * max(1, |initial loss|)``.
        options : Mapping[str, Any], optional
            Passed to ``scipy.optimize.minimize(options=...)`` last, so it
            overrides ``maxiter``, ``xatol`` and ``fatol`` (e.g.
            ``{"xtol": ..., "ftol": ...}`` for Powell).

        Returns
        -------
        OSRResult
            Frozen dataclass with optimal coefficients, loss comparison, variance table,
            and presentation methods. ``loss_initial`` / ``loss_opt`` are NaN,
            with a RuntimeWarning, when they cannot be computed.
        """
        from puremacro.dsge.policy import osr as _osr

        return _osr(
            self,
            rule_params=rule_params,
            weights=weights,
            bounds=bounds,
            target_vars=target_vars,
            optimizer=optimizer,
            maxiter=maxiter,
            penalty=penalty,
            xatol=xatol,
            fatol=fatol,
            options=options,
        )

    def optimal_policy(
        self,
        loss: Mapping[str, Any] | Sequence[float] | str,
        rule: str = "discretion",
        **kwargs: Any,
    ) -> Any:
        """Solve optimal discretionary or commitment policy for this linear model.

        Parameters
        ----------
        loss : dict, sequence, or str
            Quadratic loss specification (weights, targets, or string expression).
        rule : {"discretion", "commitment"}, default "discretion"
            Policy regime to solve.
        **kwargs : Any
            Additional options passed to optimal_policy (e.g. instruments, target_vars, beta, tol).

        Returns
        -------
        DiscretionaryPolicyResult or PolicyResult
        """
        from puremacro.dsge.policy import optimal_policy as _optimal_policy

        return _optimal_policy(self, loss=loss, rule=rule, **kwargs)

    def dsge_var(
        self,
        data: pd.DataFrame | np.ndarray,
        p: int = 4,
        lamb: float | str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Estimate Del Negro & Schorfheide (2004) DSGE-VAR(lambda).

        Parameters
        ----------
        data : pd.DataFrame or np.ndarray
            Sample observable time series.
        p : int, default 4
            VAR lag order.
        lamb : float, 'optimal', or None, default None
            Prior weight parameter lambda. If None or 'optimal', maximizes
            the marginal data density over lambda in [0.2, 5.0], or in
            ``lambda_bounds`` when given.
        **kwargs : Any
            Additional keyword arguments passed to :func:`estimate_dsge_var`.

        Returns
        -------
        DSGEVARResult
            Estimated hybrid DSGE-VAR container.
        """
        from puremacro.dsge.dsge_var import estimate_dsge_var

        return estimate_dsge_var(self, data, p=p, lamb=lamb, **kwargs)

    def _require_solution(self, what: str) -> None:
        """Refuse to report decision rules for a model without a unique
        stable solution — zero matrices are not an answer."""
        if not self.is_determinate:
            eu = tuple(self.solution.eu)
            verdict = (
                "no stable solution (Blanchard-Kahn violated)" if eu[0] == 0
                else "indeterminacy (multiple stable solutions)"
            )
            raise ModelError(
                f"{what} needs a unique stable solution, but the Blanchard-Kahn "
                f"check found {verdict}; eu={eu}. Re-solve with strict=True to see "
                "the eigenvalue diagnostics, or fix the model."
            )

    def policy(self) -> pd.DataFrame:
        """The decision rules as a labelled table.

        Rows are variables, columns are states: entry ``(i, j)`` is the
        response of variable ``i`` to a one-unit deviation of state
        ``j``. States map to themselves through ``G``, controls through
        ``F``. Under Dynare timing the column state is the *lagged*
        state ``s_{t-1}`` (this is then the ``ghx`` table).
        """
        block = np.vstack([self.solution.G, self.solution.F])
        frame = pd.DataFrame(
            block, index=list(self.states) + list(self.controls),
            columns=list(self.states),
        )
        return frame.loc[list(self.variables)]

    # -- shock covariance helpers --------------------------------------

    def _shock_sd(self, sigma, *, missing: float | None = None) -> np.ndarray:
        """Innovation standard deviations implied by a ``sigma`` argument.

        ``None`` means the declared shock covariance (``shocks`` block of a
        .mod file, or ``shock_cov=``) when there is one, else 1.0 per shock. A
        mapping replaces the values it names; the other shocks get ``missing``,
        by default the value they have without the mapping.
        """
        n_e = len(self.shocks)
        if sigma is None or isinstance(sigma, Mapping):
            declared = np.ones(n_e)
            if self._shock_cov is not None:
                declared = np.sqrt(np.clip(np.diag(np.asarray(self._shock_cov, dtype=float)), 0.0, None))
            return declared if sigma is None else _mapped_sigmas(
                sigma, self.shocks, declared if missing is None else np.full(n_e, missing),
            )
        return np.full(n_e, float(sigma))

    def _check_params(self, params: Mapping[str, float], where: str) -> None:
        """Refuse parameter overrides the equations never read."""
        from puremacro.dsge._parser import _check_parameter_names

        known = set(self._params or {}) | set(getattr(getattr(self, "_dag", None), "parameters", ()))
        _check_parameter_names(params, known, f"LinearModel.{where}")

    def _warn_unit_variance(self, what: str, sigma: Any = None) -> bool:
        """Warn when ``what`` rests on shock variances nobody declared.

        Models built with :func:`build` have no place to declare them, so
        their documented unit default is not remarked on.
        """
        undeclared = (
            sigma is None and self._shock_cov is None and self.timing == "dynare"
            and bool(self.shocks)
        )
        if undeclared:
            _warn_undeclared_variance(what, self.shocks, stacklevel=4)
        elif isinstance(sigma, Mapping) and self._shock_cov is None and self.timing == "dynare":
            unnamed = [s for s in self.shocks if s not in sigma]
            if unnamed and what != "simulate()":  # There, omitted shocks are 0.
                _warn_undeclared_variance(what, unnamed, stacklevel=4)
        self._warn_dropped_correlation(what, sigma, stacklevel=4)
        return undeclared

    def _warn_dropped_correlation(self, what: str, sigma: Any, *, stacklevel: int = 3) -> None:
        """Warn when a ``sigma`` mapping replaces a covariance with correlations.

        ``sigma=`` gives standard deviations of uncorrelated shocks.
        """
        if not isinstance(sigma, Mapping) or isinstance(sigma, _ResolvedSizes) or self._shock_cov is None:
            return
        cov = np.asarray(self._shock_cov, dtype=float)
        size = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        pairs = [
            f"{self.shocks[i]} and {self.shocks[j]} ({cov[i, j] / (size[i] * size[j]):.3g})"
            for i, j in zip(*np.nonzero(np.triu(cov, 1)))
        ]
        if pairs:
            warnings.warn(
                f"{what}: sigma= gives the standard deviations of uncorrelated shocks, so it drops "
                f"the declared correlation of {', '.join(pairs)}. To change a size and keep the "
                "correlation, give the full covariance with shock_cov= when loading or solving the model.",
                UserWarning,
                stacklevel=stacklevel + 1,
            )

    def _shock_covariance(self, sigma) -> np.ndarray:
        """Innovation covariance matrix implied by ``sigma`` (full declared
        matrix, correlations included, when ``sigma`` is None)."""
        if sigma is None and self._shock_cov is not None:
            cov = np.asarray(self._shock_cov, dtype=float)
            return 0.5 * (cov + cov.T)
        sd = self._shock_sd(sigma)
        return np.diag(sd ** 2)

    def _ordered_impulses(self, sigma) -> np.ndarray:
        """Impact columns in declaration order, preserving inactive shocks."""
        if sigma is not None or self._shock_cov is None:
            return np.diag(self._shock_sd(sigma))
        cov = self._shock_covariance(None)
        return _ordered_impulses(cov)

    def _reported_loadings(self) -> tuple[np.ndarray, np.ndarray]:
        """``(M_x, M_u)`` such that the reported vector ``[states; controls]``
        at ``t`` is ``M_x x_t + M_u u_t`` with ``x_t`` the Klein state."""
        G, F, N, L = (self.solution.G, self.solution.F,
                      self.solution.N, self.solution.L)
        if self.timing == "dynare":
            return np.vstack([G, F]), np.vstack([N, L])
        n_s, n_e = self.n_states, len(self.shocks)
        return np.vstack([np.eye(n_s), F]), np.vstack([np.zeros((n_s, n_e)), L])

    def _dynare_companion(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(A, B, C, D)`` with ``s_t = A s_{t-1} + B u_t`` and
        ``v_t = C s_{t-1} + D u_t`` for the variables in declaration order
        (Dynare's ``ghx`` / ``ghu`` timing)."""
        G, F, N, L = (self.solution.G, self.solution.F,
                      self.solution.N, self.solution.L)
        order_vars = list(self.states) + list(self.controls)
        idx = [order_vars.index(v) for v in self.variables]
        C = np.vstack([G, F])[idx]
        D = np.vstack([N, L])[idx]
        return G, N, C, D

    def decision_rules(self) -> DynareDR:
        """Decision rule representation matching Dynare's oo_.dr structure.

        First-order approximation around steady state, in Dynare's timing:
            y_t = ys + ghx * (x_{t-1} - xs) + ghu * u_t

        where ``x_{t-1}`` are the lagged states. The state rows are
        ``(G, N)`` and the control rows ``(F, L)`` of the Klein solution,
        since ``s_t = G s_{t-1} + N u_t`` and ``c_t = F s_{t-1} + L u_t``.
        For a model built with :func:`build` (Klein timing) the state rows
        describe the end-of-period value ``x_{t+1} = G x_t + N u_t``, which
        is what Dynare calls the time-``t`` state.

        Returns
        -------
        DynareDR
            Container holding ghx, ghu, steady states, and variable labels.
        """
        self._require_solution("decision_rules()")
        G, F, N, L = (self.solution.G, self.solution.F,
                      self.solution.N, self.solution.L)
        ghx_block = np.vstack([G, F])
        ghu_block = np.vstack([N, L])

        order_vars = list(self.states) + list(self.controls)
        df_ghx = pd.DataFrame(
            ghx_block, index=order_vars, columns=list(self.states)
        ).loc[list(self.variables)]
        df_ghu = pd.DataFrame(
            ghu_block, index=order_vars, columns=list(self.shocks)
        ).loc[list(self.variables)]

        return DynareDR(
            ghx=df_ghx,
            ghu=df_ghu,
            ys=self.steady_state.loc[list(self.variables)],
            state_variables=self.states,
            variable_names=self.variables,
            shock_names=self.shocks,
            units=dict(self.units) if self.units else None,
        )

    @property
    def dynare_dr(self) -> DynareDR:
        """Dynare decision rules property alias."""
        return self.decision_rules()

    @property
    def oo_dr(self) -> DynareDR:
        """Dynare oo_.dr alias for direct MATLAB/Dynare parity."""
        return self.decision_rules()

    def theoretical_moments(
        self,
        *,
        sigma: float | Mapping[str, float] | None = None,
        lags: int = 5,
        fevd_horizons: Sequence[int | None] = (1, 4, 8, 16, 32, None),
        hp_filter: float | None = None,
        bandpass_filter: tuple[float, float] | Sequence[float] | None = None,
        one_sided_hp_filter: bool | float | None = None,
        contemporaneous_correlation: bool = True,
        ar: int | None = None,
    ) -> TheoreticalMomentsResult:
        """Calculate analytical theoretical moments matching Dynare's stoch_simul.

        Solves the discrete Lyapunov equation or evaluates Gauss-Legendre
        quadrature spectral density integrals for unconditional stationary
        moments, cross-correlations, autocorrelations, and forecast error
        variance decomposition.

        Parameters
        ----------
        sigma : float | Mapping[str, float], optional
            Shock standard deviations. Default: the covariance declared in the
            .mod ``shocks`` block (or ``shock_cov=``) when present, else 1.0 for
            each shock (with a ``UserWarning`` for a ``build_dynare`` /
            ``load_mod`` model, whose moments then have an arbitrary scale).
            A mapping replaces only the values of the shocks it names. With
            ``sigma`` the shocks are uncorrelated: a mapping that drops a
            declared correlation says so in a ``UserWarning``.
        lags : int, default 5
            Number of autocorrelation lags to evaluate.
        fevd_horizons : Sequence[int | None], default (1, 4, 8, 16, 32, None)
            Forecast horizons for variance decomposition. None represents
            asymptotic infinity (unconditional variance share).
        hp_filter : float, optional
            Hodrick-Prescott filter smoothing parameter lambda (e.g. 1600.0).
            Theoretical moments are evaluated via Gauss-Legendre quadrature.
            Every moment is then the filtered variable's: the reported means
            are zero, and the ``Infinity`` row of the variance decomposition
            splits the filtered variance, as in Dynare. Its finite horizons
            remain the forecast-error decomposition of the unfiltered variable
            (Dynare's ``conditional_variance_decomposition``), for which a
            two-sided filter has no counterpart.
        bandpass_filter : tuple of (float, float), optional
            Baxter-King bandpass filter periodicities (low, high), e.g. (6, 32),
            with the same conventions as ``hp_filter``.
        one_sided_hp_filter : bool or float, optional
            One-sided HP filter. Theoretical moments are incompatible and will raise ValueError.
        contemporaneous_correlation : bool, default True
            Whether to compute and populate contemporaneous correlation matrix.
        ar : int, optional
            Number of autocorrelation lags (overrides ``lags`` if specified).

        Returns
        -------
        TheoreticalMomentsResult
            Container with moments, covariance, correlation, autocorrelation, and FEVD.
        """
        if one_sided_hp_filter is not None and one_sided_hp_filter is not False:
            raise ValueError(
                "disp_th_moments:: theoretical moments incompatible with one-sided HP filter. "
                "Use simulated moments instead."
            )

        n_filters = (hp_filter is not None) + (bandpass_filter is not None)
        if n_filters > 1:
            raise ValueError(
                "Only one filter can be specified among hp_filter, one_sided_hp_filter, and bandpass_filter."
            )

        if hp_filter is not None and hp_filter <= 0:
            raise ValueError(f"hp_filter parameter lambda must be positive, got {hp_filter}")

        if bandpass_filter is not None:
            bp = tuple(bandpass_filter)
            if len(bp) != 2 or bp[0] <= 0 or bp[1] <= bp[0]:
                raise ValueError(f"bandpass_filter requires 0 < low < high, got {bandpass_filter}")

        if ar is not None:
            if ar < 0:
                raise ValueError(f"ar must be a non-negative integer, got {ar}")
            lags = int(ar)

        self._require_solution("theoretical_moments()")
        self._warn_unit_variance("theoretical_moments()", sigma)
        sigma_u = self._shock_covariance(sigma)
        G, N = self.solution.G, self.solution.N
        M_x, M_u = self._reported_loadings()

        from puremacro.dsge._moments import (
            _first_order_noise,
            _hold_still,
            _moving,
            compute_autocorr_matrices,
            spectral_moments,
        )

        filtered_contributions = None
        if hp_filter is not None or bandpass_filter is not None:
            filter_type = "hp" if hp_filter is not None else "bandpass"
            hp_lambda = float(hp_filter) if hp_filter is not None else 1600.0
            bp_tuple: tuple[float, float] | None = (
                (float(bandpass_filter[0]), float(bandpass_filter[1]))
                if bandpass_filter is not None
                else None
            )
            _, gamma_0, gammas = spectral_moments(
                G,
                N,
                M_x,
                M_u,
                sigma_u,
                lags=lags,
                filter_type=filter_type,
                hp_lambda=hp_lambda,
                bandpass=bp_tuple,
            )
            A, B, C, D = self._dynare_companion()
            filtered_contributions = filtered_variance_contributions(
                A, B, C, D, self._ordered_impulses(sigma),
                filter_type=filter_type, hp_lambda=hp_lambda, bandpass=bp_tuple,
            )
        else:
            g_eigs = np.abs(scipy.linalg.eigvals(self.solution.G))
            if np.any(g_eigs >= 1.0 - UNIT_ROOT_TOL):
                bad = g_eigs[g_eigs >= 1.0 - UNIT_ROOT_TOL]
                raise ValueError(
                    f"State transition matrix G has non-stationary eigenvalues (|λ| >= 1.0: {bad}); "
                    "unconditional stationary moments do not exist."
                )
            _, gamma_0, gammas = first_order_moments(G, N, M_x, M_u, sigma_u, lags)

        order_vars = list(self.states) + list(self.controls)
        # A variable that no active shock reaches has no variance, only the rounding of its rule.
        moves = _moving(self, sigma_u)
        _hold_still(moves[[self.variables.index(v) for v in order_vars]], [gamma_0, *gammas])
        cov_df = pd.DataFrame(
            gamma_0, index=order_vars, columns=order_vars
        ).loc[list(self.variables), list(self.variables)]

        gammas_reordered = [
            pd.DataFrame(gk, index=order_vars, columns=order_vars).loc[
                list(self.variables), list(self.variables)
            ].to_numpy()
            for gk in gammas
        ]

        # Constants such as a fixed ratio come out as rounding noise and have no correlations
        # or variance shares.
        variances = np.diag(cov_df.to_numpy())
        stds = np.sqrt(np.maximum(variances, 0.0))
        noise = _first_order_noise(self, sigma_u, stds, moves)
        df_corr, autocorr_matrices = compute_autocorr_matrices(
            cov_df.to_numpy(), gammas_reordered, list(self.variables), noise,
        )
        if hp_filter is not None or bandpass_filter is not None:
            means = np.zeros(len(self.variables))
        else:
            means = np.array([float(self.steady_state[v]) for v in self.variables])

        df_moments = pd.DataFrame(
            {"Mean": means, "Std.Dev.": stds, "Variance": variances},
            index=list(self.variables),
        )
        label = filter_label(hp_filter, bandpass_filter)
        if label:
            df_moments.attrs["filter"] = label

        # Autocorrelations: diag(Gamma_k) / diag(Gamma_0)
        autocorr_cols = [f"Lag {k}" for k in range(1, lags + 1)]
        df_autocorr = pd.DataFrame(
            index=list(self.variables), columns=autocorr_cols, dtype=float
        )
        for k, mat in enumerate(autocorr_matrices, start=1):
            df_autocorr[f"Lag {k}"] = np.diag(mat.to_numpy())

        # Variance decomposition: the asymptotic row decomposes the variance
        # reported above, filtered or not.
        df_fevd = self._fevd_table(fevd_horizons, sigma, filtered_contributions, noise)

        return TheoreticalMomentsResult(
            moments=df_moments,
            covariance=cov_df,
            correlation=df_corr if contemporaneous_correlation else None,
            autocorr=df_autocorr,
            fevd=df_fevd,
            autocorr_matrices=autocorr_matrices,
        )

    def fevd(
        self,
        horizons: Sequence[int | None] = (1, 4, 8, 16, 32, None),
        sigma: float | Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """Forecast error variance decomposition (FEVD) shares (in percent).

        Dynare's conditional variance decomposition: the ``h``-step-ahead
        forecast error ``sum_{j=0}^{h-1} Psi_j u_{t+h-j}`` built from the
        ``ghx`` / ``ghu`` decision rules (states in Dynare's end-of-period
        timing). Correlated shocks use the lower Cholesky factor in
        declaration order. For diagonal covariances this matches
        :func:`puremacro.dsge.compute_fevd` up to the factor 100.

        Parameters
        ----------
        horizons : Sequence[int | None], default (1, 4, 8, 16, 32, None)
            Evaluation horizons. None represents asymptotic infinity.
        sigma : float | Mapping[str, float], optional
            Shock standard deviations (default: declared shock covariance,
            else 1.0). A mapping replaces the values of the shocks it names and
            leaves the others at their declared values; the innovations are
            then taken as uncorrelated, with a ``UserWarning`` when that drops
            a declared correlation.

        Returns
        -------
        pd.DataFrame
            MultiIndex DataFrame [Variable, Horizon] with percentage shares for
            each shock. Rows with zero forecast-error variance are NaN. When
            the shocks are correlated, ``.attrs`` records the convention:
            ``{"orthogonalization": "cholesky", "shock_order": (...)}``.
        """
        self._require_solution("fevd()")
        if len(self.shocks) > 1:
            self._warn_unit_variance("fevd()", sigma)
        return self._fevd_table(horizons, sigma)

    def _fevd_table(
        self,
        horizons: Sequence[int | None],
        sigma: float | Mapping[str, float] | None,
        asymptotic: np.ndarray | None = None,
        noise: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """:meth:`fevd`, optionally with given asymptotic contributions.

        ``noise`` holds the standard deviations up to which each variable is constant, when
        the caller reports correlations next to the shares: both tables then leave out the
        same variables.
        """
        impulses = self._ordered_impulses(sigma)
        A, B, C, D = self._dynare_companion()
        table = conditional_fevd(
            A, B @ impulses, C, D @ impulses, np.ones(len(self.shocks)),
            list(horizons), list(self.variables), list(self.shocks),
            asymptotic=asymptotic,
            floor=roundoff_variance_floor(self, self.variables, self._shock_covariance(sigma), noise),
        )
        table = table * 100.0
        if np.any(impulses != np.diag(np.diag(impulses))):
            table.attrs.update(
                orthogonalization="cholesky", shock_order=tuple(self.shocks))
        return table

    def fevd_result(
        self,
        horizons: Sequence[int | None] | None = None,
        sigma: float | Mapping[str, float] | None = None,
        *,
        orthogonalization: str | None = None,
    ):
        """Compute Forecast Error Variance Decomposition as a FEVDResult.

        For correlated shocks pass ``orthogonalization="cholesky"`` to get the
        shares :meth:`fevd` reports. Arguments as in
        :func:`~puremacro.dsge.compute_fevd`.
        """
        from .decomposition import compute_fevd
        # Correlated shocks have no decomposition here unless sigma= names all
        # of them: that call asks for the uncorrelated one.
        complete = isinstance(sigma, Mapping) and set(self.shocks) <= set(sigma)
        if len(self.shocks) > 1 and not complete:
            self._warn_unit_variance("fevd_result()", sigma)
        return compute_fevd(
            self, horizons=horizons, sigma=sigma, orthogonalization=orthogonalization)

    def shock_decomposition(
        self,
        data: pd.DataFrame,
        initial_state: np.ndarray | None = None,
        sigma: float | Mapping[str, float] | None = None,
        *,
        varobs: Sequence[str] | None = None,
        shock_cov: np.ndarray | None = None,
        measurement_error: Mapping[str, float] | None = None,
        prefilter: bool = False,
        observation_trends: Mapping[str, float] | None = None,
    ):
        """Compute Historical Shock Decomposition as a ShockDecompResult.

        Arguments as in :func:`~puremacro.dsge.compute_shock_decomposition`.
        To decompose a smoother run, call
        ``self.smoother(data, ...).shock_decomposition()``, which keeps that
        run's settings.
        """
        from .decomposition import compute_shock_decomposition
        self._warn_unit_variance("shock_decomposition()", sigma)
        return compute_shock_decomposition(
            self, data, initial_state=initial_state, sigma=sigma, varobs=varobs,
            shock_cov=shock_cov, measurement_error=measurement_error,
            prefilter=prefilter, observation_trends=observation_trends,
        )

    # -- estimation ----------------------------------------------------

    def estimate(self, data, *, priors=None, varobs=None, fixed_params=None,
                 measurement_error=None, prefilter=False,
                 observation_trends=None, ridge=0.0, mode_compute="lbfgs",
                 n_draws: int = 10_000, n_chains: int = 2,
                 burn_in: int = 2_000, seed: int = 0, model_name=None,
                 check_identification: bool | str = False,
                 method: str = "kalman",
                 initial_params: Mapping[str, float] | None = None, **kwargs):
        """Bayesian estimation of this model on ``data``.

        ``priors`` and ``varobs`` default to the ``estimated_params`` and
        ``varobs`` blocks of the .mod file the model came from, so a Dynare
        file needs no second copy of its own declarations. Delegates to
        :func:`~puremacro.dsge.estimate_dsge`, which is unchanged: this method
        builds the ``observation_eq`` callable that it has always required.

        Parameters
        ----------
        data : pandas.DataFrame
            One column per observable, named as in ``varobs``.
        priors : EstimatedParams or dict, optional
            Defaults to the model's own ``estimated_params`` block.
        varobs : Sequence[str], optional
            Defaults to the model's own ``varobs`` declaration.
        fixed_params : Mapping[str, float], optional
            Parameter overrides held fixed during estimation, applied on top
            of the model's calibration. Every name must be a model parameter
            (``ValueError`` otherwise).
        measurement_error : Mapping[str, float], optional
            Fixed measurement-error standard deviations by observable. Defaults
            to those the .mod file's ``shocks`` block calibrates for its
            observables; pass ``{}`` for none. An estimated ``stderr`` of an
            observable takes precedence.
        mode_compute : str, default 'lbfgs'
            See :mod:`puremacro.dsge.mode`.
        check_identification : bool | str, default False
            If True or 'warn', runs pre-flight identification check and emits
            a warning if unidentified parameters are found. If 'raise', raises
            ValueError. The check runs at the point the estimation starts
            from: every estimated parameter at its ``initial_params`` value or
            its spec ``start`` (its ``INITVAL`` when declared, else its prior
            mean), ``fixed_params`` and ``measurement_error`` as given, the
            calibration for the rest.
        initial_params : Mapping[str, float], optional
            Where the mode search starts, by estimated-parameter name; with
            ``mode_compute="none"``, the posterior mode itself. Names left out
            start from ``INITVAL`` or the prior mean. The ``mode`` of an earlier
            result can be passed as it is. A name that is not estimated raises
            ``ValueError``. Up to 7.1.1 this argument was ignored.

        Returns
        -------
        DSGEPosteriorResult

        Notes
        -----
        Only parameters of kind ``"param"`` cause the model to be re-solved,
        with the ``shocks`` block evaluated at their values; a
        shock standard deviation, a shock correlation and a measurement-error
        standard deviation are written straight into ``Q`` and ``H``. Each
        re-solve finds the steady state of its own draw.
        Every draw uses the same predetermined set: the model's states plus
        every variable that enters with a lag (Dynare's ``M_.state_var``), so
        a lag whose coefficient is calibrated to 0 but estimated (SW07's
        ``crhoms``, ``crhopinf``, ``crhow``, ``cmap``, ``cmaw``) is part of
        the model at every draw. Up to and including 4.3.0 the set detected
        at the calibration was reused and such lags were dropped.

        ``fixed_params`` names that are not model parameters raise
        ``ValueError``. The fixed values reach every likelihood the
        estimation evaluates (the mode search, the sampler and, with
        ``method="nuts"``, the analytic gradient), and they appear in the
        result's ``mode`` next to the estimated parameters. With
        ``method="nuts"`` the likelihood gradient is analytic only when every
        estimated parameter is structural and there is no
        ``measurement_error``, ``prefilter`` or ``ridge``; otherwise it is a
        finite difference of the same log-posterior the mode search uses.

        The steady state of a draw is the one the ``steady_state_model`` block
        of the .mod file gives there. Without a block, or where the block does
        not solve the model, it is searched for from the calibrated steady
        state, so a draw always gives the same result; if the search fails,
        the draw is refused. A level that a unit root leaves free keeps its
        calibrated value.

        There is no ``diffuse_filter`` argument. The Kalman recursion starts
        from the unconditional distribution and falls back to the diffuse
        prior only for a draw that has no unconditional distribution, warning
        when it does; a flag that could not change that would be decoration.
        """
        from .estimate import estimate_dsge
        from ._estimated_params import EstimatedParams, starting_values

        spec_source = self._estimated_params if priors is None else priors
        if spec_source is None:
            raise ModelError(
                "estimate() needs priors: this model carries no "
                "`estimated_params` block (it was not built from a .mod file "
                "that declares one). Pass priors=... explicitly."
            )
        if isinstance(spec_source, EstimatedParams):
            missing_prior = [s.name for s in spec_source.specs if s.prior is None]
            if missing_prior:
                raise ModelError(
                    f"LinearModel.estimate() performs Bayesian estimation and "
                    f"requires a prior for every parameter in estimated_params; "
                    f"{missing_prior} was declared without a prior shape (Dynare "
                    f"maximum likelihood estimation is not implemented yet). "
                    f"Pass priors=... explicitly or declare a prior shape in the "
                    f".mod file."
                )
            specs = spec_source.specs
            prior_dict = spec_source.priors()
            initial = spec_source.initial_params()
        else:
            from ._estimated_params import EstimatedParamSpec
            from .priors import ensure_prior

            # A plain {name: prior} dict carries no `kind`, and guessing
            # "param" for everything is silently wrong: a name like SE_eps
            # would be passed to the solver as a structural parameter the
            # equations never read, leaving Q at its declared value and the
            # likelihood flat in it. Kinds are taken from the model's own
            # estimated_params block where the name appears there, so
            # overriding a prior keeps its meaning, and anything else must be
            # a declared model parameter.
            declared = {}
            if self._estimated_params is not None:
                declared = {sp.name: sp for sp in self._estimated_params.specs}
            known_params = set(self._params or {})
            prior_dict = {k: ensure_prior(v) for k, v in dict(spec_source).items()}
            built = []
            for k, pr in prior_dict.items():
                if k in declared:
                    d = declared[k]
                    built.append(EstimatedParamSpec(
                        kind=d.kind, target=d.target, name=k, prior=pr,
                        init=d.init, lb=pr.lb, ub=pr.ub, jscale=d.jscale))
                elif k in known_params:
                    built.append(EstimatedParamSpec(
                        kind="param", target=(k,), name=k, prior=pr,
                        init=None, lb=pr.lb, ub=pr.ub))
                else:
                    raise ModelError(
                        f"estimate(): prior {k!r} names neither a declared "
                        f"model parameter nor an entry of this model's "
                        f"estimated_params block, so there is no way to know "
                        f"what it should change. Model parameters: "
                        f"{sorted(known_params)}. Declared estimated "
                        f"parameters: {sorted(declared)}."
                    )
            specs = tuple(built)
            initial = {sp.name: sp.start for sp in specs}
        initial = starting_values(initial, initial_params, fixed_params)

        obs = list(varobs) if varobs is not None else (
            list(self._varobs) if self._varobs else None)
        if not obs:
            raise ModelError(
                "estimate() needs observables: this model carries no `varobs` "
                "declaration. Pass varobs=[...] explicitly."
            )
        from .observation import _unknown_observables

        if said := _unknown_observables(self.variables, obs):
            # Before the columns of the data are read: they are not at fault.
            raise ModelError(f"estimate(): {said}")

        # A fixed value for a name the model does not have could change
        # nothing the solver sees; silently ignoring it would estimate a
        # different model from the one the caller asked for.
        unknown_fixed = sorted(
            str(k) for k in (fixed_params or {}) if k not in (self._params or {})
        )
        if unknown_fixed:
            raise ValueError(
                f"estimate(): fixed_params names {unknown_fixed}, which are not "
                f"parameters of this model, so holding them fixed could not change "
                f"the model that is estimated. Model parameters: "
                f"{sorted(self._params or {})}."
            )

        # None stands for the errors the file declares, evaluated at each draw.
        given_error = measurement_error
        if measurement_error is None:
            from .observation import declared_measurement_error

            measurement_error = declared_measurement_error(self, obs)

        if check_identification:
            from .identification import identification as _identification

            # Evaluated at one point: the starting values on top of the
            # calibration and the fixed overrides the estimation itself uses
            # (_make_observation_eq), not at the calibration.
            ident_res = _identification(
                self, varobs=obs,
                params=tuple(replace(sp, init=initial[sp.name]) for sp in specs),
                fixed_params=fixed_params,
                measurement_error=given_error,
            )
            if not ident_res.is_identified:
                unident_count = max(
                    ident_res.j1_n_params - ident_res.j1_rank,
                    ident_res.j2_n_params - ident_res.j2_rank,
                )
                offending = (
                    ident_res.j1_null_combinations
                    or ident_res.j2_null_combinations
                )
                msg = (
                    f"estimate(): DSGE parameter identification pre-flight check failed. "
                    f"Model has {unident_count} structurally unidentified parameter direction(s). "
                    f"J1 rank: {ident_res.j1_rank}/{ident_res.j1_n_params}, "
                    f"J2 rank: {ident_res.j2_rank}/{ident_res.j2_n_params}. "
                    f"Unidentified direction(s), as joint changes of the "
                    f"parameters that the observables cannot detect: {list(offending)}"
                )
                if check_identification == "raise":
                    raise ValueError(msg)
                else:
                    warnings.warn(msg, UserWarning)

        observation_eq = _make_observation_eq(
            self, specs, obs, fixed_params=fixed_params,
            measurement_error=given_error, prefilter=prefilter,
            ridge=ridge,
        )
        from .smoother import _trend_matrix, _warn_levels_for_logs, _warn_not_demeaned

        frame = data
        if observation_trends:
            frame = data.copy()
            trend = _trend_matrix(observation_trends, obs, len(data))
            frame[obs] = frame[obs].to_numpy(dtype=float) - trend
        if all(v in frame.columns for v in obs):
            y_obs = frame[obs].to_numpy(dtype=float)
            _warn_levels_for_logs("estimate", self, obs, y_obs, prefilter)
            _warn_not_demeaned("estimate", obs, y_obs, prefilter, observation_trends)

        # method="nuts" differentiates the likelihood analytically through
        # model_template (puremacro.dsge._gradients), which re-solves only
        # structural parameters and builds the state space with the declared
        # shock covariance, no measurement error, no prefilter and no ridge.
        # When the estimation needs any of those, the analytic target would
        # be a different likelihood from observation_eq's, so NUTS falls back
        # to finite differences of observation_eq's log-posterior instead.
        # fixed_params is not in that list because it reaches both targets:
        # observation_eq has it in its base parameters, and estimate_dsge
        # passes it to the analytic target (and to the OccBin re-solves,
        # which also start from model_template). Up to 4.3.0 it was given
        # to observation_eq only, so NUTS sampled the posterior at the
        # calibrated values of the parameters the mode search held fixed.
        analytic_ok = (
            all(sp.kind == "param" for sp in specs)
            and not measurement_error
            and not prefilter
            and not ridge
        )
        from .dynare import _with_shocks_at_own

        template = (_with_shocks_at_own(self, [sp.name for sp in specs if sp.kind == "param"])
                    if method != "nuts" or analytic_ok else None)
        if template is not None and self._measurement_error and not measurement_error:
            # measurement_error={} drops the error the file calibrates, and the
            # analytic target reads it from the model.
            template = copy.copy(template)
            object.__setattr__(template, "_measurement_error", None)

        return estimate_dsge(
            frame,
            observation_eq=observation_eq,
            priors=prior_dict,
            observed_vars=obs,
            initial_params=initial,
            fixed_params=dict(fixed_params) if fixed_params else None,
            model_name=model_name or "mod",
            mode_compute=mode_compute,
            n_draws=n_draws, n_chains=n_chains, burn_in=burn_in, seed=seed,
            method=method,
            model_template=template,
            **kwargs,
        )

    # -- filtering and forecasting -------------------------------------

    def smoother(self, data, **kwargs):
        """Kalman-smooth ``data`` at this model's calibrated parameters.

        Dynare's ``calib_smoother``. ``varobs`` defaults to the ``varobs``
        declaration of the .mod file the model came from, and
        ``measurement_error`` to the standard deviations its ``shocks`` block
        calibrates for observed variables (pass ``{}`` for none). Returns a
        :class:`~puremacro.dsge._results.SmootherResult` carrying the smoothed
        variables at their own dates (``smoothed_variables``), the smoothed
        structural innovations, the fitted observables and the state that
        enters each period (``states``). Arguments as in
        :func:`~puremacro.dsge.smooth_model`.
        """
        from .smoother import smooth_model

        self._warn_unit_variance("smoother()", kwargs.get("shock_cov"))
        return smooth_model(self, data, **kwargs)

    def forecast(self, horizon: int = 8, **kwargs):
        """Forecast the observables ``horizon`` periods ahead.

        With ``data=``, the forecast starts from the terminal filtered state;
        without it, from the steady state. The band covers future shocks, the
        uncertainty about the terminal state and, for observables, measurement
        error; the parameters are held fixed. Arguments as in
        :func:`~puremacro.dsge.forecast_model`.
        """
        from .smoother import forecast_model

        self._warn_unit_variance("forecast()", kwargs.get("shock_cov"))
        return forecast_model(self, horizon, **kwargs)

    def particle_filter(self, data, observed_vars, **kwargs):
        """Evaluate nonlinear log-likelihood via vectorized particle filtering.

        Delegates to :func:`puremacro.dsge.particle_filter.particle_filter`.
        """
        from .particle_filter import particle_filter

        self._warn_unit_variance("particle_filter()")
        return particle_filter(self, data, observed_vars, **kwargs)


    # -- simulation ----------------------------------------------------

    def _paths(self, horizon: int, impulse: np.ndarray) -> np.ndarray:
        """MA response of the reported ``[states; controls]`` vector to
        ``impulse`` at t=0, one row per date ``0..horizon``.

        Under Klein timing the state rows are zero at ``h=0`` (the
        innovation moves the state into ``t+1``); under Dynare timing the
        states respond on impact and every row is dated the same period.
        """
        G, N = self.solution.G, self.solution.N
        M_x, M_u = self._reported_loadings()
        out = np.zeros((horizon + 1, self.n_states + self.n_controls))
        out[0] = M_u @ impulse
        x = N @ impulse
        for h in range(1, horizon + 1):
            out[h] = M_x @ x
            x = G @ x
        return out

    def irf(self, shock: str, horizon: int = 20, size: float = 1.0) -> pd.DataFrame:
        """Impulse responses to a one-time ``size`` innovation in ``shock``.

        Parameters
        ----------
        shock : str
            Name of the innovation.
        horizon : int, default 20
            Periods after impact.
        size : float, default 1.0
            Innovation size, in the units the model's equations use.

        Returns
        -------
        pandas.DataFrame
            Indexed by horizon ``0..horizon``, one column per variable in
            declaration order. Values are log deviations for variables
            with ``units[name] == "log"`` (multiply by 100 for percent)
            and level deviations otherwise. Row ``h`` holds every
            variable at date ``h``: under Klein timing (:func:`build`) the
            states are zero in the ``h=0`` row for a standard AR(1)
            driving process, while under Dynare timing
            (:func:`build_dynare`, :func:`load_mod`) states and controls
            both respond on impact, as in Dynare's ``oo_.irfs``.
        """
        if shock not in self.shocks:
            raise ModelError(
                f"no shock named {shock!r}; declared: {list(self.shocks)}"
            )
        if horizon < 0:
            raise ValueError(f"horizon must be non-negative, got {horizon}")
        self._require_solution("irf()")
        impulse = np.zeros(len(self.shocks))
        impulse[self.shocks.index(shock)] = size
        return self._impulse_frame(horizon, impulse)

    def _impulse_frame(self, horizon: int, impulse: np.ndarray) -> pd.DataFrame:
        paths = self._paths(horizon, impulse)
        frame = pd.DataFrame(
            paths, columns=list(self.states) + list(self.controls),
        )
        frame.index.name = "h"
        return frame[list(self.variables)]

    def news_irf(
        self,
        shock: str,
        lead: int = 0,
        horizon: int = 40,
        size: float = 1.0,
    ) -> Any:
        """Compute impulse response function for surprise or news (anticipated) shock.

        Parameters
        ----------
        shock : str
            Name of the structural shock innovation.
        lead : int, default 0
            Anticipation lead (0 for contemporaneous surprise shock).
            When lead = k > 0, an announcement arrives at t=0 about an innovation
            of magnitude `size` realizing at date t=k.
        horizon : int, default 40
            Simulation horizon in periods.
        size : float, default 1.0
            Magnitude of the shock.

        Returns
        -------
        NewsIRFResult
        """
        from puremacro.dsge.news import news_irf
        return news_irf(self, shock=shock, lead=lead, horizon=horizon, size=size)

    def plot(
        self,
        shock: str | None = None,
        horizon: int = 20,
        size: float = 1.0,
        variables: Sequence[str] | None = None,
        *,
        ax=None,
        title: str = "",
        ylabel: str = "Response",
    ):
        """Plot impulse responses for the DSGE model."""
        from ..plot import _new_ax

        if shock is None:
            if not self.shocks:
                raise ValueError("Model has no shocks declared to plot.")
            shock = self.shocks[0]

        df = self.irf(shock=shock, horizon=horizon, size=size)
        if variables is not None:
            vars_to_plot = [v for v in variables if v in df.columns]
        else:
            vars_to_plot = list(df.columns)

        fig, ax = _new_ax(ax)
        for col in vars_to_plot:
            ax.plot(df.index, df[col], label=col, linewidth=1.2)

        ax.axhline(0.0, color="0.3", linewidth=0.6, linestyle=":")
        ax.set_xlabel("Horizon (h)")
        ax.set_ylabel(ylabel)
        if not title:
            title = f"DSGE IRF to {shock} shock"
        ax.set_title(title)
        ax.legend(loc="best", frameon=False)
        return fig

    def interactive_irf(
        self,
        parameters: Sequence[str] | Mapping[str, tuple[float, ...]] | None = None,
        shocks: Sequence[str] | str | None = None,
        variables: Sequence[str] | None = None,
        horizon: int = 20,
        *,
        param_bounds: Mapping[str, tuple[float, float]] | None = None,
        param_steps: Mapping[str, float] | None = None,
        ncols: int = 2,
        figsize: tuple[float, float] | None = None,
        title: str = "",
        size: float = 1.0,
        show_baseline: bool = True,
        show_reset: bool = True,
        strict: bool = False,
        qz_criterium: float | None = None,
        **kwargs,
    ):
        """Spawn an interactive parameter exploration dashboard with Matplotlib Sliders.

        Delegates to :func:`puremacro.dsge.widgets.interactive_irf`.
        """
        from puremacro.dsge.widgets import interactive_irf

        return interactive_irf(
            self,
            parameters=parameters,
            shocks=shocks,
            variables=variables,
            horizon=horizon,
            param_bounds=param_bounds,
            param_steps=param_steps,
            ncols=ncols,
            figsize=figsize,
            title=title,
            size=size,
            show_baseline=show_baseline,
            show_reset=show_reset,
            strict=strict,
            qz_criterium=qz_criterium,
            **kwargs,
        )

    def simulate(
        self,
        periods: int = 200,
        shocks: np.ndarray | None = None,
        *,
        sigma=None,
        seed: int | np.random.Generator | None = 0,
        burn: int = 100,
        initial_state: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Simulate the model with i.i.d. Gaussian innovations or supplied shocks.

        Parameters
        ----------
        periods : int, default 200
            Periods returned, after ``burn``.
        shocks : np.ndarray, optional
            Pre-specified shock innovations of shape ``(periods, n_shocks)``
            or ``(periods + burn, n_shocks)``. If provided, random draws are bypassed.
            A DataFrame with text columns or a mapping is read by shock name;
            the paths of a mapping are completed with zeros, up to ``periods``
            when none is longer and otherwise up to ``periods + burn``.
        sigma : float | Mapping[str, float], optional
            Innovation standard deviations. A scalar applies to every
            shock; a mapping sets them by name (missing shocks get 0). The
            draws are then uncorrelated across shocks.
            Default: the declared shock covariance (``shocks`` block /
            ``shock_cov=``, correlations included) when there is one,
            else 1.0 for every shock.
        seed : int, default 0
            Seed for ``numpy.random.default_rng``.
        burn : int, default 100
            Discarded initial periods.
        initial_state : np.ndarray, Series or mapping, optional
            State before the first date, in deviations: an array in the order of
            ``states`` (or of ``variables``), or values labelled by variable name.
            Default is zeros.

        Returns
        -------
        pandas.DataFrame
            ``periods`` rows, one column per variable, in the same
            deviation units and timing as :meth:`irf`: row ``t`` holds
            every variable at date ``t``.
        """
        self._require_solution("simulate()")
        if shocks is None:
            self._warn_unit_variance("simulate()", sigma)
        n_e = len(self.shocks)
        if shocks is not None:
            from ._path_inputs import align_shocks, simulated_dates
            shocks_in = align_shocks(shocks, self.shocks, dates=simulated_dates(shocks, periods, burn))
            if shocks_in.ndim == 1:
                if n_e == 1:
                    shocks_in = shocks_in.reshape(-1, 1)
                elif len(shocks_in) == n_e:
                    shocks_in = shocks_in.reshape(1, n_e)
                else:
                    shocks_in = shocks_in.reshape(-1, 1)
            if n_e > 0 and shocks_in.shape[1] != n_e:
                raise ValueError(
                    f"shocks column dimension ({shocks_in.shape[1]}) does not match "
                    f"model shocks ({n_e})"
                )
            if shocks_in.shape[0] == periods + burn:
                total = periods + burn
                actual_burn = burn
            elif shocks_in.shape[0] == periods:
                total = periods
                actual_burn = 0
            else:
                total = len(shocks_in)
                actual_burn = 0
            actual_shocks = shocks_in
        else:
            rng = np.random.default_rng(seed)
            total = periods + burn
            actual_burn = burn
            if sigma is None and self._shock_cov is not None:
                cov = self._shock_covariance(None)
                actual_shocks = (
                    rng.multivariate_normal(np.zeros(n_e), cov, size=total, method="cholesky")
                    if n_e else np.zeros((total, 0))
                )
            else:
                sd = self._shock_sd(sigma, missing=0.0)
                actual_shocks = rng.standard_normal((total, n_e)) * sd

        G, N = self.solution.G, self.solution.N
        M_x, M_u = self._reported_loadings()
        out = np.zeros((total, self.n_states + self.n_controls))
        if initial_state is not None:
            from ._path_inputs import align_states
            named = align_states(initial_state, self.states, self.variables, "initial_state")
            init_arr = named if named is not None else np.asarray(initial_state, dtype=float).ravel()
            if len(init_arr) == self.n_states:
                x = init_arr.copy()
            elif len(init_arr) == len(self.variables):
                x = np.array([init_arr[list(self.variables).index(s)] for s in self.states], dtype=float)
            else:
                raise ValueError(
                    f"initial_state length ({len(init_arr)}) must equal n_states ({self.n_states}) "
                    f"or n_vars ({len(self.variables)})"
                )
        elif actual_burn == 0 and getattr(self, "_histval", None):
            histval_map = getattr(self, "_histval", {})
            x = np.array(
                [
                    float(histval_map.get(s, self.steady_state[s]))
                    - float(self.steady_state[s])
                    for s in self.states
                ],
                dtype=float,
            )
        else:
            x = np.zeros(self.n_states)
        for t in range(total):
            out[t] = M_x @ x + M_u @ actual_shocks[t]
            x = G @ x + N @ actual_shocks[t]
        frame = pd.DataFrame(out, columns=list(self.states) + list(self.controls))
        return frame.iloc[actual_burn:].reset_index(drop=True)[list(self.variables)]

    def stoch_simul(
        self,
        order: int = 1,
        *,
        irf: int = 40,
        periods: int = 0,
        sigma: float | Mapping[str, float] | None = None,
        seed: int = 0,
        burn: int = 100,
        lags: int = 5,
        hp_filter: float | None = None,
        bandpass_filter: tuple[float, float] | Sequence[float] | None = None,
        one_sided_hp_filter: bool | float | None = None,
        simul_replic: int = 0,
        contemporaneous_correlation: bool = True,
        ar: int | None = None,
        qz_criterium: float | None = None,
        pruning: bool | None = None,
    ) -> StochSimulResult:
        """Execute Dynare-compatible stoch_simul routine.

        Computes:
        1. Decision rules (oo_.dr)
        2. Analytical theoretical moments (moments, covariance, correlation, autocorrelations, FEVD)
        3. Impulse response functions to a one-standard-deviation innovation in each shock
        4. Simulated sample moments (if periods > 0), with Monte Carlo SEs if simul_replic > 0.

        Parameters
        ----------
        order : int, default 1
            Approximation order (1, 2, or 3). If order=2 or 3, the higher-order
            solution is computed with the requested shock covariance and the call is
            delegated to :meth:`PrunedDSGESolution.stoch_simul` or
            :meth:`Order3PrunedSolution.stoch_simul`.
        irf : int, default 40
            Horizon for impulse response functions. Set to 0 to skip IRFs.
            At first order correlated shocks use Cholesky columns in shock
            declaration order. Use ``irf(shock, size=...)`` for an isolated
            innovation in one shock, holding all others fixed.
        periods : int, default 0
            Number of simulation periods. If > 0, generates simulated moments.
        sigma : float | Mapping[str, float], optional
            Shock standard deviations. Default: the covariance declared in the
            .mod ``shocks`` block (or ``shock_cov=``) when present. A model that
            declares none is given 1.0 for each shock, with a ``UserWarning``
            for ``build_dynare`` / ``load_mod`` models; Dynare would use zero,
            and so does :meth:`execute_mod_commands`. A mapping replaces only
            the values of the shocks it names. With ``sigma`` the shocks are
            uncorrelated: a mapping that drops a declared correlation says so
            in a ``UserWarning``.
        seed : int, default 0
            RNG seed for simulation when periods > 0.
        burn : int, default 100
            Burn-in periods dropped before calculating simulated moments.
        lags : int, default 5
            Number of autocorrelation lags.
        hp_filter : float, optional
            Hodrick-Prescott filter smoothing parameter lambda. Applied to the
            theoretical moments at order 1 and to the simulated ones at every
            order. Filtered theoretical moments are not defined above first
            order, so at order 2 or 3 the call needs ``periods > 0`` and
            returns ``theoretical_moments=None``; without it a
            ``NotImplementedError`` is raised, as Dynare stops with "Theoretical
            filtered moments not implemented above 1st order". A linear model is
            its own first-order approximation and has them at any order.
        bandpass_filter : tuple of (float, float), optional
            Baxter-King bandpass filter periodicities (low, high), under the
            same rules as ``hp_filter``.
        one_sided_hp_filter : bool or float, optional
            One-sided HP filter. When periods > 0, applies recursive forward
            Kalman filter to simulated trajectories.
        simul_replic : int, default 0
            Number of simulation replications. If > 0, runs M independent
            replications and computes Monte Carlo standard errors.
        contemporaneous_correlation : bool, default True
            Whether to compute and expose contemporaneous correlation matrix.
        ar : int, optional
            Number of autocorrelation lags (overrides ``lags`` if specified).
        qz_criterium : float, optional
            Eigenvalue modulus above which a root counts as explosive. The model
            is solved again when it differs from the threshold it was solved with,
            which is the default.
        pruning : bool, optional
            At order 2, report the exact moments of the pruned solution, as
            Dynare's ``stoch_simul(order=2, pruning)`` does, instead of
            first-order second moments with the second-order mean (default False
            at order 2, True at order 3). Simulations at orders 2 and 3 are
            always pruned. No effect at order 1.

        Returns
        -------
        StochSimulResult
            Container holding dr, theoretical_moments, simulated_moments, irfs, and export methods.
        """
        if order not in (1, 2, 3):
            raise ValueError(f"unsupported perturbation order {order}; must be 1, 2, or 3")
        filtered = check_moment_options(
            hp_filter, bandpass_filter, one_sided_hp_filter, periods, simul_replic,
        )
        if ar is not None:
            if ar < 0:
                raise ValueError(f"ar must be a non-negative integer, got {ar}")
            lags = int(ar)

        undeclared = self._warn_unit_variance("stoch_simul()", sigma)

        if order == 2:
            sol2 = self.solve_second_order(
                shock_cov=self._shock_covariance(sigma), qz_criterium=qz_criterium,
            )
            return sol2.stoch_simul(
                order=2,
                irf=irf,
                periods=periods,
                sigma=1.0,
                seed=seed,
                burn=burn,
                lags=lags,
                pruning=False if pruning is None else bool(pruning),
                hp_filter=hp_filter,
                bandpass_filter=bandpass_filter,
                one_sided_hp_filter=one_sided_hp_filter,
                simul_replic=simul_replic,
            )
        if order == 3:
            if pruning is not None and not pruning:
                raise NotImplementedError(
                    "order=3 solutions are simulated with pruning, and Dynare reports no theoretical "
                    "moments at order 3 without it. Use pruning=True (the default at order 3)."
                )
            sol3 = self.solve_third_order(
                shock_cov=self._shock_covariance(sigma), qz_criterium=qz_criterium,
            )
            return sol3.stoch_simul(
                order=3,
                irf=irf,
                periods=periods,
                sigma=1.0,
                seed=seed,
                burn=burn,
                lags=lags,
                hp_filter=hp_filter,
                bandpass_filter=bandpass_filter,
                one_sided_hp_filter=one_sided_hp_filter,
                simul_replic=simul_replic,
            )

        if qz_criterium is not None and float(qz_criterium) != solver_threshold(self):
            return self.solve(qz_criterium=qz_criterium).stoch_simul(
                irf=irf, periods=periods, sigma=sigma, seed=seed, burn=burn, lags=lags,
                hp_filter=hp_filter, bandpass_filter=bandpass_filter,
                one_sided_hp_filter=one_sided_hp_filter, simul_replic=simul_replic,
                contemporaneous_correlation=contemporaneous_correlation, ar=ar,
            )

        self._require_solution("stoch_simul()")
        sd = self._shock_sd(sigma)
        sigma_full = None if sigma is None and not undeclared else _ResolvedSizes(zip(self.shocks, sd))

        dr = self.decision_rules()

        theo = None
        if not filtered or hp_filter is not None or bandpass_filter is not None:
            theo = self.theoretical_moments(
                sigma=sigma_full,
                lags=lags,
                hp_filter=hp_filter,
                bandpass_filter=bandpass_filter,
                one_sided_hp_filter=None,
                contemporaneous_correlation=contemporaneous_correlation,
                ar=ar,
            )

        irfs: dict[str, pd.Series] = {}
        if irf > 0:
            impulses = self._ordered_impulses(sigma)
            for j, sh in enumerate(self.shocks):
                df_irf = self._impulse_frame(irf, impulses[:, j])
                for v in self.variables:
                    irfs[f"{v}_{sh}"] = df_irf[v]

        sim_moments = None
        sim_corr = None
        if periods > 0:
            from ._moments import _first_order_noise, _moving

            var_names = list(self.variables)
            sigma_u = self._shock_covariance(sigma_full)
            sim_moments, sim_corr = simulated_moments(
                lambda source: self.simulate(
                    periods=periods, sigma=sigma_full, seed=source, burn=burn,
                ),
                var_names,
                np.array([float(self.steady_state.get(v, 0.0)) for v in var_names]),
                seed=seed,
                simul_replic=simul_replic,
                hp_filter=hp_filter,
                bandpass_filter=bandpass_filter,
                one_sided_hp_filter=one_sided_hp_filter,
                noise=lambda sd: _first_order_noise(self, sigma_u, sd, _moving(self, sigma_u)),
            )

        return StochSimulResult(
            dr=dr,
            theoretical_moments=theo,
            simulated_moments=sim_moments,
            irfs=irfs,
            order=1,
            variable_names=tuple(self.variables),
            shock_names=tuple(self.shocks),
            _sim_corr=sim_corr,
        )

    def summary(self) -> str:
        """One-screen description: sizes, steady state, BK verdict."""
        eu = self.solution.eu
        verdict = {
            (1, 1): "unique stable solution",
            (1, 0): "indeterminate (multiple stable solutions)",
            (0, 0): "no stable solution (Blanchard-Kahn violated)",
        }.get(tuple(eu), f"eu={tuple(eu)}")
        timing = (
            "Dynare (states dated end-of-period, respond on impact)"
            if self.timing == "dynare" else
            "Klein (states predetermined at t, move at t+1)"
        )
        lines = [
            f"LinearModel · {len(self.variables)} variables "
            f"({self.n_states} states, {self.n_controls} controls), "
            f"{len(self.shocks)} shock(s)",
            f"  jacobians    : {self.method}-step",
            f"  timing       : {timing}",
            f"  steady state : residual {self.residual_norm:.2e}",
            f"  Blanchard-Kahn: {verdict}",
            "  steady state values:",
        ]
        for name in self.variables:
            lines.append(
                f"    {name:<10s} {self.steady_state[name]:>12.6g}  "
                f"[{self.units[name]}]"
            )
        return "\n".join(lines)

    def _steady_miss(self, levels: np.ndarray, params: Mapping[str, float], tol: float) -> np.ndarray:
        """How far each equation is from holding at constant ``levels``.

        Infinite where it cannot be evaluated; see ``steady._steady_violation``.
        """
        from .steady import _steady_violation

        par_vec = _Vec(list(params.keys()), list(params.values()), what="parameter")
        e_0 = _Vec(list(self.shocks), np.zeros(len(self.shocks)), what="shock")

        def static(at: np.ndarray) -> np.ndarray:
            y_v = _Vec(list(self.variables), at, what="variable")
            if self._dynare_equations is not None:
                return np.asarray(self._dynare_equations(y_v, y_v, y_v, e_0, par_vec), dtype=float)
            if self._equations is not None:
                return np.asarray(self._equations(y_v, y_v, e_0, par_vec), dtype=float)
            return np.zeros(len(self.variables))

        unknown = np.full(len(self.variables), np.inf)
        try:
            residuals = static(levels)
            return _steady_violation(static, levels, residuals, tol) \
                if residuals.shape == unknown.shape else unknown
        except Exception:
            return unknown

    def _declared_steady_state(
        self, evaluate: Callable[..., Any], params: Mapping[str, float], tol: float, *, stacklevel: int,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """The file's analytical steady state at ``params`` and its :meth:`_steady_miss`.

        Warns when it is not one; ``None`` when the block cannot be evaluated.
        """
        try:
            levels = np.asarray(evaluate(params), dtype=float)
        except Exception:
            return None, np.zeros(0)
        if levels.shape != (len(self.variables),):
            return None, np.zeros(0)
        miss = self._steady_miss(levels, params, tol)
        if np.max(miss, initial=0.0) > tol:
            tags = getattr(getattr(self, "_dag", None), "equation_tags", None) or {}
            _warn_rejected_steady_state(
                dict(zip(self.variables, levels)), miss,
                [str(tags.get(i, {}).get("name", f"equation {i + 1}")) for i in range(len(miss))],
                absolute=self._steady_miss(levels, params, 0.0), stacklevel=stacklevel + 1)
        return levels, miss

    def steady(
        self,
        params: Mapping[str, float] | None = None,
        *,
        tol: float = 1e-8,
        solve_algo: str = "block",
        homotopy: Mapping[str, tuple[float, float]] | None = None,
        homotopy_steps: int = 10,
    ) -> pd.Series:
        """Evaluate or solve for the deterministic steady state at ``params``.

        When the model carries a compiled ``steady_state_model; ... end;``
        evaluator (``_steady_state_model_fn``), it is evaluated first in O(1)
        time and checked against the dynamic equations. If the residual exceeds
        ``tol`` (with a ``UserWarning`` when it is more than rounding), falls back to
        nonlinear root-finding (:func:`puremacro.dsge.steady.steady`) with optional
        homotopy continuation. Without a block, Newton steps from the model's own
        steady state come first, in one step or by way of parameters in between. Where a
        unit root leaves a level free, a warning names the variable that keeps its level.
        """
        variables = list(self.variables)
        shocks = list(self.shocks)
        merged = dict(self._params or {})
        if params:
            self._check_params(params, "steady")
            merged.update({str(k): float(v) for k, v in dict(params).items()})

        if self.calibrated_parameters:
            dag = getattr(self, "_dag")
            dag.validate_overrides(params)
            merged, _ = dag.evaluate_calibration(merged)

        ss_fn = getattr(self, "_steady_state_model_fn", None)
        if ss_fn is None and hasattr(self, "_dag") and self._dag is not None:
            if getattr(self._dag, "steady_state_model", None):
                ss_fn = getattr(self._dag, "_steady_state_model_fn", None)

        cand_arr: np.ndarray | None = None
        if ss_fn is not None:
            cand_arr, miss = self._declared_steady_state(ss_fn, merged, tol, stacklevel=2)
            if cand_arr is not None and np.max(miss, initial=0.0) <= tol:
                return pd.Series(cand_arr, index=variables, name="steady_state")

        curr_arr = np.array([float(self.steady_state[v]) for v in variables], dtype=float)
        if cand_arr is None and solve_algo == "block" and not homotopy:
            from .dynare import _follow_steady_state, _followed_steady_state_info, _walk_steady_state
            from .steady import _singular_policy

            regular = _singular_policy(getattr(self, "_allow_singular", None)) is False
            followed = _follow_steady_state(self, merged, self.steady_state, tol, regular=regular)
            if followed is None:
                followed = _walk_steady_state(self, merged, tol, regular=regular)
            if followed is not None:
                found = pd.Series(followed, index=variables, name="steady_state")
                _followed_steady_state_info(self, merged, found.to_numpy())
                return found
        if cand_arr is None and np.max(self._steady_miss(curr_arr, merged, tol), initial=0.0) <= tol:
            return pd.Series(curr_arr, index=variables, name="steady_state")

        guess_arr = (
            cand_arr
            if (cand_arr is not None and cand_arr.shape == (len(variables),) and np.all(np.isfinite(cand_arr)))
            else curr_arr
        )
        guess_dict = {v: float(guess_arr[i]) for i, v in enumerate(variables)}
        eq_target = self._dynare_equations if self._dynare_equations is not None else self._equations
        if eq_target is None:
            return pd.Series(guess_arr, index=variables, name="steady_state")

        from .steady import steady as _solve_ss

        ss_arr, _ = _solve_ss(
            eq_target,
            variables=variables,
            guess=guess_dict,
            params=merged,
            shocks=shocks,
            solve_algo=solve_algo,
            homotopy=homotopy,
            homotopy_steps=homotopy_steps,
            tol=tol,
            allow_singular=getattr(self, "_allow_singular", None),
        )
        return pd.Series(ss_arr, index=variables, name="steady_state")

    def solve(
        self,
        order: int = 1,
        *,
        shock_cov: np.ndarray | None = None,
        qz_criterium: float | None = None,
        pruning: bool = True,
        params: Mapping[str, float] | None = None,
        tol: float = 1e-8,
    ):
        """Return the perturbation solution at ``order`` 1, 2 or 3.

        ``order=1`` returns the solved first-order model itself (re-solved when
        ``qz_criterium`` or ``params`` is given); ``order=2`` returns the pruned
        second-order solution (:class:`~puremacro.dsge.pruning.PrunedDSGESolution`)
        and ``order=3`` the pruned third-order solution
        (:class:`~puremacro.dsge.pruning.Order3PrunedSolution`). ``shock_cov``
        overrides the declared innovation covariance used in the risk terms.
        ``qz_criterium``, the modulus above which a root counts as explosive,
        defaults at every order to the threshold this model was solved with.

        ``pruning`` mirrors Dynare's option: higher-order solutions are always
        simulated with pruning (Kim, Kim, Schaumburg and Sims 2008; Andreasen,
        Fernandez-Villaverde and Rubio-Ramirez 2018), so ``pruning=False`` raises
        ``NotImplementedError`` at orders 2 and 3 and has no effect at order 1.
        """
        if order >= 2 and not pruning:
            raise NotImplementedError(
                f"order={order} solutions are simulated with pruning; unpruned higher-order "
                "simulation is not implemented. Use pruning=True (the default)."
            )
        if params is not None:
            self._check_params(params, "solve")
            if shock_cov is None and self._shock_cov is not None and not self.calibrated_parameters:
                from puremacro.dsge._parser import _warn_kept_shock_scale

                _warn_kept_shock_scale(getattr(self, "_dag", None), params, "LinearModel.solve")
            analytical = getattr(self, "_steady_state_model_fn", None)
            merged = {**(self._params or {}), **{str(k): float(v) for k, v in params.items()}}
            given = False
            if self.calibrated_parameters:
                dag = getattr(self, "_dag")
                dag.validate_overrides(params)
                merged, _ = dag.evaluate_calibration(merged)
            if analytical is not None:
                declared, miss = self._declared_steady_state(analytical, merged, tol, stacklevel=2)
                given = declared is not None and bool(np.max(miss, initial=0.0) <= tol)
            if self._dynare_equations is not None:
                from puremacro.dsge.dynare import _resolve_dynare_model

                m_resolved = _resolve_dynare_model(
                    self,
                    params,
                    qz_criterium=qz_criterium,
                    shock_cov=shock_cov,
                    # What the file computes from its parameters follows them in every declaration.
                    keep_shocks=not self.calibrated_parameters,
                    tol=tol,
                )
            elif self._equations is not None:
                m_resolved = _resolve_build_model(
                    self,
                    params,
                    qz_criterium=qz_criterium,
                    shock_cov=shock_cov,
                )
            else:
                raise ModelError("Cannot re-solve model with new params without equations.")
            if not given and m_resolved.steady_state_info is None:
                from .dynare import _followed_steady_state_info

                object.__setattr__(m_resolved, "_steady_state_info", _followed_steady_state_info(
                    self, merged, m_resolved.steady_state.to_numpy(dtype=float)))
            if order == 1:
                return m_resolved
            return m_resolved.solve(
                order=order,
                shock_cov=shock_cov,
                qz_criterium=qz_criterium,
                pruning=pruning,
            )

        if order == 1:
            if shock_cov is not None:
                cov, n_e = np.asarray(shock_cov, dtype=float), len(self.shocks)
                if cov.shape != (n_e, n_e):
                    raise ValueError(f"shock_cov must be ({n_e}, {n_e}), got {cov.shape}")
                sized = copy.copy(self)
                object.__setattr__(sized, "_shock_cov", cov)
                object.__setattr__(sized, "_shock_cov_overridden", True)
                return sized if qz_criterium is None else sized.solve(qz_criterium=qz_criterium)
            if qz_criterium is not None:
                div = float(qz_criterium)
                if self.timing == "dynare":
                    state_idx = [self.variables.index(v) for v in self.states]
                    a_plus, a_0, a_minus, b_u = self._A_plus, self._A_0, self._A_minus, self._B_u
                    if a_plus is None or a_0 is None or a_minus is None or b_u is None:
                        sol_full = klein_solve(
                            self.A, self.B, n_pre=len(self.states), C=self.C, strict=True, div=div,
                        )
                        F_full = np.asarray(sol_full.F, dtype=float)
                        L_full = np.asarray(sol_full.L, dtype=float)
                    else:
                        from puremacro.dsge.dynare import _solve_lead_lag_system

                        _, _, _, sol_full, F_full, L_full = _solve_lead_lag_system(
                            a_plus, a_0, a_minus, b_u, state_idx, strict=True, qz_criterium=div,
                        )
                    ctrl_idx = [self.variables.index(v) for v in self.controls]
                    G = F_full[state_idx]
                    N = L_full[state_idx]
                    F = F_full[ctrl_idx]
                    L = L_full[ctrl_idx]
                    sol = KleinSolution(
                        G=G, F=F, N=N, L=L, eu=tuple(sol_full.eu), eigenvalues=sol_full.eigenvalues,
                        residual=sol_full.residual, div=sol_full.div,
                    )
                    res = copy.copy(self)
                    object.__setattr__(res, "solution", sol)
                    object.__setattr__(res, "_qz_criterium", qz_criterium)
                    return res
                else:
                    sol = klein_solve(
                        self.A, self.B, n_pre=len(self.states), C=self.C, strict=True, div=div,
                    )
                    res = copy.copy(self)
                    object.__setattr__(res, "solution", sol)
                    object.__setattr__(res, "_qz_criterium", qz_criterium)
                    return res
            return self
        if order == 2:
            return self.solve_second_order(shock_cov=shock_cov, qz_criterium=qz_criterium)
        if order == 3:
            return self.solve_third_order(shock_cov=shock_cov, qz_criterium=qz_criterium)
        raise ValueError(f"unsupported perturbation order {order}; must be 1, 2, or 3")

    solve_perturbation = solve

    @property
    def shock_groups(self) -> dict[str, list[str]]:
        """Dictionary of parsed shock groups if defined in .mod file."""
        return getattr(self, "_shock_groups", {}) or (
            getattr(self._dag, "shock_groups", {}) if hasattr(self, "_dag") and self._dag else {}
        )

    @property
    def histval(self) -> dict[str, float] | None:
        """Historical initial values declared in a ``histval; ... end;`` block."""
        return getattr(self, "_histval", None) or (
            getattr(self._dag, "histval_values", None) if hasattr(self, "_dag") and self._dag else None
        )

    @property
    def endval(self) -> dict[str, float] | None:
        """Terminal values declared in an ``endval; ... end;`` block."""
        return getattr(self, "_endval", None) or (
            getattr(self._dag, "endval_values", None) if hasattr(self, "_dag") and self._dag else None
        )

    @property
    def mod_commands(self) -> list[dict[str, Any]]:
        """List of parsed native Dynare command specifications from the ``.mod`` file."""
        dag = getattr(self, "_dag", None)
        if dag is not None and getattr(dag, "commands", None):
            return list(dag.commands)
        opts = getattr(self, "_mod_options", None) or {}
        if "commands" in opts:
            return list(opts["commands"])
        return []

    def ramsey_policy(
        self,
        objective: Any | None = None,
        *,
        planner_discount: float | None = None,
        instruments: Sequence[str] | str | None = None,
        strict: bool = False,
        multiplier_prefix: str = "mult_",
        policy_eq: int | str | Sequence[int | str] | None = None,
        guess: Mapping[str, float] | None = None,
    ):
        """Solve the Ramsey optimal commitment policy problem to first order.

        Defaults ``objective``, ``planner_discount``, and ``instruments`` from
        the ``planner_objective`` and ``ramsey_policy`` declarations of the
        ``.mod`` file when present. ``policy_eq`` names the policy rule that the
        planner replaces and ``guess`` starts the search for the steady state of
        the optimal policy; see :func:`puremacro.dsge.ramsey.ramsey_model`.
        """
        from puremacro.dsge.ramsey import _planner_discount, ramsey_model

        dag = getattr(self, "_dag", None)
        if (
            objective is None
            and planner_discount is None
            and instruments is None
            and policy_eq is None
            and guess is None
            and getattr(self, "_ramsey_result", None) is not None
        ):
            return getattr(self, "_ramsey_result")

        ramsey_opts = (
            dict(getattr(dag, "ramsey_policy_options", {}) or {})
            if dag is not None
            else dict((self._mod_options or {}).get("ramsey_policy", {}) or {})
        )
        eff_obj = objective
        if eff_obj is None and dag is not None:
            eff_obj = getattr(dag, "planner_objective", None)
        if eff_obj is None and self._mod_options:
            eff_obj = self._mod_options.get("planner_objective")
        if eff_obj is None:
            raise ModelError(
                "ramsey_policy() requires a planner_objective; pass objective=... "
                "or declare `planner_objective ...;` in the .mod file."
            )

        eff_beta = planner_discount
        if eff_beta is None:
            eff_beta = _planner_discount(ramsey_opts.get("planner_discount", 0.99), self._params or {})

        eff_inst = instruments
        if eff_inst is None:
            eff_inst = ramsey_opts.get("instruments")

        target_model: Any = self
        if dag is not None and len(dag.equations) < len(dag.variables):
            ss_sub = {
                v: float(self.steady_state[v])
                for v in dag.variables
                if v in self.steady_state.index
            }
            target_model = dataclasses.replace(
                dag,
                parameter_values=dict(self._params or dag.parameter_values),
                steady_state=ss_sub or dag.steady_state,
            )

        return ramsey_model(
            target_model,
            objective=eff_obj,
            planner_discount=float(eff_beta),
            instruments=eff_inst,
            strict=strict,
            multiplier_prefix=multiplier_prefix,
            policy_eq=policy_eq,
            guess=guess,
        )

    def execute_mod_commands(
        self,
        data: pd.DataFrame | None = None,
        *,
        sigma: float | Mapping[str, float] | None = None,
        ordered: bool = False,
    ) -> DynareCommandResults:
        """Execute all native Dynare command blocks declared in the ``.mod`` file.

        Dispatches parsed ``stoch_simul``, ``ramsey_policy`` / ``planner_objective``,
        ``osr`` / ``osr_params`` / ``optim_weights``, ``calib_smoother``,
        ``shock_decomposition``, ``histval`` / ``endval``, and
        ``perfect_foresight_solver`` commands to their corresponding solvers.

        Parameters
        ----------
        data : pd.DataFrame, optional
            Observable time-series DataFrame required when the ``.mod`` file
            contains ``calib_smoother`` or ``shock_decomposition`` commands.
        sigma : float or Mapping[str, float], optional
            Optional shock standard deviation override. A file that declares no
            shock variance is executed with zero variances, as in Dynare, and
            a ``UserWarning``. A mapping leaves the shocks it does not name
            at the file's standard deviations. It reaches ``stoch_simul``,
            ``calib_smoother`` and ``shock_decomposition``, whose shocks are
            then uncorrelated (a ``UserWarning`` says when that drops a
            correlation the file declares).
        ordered : bool, default False
            Execute each supported invocation in source order, preserving its
            options, variable selection and result snapshot. Supported options
            persist within the study; omitted stoch_simul order resets to 2
            and variable selections reset each call.
            Use ``load_mod(command_mode="ordered")`` to reject incompatible
            programs before any solve. Legacy category aggregation is the default.

        Returns
        -------
        DynareCommandResults
            Structured results container with attributes ``.stoch_simul``,
            ``.ramsey``, ``.osr``, ``.smoother``, ``.shock_decomposition``,
            ``.histval``, ``.endval``, and ``.perfect_foresight``.
        """
        if ordered:
            from ._mod_execution import _execute_ordered
            return _execute_ordered(self, data, sigma)

        dag = getattr(self, "_dag", None)
        cmd_list = self.mod_commands
        cmd_names = [c.get("command") for c in cmd_list]

        stoch_res = None
        ramsey_res = getattr(self, "_ramsey_result", None)
        osr_res = None
        smoother_res = None
        decomp_res = None
        pf_res = None
        histval_dict = dict(self.histval) if self.histval else None
        endval_dict = dict(self.endval) if self.endval else None
        executed: list[str] = []

        if histval_dict is not None:
            executed.append("histval")
        if endval_dict is not None:
            executed.append("endval")

        # Dynare's M_.Sigma_e starts at zero: the stochastic commands of a file
        # that declares no variance do not run with unit innovations.
        undeclared = sigma is None and self._shock_cov is None and bool(self.shocks)
        if self._shock_cov is None and isinstance(sigma, Mapping):
            sigma = {**dict.fromkeys(self.shocks, 0.0), **sigma}

        # 1. Ramsey policy
        has_ramsey = (
            "ramsey_policy" in cmd_names
            or "ramsey_model" in cmd_names
            or (dag is not None and getattr(dag, "planner_objective", None) is not None)
            or ramsey_res is not None
        )
        if has_ramsey:
            if ramsey_res is None:
                ramsey_res = self.ramsey_policy()
            executed.append("ramsey_policy")

        # 2. Optimal Simple Rules (OSR)
        has_osr = "osr" in cmd_names or (
            dag is not None
            and bool(getattr(dag, "osr_params", None))
            and bool(getattr(dag, "optim_weights", None))
        )
        if has_osr:
            if dag is not None:
                rule_params = list(dag.osr_params)
                raw_weights = dag.evaluate_optim_weights(self._params)
                bounds = dict(dag.osr_params_bounds) if dag.osr_params_bounds else None
                osr_opts = dict(dag.osr_options)
            else:
                opts = self._mod_options or {}
                rule_params = list(opts.get("osr_params", []))
                raw_weights = dict(opts.get("optim_weights", {}))
                bounds = opts.get("osr_params_bounds")
                osr_opts = dict(opts.get("osr", {}))

            weights_clean: dict[str, float] = {}
            for k, v in raw_weights.items():
                if isinstance(k, str):
                    weights_clean[k] = float(v)
                elif isinstance(k, tuple) and len(k) == 2 and k[0] == k[1]:
                    weights_clean[str(k[0])] = float(v)
                elif float(v) != 0.0:
                    raise ModelError(
                        f"optim_weights gives a weight to the covariance {k}; osr minimises a weighted sum of "
                        "variances only. Define a combination of the variables in the model and weight its variance."
                    )
            optimizer = str(osr_opts.get("optimizer", "Nelder-Mead"))
            maxiter = int(osr_opts.get("maxiter", 1000))
            osr_res = self.osr(
                rule_params=rule_params,
                weights=weights_clean,
                bounds=bounds,
                optimizer=optimizer,
                maxiter=maxiter,
            )
            executed.append("osr")

        # 3. stoch_simul
        if undeclared and {"stoch_simul", "calib_smoother", "shock_decomposition"} & set(cmd_names):
            from ._mod_execution import _command_without_variances
        if "stoch_simul" in cmd_names:
            if undeclared:
                _command_without_variances("stoch_simul")
            ss_opts: dict[str, Any] = {}
            for c in cmd_list:
                if c.get("command") == "stoch_simul":
                    ss_opts.update(c.get("options", {}))
            hp_val = float(ss_opts["hp_filter"]) if ss_opts.get("hp_filter") else None
            band = ss_opts.get("bandpass_filter")
            one_sided = ss_opts.get("one_sided_hp_filter")
            stoch_res = self.stoch_simul(
                order=int(ss_opts.get("order", 1)),
                irf=int(ss_opts.get("irf", 40)),
                periods=int(ss_opts.get("periods", 0)),
                burn=int(ss_opts.get("drop", 100)),
                sigma=0.0 if undeclared else sigma,
                ar=int(ss_opts["ar"]) if "ar" in ss_opts else None,
                hp_filter=hp_val,
                # A bare `bandpass_filter` is Dynare's default band [6,32].
                bandpass_filter=(6.0, 32.0) if band is True else (band or None),
                one_sided_hp_filter=one_sided if one_sided is True else (
                    float(one_sided) if one_sided else None),
                simul_replic=int(ss_opts.get("simul_replic", 0)),
                pruning=bool(ss_opts["pruning"]) if "pruning" in ss_opts else None,
            )
            executed.append("stoch_simul")

        # 4. calib_smoother
        if "calib_smoother" in cmd_names:
            if data is None:
                raise ValueError(
                    "calib_smoother command in .mod file requires `data` DataFrame "
                    "passed to `model.execute_mod_commands(data=...)`."
                )
            if undeclared:
                _command_without_variances("calib_smoother")
            self._warn_dropped_correlation("calib_smoother", sigma)
            smoother_res = self.smoother(
                data, shock_cov=None if sigma is None else self._shock_covariance(sigma))
            executed.append("calib_smoother")

        # 5. shock_decomposition
        if "shock_decomposition" in cmd_names:
            if data is None:
                raise ValueError(
                    "shock_decomposition command in .mod file requires `data` DataFrame "
                    "passed to `model.execute_mod_commands(data=...)`."
                )
            if undeclared:
                _command_without_variances("shock_decomposition")
            decomp_res = self.shock_decomposition(data, sigma=sigma, varobs=self._varobs)
            executed.append("shock_decomposition")

        # 6. perfect_foresight_solver / simul
        has_pf = "perfect_foresight_solver" in cmd_names or (
            dag is not None and bool(getattr(dag, "perfect_foresight_options", None))
        )
        if has_pf:
            pf_opts = (
                dict(dag.perfect_foresight_options)
                if dag is not None
                else dict((self._mod_options or {}).get("perfect_foresight", {}) or {})
            )
            periods_pf = int(pf_opts.get("periods", 100))
            tol_pf = float(pf_opts.get("tol", 1e-8))
            max_iter_raw = pf_opts.get("maxit") or pf_opts.get("max_iter") or 50
            max_iter_pf = int(max_iter_raw)

            # Construct deterministic shock path from shocks(periods=..., values=...) if present
            exo_shocks: np.ndarray | None = None
            ant = self.anticipated_shocks or (
                dag.shocks_config.get("anticipated")
                if dag is not None and getattr(dag, "shocks_config", None)
                else None
            )
            if ant:
                exo_shocks = np.zeros((periods_pf, len(self.shocks)), dtype=float)
                for sh_name, spec in ant.items():
                    if sh_name in self.shocks:
                        j = self.shocks.index(sh_name)
                        for p_idx, val in zip(spec.get("periods", []), spec.get("values", [])):
                            if 1 <= int(p_idx) <= periods_pf:
                                exo_shocks[int(p_idx) - 1, j] = float(val)

            # Read parsed endval from the model so the solver retains its
            # command provenance (steady/endval_steady). Passing it as a
            # Python override would instead make endogenous values literal.
            pf_res = self.perfect_foresight(
                periods=periods_pf,
                shocks=exo_shocks,
                histval=histval_dict,
                tol=tol_pf,
                max_iter=max_iter_pf,
            )
            executed.append("perfect_foresight_solver")

        return DynareCommandResults(
            stoch_simul=stoch_res,
            ramsey=ramsey_res,
            osr=osr_res,
            smoother=smoother_res,
            shock_decomposition=decomp_res,
            histval=histval_dict,
            endval=endval_dict,
            perfect_foresight=pf_res,
            commands_executed=tuple(executed),
        )

    def model_info(self) -> Any:
        """Return structural diagnostic summary of the model."""
        from puremacro.dsge._utils import model_info as _model_info

        dag = getattr(self, "_dag", self)
        return _model_info(dag)

    def write_latex_dynamic_model(
        self,
        filepath: Any = None,
        write_equation_tags: bool = True,
    ) -> str:
        """Render the dynamic model equations in LaTeX."""
        from puremacro.dsge._utils import write_latex_dynamic_model as _write_latex

        dag = getattr(self, "_dag", self)
        return _write_latex(dag, filepath=filepath, write_equation_tags=write_equation_tags)

    def perfect_foresight(
        self,
        periods: int | None = None,
        shocks: Any | None = None,
        y_init: np.ndarray | None = None,
        y_end: np.ndarray | None = None,
        mcp: bool = False,
        mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
        **kwargs,
    ):
        """Solve deterministic non-linear perfect foresight path via stacked Newton-Raphson.

        ``periods`` defaults to 100, or to the number of rows of ``shocks`` when
        there are more; an array with fewer rows needs ``periods``. See
        :func:`puremacro.dsge.solve_perfect_foresight`.
        """
        from puremacro.dsge.perfect_foresight import solve_perfect_foresight

        return solve_perfect_foresight(
            self,
            periods=periods,
            shocks=shocks,
            y_init=y_init,
            y_end=y_end,
            mcp=mcp,
            mcp_bounds=mcp_bounds,
            **kwargs,
        )

    solve_perfect_foresight = perfect_foresight

    def simulate_surprise_shocks(
        self,
        surprise_shocks: np.ndarray | Mapping[str, Sequence[float]],
        horizon: int = 100,
        **kwargs,
    ):
        """Simulate rolling unanticipated surprise shocks under perfect foresight."""
        from puremacro.dsge.perfect_foresight import simulate_surprise_shocks

        return simulate_surprise_shocks(
            self,
            surprise_shocks=surprise_shocks,
            horizon=horizon,
            **kwargs,
        )

    def conditional_forecast(
        self,
        conditions: Mapping[str, Sequence[float | None]] | None = None,
        *,
        target_paths: Mapping[str, Sequence[float | None]] | None = None,
        horizon: int | None = None,
        controlled_shocks: Sequence[str] | None = None,
        x0: np.ndarray | Mapping[str, float] | None = None,
        shock_cov: np.ndarray | None = None,
        method: str = "covariance_weighted",
        exact: bool = True,
        ci: float | Sequence[float] | None = None,
        n_sims: int = 0,
        seed: int = 0,
    ):
        """Compute conditional forecast using Waggoner & Zha (1999) shock inversion."""
        from .conditional import conditional_forecast as _cond_fc

        # One shock is the only way to meet a condition, whatever its size.
        if len(self.shocks) > 1 or ci is not None or n_sims:
            self._warn_unit_variance("conditional_forecast()", shock_cov)
        return _cond_fc(
            self,
            conditions=conditions,
            target_paths=target_paths,
            horizon=horizon,
            controlled_shocks=controlled_shocks,
            x0=x0,
            shock_cov=shock_cov,
            method=method,
            exact=exact,
            ci=ci,
            n_sims=n_sims,
            seed=seed,
        )

    def shock_groups_decomposition(
        self,
        data: Any,
        groups: Mapping[str, Sequence[str]] | None = None,
        *,
        initial_state: np.ndarray | None = None,
        sigma: float | Mapping[str, float] | Sequence[float] | None = None,
        varobs: Sequence[str] | None = None,
        shock_cov: np.ndarray | None = None,
        measurement_error: Mapping[str, float] | None = None,
        prefilter: bool = False,
        observation_trends: Mapping[str, float] | None = None,
    ):
        """Compute grouped historical shock decomposition.

        Arguments as in :func:`~puremacro.dsge.shock_groups_decomposition`.
        """
        from .shock_groups import shock_groups_decomposition as _sg_decomp
        return _sg_decomp(
            self,
            data=data,
            groups=groups,
            initial_state=initial_state,
            sigma=sigma,
            varobs=varobs,
            shock_cov=shock_cov,
            measurement_error=measurement_error,
            prefilter=prefilter,
            observation_trends=observation_trends,
        )

    def bayesian_irf(
        self,
        draws: Any = None,
        param_names: Sequence[str] | None = None,
        *,
        horizon: int = 40,
        bands: Sequence[float] = (0.68, 0.90, 0.95),
        quantiles: Sequence[float] | None = None,
        shock: str | None = None,
        variables: Sequence[str] | None = None,
        size: float = 1.0,
        burn_in: int = 0,
        qz_criterium: float | None = None,
    ):
        """Compute Bayesian posterior impulse response functions and fan chart bands."""
        from .bayesian import bayesian_irf as _b_irf
        return _b_irf(
            self,
            draws=draws,
            param_names=param_names,
            horizon=horizon,
            bands=bands,
            quantiles=quantiles,
            shock=shock,
            variables=variables,
            size=size,
            burn_in=burn_in,
            qz_criterium=qz_criterium,
        )

    def prior_predictive(
        self,
        priors: Mapping[str, Any] | None = None,
        *,
        n_draws: int = 500,
        draws: int | None = None,
        seed: int = 0,
        moments: bool = True,
        irf: int | bool | None = 40,
        qz_criterium: float | None = None,
    ):
        """Perform prior predictive simulation directly from prior distributions."""
        from .bayesian import prior_predictive as _p_pred
        return _p_pred(
            self,
            priors=priors,
            n_draws=n_draws,
            draws=draws,
            seed=seed,
            moments=moments,
            irf=False if irf is None else irf,
            qz_criterium=qz_criterium,
        )

    def solve_second_order(
        self,
        shock_cov: np.ndarray | None = None,
        *,
        qz_criterium: float | None = None,
    ):
        """Solve second-order perturbation approximation with pruning (SGU 2004, Kim et al. 2008).

        Parameters
        ----------
        shock_cov : np.ndarray, optional
            Covariance matrix of innovations Σ_u. Defaults to the covariance
            declared with the model (``shocks`` block / ``shock_cov=``), else
            the identity matrix, with a ``UserWarning``.
        qz_criterium : float, optional
            Eigenvalue modulus above which a root counts as explosive. Defaults
            to the threshold this model was solved with.

        Returns
        -------
        PrunedDSGESolution
            Second-order solution equipped with `.simulate()` and `.girf()`.
            Its steady-state summaries are `.ergodic_mean()` (alias
            `.stochastic_steady_state()`), the unconditional mean of the
            pruned solution; `.risky_steady_state()`, the zero-shock fixed
            point where only the risk term ``0.5 ghs2 sigma^2`` acts; and
            `.risk_decomposition()`, which splits the ergodic mean into that
            risk term and the state and shock curvature terms.
        """
        if self._dynare_equations is None:
            raise ModelError(
                "solve_second_order requires the model to be built with build_dynare "
                "or load_mod (using canonical lead-lag equations)."
            )
        from puremacro.dsge.dynare import solve_dynare_2nd_order

        cov = shock_cov if shock_cov is not None else self._shock_cov
        solution = solve_dynare_2nd_order(
            self._dynare_equations,
            variables=self.variables,
            shocks=self.shocks,
            params=self._params,
            steady_state=self.steady_state.to_dict(),
            states=self.states,
            shock_cov=cov,
            method=self.method,
            qz_criterium=solver_threshold(self) if qz_criterium is None else float(qz_criterium),
        )
        if self._measurement_error:
            object.__setattr__(solution, "_measurement_error", dict(self._measurement_error))
        return solution

    def solve_third_order(
        self,
        shock_cov: np.ndarray | None = None,
        *,
        qz_criterium: float | None = None,
    ):
        """Solve third-order perturbation approximation with pruning (Andreasen et al. 2018).

        ``shock_cov`` and ``qz_criterium`` are as in :meth:`solve_second_order`.
        """
        if self._dynare_equations is None:
            raise ModelError(
                "solve_third_order requires the model to be built with build_dynare "
                "or load_mod (using canonical lead-lag equations)."
            )
        from puremacro.dsge.dynare import solve_dynare_3rd_order

        cov = shock_cov if shock_cov is not None else self._shock_cov
        solution = solve_dynare_3rd_order(
            self._dynare_equations,
            variables=self.variables,
            shocks=self.shocks,
            params=self._params,
            steady_state=self.steady_state.to_dict(),
            states=self.states,
            shock_cov=cov,
            method=self.method,
            qz_criterium=solver_threshold(self) if qz_criterium is None else float(qz_criterium),
        )
        if self._measurement_error:
            object.__setattr__(solution, "_measurement_error", dict(self._measurement_error))
        return solution


def _resolve_build_model(model, params, *, strict: bool = True,
                         qz_criterium: float | None = None,
                         shock_cov: np.ndarray | None = None,
                         previous_ss: Mapping[str, float] | None = None,
                         allow_singular: bool | None = None) -> "LinearModel":
    """Re-solve a :func:`build` model (first order) at new parameter values.

    ``params`` override the calibration. The steady state is followed from the
    stored one (or from ``previous_ss``, when given) as in
    :func:`puremacro.dsge.dynare._follow_steady_state`; when that fails, it is
    the guess the steady state is solved for from, so the Jacobians are never
    taken at a stale point. The model's own linearisation (``"log"``/
    ``"level"``), differentiation method, QZ criterium, anticipated shocks,
    declared shock covariance (``shock_cov`` replaces it) and
    structural-singularity opt-in (``build(..., allow_singular=)``;
    ``allow_singular`` replaces it) are kept; derivatives are not re-verified.
    """
    from .dynare import _follow_steady_state, _steady_reference, _walk_steady_state
    from .steady import _singular_policy

    if getattr(model, "_equations", None) is None:
        raise ModelError("_resolve_build_model needs a model built with build().")
    merged = dict(getattr(model, "_params", None) or {})
    merged.update({k: float(v) for k, v in dict(params).items()})
    variables = list(model.variables)
    shocks = list(model.shocks)
    ss = {str(k): float(v) for k, v in model.steady_state.items()}
    if previous_ss is not None:
        ss.update({str(k): float(v) for k, v in dict(previous_ss).items() if k in ss})
    lin = getattr(model, "_linearize", None)
    if lin not in ("log", "level"):
        lin = "log" if any(u == "log" for u in (model.units or {}).values()) else "level"
    tol = 1e-9
    qz = qz_criterium
    if qz is None:
        qz = solver_threshold(model)
    singular = getattr(model, "_allow_singular", None) if allow_singular is None else allow_singular
    regular = _singular_policy(singular) is False
    found = _follow_steady_state(model, merged, ss, tol, regular=regular)
    if found is None:
        found = _walk_steady_state(model, merged, tol, regular=regular)
    exact = found is not None
    ss = ss if found is None else found
    solved = build(
        model._equations,
        variables=variables,
        states=list(model.states),
        shocks=shocks,
        params=merged,
        steady_state=ss if exact else None,
        guess=None if exact else ss,
        linearize=lin,
        method=model.method,
        verify_derivatives=False,
        strict=strict,
        tol=tol,
        qz_criterium=qz,
        anticipated_shocks=getattr(model, "anticipated_shocks", None),
        allow_singular=singular,
    )
    cov = getattr(model, "_shock_cov", None) if shock_cov is None else shock_cov
    if cov is not None:
        extra = {a: getattr(solved, a) for a in ("_qz_criterium", "_steady_state_info", "_linearize",
                                                  "_allow_singular")
                 if hasattr(solved, a)}
        solved = dataclasses.replace(solved, _shock_cov=np.asarray(cov, dtype=float))
        for a, v in extra.items():
            object.__setattr__(solved, a, v)
    object.__setattr__(solved, "_steady_reference_cache", _steady_reference(model))
    return solved


def _make_observation_eq(model, specs, varobs, *, fixed_params=None,
                         measurement_error=None, prefilter=False, ridge=0.0):
    """``theta -> StateSpaceModel``, re-solving only when the model changes.

    ``EstimatedParamSpec.kind`` decides that: ``"param"`` enters the model's
    equations and needs a re-solve; ``"stderr_shock"``, ``"corr_shock"`` and
    ``"stderr_obs"`` are written straight into ``Q`` or ``H``.

    What that is worth, measured on SW07 rather than assumed: a
    finite-difference sweep over its 36 estimated parameters takes 37
    evaluations and 30 solves, because 7 of the 36 are shock scale parameters
    that cannot change the solved model — 19% avoided. **For the Metropolis
    chain itself the saving is zero**, since a random-walk proposal moves every
    parameter at once and so changes the structural block on every draw. The
    cache pays during the mode search and would pay far more under a blocked
    or single-site sampler.

    The cache holds one entry. A Metropolis chain does not revisit an exact
    structural vector, so depth 1 captures the case that matters (a sweep that
    perturbed only a shock parameter) without growing without bound.

    ``observation_eq.n_solves`` is a documented test hook, not incidental
    state.

    Every draw is solved with one predetermined set,
    :func:`puremacro.dsge.dynare._resolve_states`: the model's states plus every
    variable that enters with a lag (the symbolic lag incidence of a .mod, as
    Dynare's ``M_.state_var``). ``model.states`` alone was detected at the
    calibration, where SW07's estimated ``crhoms``, ``crhopinf``, ``crhow``,
    ``cmap`` and ``cmaw`` are 0, and re-solving with it dropped those five lags
    at every draw. A lag the set still misses (possible only for a callable
    whose coefficient is 0 even at a generic parameter point) is caught after
    the solve, added, and the draw re-solved.
    """
    from .observation import declared_measurement_error, make_state_space_from_varobs
    from .dynare import (
        _draw_shock_cov, _require_covariance, _resolve_dynare_model, _with_shocks_at_own,
    )

    if model._dynare_equations is None:
        raise ModelError(
            "estimate() needs a model built with build_dynare or load_mod: "
            "re-solving at each draw requires the canonical lead-lag equations."
        )

    structural = [s.name for s in specs if s.kind == "param"]
    unknown = [n for n in structural if n not in (model._params or {})]
    if unknown:
        raise ModelError(
            f"_make_observation_eq: {unknown} are marked as structural "
            "parameters but the model has no such parameters, so varying them "
            "could not change anything the solver sees. Model parameters: "
            f"{sorted(model._params or {})}."
        )
    se_shock = {s.name: s.target[0] for s in specs if s.kind == "stderr_shock"}
    corr_shock = {s.name: s.target for s in specs if s.kind == "corr_shock"}
    me_obs = {s.name: s.target[0] for s in specs if s.kind == "stderr_obs"}

    base_params = dict(model._params or {})
    if fixed_params:
        base_params.update({k: float(v) for k, v in fixed_params.items()})
    model = _with_shocks_at_own(model, structural)

    # A steady_state_model block can compute parameters. They follow every draw,
    # and so do the variances the shocks block states in terms of them.
    if model.calibrated_parameters:
        model._dag.validate_overrides({**(fixed_params or {}), **dict.fromkeys(structural, 0.0)})

    cache: dict = {}

    def observation_eq(params):
        key = tuple(float(params[n]) for n in structural)
        solved = cache.get(key)
        if solved is None:
            cache.clear()
            merged = dict(base_params)
            merged.update({n: float(params[n]) for n in structural})
            # The search for the steady state starts at the calibration, so that a draw has the
            # same one, or none, whatever was evaluated before it.
            solved = _resolve_dynare_model(model, merged)
            cache[key] = solved
            observation_eq._last_solved = solved
            observation_eq.n_solves += 1

        declared = solved._shock_cov
        cov = _require_covariance(_draw_shock_cov(
            solved, np.eye(len(solved.shocks)) if declared is None else np.asarray(declared, dtype=float),
            {shock: float(params[name]) for name, shock in se_shock.items()},
            {pair: float(params[name]) for name, pair in corr_shock.items()},
        ))

        me = declared_measurement_error(solved, varobs) if measurement_error is None else dict(measurement_error)
        for name, v in me_obs.items():
            me[v] = float(params[name])

        return make_state_space_from_varobs(
            solved, varobs, shock_cov=cov,
            measurement_error=me, prefilter=prefilter, ridge=ridge,
        )

    observation_eq.n_solves = 0
    observation_eq._last_solved = model
    return observation_eq


# ---------------------------------------------------------------------
# differentiation
# ---------------------------------------------------------------------

def _jacobian(f: Callable, x0: np.ndarray, n_out: int, method: str) -> np.ndarray:
    """Jacobian of ``f`` at ``x0``, shape ``(n_out, len(x0))``."""
    n = len(x0)
    jac = np.zeros((n_out, n))
    if method == "complex":
        base = np.asarray(x0, dtype=complex)
        for j in range(n):
            pert = base.copy()
            pert[j] += 1j * _CSTEP
            out = np.asarray(f(pert), dtype=complex)
            jac[:, j] = out.imag / _CSTEP
        return jac
    base = np.asarray(x0, dtype=float)
    for j in range(n):
        step = _FDSTEP * max(1.0, abs(base[j]))
        up, dn = base.copy(), base.copy()
        up[j] += step
        dn[j] -= step
        jac[:, j] = (np.asarray(f(up), dtype=float)
                     - np.asarray(f(dn), dtype=float)) / (2.0 * step)
    return jac


_NOT_ANALYTIC = (
    "The usual cause is a residual function that is not analytic — abs() / "
    "np.abs(), np.linalg.norm(), a np.real()/float() cast that throws the "
    "imaginary part away, or a fractional power of a quantity that goes "
    "negative under perturbation. Rewrite the offending term. Where the "
    "residual is genuinely smooth at the steady state and only the complex "
    "arithmetic is broken (abs(x) evaluated far from x = 0), method='central' "
    "gives the right derivative to ~1e-8 instead of ~1e-15; at an actual kink "
    "neither scheme is right — an occasionally-binding constraint belongs in "
    "puremacro.dsge.occbin."
)

# Cross-check settings.
#
# _VERIFY_SEED seeds the probe directions. It is fixed so that build() is
# bit-for-bit reproducible across runs and machines; nothing about the
# result depends on the particular value, only on the directions having no
# systematically small component (see _probe_directions).
_VERIFY_SEED = 8675309
_VERIFY_PROBES = 2
# Relative tolerance on one entry of the directional derivative.
_VERIFY_RTOL = 1e-4
# How much rounding noise a finite difference is allowed, in multiples of
# eps * |f|: the quotient (f(x+d) - f(x-d))/2 cannot be more accurate than
# the representation error of the two residual values it subtracts.
_FD_NOISE = 64.0
_EPS = float(np.finfo(float).eps)


def _probe_directions(n: int) -> list:
    """Deterministic probe directions with no systematically small entry.

    Drawn from ``np.random.default_rng(_VERIFY_SEED)`` so that two builds
    of the same model agree bit for bit — the package's determinism
    contract — but with the magnitudes forced into ``[0.5, 1.5]`` and only
    the signs left to the draw.

    A plain standard-normal direction (what this used to be) is unusable
    here: whichever component happens to come out near zero is a *permanent*
    blind spot shared by every model, because the seed is fixed. With
    ``default_rng(0)`` that was component 52 at 4.45e-3, 200x smaller than
    its neighbours, so an error in column 52 of any model with 53 or more
    columns entered the comparison at 1/200 weight.
    """
    rng = np.random.default_rng(_VERIFY_SEED)
    return [np.where(rng.standard_normal(n) < 0.0, -1.0, 1.0)
            * (0.5 + rng.random(n)) for _ in range(_VERIFY_PROBES)]


def _fd_directional(f: Callable, x0: np.ndarray, d: np.ndarray):
    """Central difference of ``f`` along the displacement ``d``.

    Returns ``(fd, noise)`` where ``fd ≈ J @ d`` — deliberately *not*
    divided by the step, so that it is compared against ``jac @ d`` on the
    scale the residual values themselves were computed on — and ``noise``
    is the rounding error of that estimate, one entry per equation.
    ``(None, None)`` if either evaluation is not finite: a NaN must never
    be allowed to read as "agrees".
    """
    up = np.asarray(f(x0 + d), dtype=float)
    dn = np.asarray(f(x0 - d), dtype=float)
    if not (np.all(np.isfinite(up)) and np.all(np.isfinite(dn))):
        return None, None
    return 0.5 * (up - dn), _FD_NOISE * _EPS * np.maximum(np.abs(up), np.abs(dn))


def _worst_column(f: Callable, x0: np.ndarray, jac: np.ndarray, row: int) -> int:
    """Which argument the flagged equation's derivative is wrong in.

    Only ever called on the way to raising, so its cost (one central
    difference per column, of one equation) does not matter.
    """
    worst, worst_gap = -1, -1.0
    for j in range(jac.shape[1]):
        h = np.zeros_like(x0)
        h[j] = _FDSTEP * max(1.0, abs(float(x0[j])))
        try:
            up = float(np.asarray(f(x0 + h), dtype=float)[row])
            dn = float(np.asarray(f(x0 - h), dtype=float)[row])
        except Exception:                                  # pragma: no cover
            continue
        if not (np.isfinite(up) and np.isfinite(dn)):
            continue
        gap = abs(jac[row, j] * h[j] - 0.5 * (up - dn))
        if gap > worst_gap:
            worst, worst_gap = j, gap
    return worst


def _verify_jacobian(label: str, f: Callable, x0: np.ndarray,
                     jac: np.ndarray, names: Sequence[str] | None = None) -> None:
    """Cross-check one complex-step Jacobian against finite differences.

    Complex-step is exact *if* the residual function is analytic, and
    silently wrong if it is not — ``Im f(x + ih)`` is identically zero
    through an ``abs()``, so the derivative comes back as zero with no
    error anywhere. Finite differences have no such blind spot, and
    disagreeing with them is the signature of the failure.

    The comparison is made **per equation and relative to that equation's
    own derivative**, with a floor at the finite difference's own rounding
    noise. A single block-wide absolute tolerance (what this used to be)
    checks nothing in a model that mixes scales: one variable in dollars,
    or one equation written 1e-4 times smaller than its neighbours, lifts
    the threshold above every other equation's derivative.

    The finite difference is not treated as an infallible oracle either:
    see :func:`_adjudicate_gap`, which re-probes a flagged equation at
    eight times and an eighth of the step and only believes the
    disagreement if the finite difference reproduces itself better than
    it reproduces the complex step.

    Costs four extra evaluations per block (two probe directions), plus a
    handful more on the way to a diagnosis.
    """
    if jac.size == 0:
        return
    x0 = np.asarray(x0, dtype=float)
    col_scale = np.maximum(1.0, np.abs(x0))
    for v in _probe_directions(jac.shape[1]):
        d = _FDSTEP * col_scale * v
        fd, noise = _fd_directional(f, x0, d)
        shrink = 1.0
        while fd is None and shrink > 1e-8:
            # A model defined only on part of the real line (a fractional
            # power, a log of a quantity whose steady state is 0) can be
            # impossible to probe at the default step. Try closer in
            # before giving up — but never fall through the comparison.
            shrink *= 1e-3
            fd, noise = _fd_directional(f, x0, d * shrink)
        if fd is None:
            warnings.warn(
                f"build: could not cross-check the complex-step Jacobian of "
                f"the {label} block — equations() is not finite at any "
                f"finite-difference probe around the steady state, so a "
                f"non-analytic term in this block would go undetected. "
                f"Check that block by hand, or pass method='central'.",
                UserWarning, stacklevel=3,
            )
            return
        d = d * shrink
        cs = jac @ d
        gap = np.abs(cs - fd)
        tol = np.maximum(_VERIFY_RTOL * np.maximum(np.abs(cs), np.abs(fd)), noise)
        flagged = np.flatnonzero(gap > tol)
        if flagged.size:
            _adjudicate_gap(label, f, x0, jac, d, cs, fd, gap, tol, flagged, names)


def _adjudicate_gap(label, f, x0, jac, d, cs, fd, gap, tol, flagged, names) -> None:
    """Decide whether a flagged disagreement is the model's fault or the FD's.

    The finite difference is not an infallible oracle. Its rounding error
    is fixed in absolute terms, so relative to the derivative it grows as
    the step shrinks; its truncation error falls off as the step squared;
    and a residual with heavy subtractive cancellation
    (``(c + k + 1e9) - 1e9 - y``: analytic, exactly the case complex-step
    exists for, but impossible to difference) can be pure quantisation
    noise at every step. In all three the finite difference disagrees
    with *itself*.

    So the probe is repeated at ``8 d`` and ``d / 8``, the three
    estimates of ``J @ d`` are put on the same scale, and the complex
    step is called wrong only when it sits further from them than they
    sit from each other. Otherwise the check reports itself inconclusive
    and the complex-step Jacobian — the accurate one in exactly these
    cases — is kept.
    """
    big, _ = _fd_directional(f, x0, 8.0 * d)
    fine, _ = _fd_directional(f, x0, d / 8.0)
    confirmed: list = []
    spread = None
    if big is not None and fine is not None:
        estimates = np.stack([big / 8.0, fd, 8.0 * fine])
        spread = estimates.max(axis=0) - estimates.min(axis=0)
        confirmed = [int(i) for i in flagged if gap[i] > 4.0 * spread[i]]
    if not confirmed:
        worst = int(flagged[np.argmax(gap[flagged] / np.maximum(
            np.maximum(np.abs(cs[flagged]), np.abs(fd[flagged])),
            np.finfo(float).tiny))])
        why = ("the residual is not finite at a second step size"
               if spread is None else
               f"the finite difference disagrees with itself by "
               f"{spread[worst]:.2e} across step sizes, against a "
               f"disagreement of {gap[worst]:.2e} with the complex step, so "
               f"it is the finite difference that is ill-conditioned here")
        warnings.warn(
            f"build: the complex-step/finite-difference cross-check on the "
            f"{label} block is inconclusive for equation(s) "
            f"{[int(i) for i in flagged]} — {why}. The complex-step Jacobian "
            f"was accepted unchecked for those equations. A large additive "
            f"constant in the residual is the usual reason; subtracting it "
            f"restores the check.",
            UserWarning, stacklevel=4,
        )
        return
    assert spread is not None
    row = int(max(confirmed, key=lambda i: gap[i] / max(tol[i], np.finfo(float).tiny)))
    col = _worst_column(f, x0, jac, row)
    where = ""
    if col >= 0:
        col_name = (repr(names[col]) if names is not None and col < len(names)
                    else f"index {col}")
        where = (f" The derivative with respect to {col_name} is the largest "
                 f"single contributor.")
    raise ModelError(
        f"complex-step and finite-difference derivatives disagree for the "
        f"{label} block: equation {row} gives {cs[row]:.6e} by complex step "
        f"against {fd[row]:.6e} by finite difference (gap {gap[row]:.2e}, "
        f"tolerance {tol[row]:.2e}), while the finite difference reproduces "
        f"itself to {spread[row]:.2e} across three step sizes."
        f"{where} {_NOT_ANALYTIC}"
    )


def _check_analytic(blocks: dict, method: str) -> None:
    """Validate complex-step Jacobians before they become a solved model.

    ``blocks`` maps a label to ``(jacobian, function, base_point)``, with
    an optional fourth element naming the columns.
    """
    if method != "complex":
        return
    for label, spec in blocks.items():
        J, names = spec[0], (spec[3] if len(spec) > 3 else None)
        if J.size == 0:
            continue
        if not np.any(J):
            if label == "shock" and names is not None:
                raise ModelError(
                    f"none of the declared shocks {list(names)} enters any "
                    f"equation: the Jacobian of the shock block is identically "
                    f"zero, so every IRF and every variance decomposition "
                    f"would be zero. Reference the innovation in an equation "
                    f"(e.g. `xp.z - p.rho * x.z - e.{names[0]}`), or drop it "
                    f"from shocks=. If it is referenced, then the derivative "
                    f"is being lost instead: {_NOT_ANALYTIC}"
                )
            raise ModelError(
                f"complex-step differentiation produced an all-zero Jacobian "
                f"for the {label} block. {_NOT_ANALYTIC}"
            )
        if label == "shock" and names is not None:
            dead = [names[j] for j in np.flatnonzero(~np.any(J, axis=0))]
            if dead:
                warnings.warn(
                    f"build: shock(s) {dead} enter no equation — their IRFs "
                    f"and their share of every variance decomposition are "
                    f"identically zero. Drop them from shocks=, or check for "
                    f"a typo in the equation that should use them.",
                    UserWarning, stacklevel=3,
                )
    for label, spec in blocks.items():
        J, f, x0 = spec[0], spec[1], spec[2]
        _verify_jacobian(label, f, x0, J, spec[3] if len(spec) > 3 else None)


# ---------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------

def _validate_names(variables, states, shocks) -> tuple:
    variables = tuple(variables)
    states = tuple(states)
    shocks = tuple(shocks)
    if len(set(variables)) != len(variables):
        raise ModelError(f"duplicate variable names in {list(variables)}")
    if len(set(shocks)) != len(shocks):
        raise ModelError(f"duplicate shock names in {list(shocks)}")
    unknown = [s for s in states if s not in variables]
    if unknown:
        raise ModelError(
            f"states {unknown} are not in variables {list(variables)}"
        )
    if len(set(states)) != len(states):
        raise ModelError(f"duplicate state names in {list(states)}")
    if not states:
        raise ModelError(
            "a model needs at least one predetermined variable; declare the "
            "capital stock / exogenous process(es) in states="
        )
    controls = tuple(v for v in variables if v not in set(states))
    return variables, states, controls, shocks


# The root finder's own tolerance, deliberately independent of the caller's
# `tol`. `tol` is the *acceptance* tolerance on max|f(ss, ss, 0)|; handing
# it to hybr as well meant a loose tol bought a sloppy steady state that
# then passed its own widened gate, and every downstream derivative
# inherited the error.
_SS_XTOL = 1e-12


def _check_equation_count(resid: np.ndarray, n: int) -> None:
    """One residual per variable, or a message naming what came back."""
    if resid.shape != (n,):
        raise ModelError(
            f"equations() returned {resid.shape[0] if resid.ndim else 1} "
            f"residual(s) for {n} variables — a square system needs one "
            f"equation per variable"
        )


def _solve_steady_state(f, variables, shocks, params, guess, tol,
                        solve_algo: str = "block",
                        homotopy: Mapping[str, tuple[float, float]] | None = None,
                        homotopy_steps: int = 10,
                        allow_singular: bool | None = None) -> tuple[np.ndarray, dict]:
    """``(ss, info)`` from :func:`~puremacro.dsge.steady.steady`."""
    from .steady import steady
    return steady(
        f,
        variables=variables,
        guess=guess,
        params=params,
        shocks=shocks,
        solve_algo=solve_algo,
        homotopy=homotopy,
        homotopy_steps=homotopy_steps,
        tol=tol,
        allow_singular=allow_singular,
    )


def build(equations: Callable, *, variables: Sequence[str],
          states: Sequence[str], shocks: Sequence[str],
          params: Mapping | None = None,
          steady_state: Mapping | None = None,
          guess: Mapping | None = None,
          solve_algo: str = "block",
          homotopy: Mapping[str, tuple[float, float]] | None = None,
          homotopy_steps: int = 10,
          linearize: str = "log",
          method: str = "complex",
          verify_derivatives: bool = True,
          strict: bool = True,
          tol: float = 1e-9,
          qz_criterium: float = 1.0 + 1e-8,
          anticipated_shocks: dict | None = None,
          allow_singular: bool | None = None) -> LinearModel:
    """Linearise and solve a model written as an equilibrium-condition function.

    Parameters
    ----------
    equations : callable
        ``equations(xp, x, e, p)`` returning one residual per equation,
        where ``xp`` / ``x`` are the ``t+1`` / ``t`` variable vectors,
        ``e`` the innovations and ``p`` the parameters. All four support
        attribute access (``x.k``), string indexing (``x["k"]``),
        positional indexing and unpacking. Must return exactly
        ``len(variables)`` residuals.
    variables : sequence of str
        Variable names. Fixes the order everything else is reported in.
    states : sequence of str
        The predetermined subset of ``variables``. Everything else is
        treated as forward-looking.
    shocks : sequence of str
        Innovation names.
    params : mapping, optional
        Parameter values, exposed to ``equations`` as ``p``.
    steady_state : mapping, optional
        A known steady state. Verified against the equations
        (``max|f| <= tol``, and every residual finite) rather than
        trusted.
    guess : mapping, optional
        Starting values for solving the steady state numerically.
        Required unless ``steady_state`` is given. A model with several
        steady states returns whichever root the guess leads to.
    linearize : {"log", "level"}, default "log"
        ``"log"`` gives log deviations — the usual choice, and the one
        that makes IRFs read as percentages. Variables whose steady
        state is not strictly positive fall back to level deviations
        automatically; :attr:`LinearModel.units` records which is which.
    method : {"complex", "central"}, default "complex"
        Differentiation scheme. See the module docstring on when
        ``"central"`` is necessary.
    verify_derivatives : bool, default True
        Cross-check the complex-step Jacobians against finite differences
        and raise if they disagree — the only way to catch a residual
        function that is not analytic, since complex-step fails silently
        on those. The comparison is per equation and relative to that
        equation's own derivative, with a floor at the finite difference's
        rounding noise; a disagreement is confirmed at a second step size
        before it is raised, so an ill-conditioned residual is reported as
        an inconclusive check (``UserWarning``) rather than as the model's
        fault. Costs twelve extra function evaluations.
    strict : bool, default True
        Raise :class:`~puremacro.dsge.klein.BlanchardKahnError` when the
        model has no unique stable solution, rather than returning zero
        matrices.
    tol : float, default 1e-9
        Acceptance tolerance on the steady state: ``build`` raises unless
        ``max|f(ss, ss, 0)| <= tol``, whether ``ss`` was supplied or
        solved for. It is *not* passed to the root finder, which always
        works to ~1e-12 — a loose ``tol`` widens what is accepted, it does
        not buy a sloppier solve.
    allow_singular : bool or None, default None
        Forwarded to :func:`~puremacro.dsge.steady.steady` when the steady
        state is solved for from ``guess``: what to do when the static
        system is structurally singular (its steady state is not locally
        unique). ``None`` uses the ambient
        :func:`~puremacro.dsge.steady.allow_structural_singularity` setting,
        which by default accepts a unit-root law of motion with a
        :class:`~puremacro.dsge.steady.StructuralSingularityWarning` and
        raises :class:`~puremacro.dsge.steady.StructuralSingularityError`
        for any other structure; ``True`` accepts any structure the
        full-system solve can satisfy, with the warning; ``False`` raises
        for every structurally singular model.

    Returns
    -------
    LinearModel
        The solver's ``info`` dict is kept as
        :attr:`LinearModel.steady_state_info` (``None`` when ``steady_state``
        was supplied).

    Raises
    ------
    ModelError
        Names, equation count, or analyticity problems.
    SteadyStateError
        The steady state does not solve the model, or would not converge.
    BlanchardKahnError
        No unique stable solution (when ``strict``).
    """
    if linearize not in ("log", "level"):
        raise ValueError(f"linearize must be 'log' or 'level', got {linearize!r}")
    if method not in ("complex", "central"):
        raise ValueError(f"method must be 'complex' or 'central', got {method!r}")

    variables, states, controls, shocks = _validate_names(variables, states, shocks)
    n = len(variables)
    n_e = len(shocks)
    par = _Vec(tuple(params or {}), list((params or {}).values()), "parameter")

    if steady_state is None:
        if guess is None:
            raise ModelError(
                "pass either steady_state= (a known one) or guess= (starting "
                "values to solve for it)"
            )
        missing = [v for v in variables if v not in guess]
        if missing:
            raise ModelError(f"guess is missing values for {missing}")
        # Check the equation count at the guess before handing the
        # function to the root finder: scipy reports a wrong count as a
        # TypeError about the shape of '_wrapped_fun', which names
        # nothing the caller wrote.
        guess_vec = _Vec(variables, np.array([float(guess[v]) for v in variables]))
        _check_equation_count(
            np.asarray(equations(guess_vec, guess_vec,
                                 _Vec(shocks, np.zeros(n_e), "shock"), par),
                       dtype=float), n)
        ss, ss_info = _solve_steady_state(
            equations, variables, shocks, par, guess, tol,
            solve_algo=solve_algo, homotopy=homotopy, homotopy_steps=homotopy_steps,
            allow_singular=allow_singular,
        )
    else:
        ss_info = None
        missing = [v for v in variables if v not in steady_state]
        if missing:
            raise ModelError(f"steady_state is missing values for {missing}")
        ss = np.array([float(steady_state[v]) for v in variables])

    # Equation count is only knowable once the function has been called.
    zeros_e = np.zeros(n_e)
    ss_vec = _Vec(variables, ss)
    resid0 = np.asarray(
        equations(ss_vec, ss_vec, _Vec(shocks, zeros_e, "shock"), par), dtype=float,
    )
    _check_equation_count(resid0, n)
    # Finiteness first: `nan > tol` is False, so a NaN residual would
    # otherwise walk straight through the gate below and be reported as a
    # solved, determinate model. (Complex-step keeps going where real
    # arithmetic gives up — k**(alpha-1) at k < 0 is nan in float but
    # takes the principal branch in complex — so the Jacobians come out
    # finite and meaningless.)
    if not np.all(np.isfinite(resid0)):
        bad = int(np.argmax(~np.isfinite(resid0)))
        raise SteadyStateError(
            f"equations() does not return a finite residual at the steady "
            f"state: equation index {bad} evaluates to {resid0[bad]}. Steady "
            f"state: {({v: float(x) for v, x in zip(variables, ss)})}. A "
            f"non-finite residual cannot "
            f"be verified, so the model is rejected rather than linearised "
            f"around a point that is not a steady state."
        )
    residual_norm = float(np.max(np.abs(resid0)))
    from .steady import _steady_violation

    def static_residual(levels: np.ndarray) -> np.ndarray:
        at = _Vec(variables, levels)
        return np.asarray(equations(at, at, _Vec(shocks, zeros_e, "shock"), par), dtype=float)

    violation = _steady_violation(static_residual, ss, resid0, tol)
    if np.max(violation) > tol:
        worst = int(np.argmax(violation))
        raise SteadyStateError(
            f"the supplied steady state does not solve the model: "
            f"max|f(ss, ss, 0)| = {violation[worst]:.3e}"
            + (" of the size of its terms" if abs(resid0[worst]) <= tol else "") + f" > tol = {tol:.3e}. "
            f"Worst equation: index {worst}."
        )

    # Per-variable substitution: x = ss*exp(xhat) where that is defined,
    # x = ss + xhat elsewhere. Mixing is standard practice — a variable
    # with a zero or negative steady state (net exports, a log-level
    # process) has no log deviation to speak of.
    use_log = np.array([
        linearize == "log" and ss[i] > 0.0 for i in range(n)
    ])
    units = {
        name: ("log" if use_log[i] else "level")
        for i, name in enumerate(variables)
    }

    def levels(hat):
        out = np.empty(n, dtype=np.asarray(hat).dtype)
        for i in range(n):
            out[i] = ss[i] * np.exp(hat[i]) if use_log[i] else ss[i] + hat[i]
        return out

    zeros_n = np.zeros(n)

    def f_of_next(hat_p):
        return equations(_Vec(variables, levels(hat_p)),
                         _Vec(variables, levels(zeros_n)),
                         _Vec(shocks, np.zeros(n_e, dtype=np.asarray(hat_p).dtype),
                              "shock"), par)

    def f_of_now(hat_c):
        return equations(_Vec(variables, levels(zeros_n)),
                         _Vec(variables, levels(hat_c)),
                         _Vec(shocks, np.zeros(n_e, dtype=np.asarray(hat_c).dtype),
                              "shock"), par)

    def f_of_shock(eps):
        dtype = np.asarray(eps).dtype
        return equations(_Vec(variables, levels(np.zeros(n, dtype=dtype))),
                         _Vec(variables, levels(np.zeros(n, dtype=dtype))),
                         _Vec(shocks, eps, "shock"), par)

    Fp = _jacobian(f_of_next, zeros_n, n, method)
    Fc = _jacobian(f_of_now, zeros_n, n, method)
    Fu = _jacobian(f_of_shock, zeros_e, n, method) if n_e else np.zeros((n, 0))
    for label, J, cols in (("t+1", Fp, variables), ("t", Fc, variables),
                           ("shock", Fu, shocks)):
        if J.size and not np.all(np.isfinite(J)):
            i, j = np.unravel_index(
                int(np.argmax(~np.isfinite(J))), J.shape)
            raise ModelError(
                f"the {label} Jacobian of equations() is not finite: the "
                f"derivative of equation {int(i)} with respect to "
                f"{cols[int(j)]!r} came out {J[i, j]}. Differentiating at a "
                f"point where the residual is not differentiable (a negative "
                f"base under a fractional power, a log of a non-positive "
                f"quantity, a division by zero) gives no usable model."
            )
    if verify_derivatives:
        _check_analytic({
            "t+1": (Fp, f_of_next, zeros_n, variables),
            "t": (Fc, f_of_now, zeros_n, variables),
            "shock": (Fu, f_of_shock, zeros_e, shocks),
        }, method)

    # f = 0 linearised is  Fp z' + Fc z + Fu u = 0, i.e. Klein's
    # A E_t z' = B z + C u with A = Fp, B = -Fc, C = -Fu.
    order = [variables.index(v) for v in (*states, *controls)]
    A = Fp[:, order]
    B = -Fc[:, order]
    C = -Fu

    solution = klein_solve(A, B, len(states), C, strict=strict, div=qz_criterium)

    model = LinearModel(
        # tuple(...) is a no-op at run time (_validate_names already
        # returned tuples) and keeps the declared Sequence[str] parameter
        # types from leaking into the frozen dataclass's tuple fields.
        variables=tuple(variables), states=tuple(states), controls=controls,
        shocks=tuple(shocks),
        steady_state=pd.Series(ss, index=list(variables)), units=units,
        solution=solution, A=A, B=B, C=C, method=method,
        residual_norm=residual_norm,
        _equations=equations,
        _params=dict(params or {}),
        anticipated_shocks=anticipated_shocks,
    )
    object.__setattr__(model, "_qz_criterium", qz_criterium)
    object.__setattr__(model, "_steady_state_info", ss_info)
    object.__setattr__(model, "_linearize", linearize)
    # Kept so that every re-solve at other parameter values
    # (_resolve_build_model: osr, widgets, estimation, SMC, gradients)
    # honours the caller's structural-singularity opt-in.
    object.__setattr__(model, "_allow_singular", allow_singular)
    return model
