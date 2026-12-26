"""General Bayesian DSGE Estimation pipeline for puremacro.

Provides:
- BayesianEstimationResult: frozen dataclass containing estimation mode, SE,
  MCMC chains, posterior summary, and diagnostics.
- estimate_dsge_bayesian: model-agnostic Bayesian estimation driver implementing
  mode finding (L-BFGS-B / Nelder-Mead), Laplace approximation (numerical Hessian),
  and Random-Walk Metropolis-Hastings (RWMH) with adaptive proposal scaling.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from puremacro.dsge._results import NUTSResult
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

from puremacro.dsge.priors import (
    Prior,
    _beta_ab,
    _sample_prior,
    _validate_priors,
    _weibull_shape_scale,
    ensure_prior,
    grad_log_prior,
)
from puremacro.dsge._results import BayesianIRFResult, PriorPredictiveResult
from puremacro.mcmc import gelman_rubin, geweke_z
from puremacro.solvers.diagnostics import SolverDiagnosticRecord, make_solver_diagnostic_record


# Value neg_log_posterior returns for an infeasible draw. Any Hessian
# stencil point that hits it makes the resulting curvature meaningless.
_NEG_LOG_POST_PENALTY = 1e20

# Exceptions a log-likelihood is *allowed* to raise to mean "this draw is
# infeasible". Anything else is a bug in the caller's function and must
# not be swallowed into a silently degenerate result.
_INFEASIBLE_DRAW_ERRORS = (
    np.linalg.LinAlgError,
    ValueError,
    FloatingPointError,
    ZeroDivisionError,
    OverflowError,
    ArithmeticError,
)

# Consecutive infeasible likelihood evaluations tolerated before giving up.
_MAX_CONSECUTIVE_FAILURES = 500


class _BayesianDiagnostics(dict):
    """Dict-compatible MCMC & Laplace diagnostics carrying `SolverDiagnosticRecord` items."""

    @property
    def records(self) -> list[SolverDiagnosticRecord]:
        return list(self.get("records", ()))

    @property
    def codes(self) -> list[str]:
        return [
            str(r.evidence.get("code", ""))
            for r in self.records
            if r.evidence.get("code")
        ]


@dataclass(frozen=True)
class BayesianEstimationResult(_TabularResultMixin):
    """Consolidated result of general Bayesian DSGE estimation."""

    mode: np.ndarray
    mode_se: np.ndarray
    param_names: list[str]
    log_posterior_mode: float
    chains: np.ndarray
    acceptance_rate: float
    posterior_summary: pd.DataFrame
    diagnostics: dict[str, Any]
    priors: dict[str, Any] | None = None
    laplace_mdd: float | None = None
    marginal_data_density: float | None = None
    smc_diagnostics: Any = None
    solver_diagnostics: SolverDiagnosticRecord | None = None

    def to_frame(self) -> pd.DataFrame:
        """Return posterior summary statistics as a DataFrame."""
        return self.posterior_summary.copy()

    def summary(self) -> pd.DataFrame:
        """Return posterior summary statistics as a DataFrame."""
        return self.posterior_summary.copy()

    def to_markdown(self, **kwargs) -> str:
        """Render posterior summary table as Markdown."""
        from puremacro.reports import _df_to_markdown

        return _df_to_markdown(self.posterior_summary, **kwargs)

    def to_latex(self, **kwargs) -> str:
        """Render posterior summary table as LaTeX tabular."""
        from puremacro.reports import _df_to_latex

        return _df_to_latex(self.posterior_summary, **kwargs)

    def to_typst(self, **kwargs) -> str:
        """Render posterior summary table as Typst table."""
        from puremacro.reports import _df_to_typst

        return _df_to_typst(self.posterior_summary, **kwargs)

    def plot_posteriors(self, style: str = "publication") -> Figure:
        """Plot marginal posterior distributions for all estimated parameters.

        Parameters
        ----------
        style : str, default 'publication'
            Plot styling theme. 'publication' uses clean academic grayscale
            styling with despined axes and credible intervals.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        k = len(self.param_names)
        if k == 1:
            n_cols, n_rows = 1, 1
        elif k <= 4:
            n_cols = 2
            n_rows = (k + 1) // 2
        elif k <= 9:
            n_cols = 3
            n_rows = (k + 2) // 3
        else:
            n_cols = 4
            n_rows = (k + 3) // 4

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(3.8 * n_cols, 2.8 * n_rows), squeeze=False
        )

        for i, name in enumerate(self.param_names):
            r, c = i // n_cols, i % n_cols
            ax = axes[r, c]
            draws = self.chains[:, :, i].ravel()
            draws = draws[np.isfinite(draws)]

            if style == "publication":
                ax.hist(
                    draws,
                    bins=25,
                    density=True,
                    color="0.85",
                    edgecolor="0.6",
                    linewidth=0.5,
                    alpha=0.6,
                )
                try:
                    kde = stats.gaussian_kde(draws)
                    x_grid = np.linspace(draws.min(), draws.max(), 200)
                    ax.plot(
                        x_grid,
                        kde(x_grid),
                        color="0.1",
                        linewidth=1.6,
                        label="Posterior KDE",
                    )
                except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                    pass

                mode_val = float(self.mode[i])
                ax.axvline(
                    mode_val,
                    color="0.0",
                    linestyle="--",
                    linewidth=1.2,
                    label=f"Mode: {mode_val:.3g}",
                )

                q16, q84 = np.percentile(draws, [16, 84])
                ax.axvspan(
                    q16, q84, color="0.7", alpha=0.25, label="68% CI"
                )

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.set_title(name, fontsize=11, fontweight="bold")
                ax.set_xlabel("Value", fontsize=9)
                ax.set_ylabel("Density", fontsize=9)
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.hist(draws, bins=25, density=True, alpha=0.7)
                ax.axvline(float(self.mode[i]), color="r", linestyle="--")
                ax.set_title(name)

        # Hide any unused subplots
        for i in range(k, n_rows * n_cols):
            axes[i // n_cols, i % n_cols].set_visible(False)

        fig.tight_layout()
        return fig

    def plot_priors_posteriors(self) -> Figure:
        """Plot prior density vs posterior marginal density for each parameter.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        k = len(self.param_names)
        if k == 1:
            n_cols, n_rows = 1, 1
        elif k <= 4:
            n_cols = 2
            n_rows = (k + 1) // 2
        elif k <= 9:
            n_cols = 3
            n_rows = (k + 2) // 3
        else:
            n_cols = 4
            n_rows = (k + 3) // 4

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(3.8 * n_cols, 2.8 * n_rows), squeeze=False
        )

        for i, name in enumerate(self.param_names):
            r, c = i // n_cols, i % n_cols
            ax = axes[r, c]
            draws = self.chains[:, :, i].ravel()
            draws = draws[np.isfinite(draws)]

            # Determine support range
            d_min, d_max = np.percentile(draws, [0.5, 99.5])
            prior_obj = None
            if self.priors and name in self.priors:
                prior_obj = ensure_prior(self.priors[name])

            if prior_obj is not None:
                p_mean = float(prior_obj.mean)
                p_std = float(prior_obj.std)
                p_lb = float(prior_obj.lb) if prior_obj.lb is not None else -np.inf
                p_ub = float(prior_obj.ub) if prior_obj.ub is not None else np.inf
                x_lo = max(p_lb, min(float(d_min), p_mean - 3.2 * p_std))
                x_hi = min(p_ub, max(float(d_max), p_mean + 3.2 * p_std))
                if not (np.isfinite(x_lo) and np.isfinite(x_hi)) or x_lo >= x_hi:
                    x_lo, x_hi = d_min - 0.1 * abs(d_min), d_max + 0.1 * abs(d_max)
                x_grid = np.linspace(x_lo, x_hi, 300)

                # Prior curve
                try:
                    prior_pdf = prior_obj.pdf(x_grid)
                    ax.plot(
                        x_grid,
                        prior_pdf,
                        color="0.45",
                        linestyle="--",
                        linewidth=1.4,
                        label="Prior",
                    )
                except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                    pass
            else:
                x_grid = np.linspace(d_min, d_max, 300)

            # Posterior curve
            try:
                kde = stats.gaussian_kde(draws)
                post_pdf = kde(x_grid)
                ax.plot(
                    x_grid,
                    post_pdf,
                    color="0.0",
                    linestyle="-",
                    linewidth=1.7,
                    label="Posterior",
                )
                ax.fill_between(x_grid, 0, post_pdf, color="0.85", alpha=0.45)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
                ax.hist(
                    draws,
                    bins=20,
                    density=True,
                    color="0.8",
                    alpha=0.5,
                    label="Posterior",
                )

            # Mode indicator
            mode_val = float(self.mode[i])
            ax.axvline(
                mode_val,
                color="0.2",
                linestyle=":",
                linewidth=1.2,
                label=f"Mode ({mode_val:.3g})",
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_title(name, fontsize=11, fontweight="bold")
            ax.set_xlabel("Value", fontsize=9)
            ax.set_ylabel("Density", fontsize=9)
            ax.legend(frameon=False, fontsize=8)

        # Hide any unused subplots
        for i in range(k, n_rows * n_cols):
            axes[i // n_cols, i % n_cols].set_visible(False)

        fig.tight_layout()
        return fig


def _compute_numerical_hessian(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    h_scale: float = 1e-4,
) -> np.ndarray:
    """Central-difference numerical Hessian scaled by parameter magnitude."""
    x0 = np.asarray(x0, dtype=float).ravel()
    n = len(x0)
    H = np.zeros((n, n), dtype=float)
    steps = np.zeros(n, dtype=float)
    for i in range(n):
        steps[i] = h_scale * max(abs(x0[i]), 1.0)

    for i in range(n):
        ei = np.zeros(n, dtype=float)
        ei[i] = steps[i]
        for j in range(i, n):
            ej = np.zeros(n, dtype=float)
            ej[j] = steps[j]
            f_pp = f(x0 + ei + ej)
            f_pm = f(x0 + ei - ej)
            f_mp = f(x0 - ei + ej)
            f_mm = f(x0 - ei - ej)
            hij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * steps[i] * steps[j])
            H[i, j] = hij
            H[j, i] = hij
    return H


def _effective_prior_support(p: Prior) -> tuple[float, float]:
    """Intersect declared `[lb, ub]` with the prior family's open support."""
    lo = float(p.lb)
    hi = float(p.ub)
    dist = p.dist.lower()
    shift = float(p.get("shift") or 0.0)
    if dist == "beta":
        scale = float(p.get("scale") or 1.0)
        lo = max(lo, shift)
        hi = min(hi, shift + scale)
    elif dist in ("gamma", "weibull"):
        lo = max(lo, shift)
    elif dist == "invgamma":
        lo = max(lo, 0.0)
    return lo, hi


def _detect_prior_boundary_poles(prior_objs: Mapping[str, Prior]) -> list[str]:
    """Return parameter names whose prior density has a pole or zero-derivative cusp at a boundary."""
    poles: list[str] = []
    for name, p in prior_objs.items():
        dist = p.dist.lower()
        shift = float(p.get("shift") or 0.0)
        try:
            if dist == "beta":
                scale = float(p.get("scale") or 1.0)
                a_b, b_b = _beta_ab((p.mean - shift) / scale, p.std / scale)
                if a_b <= 1.0 + 1e-12 or b_b <= 1.0 + 1e-12:
                    poles.append(f"{name} (Beta alpha={a_b:.3g}, beta={b_b:.3g})")
            elif dist == "gamma":
                k_g = ((p.mean - shift) / p.std) ** 2
                if k_g <= 1.0 + 1e-12:
                    poles.append(f"{name} (Gamma shape={k_g:.3g})")
            elif dist == "weibull":
                w_shape = p.get("shape")
                if w_shape is None:
                    w_shape, _ = _weibull_shape_scale(p.mean - shift, p.std)
                if float(w_shape) <= 1.0 + 1e-12:
                    poles.append(f"{name} (Weibull shape={float(w_shape):.3g})")
        except Exception:
            continue
    return poles


def _build_unconstrained_bijector(
    supports: Sequence[tuple[float, float]],
) -> tuple[
    Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, float, np.ndarray]],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """Build smooth unconstrained bijectors `u <-> theta` with exact log-Jacobian and derivative.

    Returns `(forward_with_jac, to_unconstrained, batch_to_constrained)`:
    - `forward_with_jac(u)` -> `(theta, dtheta_du, log_abs_det_jac, d_log_jac_du)`
    - `to_unconstrained(theta)` -> `u`
    - `batch_to_constrained(u_arr)` -> `theta_arr`
    """
    kinds: list[tuple[str, float, float]] = []
    for lo, hi in supports:
        lo_fin = math.isfinite(lo)
        hi_fin = math.isfinite(hi)
        if lo_fin and hi_fin:
            kinds.append(("both", float(lo), float(hi)))
        elif lo_fin:
            kinds.append(("lower", float(lo), math.inf))
        elif hi_fin:
            kinds.append(("upper", -math.inf, float(hi)))
        else:
            kinds.append(("real", -math.inf, math.inf))

    def forward_with_jac(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        u_arr = np.asarray(u, dtype=float).ravel()
        d = len(u_arr)
        theta = np.empty(d, dtype=float)
        dtheta_du = np.empty(d, dtype=float)
        d_log_jac_du = np.empty(d, dtype=float)
        log_jac_sum = 0.0

        for j, (kind, lo, hi) in enumerate(kinds):
            uj = float(u_arr[j])
            if kind == "real":
                theta[j] = uj
                dtheta_du[j] = 1.0
                d_log_jac_du[j] = 0.0
            elif kind == "lower":
                uc = min(max(uj, -500.0), 500.0)
                eu = math.exp(uc)
                theta[j] = lo + max(eu, 1e-300)
                dtheta_du[j] = eu
                log_jac_sum += uc
                d_log_jac_du[j] = 1.0
            elif kind == "upper":
                uc = min(max(uj, -500.0), 500.0)
                emu = math.exp(-uc)
                theta[j] = hi - max(emu, 1e-300)
                dtheta_du[j] = emu
                log_jac_sum -= uc
                d_log_jac_du[j] = -1.0
            else:
                span = hi - lo
                s = float(expit(uj))
                s_eval = min(max(s, 1e-15), 1.0 - 1e-15)
                theta[j] = lo + span * s_eval
                dtheta_du[j] = span * s * (1.0 - s)
                au = abs(uj)
                log_jac_sum += math.log(span) - au - 2.0 * math.log1p(math.exp(-au))
                d_log_jac_du[j] = 1.0 - 2.0 * s

        return theta, dtheta_du, log_jac_sum, d_log_jac_du

    def to_unconstrained(theta: np.ndarray) -> np.ndarray:
        th_arr = np.asarray(theta, dtype=float).ravel()
        u = np.empty(len(th_arr), dtype=float)
        for j, (kind, lo, hi) in enumerate(kinds):
            tj = float(th_arr[j])
            if kind == "real":
                u[j] = tj
            elif kind == "lower":
                u[j] = math.log(max(tj - lo, 1e-12))
            elif kind == "upper":
                u[j] = -math.log(max(hi - tj, 1e-12))
            else:
                span = hi - lo
                p = min(max((tj - lo) / span, 1e-12), 1.0 - 1e-12)
                u[j] = math.log(p) - math.log(1.0 - p)
        return u

    def batch_to_constrained(u_arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(u_arr, dtype=float)
        out = np.empty_like(arr)
        for j, (kind, lo, hi) in enumerate(kinds):
            uj = arr[..., j]
            if kind == "real":
                out[..., j] = uj
            elif kind == "lower":
                out[..., j] = lo + np.exp(np.clip(uj, -500.0, 500.0))
            elif kind == "upper":
                out[..., j] = hi - np.exp(np.clip(-uj, -500.0, 500.0))
            else:
                s = np.clip(expit(uj), 1e-15, 1.0 - 1e-15)
                out[..., j] = lo + (hi - lo) * s
        return out

    return forward_with_jac, to_unconstrained, batch_to_constrained


def estimate_dsge_bayesian(
    log_likelihood_fn: Callable[[Any], float] | None = None,
    priors: dict[str, Any] | None = None,
    initial_params: np.ndarray | Mapping[str, float] | None = None,
    n_draws: int = 1000,
    n_burn: int = 200,
    n_chains: int = 2,
    target_accept: float = 0.28,
    tune_interval: int = 100,
    seed: int | None = 42,
    *,
    model: Any = None,
    data: pd.DataFrame | np.ndarray | None = None,
    varobs: Sequence[str] | None = None,
    sampler: Literal["rwmh", "nuts", "smc"] = "rwmh",
    grad_mode: Literal["analytic", "fd"] = "analytic",
    grad_log_likelihood_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lik_init: str | int = "stationary",
    presample: int = 0,
    burn: int | None = None,
    smc_particles: int = 1000,
    smc_stages: int | None = None,
    nuts_target_accept: float = 0.8,
    nuts_max_tree_depth: int = 8,
    fixed_params: Mapping[str, float] | None = None,
    loglinear: bool = False,
    prefilter: bool = False,
    measurement_errors: Mapping[str, float] | np.ndarray | None = None,
) -> BayesianEstimationResult:
    """Bayesian estimation of DSGE parameters via RWMH, NUTS, or tempered SMC."""
    if sampler not in ("rwmh", "nuts", "smc"):
        raise ValueError(
            f"estimate_dsge_bayesian: sampler must be 'rwmh', 'nuts', or 'smc'; got {sampler!r}"
        )
    if grad_mode not in ("analytic", "fd"):
        raise ValueError(
            f"estimate_dsge_bayesian: grad_mode must be 'analytic' or 'fd'; got {grad_mode!r}"
        )
    if burn is not None:
        n_burn = int(burn)
    eff_seed = 42 if seed is None else int(seed)

    # Allow estimate_dsge_bayesian(model, priors, ..., data=df) or keyword-only model/data
    if log_likelihood_fn is not None and not callable(log_likelihood_fn) and model is None:
        if hasattr(log_likelihood_fn, "variables"):
            model = log_likelihood_fn
            log_likelihood_fn = None

    if priors is None and model is not None:
        declared = getattr(model, "_estimated_params", None) or getattr(model, "estimated_params", None)
        if declared is not None and callable(getattr(declared, "priors", None)):
            priors = dict(declared.priors())
    if priors is None:
        raise ValueError("estimate_dsge_bayesian: priors must be supplied")

    _validate_priors(priors, caller="estimate_dsge_bayesian")
    param_names = list(priors.keys())
    d = len(param_names)
    prior_objs = {name: ensure_prior(spec) for name, spec in priors.items()}
    bounds = [(p.lb, p.ub) for p in prior_objs.values()]
    supports = [_effective_prior_support(p) for p in prior_objs.values()]

    # Prepare model + data likelihood and analytical score evaluator when model & data are supplied
    y_arr: np.ndarray | None = None
    obs_names: list[str] | None = None
    if model is not None and data is not None:
        if varobs is not None:
            obs_names = list(varobs)
        elif getattr(model, "_varobs", None):
            obs_names = list(getattr(model, "_varobs"))
        elif isinstance(data, pd.DataFrame):
            obs_names = list(data.columns)
        else:
            obs_names = list(model.variables)

        if isinstance(data, pd.DataFrame):
            missing_cols = set(obs_names) - set(data.columns)
            if missing_cols:
                raise ValueError(f"estimate_dsge_bayesian: data missing varobs columns {sorted(missing_cols)}")
            y_arr = data[obs_names].to_numpy(dtype=float)
        else:
            y_arr = np.asarray(data, dtype=float)
            if y_arr.ndim == 1:
                y_arr = y_arr[:, None]
        if loglinear:
            if np.any(y_arr <= 0.0):
                raise ValueError("estimate_dsge_bayesian: loglinear=True requires positive observations")
            y_arr = np.log(y_arr)
        if prefilter:
            y_arr = y_arr - np.nanmean(y_arr, axis=0, keepdims=True)

        if log_likelihood_fn is None:
            from puremacro.dsge._gradients import _parse_noise_param_spec, _re_solve_model
            from puremacro.dsge._ordered_unit_roots import _run_diffuse_dsge_filter
            from puremacro.dsge.observation import make_state_space_from_varobs

            base_p = dict(getattr(model, "_params", None) or getattr(model, "parameter_values", None) or {})
            shocks_m = list(getattr(model, "shocks", ()) or ())

            def _model_loglik(theta_vec: np.ndarray) -> float:
                active = dict(fixed_params or {})
                for nm_k, val_k in zip(param_names, theta_vec):
                    active[nm_k] = float(val_k)

                struct_ov: dict[str, float] = {}
                se_s: dict[str, float] = {}
                corr_s: dict[tuple[str, str], float] = {}
                me_o: dict[str, float] = (
                    {str(k): float(v) for k, v in measurement_errors.items()}
                    if isinstance(measurement_errors, Mapping)
                    else {}
                )
                corr_o: dict[tuple[str, str], float] = {}

                for nm_k, val_k in active.items():
                    fv = float(val_k)
                    if nm_k in base_p:
                        struct_ov[nm_k] = fv
                        continue
                    kind_k, targ_k = _parse_noise_param_spec(nm_k, shocks_m, obs_names, model)
                    if kind_k == "stderr_shock":
                        if fv < 0.0:
                            return -math.inf
                        se_s[targ_k[0]] = fv
                    elif kind_k == "stderr_obs":
                        if fv < 0.0:
                            return -math.inf
                        me_o[targ_k[0]] = fv
                    elif kind_k == "corr_shock":
                        if not (-1.0 < fv < 1.0):
                            return -math.inf
                        corr_s[(targ_k[0], targ_k[1])] = fv
                    elif kind_k == "corr_obs":
                        if not (-1.0 < fv < 1.0):
                            return -math.inf
                        corr_o[(targ_k[0], targ_k[1])] = fv

                cov_Q: np.ndarray | None = None
                if se_s or corr_s:
                    n_e = len(shocks_m)
                    bQ = getattr(model, "_shock_cov", None)
                    if bQ is None:
                        bQ = getattr(model, "shock_cov", None)
                    Qm = np.eye(n_e) if bQ is None else np.array(bQ, dtype=float, copy=True)
                    Qm = 0.5 * (Qm + Qm.T)
                    sd_e = np.sqrt(np.clip(np.diag(Qm), 0.0, None))
                    with np.errstate(all="ignore"):
                        den = np.outer(sd_e, sd_e)
                        Ce = np.where(den > 0.0, Qm / den, np.eye(n_e))
                    np.fill_diagonal(Ce, 1.0)
                    for s_nm, sv in se_s.items():
                        sd_e[shocks_m.index(s_nm)] = sv
                    for (s1, s2), rv in corr_s.items():
                        i1, i2 = shocks_m.index(s1), shocks_m.index(s2)
                        Ce[i1, i2] = Ce[i2, i1] = rv
                    if n_e > 0:
                        np.linalg.cholesky(Ce)
                    cov_Q = 0.5 * (np.outer(sd_e, sd_e) * Ce + (np.outer(sd_e, sd_e) * Ce).T)

                solved_m = _re_solve_model(
                    model, struct_ov, shock_cov=cov_Q, pinned_params=set(struct_ov.keys()),
                )
                if not getattr(solved_m, "is_determinate", True):
                    return -math.inf

                H_ov: np.ndarray | None = None
                me_pass: Any = me_o if me_o else (
                    None if isinstance(measurement_errors, np.ndarray) else measurement_errors
                )
                if corr_o or (isinstance(measurement_errors, np.ndarray) and measurement_errors.ndim == 2):
                    n_o = len(obs_names)
                    if isinstance(measurement_errors, np.ndarray) and measurement_errors.ndim == 2:
                        Hb = np.array(measurement_errors, dtype=float, copy=True)
                    else:
                        Hb = np.diag(np.array([float(me_o.get(o, 0.0)) for o in obs_names]) ** 2)
                    sd_o = np.sqrt(np.clip(np.diag(Hb), 0.0, None))
                    with np.errstate(all="ignore"):
                        deno = np.outer(sd_o, sd_o)
                        Co = np.where(deno > 0.0, Hb / deno, np.eye(n_o))
                    np.fill_diagonal(Co, 1.0)
                    for o_nm, sv in me_o.items():
                        sd_o[obs_names.index(o_nm)] = sv
                    for (o1, o2), rv in corr_o.items():
                        i1, i2 = obs_names.index(o1), obs_names.index(o2)
                        Co[i1, i2] = Co[i2, i1] = rv
                    np.linalg.cholesky(Co)
                    H_ov = 0.5 * (np.outer(sd_o, sd_o) * Co + (np.outer(sd_o, sd_o) * Co).T)
                    me_pass = None

                ssm_m = make_state_space_from_varobs(
                    solved_m, obs_names, shock_cov=cov_Q, measurement_error=me_pass, prefilter=False,
                )
                if H_ov is not None:
                    ssm_m.H = H_ov
                if loglinear:
                    ys_o = np.array([float(solved_m.steady_state[o]) for o in obs_names], dtype=float)
                    if np.any(~np.isfinite(ys_o)) or np.any(ys_o <= 0.0):
                        return -math.inf
                    ssm_m.Z = ssm_m.Z / ys_o[:, None]
                    ssm_m.d = np.zeros(len(obs_names)) if prefilter else np.log(ys_o)
                elif prefilter:
                    ssm_m.d = np.zeros(len(obs_names))

                eff_li = "auto" if lik_init == "stationary" else lik_init
                kf_out = _run_diffuse_dsge_filter(y_arr, ssm_m, lik_init=eff_li)
                if presample > 0:
                    return float(kf_out["period_loglik"][presample:].sum())
                return float(kf_out["loglik"])

            log_likelihood_fn = _model_loglik

    if log_likelihood_fn is None:
        raise ValueError(
            "estimate_dsge_bayesian: supply either log_likelihood_fn or both model and data"
        )

    # Initial parameter vector
    if initial_params is not None:
        if isinstance(initial_params, Mapping):
            init_vec = np.array([float(initial_params[nm]) for nm in param_names], dtype=float)
        else:
            init_vec = np.asarray(initial_params, dtype=float).ravel().copy()
        if len(init_vec) != d:
            raise ValueError(
                f"initial_params length {len(init_vec)} does not match {d} priors"
            )
    else:
        init_vec = np.zeros(d, dtype=float)
        for i, (p, (lo_s, hi_s)) in enumerate(zip(prior_objs.values(), supports)):
            val = p.mean
            if np.isfinite(lo_s) and val <= lo_s:
                val = lo_s + 1e-3
            if np.isfinite(hi_s) and val >= hi_s:
                val = hi_s - 1e-3
            init_vec[i] = val

    # Prior evaluation
    def log_prior_eval(theta: np.ndarray) -> float:
        total_lp = 0.0
        for i, p in enumerate(prior_objs.values()):
            val = theta[i]
            if not (p.lb <= val <= p.ub):
                return -math.inf
            lp = p.logpdf(val)
            if not np.isfinite(lp):
                return -math.inf
            total_lp += float(lp)
        return total_lp

    # Likelihood evaluation.
    #
    # The calling convention (array vs dict) is probed ONCE and then bound.
    # The previous code wrapped every call in `except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception): return
    # -inf`, so a plain bug in the user's log_likelihood_fn -- an
    # AttributeError, a typo in a key -- turned into a chain that never
    # moved and a "result" reporting a degenerate posterior, with no
    # warning. Only the errors in _INFEASIBLE_DRAW_ERRORS are treated as
    # "this draw is infeasible"; everything else propagates.
    call_style: list[str | None] = [None]
    consecutive_failures = [0]

    def _call_log_likelihood(theta: np.ndarray):
        if call_style[0] is None:
            try:
                out = log_likelihood_fn(theta)
                call_style[0] = "array"
                return out
            except (TypeError, KeyError, IndexError) as exc_array:
                try:
                    out = log_likelihood_fn({
                        name: float(theta[i])
                        for i, name in enumerate(param_names)
                    })
                except (TypeError, KeyError, IndexError) as exc_dict:
                    raise TypeError(
                        "estimate_dsge_bayesian: log_likelihood_fn accepts "
                        "neither a 1-D parameter array nor a "
                        "{name: value} dict. Array call raised "
                        f"{type(exc_array).__name__}: {exc_array}; dict call "
                        f"raised {type(exc_dict).__name__}: {exc_dict}."
                    ) from exc_dict
                call_style[0] = "dict"
                return out
        if call_style[0] == "array":
            return log_likelihood_fn(theta)
        return log_likelihood_fn(
            {name: float(theta[i]) for i, name in enumerate(param_names)}
        )

    def log_likelihood_eval(theta: np.ndarray) -> float:
        for i, p in enumerate(prior_objs.values()):
            if not (p.lb <= theta[i] <= p.ub):
                return -math.inf
        try:
            val = _call_log_likelihood(theta)
        except _INFEASIBLE_DRAW_ERRORS as exc:
            consecutive_failures[0] += 1
            if consecutive_failures[0] >= _MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(
                    "estimate_dsge_bayesian: log_likelihood_fn failed on "
                    f"{consecutive_failures[0]} consecutive draws inside the "
                    "prior support; the posterior is not evaluable, so no "
                    "chain would be meaningful. Last failure: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            return -math.inf
        if isinstance(val, (int, float, np.floating)) and np.isfinite(val):
            consecutive_failures[0] = 0
            return float(val)
        consecutive_failures[0] += 1
        if consecutive_failures[0] >= _MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                "estimate_dsge_bayesian: log_likelihood_fn returned a "
                f"non-finite value on {consecutive_failures[0]} consecutive "
                f"draws inside the prior support (last value: {val!r}); the "
                "posterior is not evaluable."
            )
        return -math.inf

    # Posterior evaluation
    def log_posterior_eval(theta: np.ndarray) -> float:
        lp = log_prior_eval(theta)
        if not np.isfinite(lp):
            return -math.inf
        ll = log_likelihood_eval(theta)
        if not np.isfinite(ll):
            return -math.inf
        return float(lp + ll)

    def neg_log_posterior(theta: np.ndarray) -> float:
        lp = log_posterior_eval(theta)
        return -lp if np.isfinite(lp) else _NEG_LOG_POST_PENALTY

    # Analytical posterior + gradient evaluator when available
    analytic_post_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None
    if grad_mode == "analytic":
        if grad_log_likelihood_fn is not None:
            def _custom_analytic_post_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                lp_v = log_posterior_eval(theta)
                if not np.isfinite(lp_v):
                    return -math.inf, np.zeros(d, dtype=float)
                try:
                    g_ll = np.asarray(grad_log_likelihood_fn(theta), dtype=float).ravel()
                    g_pr = grad_log_prior(theta, prior_objs, param_names)
                except _INFEASIBLE_DRAW_ERRORS:
                    return -math.inf, np.zeros(d, dtype=float)
                g_tot = g_ll + g_pr
                if not np.all(np.isfinite(g_tot)):
                    return -math.inf, np.zeros(d, dtype=float)
                return float(lp_v), g_tot

            analytic_post_and_grad = _custom_analytic_post_and_grad
        elif model is not None and y_arr is not None and obs_names is not None:
            from puremacro.dsge._gradients import log_posterior_and_gradient

            def _model_analytic_post_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                return log_posterior_and_gradient(
                    theta,
                    param_names,
                    model,
                    y_arr,
                    obs_names,
                    prior_objs,
                    dict(fixed_params) if fixed_params else None,
                    presample=presample,
                    lik_init=lik_init,
                    loglinear=loglinear,
                    prefilter=prefilter,
                    measurement_errors=measurement_errors,
                )

            analytic_post_and_grad = _model_analytic_post_and_grad

    # Ensure finite start for optimization
    if not np.isfinite(log_posterior_eval(init_vec)):
        rng_init = np.random.default_rng(eff_seed)
        found = False
        for _ in range(300):
            cand = np.array([
                rng_init.uniform(
                    lo_s if np.isfinite(lo_s) else -5.0,
                    hi_s if np.isfinite(hi_s) else 5.0,
                )
                for lo_s, hi_s in supports
            ])
            if np.isfinite(log_posterior_eval(cand)):
                init_vec = cand
                found = True
                break
        if not found:
            init_vec = np.array([
                np.clip(p.mean, lo_s + 1e-4, hi_s - 1e-4)
                if (np.isfinite(lo_s) and np.isfinite(hi_s))
                else p.mean
                for p, (lo_s, hi_s) in zip(prior_objs.values(), supports)
            ])

    # =========================================================================
    # Step 1: Mode Finding
    # =========================================================================
    best_x = init_vec.copy()
    best_fun = neg_log_posterior(init_vec)
    lbfgs_converged = False
    mode_iters = 0

    if analytic_post_and_grad is not None:
        def _neg_post_and_grad_opt(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lp_v, g_v = analytic_post_and_grad(theta)
            if not np.isfinite(lp_v) or not np.all(np.isfinite(g_v)):
                return _NEG_LOG_POST_PENALTY, np.zeros(d, dtype=float)
            return float(-lp_v), -np.asarray(g_v, dtype=float)

        try:
            opt_lbfgs = minimize(
                _neg_post_and_grad_opt,
                init_vec,
                method="L-BFGS-B",
                jac=True,
                bounds=supports,
                options={"maxiter": 1000, "ftol": 1e-9, "gtol": 1e-6},
            )
            mode_iters += int(getattr(opt_lbfgs, "nit", 0) or 0)
            if np.isfinite(opt_lbfgs.fun) and opt_lbfgs.fun < best_fun:
                best_x = np.asarray(opt_lbfgs.x, dtype=float)
                best_fun = float(opt_lbfgs.fun)
                lbfgs_converged = bool(opt_lbfgs.success)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            pass
    else:
        try:
            opt_lbfgs = minimize(
                neg_log_posterior,
                init_vec,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-8, "gtol": 1e-5},
            )
            mode_iters += int(getattr(opt_lbfgs, "nit", 0) or 0)
            if opt_lbfgs.success and np.isfinite(opt_lbfgs.fun) and opt_lbfgs.fun < best_fun:
                best_x = opt_lbfgs.x
                best_fun = opt_lbfgs.fun
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            pass

    # Try Nelder-Mead if L-BFGS-B did not converge analytically or to refine
    if not lbfgs_converged:
        try:
            opt_nm = minimize(
                neg_log_posterior,
                best_x,
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-6},
            )
            mode_iters += int(getattr(opt_nm, "nit", 0) or 0)
            if np.isfinite(opt_nm.fun) and opt_nm.fun < best_fun:
                best_x = opt_nm.x
                best_fun = opt_nm.fun
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            pass

    mode = np.asarray(best_x, dtype=float)
    log_posterior_mode = float(-best_fun)

    # =========================================================================
    # Step 2: Laplace Approximation & Boundary-Pole / 2-Sigma Guard
    # =========================================================================
    penalty_hits = [0]

    def _neg_log_posterior_probed(theta: np.ndarray) -> float:
        val = neg_log_posterior(theta)
        if val >= _NEG_LOG_POST_PENALTY:
            penalty_hits[0] += 1
        return val

    H_neg = _compute_numerical_hessian(
        _neg_log_posterior_probed, mode, h_scale=1e-4
    )
    H_neg_sym = (H_neg + H_neg.T) / 2.0

    prior_vars = np.array([p.std ** 2 for p in prior_objs.values()], dtype=float)
    prior_vars = np.where(np.isfinite(prior_vars) & (prior_vars > 0.0),
                          prior_vars, 1.0)

    at_bound = [
        name for i, (name, (lo_s, hi_s)) in enumerate(zip(param_names, supports))
        if min(abs(mode[i] - lo_s), abs(hi_s - mode[i]))
        <= 1e-4 * max(abs(mode[i]), 1.0)
    ]
    hessian_usable = penalty_hits[0] == 0 and np.all(np.isfinite(H_neg_sym))
    hessian_strictly_pd = False
    raw_inv_H: np.ndarray | None = None

    if not hessian_usable:
        warnings.warn(
            "estimate_dsge_bayesian: the numerical Hessian at the reported "
            f"mode is not a curvature measurement ({penalty_hits[0]} of the "
            "finite-difference stencil points fall outside the prior "
            "support or gave a non-finite log-posterior"
            + (f"; parameters on a bound: {at_bound}" if at_bound else "")
            + "). The Laplace approximation is undefined there, so mode_se "
            "is returned as NaN and the proposal covariance falls back to "
            "diag(prior_std**2). A mode on a prior bound usually means the "
            "data want a value the prior forbids -- widen the bound rather "
            "than reading these standard errors.",
            UserWarning,
            stacklevel=2,
        )
        sigma_hat = np.diag(prior_vars)
        mode_se = np.full(d, np.nan)
    else:
        try:
            eigvals, eigvecs = np.linalg.eigh(H_neg_sym)
            if np.all(eigvals > 1e-6):
                inv_H = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
                sigma_hat = (inv_H + inv_H.T) / 2.0
                hessian_strictly_pd = True
                raw_inv_H = sigma_hat.copy()
            else:
                warnings.warn(
                    "estimate_dsge_bayesian: the numerical Hessian at the "
                    f"reported mode has {int(np.sum(eigvals <= 1e-6))} of "
                    f"{d} eigenvalues <= 1e-6 (min {eigvals.min():.3e}); "
                    "that point is not a well-identified local maximum. "
                    "Eigenvalues are floored at 1e-4 to build a usable "
                    "proposal, so mode_se understates the true uncertainty "
                    "in the flat directions.",
                    UserWarning,
                    stacklevel=2,
                )
                clipped_eigvals = np.maximum(eigvals, 1e-4)
                inv_H = eigvecs @ np.diag(1.0 / clipped_eigvals) @ eigvecs.T
                sigma_hat = (inv_H + inv_H.T) / 2.0
        except (np.linalg.LinAlgError, ValueError, Exception):
            sigma_hat = np.diag(prior_vars)

        sigma_hat = (sigma_hat + sigma_hat.T) / 2.0
        try:
            np.linalg.cholesky(sigma_hat)
        except np.linalg.LinAlgError:
            min_eig = np.min(np.linalg.eigvalsh(sigma_hat))
            ridge = max(1e-6, -min_eig + 1e-4)
            sigma_hat = sigma_hat + ridge * np.eye(d)
        mode_se = np.sqrt(np.maximum(np.diag(sigma_hat), 1e-12))

    # Boundary-pole & 2-sigma boundary-clearance guard for Laplace MDD
    pole_reasons = _detect_prior_boundary_poles(prior_objs)
    truncation_reasons: list[str] = []
    if hessian_strictly_pd and raw_inv_H is not None:
        se_check = np.sqrt(np.maximum(np.diag(raw_inv_H), 0.0))
        for i, (name, (lo_s, hi_s)) in enumerate(zip(param_names, supports)):
            if math.isfinite(lo_s) and (mode[i] - lo_s) < 2.0 * se_check[i]:
                truncation_reasons.append(
                    f"{name}: mode - lb = {mode[i] - lo_s:.3g} < 2*se = {2.0 * se_check[i]:.3g}"
                )
            if math.isfinite(hi_s) and (hi_s - mode[i]) < 2.0 * se_check[i]:
                truncation_reasons.append(
                    f"{name}: ub - mode = {hi_s - mode[i]:.3g} < 2*se = {2.0 * se_check[i]:.3g}"
                )

    laplace_mdd_val: float | None = None
    laplace_withhold_msg: str | None = None
    solver_diag: SolverDiagnosticRecord

    if pole_reasons or truncation_reasons or not hessian_strictly_pd or raw_inv_H is None or not np.isfinite(log_posterior_mode):
        reasons: list[str] = []
        if pole_reasons:
            reasons.append("prior boundary pole(s): " + ", ".join(pole_reasons))
        if truncation_reasons:
            reasons.append("mode within 2*sigma of finite bound: " + ", ".join(truncation_reasons))
        if not hessian_strictly_pd:
            reasons.append("negative Hessian at mode is non-positive-definite or boundary-clipped")
        laplace_withhold_msg = (
            "LAPLACE_MDD_WITHHELD_BOUNDARY: Laplace marginal data density withheld ("
            + "; ".join(reasons)
            + "). Use sampler='smc' marginal_data_density or Geweke modified harmonic mean."
        )
        solver_diag = make_solver_diagnostic_record(
            converged=bool(np.isfinite(log_posterior_mode)),
            iterations=mode_iters,
            stopping_reason="laplace_boundary_guard",
            solver_method=f"bayesian_{sampler}",
            is_accurate=True,
            is_supported=False,
            regime="boundary_pole_or_truncation",
            warnings=(laplace_withhold_msg,),
            boundary_metrics={
                "prior_poles": pole_reasons,
                "two_sigma_truncations": truncation_reasons,
                "hessian_pd": hessian_strictly_pd,
            },
            evidence={
                "code": "LAPLACE_MDD_WITHHELD_BOUNDARY",
                "severity": "warning",
                "message": laplace_withhold_msg,
            },
        )
    else:
        from puremacro.dsge.marginal import laplace_mdd as _compute_laplace_mdd

        laplace_mdd_val = float(_compute_laplace_mdd(log_posterior_mode, raw_inv_H))
        solver_diag = make_solver_diagnostic_record(
            converged=True,
            iterations=mode_iters,
            stopping_reason="mode_and_laplace_verified",
            solver_method=f"bayesian_{sampler}",
            is_accurate=True,
            is_supported=True,
            regime="interior",
            evidence={"code": "LAPLACE_MDD_OK", "severity": "info"},
        )

    sigma_hat = (sigma_hat + sigma_hat.T) / 2.0
    try:
        L_prop = np.linalg.cholesky(sigma_hat)
    except np.linalg.LinAlgError:
        min_eig = np.min(np.linalg.eigvalsh(sigma_hat))
        ridge = max(1e-6, -min_eig + 1e-4)
        sigma_hat = sigma_hat + ridge * np.eye(d)
        L_prop = np.linalg.cholesky(sigma_hat)

    # =========================================================================
    # Step 3: Posterior Sampling Dispatch ('rwmh', 'nuts', 'smc')
    # =========================================================================
    smc_diag_out: Any = None
    mdd_out: float | None = laplace_mdd_val
    nuts_divergences_total: int | None = None

    if sampler == "rwmh":
        c_0 = 2.38 / math.sqrt(d)
        chains = np.empty((n_chains, n_draws, d), dtype=float)
        chain_accept_rates = []

        eff_tune_interval = min(tune_interval, max(10, n_burn // 4)) if n_burn > 0 else 1

        for chain_idx in range(n_chains):
            chain_rng = np.random.default_rng(eff_seed + chain_idx * 1000 + 1)

            if chain_idx == 0:
                curr_theta = mode.copy()
            else:
                perturb = 0.05 * (L_prop @ chain_rng.standard_normal(d))
                curr_theta = mode + perturb
                if not np.isfinite(log_posterior_eval(curr_theta)):
                    curr_theta = mode.copy()

            curr_lp = log_posterior_eval(curr_theta)
            c_scale = c_0

            window_accepts = 0
            window_count = 0
            for _ in range(n_burn):
                z = chain_rng.standard_normal(d)
                prop_theta = curr_theta + c_scale * (L_prop @ z)
                prop_lp = log_posterior_eval(prop_theta)

                if np.isfinite(prop_lp):
                    log_alpha = prop_lp - curr_lp
                    if np.log(chain_rng.uniform()) < log_alpha:
                        curr_theta = prop_theta
                        curr_lp = prop_lp
                        window_accepts += 1
                window_count += 1

                if window_count >= eff_tune_interval:
                    acc_rate = window_accepts / window_count
                    c_scale *= math.exp(0.5 * (acc_rate - target_accept))
                    c_scale = float(np.clip(c_scale, 1e-3, 50.0))
                    window_accepts = 0
                    window_count = 0

            chain_accepts = 0
            for t in range(n_draws):
                z = chain_rng.standard_normal(d)
                prop_theta = curr_theta + c_scale * (L_prop @ z)
                prop_lp = log_posterior_eval(prop_theta)

                if np.isfinite(prop_lp):
                    log_alpha = prop_lp - curr_lp
                    if np.log(chain_rng.uniform()) < log_alpha:
                        curr_theta = prop_theta
                        curr_lp = prop_lp
                        chain_accepts += 1

                chains[chain_idx, t, :] = curr_theta

            chain_accept_rates.append(chain_accepts / max(n_draws, 1))

        acceptance_rate = float(np.mean(chain_accept_rates))
        if not (0.05 <= acceptance_rate <= 0.60):
            warnings.warn(
                f"estimate_dsge_bayesian: mean acceptance rate "
                f"{acceptance_rate:.3f} is outside [0.05, 0.60]; the chains are "
                "either stuck (too low) or taking steps far smaller than the "
                "posterior scale (too high). The posterior summary below is not "
                "trustworthy.",
                UserWarning,
                stacklevel=2,
            )

    elif sampler == "nuts":
        from puremacro.dsge.nuts import _numerical_gradient, nuts_sample

        fwd_bij, inv_bij, batch_fwd_bij = _build_unconstrained_bijector(supports)

        def _unconstrained_target_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
            th_vec, dtheta_du, log_jac, d_log_jac_du = fwd_bij(u_vec)
            if analytic_post_and_grad is not None:
                lp_th, g_th = analytic_post_and_grad(th_vec)
            else:
                lp_th = log_posterior_eval(th_vec)
                if not np.isfinite(lp_th):
                    return -math.inf, np.zeros(d, dtype=float)
                g_th = _numerical_gradient(
                    log_posterior_eval,
                    th_vec,
                    eps=1e-5,
                    fx=lp_th,
                    method="central",
                    bounds=supports,
                )
            if not np.isfinite(lp_th) or not np.all(np.isfinite(g_th)):
                return -math.inf, np.zeros(d, dtype=float)
            total_lp_u = float(lp_th + log_jac)
            total_grad_u = g_th * dtheta_du + d_log_jac_du
            if not np.isfinite(total_lp_u) or not np.all(np.isfinite(total_grad_u)):
                return -math.inf, np.zeros(d, dtype=float)
            return total_lp_u, total_grad_u

        u_mode = inv_bij(mode)
        _, jac_at_mode, _, _ = fwd_bij(u_mode)
        inv_j = 1.0 / np.maximum(np.abs(jac_at_mode), 1e-6)
        Sigma_u = (inv_j[:, None] * sigma_hat) * inv_j[None, :]
        Sigma_u = 0.5 * (Sigma_u + Sigma_u.T)
        try:
            u_eigs, u_vecs = np.linalg.eigh(Sigma_u)
            u_eigs_c = np.clip(u_eigs, 1e-4, 1e4)
            Sigma_u_reg = (u_vecs * u_eigs_c) @ u_vecs.T
            Sigma_u_reg = 0.5 * (Sigma_u_reg + Sigma_u_reg.T)
            L_u = np.linalg.cholesky(Sigma_u_reg)
        except np.linalg.LinAlgError:
            u_var_diag = np.clip(np.diag(Sigma_u), 1e-4, 1e4)
            L_u = np.diag(np.sqrt(u_var_diag))
        log_det_L_u = float(np.sum(np.log(np.diag(L_u))))

        def _whitened_target_and_grad(z_vec: np.ndarray) -> tuple[float, np.ndarray]:
            u_vec = u_mode + L_u @ np.asarray(z_vec, dtype=float).ravel()
            lp_u, g_u = _unconstrained_target_and_grad(u_vec)
            if not math.isfinite(lp_u) or not np.all(np.isfinite(g_u)):
                return -math.inf, np.zeros(d, dtype=float)
            return float(lp_u + log_det_L_u), L_u.T @ g_u

        eff_nuts_accept = (
            float(target_accept)
            if target_accept != 0.28
            else float(nuts_target_accept)
        )
        nuts_res = nuts_sample(
            _whitened_target_and_grad,
            init_params=np.zeros(d, dtype=float),
            n_draws=n_draws,
            n_chains=n_chains,
            warmup=max(int(n_burn), 50),
            target_accept=eff_nuts_accept,
            max_tree_depth=int(nuts_max_tree_depth),
            mass_matrix_diag=np.ones(d, dtype=float),
            param_names=param_names,
            seed=eff_seed,
            data_n_obs=max(0, (len(y_arr) - presample) if y_arr is not None else 0),
        )
        u_draws = u_mode + np.einsum("ij,ctj->cti", L_u, nuts_res.draws)
        chains = batch_fwd_bij(u_draws)
        acceptance_rate = float(np.mean(nuts_res.accept_rates)) if nuts_res.accept_rates else 0.0
        nuts_divergences_total = int(np.sum(nuts_res.divergences))

    else:
        # sampler == "smc"
        from puremacro.dsge.smc import smc_estimate, systematic_resample

        eff_stages = int(smc_stages) if smc_stages is not None else 50
        n_obs_count = max(0, (len(y_arr) - presample) if y_arr is not None else 0)
        smc_ll_fn: Any = log_likelihood_eval
        smc_res = smc_estimate(
            smc_ll_fn,
            prior_objs,
            n_particles=max(int(smc_particles), 10),
            n_stages=max(eff_stages, 2),
            adaptive_tempering=True,
            seed=eff_seed,
            data_n_obs=n_obs_count,
        )
        mdd_out = float(smc_res.mdd)
        acceptance_rate = (
            float(np.mean(smc_res.acceptance_rates))
            if len(smc_res.acceptance_rates) > 0
            else 0.0
        )
        w_final = np.asarray(smc_res.weights, dtype=float)
        w_final = w_final / np.sum(w_final)
        chains = np.empty((n_chains, n_draws, d), dtype=float)
        for c_idx in range(n_chains):
            rng_c = np.random.default_rng(eff_seed + 7919 + c_idx)
            if n_draws <= len(w_final):
                idx_all = systematic_resample(w_final, rng_c)
                perm = rng_c.permutation(len(idx_all))[:n_draws]
                chains[c_idx] = smc_res.particles[idx_all[perm]]
            else:
                chosen = rng_c.choice(len(w_final), size=n_draws, replace=True, p=w_final)
                chains[c_idx] = smc_res.particles[chosen]
        smc_diag_out = {
            "mdd": float(smc_res.mdd),
            "mdd_se": float(smc_res.mdd_se),
            "n_stages": len(smc_res.stage_tempering),
            "stage_tempering": list(smc_res.stage_tempering),
            "ess_history": list(smc_res.ess_history),
            "acceptance_rates": list(smc_res.acceptance_rates),
            "result": smc_res,
        }

    # =========================================================================
    # Step 4: Posterior Summary
    # =========================================================================
    flat_draws = chains.reshape(-1, d)
    draw_sd = flat_draws.std(axis=0, ddof=1) if len(flat_draws) > 1 else np.zeros(d)
    degenerate = [
        name for i, name in enumerate(param_names)
        if draw_sd[i] <= 1e-10 * max(abs(float(mode[i])), 1.0)
    ]
    if degenerate:
        warnings.warn(
            "estimate_dsge_bayesian: the chains did not move for "
            f"{degenerate}; their posterior standard deviation is "
            "numerically zero. This is a failed sampler run, not a sharp "
            "posterior -- do not report these draws as a posterior "
            "distribution.",
            UserWarning,
            stacklevel=2,
        )
    summary_df = pd.DataFrame(
        {
            "mean": flat_draws.mean(axis=0),
            "std": draw_sd,
            "16%": np.percentile(flat_draws, 16, axis=0),
            "50%": np.percentile(flat_draws, 50, axis=0),
            "84%": np.percentile(flat_draws, 84, axis=0),
            "5%": np.percentile(flat_draws, 5, axis=0),
            "95%": np.percentile(flat_draws, 95, axis=0),
        },
        index=param_names,
    )

    # =========================================================================
    # Step 5: Diagnostics (Gelman-Rubin Split-Rhat, Geweke, & Laplace Guard)
    # =========================================================================
    diagnostics = _BayesianDiagnostics({
        "acceptance_rate": acceptance_rate,
        "sampler": sampler,
        "records": [solver_diag],
    })
    if nuts_divergences_total is not None:
        diagnostics["divergences"] = nuts_divergences_total
    if laplace_withhold_msg is not None:
        diagnostics["LAPLACE_MDD_WITHHELD_BOUNDARY"] = laplace_withhold_msg

    half = n_draws // 2
    r_hats = []
    gewekes = []

    for i, name in enumerate(param_names):
        if half >= 4:
            gr = gelman_rubin(chains[:, :, i], split=True)
            r_hat_val = float(gr["R_hat"])
        else:
            r_hat_val = 1.0

        gw_val = float(geweke_z(chains[0, :, i]))

        diagnostics[f"r_hat_{name}"] = r_hat_val
        diagnostics[f"geweke_z_{name}"] = gw_val
        r_hats.append(r_hat_val)
        gewekes.append(gw_val)

    diagnostics["r_hat_max"] = float(np.nanmax(r_hats)) if r_hats else 1.0
    diagnostics["geweke_z_max"] = float(np.nanmax(np.abs(gewekes))) if gewekes else 0.0

    return BayesianEstimationResult(
        mode=mode,
        mode_se=mode_se,
        param_names=param_names,
        log_posterior_mode=log_posterior_mode,
        chains=chains,
        acceptance_rate=acceptance_rate,
        posterior_summary=summary_df,
        diagnostics=diagnostics,
        priors=priors,
        laplace_mdd=laplace_mdd_val,
        marginal_data_density=mdd_out,
        smc_diagnostics=smc_diag_out,
        solver_diagnostics=solver_diag,
    )


def _resolve_model_with_params(
    model: Any,
    p_dict: Mapping[str, float],
    qz_criterium: float = 1.0 + 1e-8,
) -> Any:
    """Re-solve DSGE model with new parameter values and specified QZ criterium.

    ``build_dynare`` / ``load_mod`` and ``build`` models go through the shared
    re-solves (:func:`puremacro.dsge.dynare._resolve_dynare_model`,
    :func:`puremacro.dsge.build._resolve_build_model`), so a draw keeps the
    model's declared shock covariance (up to 4.3.0 it fell back to the
    identity: SW07 sd(y) 28.894 instead of 21.695 at unchanged parameters),
    its steady state follows the parameters, and a lag calibrated to 0 stays
    a state. A parsed model (:class:`~puremacro.dsge._parser.ParsedModelDAG`)
    goes through :func:`puremacro.dsge.dynare._resolve_parsed_dag_model`: the
    draw is merged with the file's calibration, the ``steady_state_model``
    block is re-evaluated at the merged values and the ``shocks;`` block is
    kept (it used to be solved at the calibration's steady state, with the
    draw alone as its parameters and an identity covariance).

    Draws of shock standard deviations and correlations (``SE_<shock>``,
    ``CORR_<s1>_<s2>``, the ``stderr``/``corr`` entries of an
    ``estimated_params`` block) are written into the shock covariance
    (:func:`puremacro.dsge.dynare._shock_scale_overrides`) rather than passed
    to the equations as parameters, where they changed nothing.
    """
    from puremacro.dsge.dynare import _shock_scale_overrides
    from puremacro.dsge._gradients import _propagate_dependent_params

    structural, cov = _shock_scale_overrides(model, p_dict)
    dag = getattr(model, "_dag", None)
    base_p = dict(
        getattr(model, "_params", None)
        or getattr(model, "parameter_values", None)
        or (getattr(dag, "parameter_values", None) if dag is not None else None)
        or {}
    )
    p_assign = getattr(dag, "param_assignments", None) if dag is not None else None
    structural_prop = _propagate_dependent_params(
        base_p, structural, p_assign, pinned=set(structural.keys()),
    )
    # 1. Lead-lag Dynare model
    if getattr(model, "_dynare_equations", None) is not None:
        from puremacro.dsge.dynare import _resolve_dynare_model

        return _resolve_dynare_model(
            model, dict(structural_prop), strict=True, qz_criterium=qz_criterium,
            shock_cov=cov,
        )
    # 2. Parsed Model DAG / AST equations
    elif hasattr(model, "compile_equations") and hasattr(model, "variables"):
        from puremacro.dsge.dynare import _resolve_parsed_dag_model

        return _resolve_parsed_dag_model(
            model, dict(structural_prop), strict=True, qz_criterium=qz_criterium,
            shock_cov=cov,
        )
    # 3. Klein timing build() model
    elif getattr(model, "_equations", None) is not None:
        from puremacro.dsge.build import _resolve_build_model

        return _resolve_build_model(
            model, dict(structural_prop), strict=True, qz_criterium=qz_criterium,
            shock_cov=cov,
        )
    else:
        raise ValueError(f"Cannot re-solve model of type {type(model).__name__} with updated parameters.")


def _sample_from_prior(spec: Any, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Sample parameter values from a prior specification."""
    return _sample_prior(spec, n_samples, rng)


def bayesian_irf(
    model: Any,
    draws: Any = None,
    param_names: Sequence[str] | None = None,
    *,
    priors: Mapping[str, Any] | None = None,
    n_draws: int | None = None,
    seed: int = 0,
    periods: int | None = None,
    shocks: Sequence[str] | str | None = None,
    horizon: int = 40,
    bands: Sequence[float] = (0.68, 0.90, 0.95),
    quantiles: Sequence[float] | None = None,
    shock: str | None = None,
    variables: Sequence[str] | None = None,
    size: float = 1.0,
    burn_in: int = 0,
    qz_criterium: float = 1.0 + 1e-8,
) -> BayesianIRFResult:
    """Compute Bayesian impulse response functions and credible intervals across parameter draws."""
    if periods is not None:
        horizon = int(periods)

    # Swap arguments if order is inverted
    if hasattr(draws, "variables") and not hasattr(model, "variables"):
        model, draws = draws, model
    elif isinstance(model, (np.ndarray, pd.DataFrame)) and not isinstance(draws, (np.ndarray, pd.DataFrame)):
        model, draws = draws, model

    # Resolve parameter draws array and names
    if draws is None and priors is not None:
        num_draws = int(n_draws) if n_draws is not None else 50
        rng_p = np.random.default_rng(seed)
        param_names = list(priors.keys())
        draw_cols = []
        for p_name in param_names:
            p_spec = priors[p_name]
            draw_cols.append(_sample_from_prior(p_spec, num_draws, rng_p))
        draws_arr = np.column_stack(draw_cols)
    elif isinstance(draws, BayesianEstimationResult):
        if param_names is None:
            param_names = list(draws.param_names)
        chains = draws.chains
        if chains.ndim == 3:
            post_burn = chains[:, burn_in:, :]
            draws_arr = post_burn.reshape(-1, chains.shape[-1])
        else:
            draws_arr = np.asarray(chains[burn_in:], dtype=float)
    elif isinstance(draws, pd.DataFrame):
        if param_names is None:
            param_names = list(draws.columns)
        draws_arr = draws[list(param_names)].to_numpy(dtype=float)
    elif isinstance(draws, Mapping):
        if param_names is None:
            param_names = list(draws.keys())
        draws_arr = np.column_stack([draws[k] for k in param_names])
    elif isinstance(draws, np.ndarray):
        if draws.ndim == 3:
            post_burn = draws[:, burn_in:, :]
            draws_arr = post_burn.reshape(-1, draws.shape[-1])
        else:
            draws_arr = np.asarray(draws, dtype=float)
        if param_names is None:
            model_p = getattr(model, "_params", None)
            if model_p:
                param_names = list(model_p.keys())[: draws_arr.shape[1]]
            else:
                param_names = [f"param_{i+1}" for i in range(draws_arr.shape[1])]
    else:
        raise TypeError(f"Unsupported type for draws: {type(draws).__name__}")

    effective_n_draws = len(draws_arr)
    if effective_n_draws == 0:
        raise ValueError("draws is empty")

    p_names = list(param_names)
    model_vars = list(variables) if variables is not None else list(getattr(model, "variables", []))
    model_shocks = list(getattr(model, "shocks", []))

    if shocks is not None and not isinstance(shocks, str):
        target_shocks = [s for s in shocks if s in model_shocks]
    elif shock is not None:
        target_shocks = [shock]
    elif model_shocks:
        target_shocks = [model_shocks[0]]
    else:
        target_shocks = ["e_1"]

    shock_irf_lists: dict[str, list[np.ndarray]] = {s: [] for s in target_shocks}
    n_valid = 0

    for i in range(effective_n_draws):
        p_row = draws_arr[i]
        p_dict = dict(zip(p_names, p_row))
        try:
            new_m = _resolve_model_with_params(model, p_dict, qz_criterium=qz_criterium)
            if not getattr(new_m, "is_determinate", True):
                continue
            for s in target_shocks:
                irf_df = new_m.irf(s, horizon=horizon, size=size)
                v_cols = [v for v in model_vars if v in irf_df.columns]
                shock_irf_lists[s].append(irf_df[v_cols].to_numpy(dtype=float))
            n_valid += 1
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            continue

    if n_valid == 0:
        raise RuntimeError(
            f"All {effective_n_draws} parameter draws were indeterminate or failed to solve."
        )

    determinacy_rate = float(n_valid / effective_n_draws)
    idx = pd.RangeIndex(0, horizon + 1, name="horizon")

    q_set: set[float] = {0.5}
    if quantiles is not None:
        for q in quantiles:
            q_set.add(float(q))
    if bands is not None:
        for b in bands:
            b_val = float(b)
            if b_val > 1.0:
                b_val = b_val / 100.0
            tail = (1.0 - b_val) / 2.0
            q_set.add(round(tail, 4))
            q_set.add(round(1.0 - tail, 4))

    q_list = sorted(q_set)

    all_medians: dict[str, pd.DataFrame] = {}
    all_bands: dict[str, dict[float, tuple[pd.DataFrame, pd.DataFrame]]] = {}
    all_quantiles: dict[str, dict[float, pd.DataFrame]] = {}

    for s in target_shocks:
        stacked = np.array(shock_irf_lists[s])
        s_quantiles: dict[float, pd.DataFrame] = {}
        for q in q_list:
            q_arr = np.quantile(stacked, q, axis=0)
            s_quantiles[q] = pd.DataFrame(q_arr, index=idx, columns=model_vars)

        s_median = s_quantiles[0.5]
        all_medians[s] = s_median
        all_quantiles[s] = s_quantiles

        s_bands: dict[float, tuple[pd.DataFrame, pd.DataFrame]] = {}
        if bands is not None:
            for b in bands:
                b_val = float(b)
                if b_val > 1.0:
                    b_val = b_val / 100.0
                tail = (1.0 - b_val) / 2.0
                low_q = min(s_quantiles.keys(), key=lambda q: abs(q - tail))
                high_q = min(s_quantiles.keys(), key=lambda q: abs(q - (1.0 - tail)))
                s_bands[b_val] = (s_quantiles[low_q], s_quantiles[high_q])
        all_bands[s] = s_bands

    final_median: Any
    final_bands: Any
    final_quantiles: Any
    if shock is not None or len(target_shocks) == 1:
        chosen_shock = shock if shock is not None else target_shocks[0]
        final_median = all_medians[chosen_shock]
        final_bands = all_bands[chosen_shock]
        final_quantiles = all_quantiles[chosen_shock]
    else:
        final_median = all_medians
        final_bands = all_bands
        final_quantiles = all_quantiles

    return BayesianIRFResult(
        median=final_median,
        bands=final_bands,
        quantiles=final_quantiles,
        variables=tuple(model_vars),
        shocks=tuple(target_shocks),
        n_draws=effective_n_draws,
        n_valid=n_valid,
        determinacy_rate=determinacy_rate,
        horizon=horizon,
    )


def prior_predictive(
    model: Any,
    priors: Mapping[str, Any] | None = None,
    *,
    n_draws: int = 500,
    draws: np.ndarray | pd.DataFrame | None = None,
    seed: int = 0,
    moments: bool = True,
    irf: int | bool = 40,
    irf_periods: int | None = None,
    qz_criterium: float = 1.0 + 1e-8,
) -> PriorPredictiveResult:
    """Simulate theoretical moments and impulse responses across prior parameter distributions."""
    if irf_periods is not None:
        irf = int(irf_periods)
    rng = np.random.default_rng(seed)

    resolved_priors: dict[str, Any] = {}
    if draws is not None:
        if isinstance(draws, pd.DataFrame):
            param_names = list(draws.columns)
            param_draws = draws.to_numpy(dtype=float)
        else:
            param_draws = np.asarray(draws, dtype=float)
            model_p = getattr(model, "_params", {}) or {}
            param_names = list(model_p.keys())[: param_draws.shape[1]] if model_p else [f"p_{i}" for i in range(param_draws.shape[1])]
        total_draws = len(param_draws)
    else:
        total_draws = int(n_draws)
        declared = getattr(model, "_estimated_params", None)
        if declared is None:
            declared = getattr(model, "estimated_params", None)
        if priors is not None:
            resolved_priors = dict(priors)
        elif declared is not None:
            # A .mod file's estimated_params block (EstimatedParams). It used
            # to be read with ``.get("priors")``, which EstimatedParams does
            # not have: AttributeError.
            if callable(getattr(declared, "priors", None)):
                resolved_priors = dict(declared.priors())
            elif isinstance(declared, Mapping):
                resolved_priors = dict(declared.get("priors", {}) or {})
            else:
                resolved_priors = dict(getattr(declared, "priors", {}) or {})
        else:
            base_params = dict(getattr(model, "_params", {}) or getattr(model, "parameter_values", {}) or {})
            for p_name, p_val in base_params.items():
                val = float(p_val)
                if 0.0 < val < 1.0:
                    resolved_priors[p_name] = {
                        "dist": "uniform",
                        "lb": max(1e-4, val * 0.85),
                        "ub": min(0.999, val * 1.15),
                        "mean": val,
                        "std": (val * 0.3) / math.sqrt(12.0),
                    }
                elif val > 0.0:
                    resolved_priors[p_name] = {
                        "dist": "uniform",
                        "lb": max(1e-4, val * 0.85),
                        "ub": val * 1.15,
                        "mean": val,
                        "std": (val * 0.3) / math.sqrt(12.0),
                    }
                else:
                    resolved_priors[p_name] = {
                        "dist": "normal",
                        "mean": val,
                        "std": 0.05,
                    }

        param_names = list(resolved_priors.keys())
        cols = []
        for p_name in param_names:
            p_spec = resolved_priors[p_name]
            cols.append(_sample_from_prior(p_spec, total_draws, rng))
        param_draws = np.column_stack(cols) if cols else np.zeros((total_draws, 0))

    prior_draws_df = pd.DataFrame(param_draws, columns=param_names)

    valid_rows = []
    moment_records: list[dict[str, float]] = []

    for i in range(total_draws):
        row = param_draws[i]
        p_dict = dict(zip(param_names, row))
        try:
            new_m = _resolve_model_with_params(model, p_dict, qz_criterium=qz_criterium)
            if not getattr(new_m, "is_determinate", True):
                continue
            if moments:
                tm = new_m.theoretical_moments()
                tm_df = tm.moments if hasattr(tm, "moments") else tm.to_frame()
                rec = {}
                for v in tm_df.index:
                    for col in tm_df.columns:
                        rec[f"{v}_{col}"] = float(tm_df.loc[v, col])
                moment_records.append(rec)
            valid_rows.append(row)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            continue

    n_valid = len(valid_rows)
    valid_draws_df = pd.DataFrame(valid_rows, columns=param_names) if valid_rows else pd.DataFrame(columns=param_names)
    determinacy_rate = float(n_valid / total_draws) if total_draws > 0 else 0.0

    if moment_records:
        rec_df = pd.DataFrame(moment_records)
        prior_moments = pd.DataFrame(
            {
                "mean": rec_df.mean(),
                "std": rec_df.std(),
                "p5": rec_df.quantile(0.05),
                "median": rec_df.median(),
                "p95": rec_df.quantile(0.95),
            }
        )
    else:
        prior_moments = pd.DataFrame(columns=["mean", "std", "p5", "median", "p95"])

    return PriorPredictiveResult(
        prior_moments=prior_moments,
        prior_draws=prior_draws_df,
        valid_draws=valid_draws_df,
        param_names=tuple(param_names),
        determinacy_rate=determinacy_rate,
        n_draws=total_draws,
        n_valid=n_valid,
        priors=resolved_priors if draws is None else None,
    )


__all__ = [
    "BayesianEstimationResult",
    "estimate_dsge_bayesian",
    "bayesian_irf",
    "BayesianIRFResult",
    "prior_predictive",
    "PriorPredictiveResult",
]

