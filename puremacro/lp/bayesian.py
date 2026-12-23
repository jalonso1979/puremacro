"""Bayesian Local Projections (Ferreira, Miranda-Agrippino & Ricco, 2023/2025).

Implements horizon-by-horizon Bayesian Local Projections (BLP) with conjugate
Normal-Inverse-Gamma (NIG) priors centred on the iterated impulse responses and
projection coefficients implied by an auxiliary VAR(p_var), and empirical-Bayes
hyperparameter selection via closed-form marginal likelihood maximization.

At each horizon ``h``, the direct local projection regression is

.. math::

    y_{t+h} - y_{t-1} = X_t' b_h + u_{t+h}^{(h)}, \\qquad
    u_{t+h}^{(h)} \\mid \\sigma_h^2 \\sim \\mathcal{N}(0, \\sigma_h^2),

where :math:`X_t` collects the intercept, contemporaneous shock :math:`x_t`,
``lags`` autoregressive lags of :math:`(x, y, w)`, and contemporaneous controls
:math:`w_t`.  The conjugate NIG prior is

.. math::

    \\sigma_h^2 \\sim \\mathcal{IG}\\!\\left(\\frac{\\underline{\\nu}_h}{2},\\;
    \\frac{\\underline{s}_h}{2}\\right), \\qquad
    b_h \\mid \\sigma_h^2 \\sim \\mathcal{N}\\!\\left(\\underline{b}_h,\\;
    \\sigma_h^2 \\lambda_h^2 \\underline{\\Omega}_h\\right),

with prior mean :math:`\\underline{b}_h` obtained by iterating an auxiliary
reduced-form VAR(:math:`p_\\text{var}`) estimated on a pre-sample (or on the
estimation sample when ``training_fraction == 0.0``), diagonal Minnesota-type base
covariance :math:`\\underline{\\Omega}_h` scaled by univariate AR residual
variances with :math:`1/\\ell^2` lag decay, and prior scale
:math:`\\underline{s}_h = (\\underline{\\nu}_h - 2)\\hat{\\sigma}_{h,\\text{var}}^2`
(:math:`\\underline{\\nu}_h = 4`).

Integrating out :math:`(b_h, \\sigma_h^2)` yields a closed-form multivariate
Student-:math:`t` marginal likelihood :math:`p(Y_h \\mid \\lambda_h)` at every
horizon :math:`h`.  When ``prior_lambda == "ml"``, :math:`\\lambda_h` maximizes
:math:`\\log p(Y_h \\mid \\lambda_h) + \\log p(\\lambda_h)` via a log-spaced grid
search followed by bounded scalar refinement, where :math:`p(\\lambda_h)` is the
Gamma hyperprior of the paper (Section 3.4, eq. 32): mode 0.4 and a standard
deviation that rises with the horizon from about 0.11 to 0.5.

The residuals of an ``h``-step regression are serially correlated, so the NIG
posterior treats a misspecified likelihood as correct and is too narrow.  The
paper (Section 2.3, eqs. 17-18) therefore replaces the posterior scale
:math:`\\bar s_h` with a HAC version that adds the Bartlett-weighted
autocovariances of the projection residuals.  ``posterior_variance="hac"``
applies that correction and is the default with ``prior_lambda="ml"``.

Reference
---------
Ferreira, L. N., Miranda-Agrippino, S., & Ricco, G. (2025).
    Bayesian Local Projections. *The Review of Economics and Statistics* 107(5),
    1424-1438 (working paper: Warwick Economics Research Papers 1348, 2021).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import t as student_t

from .._linalg import scaled_inv_xtx, scaled_lstsq
from ._common import (
    _DefaultFloat,
    _DefaultInt,
    _is_int_like,
    check_regular_index,
    format_sample_bounds,
    validate_lp_columns_finite,
)
from ._results import LPResult

_DEFAULT_HORIZONS_20: int = _DefaultInt(20)
_DEFAULT_LAGS_4: int = _DefaultInt(4)
_DEFAULT_ALPHA_10: float = _DefaultFloat(0.10)

# Log10 grid for marginal-likelihood optimization of lambda_h:
# spans from virtually exact VAR (lambda = 1e-4, lambda^2 = 1e-8)
# to virtually unregularized OLS LP (lambda = 1e4, lambda^2 = 1e8).
_LOG10_LAMBDA_MIN = -4.0
_LOG10_LAMBDA_MAX = 4.0
_LOG10_LAMBDA_GRID_SIZE = 81
_PRIOR_NU0 = 4.0
_INTERCEPT_PRIOR_STD = 100.0

# Gamma hyperprior for lambda_h: mode and logistic path of the standard deviation,
# sd(h) = kappa + alpha / (1 + exp(-theta (h - h0))). Ferreira, Miranda-Agrippino
# and Ricco, Section 4 and Figure 1: mode 0.4, kappa 0.1, alpha 0.4, theta 0.3; the
# figure reports sd 0.16, 0.30 and 0.49 at h = 6, 12 and 24, which fixes h0 = 12.
_HYPER_MODE = 0.4
_HYPER_KAPPA, _HYPER_ALPHA, _HYPER_THETA, _HYPER_H0 = 0.1, 0.4, 0.3, 12.0

# Share of the sample used as pre-sample when the caller does not set it.
_DEFAULT_TRAINING_FRACTION = 0.2


# ---------------------------------------------------------------------------
# Result class
# ---------------------------------------------------------------------------
class BayesianLPResult(LPResult):
    """:class:`LPResult` returned by :func:`bayesian_lp`.

    Subclasses :class:`~puremacro.lp._results.LPResult` (a
    :class:`pandas.DataFrame`) with columns
    ``['h', 'beta', 'se', 'lo', 'hi', 'lambda', 'log_ml', 'var_irf', 't']``
    indexed by ``h``.  Preserves standard LP properties (``.point``, ``.se``,
    ``.ci_lower``, ``.ci_upper``, ``.t_stat``, ``.horizons``, ``.plot()``,
    ``.to_frame()``, ``.to_markdown()``, ``.to_latex()``, ``.to_typst()``)
    while exposing Bayesian posterior diagnostics and optional posterior draws.
    """

    _metadata = LPResult._metadata + [
        "status",
        "prior_lambda",
        "lambda_h",
        "log_ml",
        "log_ml_by_horizon",
        "var_irf",
        "ols_beta",
        "var_prior_lags",
        "lags",
        "training_fraction",
        "n_train",
        "hyperprior",
        "posterior_variance",
        "n_obs",
        "alpha",
        "n_draws",
        "draws",
        "log_ml_grid",
        "var_coefs",
        "prior_by_horizon",
    ]

    @property
    def _constructor(self) -> type[BayesianLPResult]:
        return BayesianLPResult

    @property
    def metadata(self) -> dict[str, Any]:
        """Estimation metadata dictionary including Bayesian prior diagnostics."""
        out = super().metadata
        for key in (
            "status",
            "prior_lambda",
            "log_ml",
            "var_prior_lags",
            "lags",
            "training_fraction",
            "n_train",
            "hyperprior",
            "posterior_variance",
            "alpha",
            "n_draws",
        ):
            out[key] = getattr(self, key, None)
        return out

    def summary(self) -> str:
        """Formatted LP summary table followed by Bayesian prior/posterior diagnostics."""
        base = super().summary()
        status = getattr(self, "status", "ok")
        prior_lam = getattr(self, "prior_lambda", None)
        lam_h = getattr(self, "lambda_h", None)
        log_ml = getattr(self, "log_ml", None)
        p_var = getattr(self, "var_prior_lags", None)
        train_frac = getattr(self, "training_fraction", None)
        n_train = getattr(self, "n_train", None)
        alpha = getattr(self, "alpha", None)
        n_draws = getattr(self, "n_draws", 0)

        lines = [
            base,
            "",
            "Bayesian Local Projection (Ferreira, Miranda-Agrippino & Ricco 2023):",
            f"  status = {status}",
        ]
        if lam_h is not None and len(np.asarray(lam_h)) > 0:
            arr = np.asarray(lam_h, dtype=float)
            if isinstance(prior_lam, str) and prior_lam == "ml":
                lines.append(
                    f"  prior_lambda = 'ml'  [lambda_h in [{arr.min():.4g}, {arr.max():.4g}], "
                    f"median = {float(np.median(arr)):.4g}]"
                    f"  hyperprior = {getattr(self, 'hyperprior', None)}"
                )
            else:
                lines.append(f"  prior_lambda = {float(arr[0]):.4g}  [fixed]")
        if log_ml is not None and np.isfinite(float(log_ml)):
            lines.append(f"  total log marginal likelihood = {float(log_ml):.4f}")
        if p_var is not None:
            n_train_val = 0 if n_train is None else int(n_train)
            train_desc = (
                f"training_fraction = {float(train_frac):.2f} (n_train = {n_train_val})"
                if train_frac and float(train_frac) > 0.0
                else "full-sample empirical prior (training_fraction = 0.0)"
            )
            lines.append(f"  VAR prior: var_prior_lags = {int(p_var)}, {train_desc}")
        if alpha is not None:
            cov_pct = 100.0 * (1.0 - float(alpha))
            draws_desc = f", n_draws = {int(n_draws)}" if n_draws else ""
            pv = getattr(self, "posterior_variance", None)
            pv_desc = ", HAC posterior variance" if pv == "hac" else ", NIG posterior variance"
            lines.append(
                f"  inference: {cov_pct:.0f}% Student-t marginal posterior intervals"
                f"{pv_desc}{draws_desc}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Input coercion and parameter validation
# ---------------------------------------------------------------------------
def _as_1d(arr: Any, what: str) -> tuple[np.ndarray, str | None, pd.Index | None]:
    """Coerce a 1-D array-like or Series (or 1-column DataFrame) to float64 ndarray."""
    idx: pd.Index | None = None
    name: str | None = None
    if isinstance(arr, pd.DataFrame):
        if arr.shape[1] != 1:
            raise ValueError(
                f"bayesian_lp: {what} must be a 1-D Series or array; got a "
                f"DataFrame with {arr.shape[1]} columns. Pass df['col'] explicitly."
            )
        idx = arr.index
        name = str(arr.columns[0])
        arr = arr.iloc[:, 0]
    elif isinstance(arr, pd.Series):
        idx = arr.index
        name = str(arr.name) if arr.name is not None else None

    if isinstance(arr, (str, bytes)):
        raise ValueError(
            f"bayesian_lp: {what} must be a 1-D numeric Series or array, got {type(arr).__name__}."
        )
    try:
        vals = np.asarray(arr, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bayesian_lp: {what} must be numeric array-like, got {type(arr).__name__}: {exc}"
        ) from exc
    if vals.ndim != 1:
        vals = vals.squeeze()
        if vals.ndim != 1:
            raise ValueError(
                f"bayesian_lp: {what} must be 1-dimensional, got shape {np.shape(arr)}."
            )
    return vals, name, idx


def _coerce_blp_inputs(
    y: Any,
    shock: Any,
    controls: Any,
    *,
    allow_index_gaps: bool = False,
) -> tuple[pd.DataFrame, str, str, list[str], str, str, list[str]]:
    """Coerce ``(y, shock, controls)`` into a validated, chronologically regular DataFrame."""
    if shock is None:
        raise ValueError("bayesian_lp: shock series/array is required.")

    y_vals, y_nm, y_idx = _as_1d(y, "y (response)")
    x_vals, x_nm, x_idx = _as_1d(shock, "shock")

    if len(y_vals) != len(x_vals):
        raise ValueError(
            f"bayesian_lp: y and shock must have the same length; got {len(y_vals)} and {len(x_vals)}."
        )

    if y_idx is not None and x_idx is not None:
        if len(y_idx) != len(x_idx) or not y_idx.equals(x_idx):
            raise ValueError(
                "bayesian_lp: Series inputs y and shock have mismatched lengths or indexes; "
                "align them explicitly before estimation."
            )
    series_index: pd.Index | None = y_idx if y_idx is not None else x_idx

    n = len(y_vals)
    data: dict[str, np.ndarray] = {"__y__": y_vals, "__x__": x_vals}
    ctl_cols: list[str] = []
    ctl_display: list[str] = []

    if controls is not None:
        if isinstance(controls, str) or (
            isinstance(controls, (list, tuple))
            and len(controls) > 0
            and all(isinstance(c, str) for c in controls)
        ):
            raise ValueError(
                "bayesian_lp: controls passed as column name(s) are not supported with 1-D "
                "(y, shock) inputs; pass a DataFrame, Series, or (T,) / (T, k) array."
            )
        if isinstance(controls, (pd.Series, pd.DataFrame)):
            if series_index is not None and not controls.index.equals(series_index):
                raise ValueError(
                    "bayesian_lp: controls index does not match y/shock Series index."
                )
            if series_index is None:
                series_index = controls.index
        if isinstance(controls, pd.DataFrame):
            if controls.columns.has_duplicates:
                dups = [str(c) for c in controls.columns[controls.columns.duplicated()].unique()]
                raise ValueError(
                    f"bayesian_lp: controls DataFrame has duplicate column names {dups!r}."
                )
            for j, col in enumerate(controls.columns):
                c_vals, _, _ = _as_1d(controls[col], f"controls[{col!r}]")
                if len(c_vals) != n:
                    raise ValueError(
                        f"bayesian_lp: controls column {col!r} has {len(c_vals)} rows, expected {n}."
                    )
                cname = f"__ctl_{j}__"
                data[cname] = c_vals
                ctl_cols.append(cname)
                ctl_display.append(str(col))
        elif isinstance(controls, pd.Series):
            c_vals, c_nm, _ = _as_1d(controls, "controls")
            if len(c_vals) != n:
                raise ValueError(
                    f"bayesian_lp: controls length ({len(c_vals)}) must match y length ({n})."
                )
            data["__ctl_0__"] = c_vals
            ctl_cols.append("__ctl_0__")
            ctl_display.append(c_nm or "c0")
        else:
            try:
                C = np.asarray(controls, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"bayesian_lp: controls must be numeric: {exc}") from exc
            if C.ndim == 1:
                if len(C) != n:
                    raise ValueError(
                        f"bayesian_lp: controls length ({len(C)}) must match y length ({n})."
                    )
                data["__ctl_0__"] = C
                ctl_cols.append("__ctl_0__")
                ctl_display.append("c0")
            elif C.ndim == 2:
                if C.shape[0] != n:
                    raise ValueError(
                        f"bayesian_lp: controls row count ({C.shape[0]}) must match y length ({n})."
                    )
                for j in range(C.shape[1]):
                    cname = f"__ctl_{j}__"
                    data[cname] = C[:, j]
                    ctl_cols.append(cname)
                    ctl_display.append(f"c{j}")
            else:
                raise ValueError(
                    f"bayesian_lp: controls array must be 1-D or 2-D, got {C.ndim}-D."
                )

    work_df = pd.DataFrame(data, index=series_index)
    check_regular_index(
        work_df.index, "bayesian_lp", cumulative=False, allow_gaps=bool(allow_index_gaps)
    )
    validate_lp_columns_finite(work_df, ["__y__", "__x__", *ctl_cols], "bayesian_lp")

    y_name = y_nm if y_nm else "y"
    x_name = x_nm if x_nm else "shock"
    return work_df, "__y__", "__x__", ctl_cols, y_name, x_name, ctl_display


def _validate_int_param(val: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"bayesian_lp: {name} must be an integer >= {minimum}; got {val!r}.")
    if not _is_int_like(val):
        raise ValueError(f"bayesian_lp: {name} must be an integer >= {minimum}; got {val!r}.")
    iv = int(val)
    if iv < minimum:
        raise ValueError(f"bayesian_lp: {name} must be >= {minimum}; got {iv}.")
    return iv


def _normalise_horizons(
    horizons: int | Iterable[int],
    horizon: int | None,
) -> list[int]:
    horizons_explicit = type(horizons) is not _DefaultInt
    if isinstance(horizons, (bool, np.bool_)):
        raise ValueError(f"bayesian_lp: horizons must be int >= 0 or iterable of ints; got {horizons!r}.")

    if isinstance(horizons, (int, np.integer)) or (
        isinstance(horizons, (float, np.floating)) and float(horizons).is_integer()
    ):
        h_max = _validate_int_param(horizons, "horizons", minimum=0)
        hs = list(range(0, h_max + 1))
    else:
        try:
            raw_list = list(horizons)
        except TypeError as exc:
            raise ValueError(
                f"bayesian_lp: horizons must be a non-negative int or iterable of ints; got {horizons!r}."
            ) from exc
        if not raw_list:
            raise ValueError("bayesian_lp: horizons cannot be empty.")
        hs_clean: list[int] = []
        for h in raw_list:
            hs_clean.append(_validate_int_param(h, "horizon entry", minimum=0))
        hs = sorted(set(hs_clean))

    if horizon is not None:
        h_alias = _validate_int_param(horizon, "horizon", minimum=0)
        alias_hs = list(range(0, h_alias + 1))
        if horizons_explicit and hs != alias_hs:
            raise ValueError(
                f"bayesian_lp: received conflicting horizon arguments horizons={hs!r} "
                f"and horizon={h_alias}; pass only one."
            )
        hs = alias_hs
    return hs


def _normalise_prior_lambda(prior_lambda: str | float) -> tuple[str, float | None]:
    if isinstance(prior_lambda, str):
        cleaned = prior_lambda.strip().lower()
        if cleaned == "ml":
            return "ml", None
        raise ValueError(
            f"bayesian_lp: prior_lambda must be 'ml' or a finite non-negative float; got {prior_lambda!r}."
        )
    if isinstance(prior_lambda, (bool, np.bool_)):
        raise ValueError(
            f"bayesian_lp: prior_lambda must be 'ml' or a finite non-negative float; got {prior_lambda!r}."
        )
    try:
        val = float(prior_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bayesian_lp: prior_lambda must be 'ml' or a finite non-negative float; got {prior_lambda!r}."
        ) from exc
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(
            f"bayesian_lp: prior_lambda must be finite and >= 0; got {prior_lambda!r}."
        )
    return "fixed", val


# ---------------------------------------------------------------------------
# Auxiliary VAR prior and VAR-iterated coefficient mapping
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _VarPriorFit:
    c: np.ndarray            # (K,)
    A_list: list[np.ndarray] # p_var matrices of shape (K, K)
    Sigma: np.ndarray        # (K, K)
    p_var: int
    K: int
    ar_sigmas: np.ndarray    # (K,) univariate AR(p_var) residual SDs for scaling Omega_0
    y_mean: float


def _univariate_ar_sigma(series: np.ndarray, p: int) -> float:
    """Residual standard deviation from a univariate AR(p) on finite rows of ``series``."""
    n = len(series)
    if n <= p + 1:
        sd = float(np.nanstd(series, ddof=0))
        return sd if sd > 0.0 else 1.0
    cols = [series[p - k - 1 : n - k - 1] for k in range(p)]
    y_dep = series[p:]
    mat = np.column_stack([y_dep, *cols])
    ok = np.all(np.isfinite(mat), axis=1)
    if int(ok.sum()) <= p + 2:
        sd = float(np.nanstd(series, ddof=0))
        return sd if sd > 0.0 else 1.0
    mat_ok = mat[ok]
    y_ok = mat_ok[:, 0]
    X_ok = np.column_stack([np.ones(len(y_ok)), mat_ok[:, 1:]])
    coef = scaled_lstsq(X_ok, y_ok)
    resid = y_ok - X_ok @ coef
    df_res = max(1, len(y_ok) - X_ok.shape[1])
    res_sd = float(np.sqrt(np.dot(resid, resid) / df_res))
    raw_sd = float(np.nanstd(y_ok, ddof=0))
    if raw_sd <= 0.0:
        return 0.0
    return max(res_sd, 1e-6 * raw_sd)


def _fit_prior_var(
    train_df: pd.DataFrame,
    y_col: str,
    x_col: str,
    ctl_cols: list[str],
    p_var: int,
) -> _VarPriorFit:
    """Fit an OLS VAR(p_var) on ``V_t = [controls_t, x_t, y_t]`` for the BLP prior."""
    var_cols = [*ctl_cols, x_col, y_col]
    V = train_df[var_cols].to_numpy(dtype=float)
    T_tr, K = V.shape
    if T_tr <= p_var + 1:
        raise ValueError(
            f"bayesian_lp: training/prior sample has {T_tr} observations, too few for "
            f"var_prior_lags={p_var}."
        )

    # Build lagged design matrix dropping any rows with NaN in lags or target
    Y_dep = V[p_var:]
    X_blocks = [np.ones((T_tr - p_var, 1), dtype=float)]
    for lag in range(1, p_var + 1):
        X_blocks.append(V[p_var - lag : T_tr - lag])
    Z = np.hstack(X_blocks)

    ok = np.all(np.isfinite(Y_dep), axis=1) & np.all(np.isfinite(Z), axis=1)
    Y_ok = Y_dep[ok]
    Z_ok = Z[ok]
    T_var = len(Y_ok)
    n_reg = 1 + K * p_var
    if T_var <= n_reg + 1:
        raise ValueError(
            f"bayesian_lp: auxiliary VAR({p_var}) has {T_var} effective observations "
            f"for {n_reg} parameters per equation; reduce var_prior_lags or "
            "adjust training_fraction."
        )

    try:
        ZtZ_inv = scaled_inv_xtx(Z_ok, name="bayesian_lp prior VAR")
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"bayesian_lp: auxiliary VAR design matrix is singular: {exc}") from exc

    B = ZtZ_inv @ (Z_ok.T @ Y_ok)  # (1 + K*p_var, K)
    c = B[0].copy()
    A_list = [B[1 + l * K : 1 + (l + 1) * K].T.copy() for l in range(p_var)]
    U = Y_ok - Z_ok @ B
    df_var = T_var - n_reg
    Sigma = (U.T @ U) / float(df_var)
    Sigma = 0.5 * (Sigma + Sigma.T)

    ar_sigmas = np.array([_univariate_ar_sigma(V[:, j], p_var) for j in range(K)], dtype=float)
    for j, cname in enumerate(var_cols):
        if ar_sigmas[j] <= 0.0:
            label = "y" if cname == y_col else ("shock" if cname == x_col else f"control {cname}")
            raise ValueError(f"bayesian_lp: {label} has zero variance in the prior sample.")

    y_fin = V[:, K - 1]
    y_mean = float(np.nanmean(y_fin))
    return _VarPriorFit(
        c=c,
        A_list=A_list,
        Sigma=Sigma,
        p_var=p_var,
        K=K,
        ar_sigmas=ar_sigmas,
        y_mean=y_mean,
    )


def _compute_var_implied_priors(
    var_fit: _VarPriorFit,
    horizons: Sequence[int],
    lp_lags: int,
    m_controls: int,
    y_est_var: float,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Compute ``(b0_h, omega0_diag_h, s0_h)`` for every horizon from the fitted VAR.

    Returns a dictionary keyed by ``h`` containing:
    - ``b0_h``: prior mean vector of shape ``(k_lp,)`` aligned with the LP design
      columns ``[1, x_t, (x_{t-1}, y_{t-1}, w_{t-1}), ..., (x_{t-p}, y_{t-p}, w_{t-p}), w_t]``.
    - ``omega0_diag_h``: diagonal entries of the Minnesota-style base prior
      covariance matrix :math:`\\underline{\\Omega}_h` (positive floats, scaled in
      units of ``1 / sigma_j^2`` so ``y * c`` scales the IRF identically).
    - ``s0_h``: Inverse-Gamma prior scale :math:`(\\underline{\\nu}_0 - 2) \\hat{\\sigma}_{h,\\text{var}}^2`.
    """
    K = var_fit.K
    p_var = var_fit.p_var
    c = var_fit.c
    A_list = var_fit.A_list
    Sigma = var_fit.Sigma
    ar_sigmas = var_fit.ar_sigmas

    x_idx = K - 2
    y_idx = K - 1
    z_dim = K - 1  # controls + shock

    # Conditional expectation E[u_{t,y} | u_{t,z}] = gamma' u_{t,z}
    Sigma_zz = Sigma[:z_dim, :z_dim]
    Sigma_zy = Sigma[:z_dim, y_idx : y_idx + 1]
    try:
        L_zz = np.linalg.cholesky(Sigma_zz)
        gamma = np.linalg.solve(L_zz.T, np.linalg.solve(L_zz, Sigma_zy)).ravel()
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "bayesian_lp: prior VAR covariance of [controls, shock] is singular; "
            "check for constant or collinear regressors."
        ) from exc

    sigma0_cond_var = float(Sigma[y_idx, y_idx] - np.dot(gamma, Sigma_zy.ravel()))
    scale_floor = 1e-12 * max(y_est_var, float(ar_sigmas[y_idx] ** 2), 1e-30)
    sigma0_cond_var = max(sigma0_cond_var, scale_floor)

    H0 = np.vstack([np.eye(z_dim, dtype=float), gamma[None, :]])  # (K, z_dim)

    # Companion matrix F (K*p_var, K*p_var) and stacked intercept tilde_c
    Kp = K * p_var
    F = np.zeros((Kp, Kp), dtype=float)
    F[:K, :] = np.hstack(A_list)
    if p_var > 1:
        F[K:, :-K] = np.eye(K * (p_var - 1), dtype=float)
    tilde_c = np.zeros(Kp, dtype=float)
    tilde_c[:K] = c

    # Precompute base Minnesota diagonal Omega_0 (shared across horizons)
    # Column order of LP design matrix X_h:
    # [const, x_t, (x_{t-1}, y_{t-1}, w_{t-1}), ..., (x_{t-p}, y_{t-p}, w_{t-p}), w_t]
    sx = ar_sigmas[x_idx]
    sy = ar_sigmas[y_idx]
    sw = ar_sigmas[:m_controls]
    omega_diag_list: list[float] = [_INTERCEPT_PRIOR_STD ** 2, 1.0 / (sx ** 2)]
    for lag in range(1, lp_lags + 1):
        decay = float(lag ** 2)
        omega_diag_list.append(1.0 / (sx ** 2 * decay))
        omega_diag_list.append(1.0 / (sy ** 2 * decay))
        for j in range(m_controls):
            omega_diag_list.append(1.0 / (sw[j] ** 2 * decay))
    for j in range(m_controls):
        omega_diag_list.append(1.0 / (sw[j] ** 2))
    omega0_diag = np.asarray(omega_diag_list, dtype=float)

    # Iterate companion forward up to max(horizons)
    h_max = max(horizons)
    horizon_set = set(horizons)
    F_pow = np.eye(Kp, dtype=float)
    sum_c = tilde_c.copy()
    cum_fev = 0.0
    A_top_z = F[:z_dim, :]  # S_z J F: rows of F corresponding to z_t = [w_t, x_t]
    c_z = c[:z_dim]

    out: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    k_lp = len(omega0_diag)

    for step in range(h_max + 1):
        Phi_h = F_pow[:K, :K]
        F_pow_next = F_pow @ F

        if step in horizon_set:
            mu_h = float(sum_c[y_idx])
            M_h = F_pow_next[y_idx, :]  # (K*p_var,)
            phi_h = Phi_h[y_idx, :] @ H0  # (z_dim,) = [w_t coefs, x_t coef]

            alpha_h = mu_h - float(np.dot(phi_h, c_z))
            lag_coefs = M_h - phi_h @ A_top_z  # (K*p_var,)

            b0 = np.zeros(k_lp, dtype=float)
            b0[0] = alpha_h if lp_lags >= 1 else (alpha_h - var_fit.y_mean)
            b0[1] = float(phi_h[m_controls])  # shock x_t coefficient (exact VAR IRF)

            pos = 2
            for lag in range(1, lp_lags + 1):
                if lag <= p_var:
                    blk = lag_coefs[(lag - 1) * K : lag * K]
                    b0[pos] = float(blk[x_idx])
                    b0[pos + 1] = float(blk[y_idx]) - (1.0 if lag == 1 else 0.0)
                    for j in range(m_controls):
                        b0[pos + 2 + j] = float(blk[j])
                else:
                    if lag == 1:
                        b0[pos + 1] = -1.0
                pos += 2 + m_controls
            for j in range(m_controls):
                b0[pos + j] = float(phi_h[j])

            phi_hyy = float(Phi_h[y_idx, y_idx])
            fev_h = (phi_hyy ** 2) * sigma0_cond_var + cum_fev
            fev_h = max(fev_h, scale_floor)
            s0_h = (_PRIOR_NU0 - 2.0) * fev_h
            out[step] = (b0, omega0_diag.copy(), s0_h)

        # Advance companion powers and forecast-error variance accumulator
        row_y = Phi_h[y_idx, :]
        cum_fev += max(0.0, float(row_y @ Sigma @ row_y))
        F_pow = F_pow_next
        sum_c = tilde_c + F @ sum_c

    return out


# ---------------------------------------------------------------------------
# Conjugate Normal-Inverse-Gamma posterior and log marginal likelihood
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _HorizonPrecomp:
    """Horizon-specific sufficient statistics independent of ``lambda``."""

    Y: np.ndarray
    X: np.ndarray
    G: np.ndarray          # X'X
    XtY: np.ndarray        # X'Y
    b_ols: np.ndarray
    s_ols: float
    b0: np.ndarray
    omega0_diag: np.ndarray
    omega0_inv_diag: np.ndarray
    L_omega: np.ndarray    # sqrt(omega0_diag)
    logdet_omega0: float
    Gt_tilde: np.ndarray   # L_omega' G L_omega
    g0: np.ndarray         # L_omega' X' (Y - X b0)
    s0: float
    nu0: float
    T_h: int
    k: int


def _prepare_horizon_precomp(
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    omega0_diag: np.ndarray,
    s0: float,
    nu0: float,
) -> _HorizonPrecomp:
    T_h, k = X.shape
    G = X.T @ X
    G = 0.5 * (G + G.T)
    XtY = X.T @ Y
    b_ols = scaled_lstsq(X, Y)
    u_ols = Y - X @ b_ols
    s_ols = max(0.0, float(np.dot(u_ols, u_ols)))

    L_omega = np.sqrt(omega0_diag)
    omega0_inv_diag = 1.0 / omega0_diag
    logdet_omega0 = float(np.sum(np.log(omega0_diag)))
    Gt_tilde = (L_omega[:, None] * G) * L_omega[None, :]
    Gt_tilde = 0.5 * (Gt_tilde + Gt_tilde.T)
    r0 = Y - X @ b0
    g0 = L_omega * (X.T @ r0)

    return _HorizonPrecomp(
        Y=Y,
        X=X,
        G=G,
        XtY=XtY,
        b_ols=b_ols,
        s_ols=s_ols,
        b0=b0,
        omega0_diag=omega0_diag,
        omega0_inv_diag=omega0_inv_diag,
        L_omega=L_omega,
        logdet_omega0=logdet_omega0,
        Gt_tilde=Gt_tilde,
        g0=g0,
        s0=float(s0),
        nu0=float(nu0),
        T_h=T_h,
        k=k,
    )


def _eval_nig_from_precomp(
    pre: _HorizonPrecomp,
    lam: float,
    *,
    need_posterior: bool = False,
) -> tuple[float, np.ndarray | None, np.ndarray | None, float]:
    """Evaluate closed-form NIG log marginal likelihood (and optionally posterior).

    Uses dual-branch Cholesky factorization to remain exact across the entire
    range from ``lam = 0`` (pure prior) through ``lam = 1e10`` (diffuse OLS):
    - When ``gamma * max(diag(Gt_tilde)) <= 1.0``: factors ``I_k + gamma * Gt_tilde``
      (well-conditioned SPD with eigenvalues >= 1, no inversion of ``lambda^2``).
    - Otherwise: factors the posterior precision ``gamma^{-1} Omega_0^{-1} + X'X``.
    """
    T_h = pre.T_h
    k = pre.k
    nu0 = pre.nu0
    s0 = pre.s0
    nu_post = nu0 + float(T_h)
    const_term = (
        float(gammaln(0.5 * nu_post) - gammaln(0.5 * nu0))
        - 0.5 * T_h * float(np.log(np.pi))
        + 0.5 * nu0 * float(np.log(s0))
    )

    if lam == 0.0:
        r0 = pre.Y - pre.X @ pre.b0
        quad = float(np.dot(r0, r0))
        s_post = s0 + quad
        log_ml = const_term - 0.5 * nu_post * float(np.log(s_post))
        if not need_posterior:
            return log_ml, None, None, s_post
        return log_ml, pre.b0.copy(), np.zeros((k, k), dtype=float), s_post

    gamma = lam * lam
    max_diag = float(np.max(np.diag(pre.Gt_tilde))) if k > 0 else 0.0
    tau = gamma * max_diag

    V_post: np.ndarray | None = None
    if tau <= 1.0:
        A = np.eye(k, dtype=float) + gamma * pre.Gt_tilde
        L_A = np.linalg.cholesky(A)
        logdet_M = 2.0 * float(np.sum(np.log(np.diag(L_A))))
        tmp = np.linalg.solve(L_A, pre.g0)
        v = np.linalg.solve(L_A.T, tmp)
        b_post = pre.b0 + gamma * (pre.L_omega * v)
        prior_pen = gamma * float(np.dot(v, v))
        if need_posterior:
            L_A_inv = np.linalg.solve(L_A, np.eye(k, dtype=float))
            A_inv = L_A_inv.T @ L_A_inv
            v_mat = gamma * (pre.L_omega[:, None] * A_inv) * pre.L_omega[None, :]
            V_post = 0.5 * (v_mat + v_mat.T)
    else:
        # Large-tau regime: direct posterior precision P = gamma^{-1} Omega_0^{-1} + X'X,
        # factored with a unit diagonal so that the units of the regressors do not matter.
        inv_gamma = 1.0 / gamma
        P_diag_prior = inv_gamma * pre.omega0_inv_diag
        P = pre.G.copy()
        P.flat[:: k + 1] += P_diag_prior
        size = np.sqrt(np.diag(P))
        P /= np.outer(size, size)
        try:
            L_P = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            P_reg = P.copy()
            P_reg.flat[:: k + 1] += 1e-15
            L_P = np.linalg.cholesky(P_reg)

        logdet_P = 2.0 * float(np.sum(np.log(np.diag(L_P)) + np.log(size)))
        logdet_M = k * float(np.log(gamma)) + pre.logdet_omega0 + logdet_P

        rhs = P_diag_prior * pre.b0 + pre.XtY
        tmp = np.linalg.solve(L_P, rhs / size)
        b_post = np.linalg.solve(L_P.T, tmp) / size
        diff_pri = b_post - pre.b0
        prior_pen = max(0.0, float(np.dot(diff_pri * P_diag_prior, diff_pri)))
        if need_posterior:
            L_P_inv = np.linalg.solve(L_P, np.eye(k, dtype=float))
            v_mat = (L_P_inv.T @ L_P_inv) / np.outer(size, size)
            V_post = 0.5 * (v_mat + v_mat.T)

    diff_ols = b_post - pre.b_ols
    sse_post = pre.s_ols + max(0.0, float(diff_ols @ pre.G @ diff_ols))
    s_post = s0 + sse_post + prior_pen
    log_ml = const_term - 0.5 * logdet_M - 0.5 * nu_post * float(np.log(s_post))
    return log_ml, (b_post if need_posterior else None), V_post, s_post


def _nig_conjugate_update(
    Y: np.ndarray,
    X: np.ndarray,
    b0: np.ndarray,
    omega0: np.ndarray,
    s0: float,
    nu0: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Closed-form conjugate NIG posterior and log marginal likelihood.

    Supports both diagonal (1-D vector) and general symmetric positive-definite
    (2-D matrix) prior base covariances ``omega0``.  Returns
    ``(b_post, V_post, s_post, nu_post, log_ml)``.
    """
    Y_arr = np.asarray(Y, dtype=float).ravel()
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    b0_arr = np.asarray(b0, dtype=float).ravel()
    om_arr = np.asarray(omega0, dtype=float)
    if om_arr.ndim == 1:
        pre = _prepare_horizon_precomp(Y_arr, X_arr, b0_arr, om_arr, s0, nu0)
        log_ml, b_post, V_post, s_post = _eval_nig_from_precomp(pre, float(lam), need_posterior=True)
        assert b_post is not None and V_post is not None
        return b_post, V_post, s_post, float(nu0) + len(Y_arr), log_ml

    # General 2-D SPD omega0: whiten X via Cholesky factor L_om (omega0 = L_om @ L_om.T)
    L_om = np.linalg.cholesky(0.5 * (om_arr + om_arr.T))
    X_w = X_arr @ L_om
    L_om_inv = np.linalg.solve(L_om, np.eye(L_om.shape[0], dtype=float))
    b0_w = L_om_inv @ b0_arr
    pre = _prepare_horizon_precomp(
        Y_arr, X_w, b0_w, np.ones(X_arr.shape[1], dtype=float), s0, nu0
    )
    log_ml, b_post_w, V_post_w, s_post = _eval_nig_from_precomp(pre, float(lam), need_posterior=True)
    assert b_post_w is not None and V_post_w is not None
    b_post = L_om @ b_post_w
    V_post = L_om @ V_post_w @ L_om.T
    V_post = 0.5 * (V_post + V_post.T)
    return b_post, V_post, s_post, float(nu0) + len(Y_arr), log_ml


def _hyperprior_gamma_params(h: int) -> tuple[float, float]:
    """Shape and scale of the Gamma hyperprior for ``lambda_h``.

    The mode is fixed and the standard deviation follows the logistic path in
    ``h``. With mode ``m = (k - 1) s`` and variance ``v = k s^2`` the scale solves
    ``s^2 + m s - v = 0``.
    """
    sd = _HYPER_KAPPA + _HYPER_ALPHA / (1.0 + np.exp(-_HYPER_THETA * (h - _HYPER_H0)))
    scale = 0.5 * (-_HYPER_MODE + np.sqrt(_HYPER_MODE ** 2 + 4.0 * sd ** 2))
    return float(1.0 + _HYPER_MODE / scale), float(scale)


def _hac_posterior_scale(resid: np.ndarray, pos: np.ndarray, h: int, s_post: float) -> float:
    """Posterior scale plus the Bartlett-weighted residual autocovariances.

    Ferreira, Miranda-Agrippino and Ricco, eq. (17). Horizon ``h`` here conditions
    on information dated ``t-1``, so the residual is MA(``h``) and the window
    covers lags ``1..h`` with weights ``1 - j / (h + 1)``. ``pos`` holds the row of
    each residual in the estimation sample: rows lost to missing values enter as
    zeros, so that a lag is always ``j`` periods.
    """
    if h == 0 or resid.size == 0:
        return s_post
    u = np.zeros(int(pos[-1] - pos[0]) + 1, dtype=float)
    u[pos - pos[0]] = resid
    extra = 0.0
    for j in range(1, min(h, len(u) - 1) + 1):
        extra += 2.0 * (1.0 - j / (h + 1.0)) * float(u[j:] @ u[:-j])
    # Positive: Bartlett weights give extra >= -SSE, and s_post - SSE >= s0 > 0.
    return s_post + extra


def _optimize_lambda_ml(
    pre: _HorizonPrecomp,
    u_grid: np.ndarray,
    hyper: tuple[float, float] | None = None,
) -> tuple[float, np.ndarray]:
    """Maximize the log marginal likelihood over ``u = log10(lambda)`` via grid + refine.

    With ``hyper = (shape, scale)`` the objective adds the log Gamma hyperprior of
    ``lambda``. The returned grid holds the log marginal likelihood alone.
    """
    def _log_hyper(lam: float) -> float:
        if hyper is None:
            return 0.0
        shape, scale = hyper
        return (shape - 1.0) * float(np.log(lam)) - lam / scale

    grid_vals = np.empty(len(u_grid), dtype=float)
    objective = np.empty(len(u_grid), dtype=float)
    for i, u in enumerate(u_grid):
        lam_u = 10.0 ** float(u)
        ml, _, _, _ = _eval_nig_from_precomp(pre, lam_u, need_posterior=False)
        grid_vals[i] = ml
        objective[i] = ml + _log_hyper(lam_u)

    best_idx = int(np.argmax(objective))
    best_u = float(u_grid[best_idx])
    best_ml = float(objective[best_idx])

    u_lo = float(u_grid[max(0, best_idx - 1)])
    u_hi = float(u_grid[min(len(u_grid) - 1, best_idx + 1)])
    if u_hi > u_lo:
        def _neg_ml(u_val: float) -> float:
            lam_u = 10.0 ** float(u_val)
            ml_val, _, _, _ = _eval_nig_from_precomp(pre, lam_u, need_posterior=False)
            return -(ml_val + _log_hyper(lam_u))

        opt = minimize_scalar(
            _neg_ml,
            bounds=(u_lo, u_hi),
            method="bounded",
            options={"xatol": 1e-6},
        )
        cand_u = float(opt.x)
        cand_ml = -float(opt.fun)
        if np.isfinite(cand_ml) and cand_ml > best_ml:
            best_u = cand_u

    return 10.0 ** best_u, grid_vals


# ---------------------------------------------------------------------------
# Public estimator
# ---------------------------------------------------------------------------
def bayesian_lp(
    y: pd.Series | np.ndarray | Sequence[float] | pd.DataFrame,
    shock: pd.Series | np.ndarray | Sequence[float],
    *,
    horizons: int | Iterable[int] = _DEFAULT_HORIZONS_20,
    lags: int = _DEFAULT_LAGS_4,
    controls: pd.DataFrame | pd.Series | np.ndarray | Sequence[Any] | None = None,
    prior_lambda: str | float = "ml",
    var_prior_lags: int | None = None,
    training_fraction: float | None = None,
    n_draws: int = 0,
    seed: int | np.random.Generator | None = 0,
    alpha: float = _DEFAULT_ALPHA_10,
    n_lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    allow_index_gaps: bool = False,
    hyperprior: str = "gamma",
    posterior_variance: str | None = None,
) -> BayesianLPResult:
    """Estimate Bayesian Local Projections (Ferreira, Miranda-Agrippino & Ricco 2023/2025).

    Per horizon ``h``, specifies a conjugate Normal-Inverse-Gamma prior on the
    local projection regression coefficients ``b_h`` and residual variance
    ``sigma_h^2`` centred on the coefficients implied by iterating an auxiliary
    reduced-form VAR(``var_prior_lags``) forward.  The prior tightness
    ``lambda_h`` can be fixed or chosen per horizon by maximizing the closed-form
    multivariate Student-t marginal likelihood times a Gamma hyperprior.

    The defaults follow the paper: the prior VAR is fitted on a pre-sample, the
    hyperprior keeps ``lambda_h`` away from zero, and the bands use the HAC
    posterior variance.  In 600 simulations per design of a bivariate VAR(2) with
    an observed shock, nominal 90% bands covered the true response 89% to 100% of
    the time at ``h = 0, 1, 4, 8, 12, 20`` (largest root 0.80 or 0.98, 200 or 400
    observations), except 83% at ``h = 20`` with the root of 0.98 and 200
    observations.  The bands are conservative at medium horizons.

    Parameters
    ----------
    y : array-like or pd.Series
        1-D response series :math:`y_t`.  Dated ``pd.Series`` inputs enforce
        chronological regularity (unsorted, duplicate, ``NaT``, or gapped
        ``DatetimeIndex`` / ``PeriodIndex`` raise ``ValueError``).
    shock : array-like or pd.Series
        1-D structural shock / policy variable :math:`x_t` of the same length
        and aligned index as ``y``.
    horizons : int or iterable of int, default 20
        Maximum horizon ``H`` (producing ``0..H``) or explicit iterable of
        non-negative integer horizons.
    lags : int, default 4
        Number of autoregressive lags of ``x``, ``y``, and ``controls`` included
        in the local projection design matrix.
    controls : DataFrame, Series, or array-like, optional
        Optional contemporaneous and lagged exogenous controls of shape ``(T,)``
        or ``(T, m)``.
    prior_lambda : 'ml' or float, default 'ml'
        Prior tightness hyperparameter :math:`\\lambda_h`.  ``'ml'`` selects
        :math:`\\lambda_h` independently at each horizon by maximizing the
        closed-form marginal likelihood, times the ``hyperprior``, over a
        log-spaced grid in ``[1e-4, 1e4]`` followed by bounded scalar
        refinement; a maximum on the edge of the grid raises a warning and sets
        ``status="lambda_at_grid_edge"``.  A finite non-negative float fixes
        :math:`\\lambda_h` across all horizons (``prior_lambda -> 0`` shrinks to
        the VAR-implied IRF; large ``prior_lambda`` recovers the OLS local
        projection).
    var_prior_lags : int or None, default None
        Lag order :math:`p_\\text{var} \\ge 1` of the auxiliary VAR used to
        construct the prior mean and scale.  Defaults to ``max(1, lags)``.
    training_fraction : float or None, default None
        Fraction of initial observations in ``[0.0, 1.0)`` reserved strictly as
        a pre-sample to fit the prior VAR (the remaining ``1 - training_fraction``
        rows are used for the LP likelihood).  ``None`` reserves 20% (more if the
        VAR needs it) when ``prior_lambda='ml'`` and nothing when
        ``prior_lambda`` is a number.  With ``0.0`` the VAR and the LP share the
        full sample: the prior mean then already fits the data it is confronted
        with, so ``prior_lambda='ml'`` issues a warning.
    n_draws : int, default 0
        Number of exact IID posterior draws :math:`(\\beta_h^{(m)})` stored in
        ``res.draws`` of shape ``(n_draws, len(horizons))``.  Point estimates,
        standard errors, and credible intervals always use exact closed-form
        analytical marginal Student-t formulas.
    seed : int, Generator, or None, default 0
        Random seed or NumPy ``Generator`` used when ``n_draws > 0``.
    alpha : float, default 0.10
        Two-sided posterior credible level ``1 - alpha`` (default 90% bands).
    n_lags, horizon, ci : optional
        House aliases for ``lags``, ``horizons``, and ``1 - alpha``; passing
        conflicting pairs raises ``ValueError``.
    allow_index_gaps : bool, default False
        Allow irregular gaps in dated indexes when rows were pre-filtered.
    hyperprior : 'gamma' or 'flat', default 'gamma'
        Prior density of :math:`\\lambda_h` used by ``prior_lambda='ml'``.
        ``'gamma'`` is the hyperprior of the paper (mode 0.4, standard deviation
        rising with the horizon from 0.11 to 0.5).  ``'flat'`` maximizes the
        marginal likelihood alone, which can drive :math:`\\lambda_h` to zero and
        the band width with it.
    posterior_variance : 'hac', 'nig' or None, default None
        ``'nig'`` is the conjugate posterior variance, exact when the projection
        residuals are independent.  ``'hac'`` adds their Bartlett-weighted
        autocovariances to the posterior scale, as the paper does because the
        residuals of an ``h``-step regression are serially correlated.  ``None``
        is ``'hac'`` with ``prior_lambda='ml'`` and ``'nig'`` with a fixed number.

    Notes
    -----
    Version 7.1.1 and earlier fitted the prior VAR on the estimation sample,
    without a hyperprior and with the NIG variance; the selected
    :math:`\\lambda_h` was then usually the lower edge of the grid and the bands
    had almost no width.  ``training_fraction=0.0, hyperprior="flat",
    posterior_variance="nig"`` reproduces that computation.

    Returns
    -------
    BayesianLPResult
        :class:`~puremacro.lp._results.LPResult` subclass (and
        :class:`pandas.DataFrame`) with columns
        ``['h', 'beta', 'se', 'lo', 'hi', 'lambda', 'log_ml', 'var_irf', 't']``,
        indexed by ``h``, plus ``draws``, ``lambda_h``, ``log_ml``, ``var_irf``,
        ``ols_beta``, ``prior_by_horizon``, ``status``, ``.summary()``,
        ``.to_frame()``, and ``.plot()``.
    """
    # 1. Resolve and validate parameters (fail closed)
    lags_explicit = type(lags) is not _DefaultInt
    lags_val = _validate_int_param(lags, "lags", minimum=0)
    if n_lags is not None:
        nl_val = _validate_int_param(n_lags, "n_lags", minimum=0)
        if lags_explicit and nl_val != lags_val:
            raise ValueError(
                f"bayesian_lp: received conflicting lag arguments lags={lags_val} "
                f"and n_lags={nl_val}; pass only one."
            )
        lags_val = nl_val

    horizons_list = _normalise_horizons(horizons, horizon)

    alpha_explicit = type(alpha) is not _DefaultFloat
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError(f"bayesian_lp: alpha must be a float in (0, 1); got {alpha!r}.")
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bayesian_lp: alpha must be a float in (0, 1); got {alpha!r}.") from exc
    if not np.isfinite(alpha_val) or not (0.0 < alpha_val < 1.0):
        raise ValueError(
            f"bayesian_lp: alpha must lie strictly between 0 and 1; got {alpha!r}."
        )
    if ci is not None:
        if isinstance(ci, (bool, np.bool_)):
            raise ValueError(f"bayesian_lp: ci must be a float in (0, 1); got {ci!r}.")
        ci_val = float(ci)
        if not np.isfinite(ci_val) or not (0.0 < ci_val < 1.0):
            raise ValueError(
                f"bayesian_lp: ci must be a coverage probability in (0, 1); got {ci!r}."
            )
        implied_alpha = 1.0 - ci_val
        if alpha_explicit and abs(alpha_val - implied_alpha) > 1e-12:
            raise ValueError(
                f"bayesian_lp: received conflicting confidence arguments alpha={alpha_val} "
                f"and ci={ci_val} (implies alpha={implied_alpha:.6g}); pass only one."
            )
        alpha_val = implied_alpha

    lam_mode, lam_fixed = _normalise_prior_lambda(prior_lambda)

    if var_prior_lags is None:
        p_var = max(1, lags_val)
    else:
        p_var = _validate_int_param(var_prior_lags, "var_prior_lags", minimum=1)

    if not isinstance(hyperprior, str) or hyperprior not in ("gamma", "flat"):
        raise ValueError(
            f"bayesian_lp: hyperprior must be 'gamma' or 'flat'; got {hyperprior!r}."
        )
    if posterior_variance is None:
        post_var = "hac" if lam_mode == "ml" else "nig"
    elif isinstance(posterior_variance, str) and posterior_variance in ("hac", "nig"):
        post_var = posterior_variance
    else:
        raise ValueError(
            f"bayesian_lp: posterior_variance must be 'hac', 'nig' or None; got {posterior_variance!r}."
        )

    auto_training = training_fraction is None
    if training_fraction is None:
        training_fraction = _DEFAULT_TRAINING_FRACTION if lam_mode == "ml" else 0.0
    if isinstance(training_fraction, (bool, np.bool_)):
        raise ValueError(
            f"bayesian_lp: training_fraction must be a float in [0.0, 1.0); got {training_fraction!r}."
        )
    try:
        train_frac = float(training_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bayesian_lp: training_fraction must be a float in [0.0, 1.0); got {training_fraction!r}."
        ) from exc
    if not np.isfinite(train_frac) or not (0.0 <= train_frac < 1.0):
        raise ValueError(
            f"bayesian_lp: training_fraction must lie in [0.0, 1.0); got {training_fraction!r}."
        )

    n_draws_val = _validate_int_param(n_draws, "n_draws", minimum=0)
    try:
        rng = np.random.default_rng(seed)
    except Exception as exc:
        raise ValueError(f"bayesian_lp: invalid seed {seed!r}: {exc}") from exc

    # 2. Coerce inputs and enforce chronological regularity & finiteness
    work_df, y_col, x_col, ctl_cols, y_name, x_name, ctl_display = _coerce_blp_inputs(
        y, shock, controls, allow_index_gaps=allow_index_gaps
    )
    n_total = len(work_df)
    m_controls = len(ctl_cols)

    if train_frac > 0.0:
        n_train = int(np.floor(train_frac * n_total))
        if auto_training:
            # Two observations per VAR coefficient, so that the prior mean is usable.
            n_train = max(n_train, p_var + 2 * (1 + (m_controls + 2) * p_var))
            train_frac = n_train / n_total
        if n_train >= n_total:
            raise ValueError(
                f"bayesian_lp: {n_total} observations are too few to reserve a pre-sample "
                f"of {n_train} for the prior VAR({p_var}); reduce var_prior_lags or lags, "
                "or fix prior_lambda."
            )
        if n_train <= p_var + 1:
            raise ValueError(
                f"bayesian_lp: training_fraction={train_frac} leaves only {n_train} "
                f"training observations, insufficient for var_prior_lags={p_var}."
            )
        train_df = work_df.iloc[:n_train]
        est_df = work_df.iloc[n_train:]
    else:
        n_train = 0
        train_df = work_df
        est_df = work_df
        if lam_mode == "ml":
            warnings.warn(
                "bayesian_lp: training_fraction=0.0 fits the prior VAR on the estimation "
                "sample, so prior_lambda='ml' uses the data twice and overstates how well "
                "the prior fits. Leave training_fraction unset, or reserve a pre-sample "
                "(for example training_fraction=0.2).",
                UserWarning,
                stacklevel=2,
            )

    # 3. Fit auxiliary VAR prior and iterate to obtain (b0_h, omega0_diag_h, s0_h)
    var_fit = _fit_prior_var(train_df, y_col, x_col, ctl_cols, p_var)
    y_est_var = float(np.nanvar(est_df[y_col].to_numpy(dtype=float)))
    priors = _compute_var_implied_priors(
        var_fit, horizons_list, lags_val, m_controls, y_est_var
    )

    # 4. Estimate conjugate NIG posterior per horizon on est_df (matching jorda.py layout)
    u_grid = np.linspace(_LOG10_LAMBDA_MIN, _LOG10_LAMBDA_MAX, _LOG10_LAMBDA_GRID_SIZE)
    lambda_grid = (10.0 ** u_grid) if lam_mode == "ml" else None
    H_num = len(horizons_list)

    rows: list[dict[str, Any]] = []
    lam_arr = np.empty(H_num, dtype=float)
    log_ml_arr = np.empty(H_num, dtype=float)
    var_irf_arr = np.empty(H_num, dtype=float)
    ols_beta_arr = np.empty(H_num, dtype=float)
    n_obs_arr = np.empty(H_num, dtype=int)
    n_obs_by_h: dict[int, int] = {}
    start_by_h: dict[int, str | int | None] = {}
    end_by_h: dict[int, str | int | None] = {}
    prior_by_horizon: dict[int, dict[str, Any]] = {}
    log_ml_grid = (
        np.empty((H_num, len(u_grid)), dtype=float) if lam_mode == "ml" else None
    )
    draws_arr = np.empty((n_draws_val, H_num), dtype=float) if n_draws_val > 0 else None
    edge_horizons: list[int] = []

    for i_h, h in enumerate(horizons_list):
        sub = est_df[[y_col, x_col, *ctl_cols]].copy()
        sub["__pos__"] = np.arange(len(sub), dtype=float)
        sub["__dy_h__"] = sub[y_col].shift(-h) - sub[y_col].shift(1)
        for lag in range(1, lags_val + 1):
            sub[f"__{x_col}_L{lag}__"] = sub[x_col].shift(lag)
            sub[f"__{y_col}_L{lag}__"] = sub[y_col].shift(lag)
            for c in ctl_cols:
                sub[f"__{c}_L{lag}__"] = sub[c].shift(lag)
        sub = sub.dropna()
        T_h = int(len(sub))
        n_obs_arr[i_h] = T_h
        n_obs_by_h[h] = T_h
        s_lo, s_hi = format_sample_bounds(sub.index)
        start_by_h[h] = s_lo
        end_by_h[h] = s_hi

        regressors = [np.ones(T_h, dtype=float), sub[x_col].to_numpy(dtype=float)]
        for lag in range(1, lags_val + 1):
            regressors.append(sub[f"__{x_col}_L{lag}__"].to_numpy(dtype=float))
            regressors.append(sub[f"__{y_col}_L{lag}__"].to_numpy(dtype=float))
            for c in ctl_cols:
                regressors.append(sub[f"__{c}_L{lag}__"].to_numpy(dtype=float))
        for c in ctl_cols:
            regressors.append(sub[c].to_numpy(dtype=float))

        k_lp = len(regressors)
        if T_h <= k_lp + 1:
            raise ValueError(
                f"bayesian_lp: insufficient effective observations ({T_h} at horizon {h}; "
                f"need at least {k_lp + 2} for {k_lp} regressors). "
                "Reduce horizons, lags, or training_fraction."
            )

        X_h = np.column_stack(regressors)
        Y_h = sub["__dy_h__"].to_numpy(dtype=float)

        # Fail closed on rank-deficient design matrix (e.g. constant shock or y == shock)
        try:
            scaled_inv_xtx(X_h, name="bayesian_lp")
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                f"bayesian_lp: design matrix at horizon {h} is singular or near-collinear: {exc}"
            ) from exc

        b0_h, omega0_diag_h, s0_h = priors[h]
        pre = _prepare_horizon_precomp(Y_h, X_h, b0_h, omega0_diag_h, s0_h, _PRIOR_NU0)

        if lam_mode == "ml":
            hyper_h = _hyperprior_gamma_params(h) if hyperprior == "gamma" else None
            lam_h, grid_ml_h = _optimize_lambda_ml(pre, u_grid, hyper_h)
            assert log_ml_grid is not None
            log_ml_grid[i_h, :] = grid_ml_h
            u_h = float(np.log10(lam_h))
            if u_h <= _LOG10_LAMBDA_MIN + 1e-3 or u_h >= _LOG10_LAMBDA_MAX - 1e-3:
                edge_horizons.append(h)
        else:
            assert lam_fixed is not None
            lam_h = lam_fixed

        log_ml_h, b_post_h, V_post_h, s_post_h = _eval_nig_from_precomp(
            pre, lam_h, need_posterior=True
        )
        assert b_post_h is not None and V_post_h is not None
        nu_post_h = _PRIOR_NU0 + float(T_h)

        beta_h = float(b_post_h[1])
        v11 = max(0.0, float(V_post_h[1, 1]))
        if post_var == "hac":
            s_band_h = _hac_posterior_scale(
                Y_h - X_h @ b_post_h, sub["__pos__"].to_numpy(dtype=int), h, s_post_h
            )
        else:
            s_band_h = s_post_h
        # Marginal posterior of b_h | Y_h is multivariate-t(nu_post, b_post, (s/nu_post) V_post)
        t_scale_h = float(np.sqrt((s_band_h / nu_post_h) * v11))
        se_h = float(np.sqrt((s_band_h / (nu_post_h - 2.0)) * v11))
        t_crit = float(student_t.ppf(1.0 - alpha_val / 2.0, df=nu_post_h))
        lo_h = beta_h - t_crit * t_scale_h
        hi_h = beta_h + t_crit * t_scale_h
        t_stat_h = (beta_h / se_h) if se_h > 0.0 else np.nan
        var_irf_h = float(b0_h[1])

        lam_arr[i_h] = lam_h
        log_ml_arr[i_h] = log_ml_h
        var_irf_arr[i_h] = var_irf_h
        ols_beta_arr[i_h] = float(pre.b_ols[1])

        rows.append(
            {
                "h": h,
                "beta": beta_h,
                "se": se_h,
                "lo": lo_h,
                "hi": hi_h,
                "lambda": lam_h,
                "log_ml": log_ml_h,
                "var_irf": var_irf_h,
                "t": t_stat_h,
            }
        )

        prior_by_horizon[h] = {
            "b0": b0_h.copy(),
            "omega0": np.diag(omega0_diag_h),
            "omega0_diag": omega0_diag_h.copy(),
            "s0": float(s0_h),
            "nu0": float(_PRIOR_NU0),
            "lambda_h": float(lam_h),
            "b_post": b_post_h.copy(),
            "V_post": V_post_h.copy(),
            "s_post": float(s_post_h),
            "s_band": float(s_band_h),
            "nu_post": float(nu_post_h),
            "log_ml": float(log_ml_h),
        }

        if draws_arr is not None:
            if v11 == 0.0:
                draws_arr[:, i_h] = beta_h
            else:
                sigma2_draws = s_band_h / rng.chisquare(nu_post_h, size=n_draws_val)
                z_draws = rng.standard_normal(n_draws_val)
                draws_arr[:, i_h] = beta_h + np.sqrt(sigma2_draws * v11) * z_draws

    total_log_ml = float(np.sum(log_ml_arr))
    status_val = "ok"
    if edge_horizons:
        status_val = "lambda_at_grid_edge"
        warnings.warn(
            f"bayesian_lp: the marginal likelihood has no interior maximum at horizon(s) "
            f"{edge_horizons}: lambda_h stopped at the edge of [1e-4, 1e4]. At the lower "
            "edge the band collapses onto the VAR response and does not measure "
            "uncertainty. Use hyperprior='gamma' with a pre-sample, or fix prior_lambda.",
            UserWarning,
            stacklevel=2,
        )

    res = BayesianLPResult(rows)
    res.index = res["h"]
    res.y_name = y_name
    res.x_name = x_name
    res.method = "BLP"
    res.ci_level = 1.0 - alpha_val

    meta: dict[str, Any] = {
        "status": status_val,
        "prior_lambda": "ml" if lam_mode == "ml" else float(lam_arr[0]),
        "lambda_h": lam_arr,
        "log_ml": total_log_ml,
        "log_ml_by_horizon": log_ml_arr,
        "var_irf": var_irf_arr,
        "ols_beta": ols_beta_arr,
        "var_prior_lags": int(p_var),
        "lags": int(lags_val),
        "training_fraction": float(train_frac),
        "n_train": int(n_train),
        "hyperprior": hyperprior if lam_mode == "ml" else None,
        "posterior_variance": post_var,
        "n_obs": n_obs_arr,
        "alpha": float(alpha_val),
        "n_draws": int(n_draws_val),
        "draws": draws_arr,
        "lambda_grid": lambda_grid,
        "log_ml_grid": log_ml_grid,
        "var_coefs": {
            "c": var_fit.c,
            "A_list": var_fit.A_list,
            "Sigma": var_fit.Sigma,
            "p": int(p_var),
        },
        "prior_by_horizon": prior_by_horizon,
    }
    for key, val in meta.items():
        object.__setattr__(res, key, val)

    res._set_specification(
        {
            "estimator": "bayesian_lp",
            "method": "BLP",
            "y_name": y_name,
            "x_name": x_name,
            "controls": list(ctl_display),
            "n_lags": int(lags_val),
            "lags": int(lags_val),
            "horizons": list(horizons_list),
            "estimand": "diff_from_t_minus_1",
            "outcome_formula": "y_{t+h} - y_{t-1}",
            "cov_type": "bayesian_posterior",
            "cov_summary": (
                "Student-t marginal posterior, HAC scale"
                if post_var == "hac"
                else "Student-t NIG marginal posterior"
            ),
            "posterior_variance": post_var,
            "hyperprior": hyperprior if lam_mode == "ml" else None,
            "prior_lambda": "ml" if lam_mode == "ml" else float(lam_arr[0]),
            "var_prior_lags": int(p_var),
            "training_fraction": float(train_frac),
            "n_train": int(n_train),
            "n_draws": int(n_draws_val),
            "alpha": float(alpha_val),
            "ci_level": float(1.0 - alpha_val),
            "interval_method": "student_t_marginal_posterior",
            "index_type": type(work_df.index).__name__,
            "allow_index_gaps": bool(allow_index_gaps),
            "n_obs_by_horizon": n_obs_by_h,
            "sample_start_by_horizon": start_by_h,
            "sample_end_by_horizon": end_by_h,
            "status": status_val,
        }
    )
    return res


__all__ = ["bayesian_lp", "BayesianLPResult"]
