"""Linear Gaussian state-space: Kalman filter, RTS / disturbance smoother,
log-likelihood, simulation smoother (Durbin-Koopman 2002).

State-space form
----------------
    alpha_{t+1} = T_mat @ alpha_t + c + R_mat @ eta_t,   eta_t ~ N(0, Q)
    y_t         = Z_mat @ alpha_t + d + eps_t,           eps_t ~ N(0, H)

System matrices are **time-invariant** 2-D arrays: ``T`` (m, m),
``Z`` (n, m), ``R`` (m, r), ``Q`` (r, r), ``H`` (n, n), plus the
intercepts ``c`` (m,) and ``d`` (n,). Time-varying (3-D, ``(T, ...)``)
system matrices are not supported; :class:`StateSpaceModel` raises a
``ValueError`` when given one. Missing observations are encoded as
``np.nan`` in y; the filter drops the corresponding rows of Z, H, d for
that period.

This module is the foundation for: Stock-Watson dynamic factor models,
unobserved-components / Beveridge-Nelson / Watson UC, nowcasting
(Giannone-Reichlin-Small), and linearised DSGE likelihoods.

References
----------
Durbin, J. and Koopman, S. J. (2012). *Time Series Analysis by State
Space Methods*, 2nd ed., Oxford University Press. The recursions
follow chapters 4 (filter) and 4.5 (disturbance smoother); the diffuse
phase follows §5.2-5.3 (exact initial filtering and smoothing).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np

from ._linalg import safe_cholesky


# ---------------------------------------------------------------------------
# System container
# ---------------------------------------------------------------------------
@dataclass
class StateSpaceModel:
    """Time-invariant linear Gaussian state-space.

    Attributes
    ----------
    T : (m, m) ndarray
        State transition.
    Z : (n, m) ndarray
        Observation loading.
    R : (m, r) ndarray, optional
        Selection matrix for the state shock (default = identity m).
    Q : (r, r) ndarray
        State-shock covariance.
    H : (n, n) ndarray
        Measurement-error covariance (set to small ridge for non-noisy y).
    c : (m,) ndarray, optional
        State intercept.
    d : (n,) ndarray, optional
        Measurement intercept.
    """
    T: np.ndarray
    Z: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None
    d: Optional[np.ndarray] = None

    def __post_init__(self):
        self.T = np.asarray(self.T, dtype=float)
        self.Z = np.asarray(self.Z, dtype=float)
        self.Q = np.asarray(self.Q, dtype=float)
        self.H = np.asarray(self.H, dtype=float)
        for name, mat in (("T", self.T), ("Z", self.Z), ("Q", self.Q), ("H", self.H)):
            if mat.ndim != 2:
                raise ValueError(
                    f"StateSpaceModel.{name} must be a 2-D (time-invariant) array; "
                    f"got shape {mat.shape}. Time-varying (T, ...) system matrices "
                    "are not supported."
                )
        m = self.T.shape[0]
        n = self.Z.shape[0]
        if self.T.shape != (m, m):
            raise ValueError(f"StateSpaceModel.T must be square (m, m); got {self.T.shape}")
        if self.Z.shape[1] != m:
            raise ValueError(f"StateSpaceModel.Z must be (n, m) with m = {m}; got {self.Z.shape}")
        if self.H.shape != (n, n):
            raise ValueError(f"StateSpaceModel.H must be (n, n) with n = {n}; got {self.H.shape}")
        if self.R is None:
            self.R = np.eye(m)
        else:
            self.R = np.asarray(self.R, dtype=float)
            if self.R.ndim != 2 or self.R.shape[0] != m:
                raise ValueError(f"StateSpaceModel.R must be (m, r) with m = {m}; got {self.R.shape}")
        r = self.R.shape[1]
        if self.Q.shape != (r, r):
            raise ValueError(f"StateSpaceModel.Q must be (r, r) with r = {r}; got {self.Q.shape}")
        if self.c is None:
            self.c = np.zeros(m)
        else:
            self.c = np.asarray(self.c, dtype=float).reshape(-1)
            if self.c.shape != (m,):
                raise ValueError(f"StateSpaceModel.c must be (m,) with m = {m}; got {self.c.shape}")
        if self.d is None:
            self.d = np.zeros(n)
        else:
            self.d = np.asarray(self.d, dtype=float).reshape(-1)
            if self.d.shape != (n,):
                raise ValueError(f"StateSpaceModel.d must be (n,) with n = {n}; got {self.d.shape}")

    def filter(self, y: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        """Run Kalman filter on observed series y."""
        return kalman_filter(y, self, **kwargs)

    def smooth(self, y: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        """Run Kalman RTS smoother on observed series y."""
        return kalman_smoother(y, self, **kwargs)



# The diffuse part of the state covariance, P_inf, is carried as
# A_inf A_inf' with A_inf (m, q), one column per diffuse direction not yet
# pinned down by data. A diffuse update removes one column exactly, so no
# rounding residual is left in a resolved direction, and the diffuse phase
# ends when no column is left.
#
# Cut-off on F_inf = |A'z|^2 relative to its rounding bound (|A|'|z|)^2:
# A'z can cancel to rounding level only relative to |A|'|z|, so below
# sqrt(eps) of that bound z carries no diffuse information.
_DIFFUSE_TOL = float(np.finfo(float).eps)


def _propagate_A_inf(Tm: np.ndarray, A_inf: np.ndarray) -> np.ndarray:
    """T P_inf T' in factored form, dropping the directions T annihilates.

    Rounding in ``T A`` is bounded entrywise by a multiple of eps ``|T| |A|``.
    Each state (row) is scaled by its bound before the numerical-rank test
    of ``np.linalg.matrix_rank``. A direction that T only shrinks, however
    far below the others, then keeps unit size and stays diffuse, while one
    that T annihilates (exactly or by cancellation) is left at rounding
    level and dropped. The test does not depend on the states' units."""
    A_next = Tm @ A_inf
    q = A_next.shape[1]
    if q == 0:
        return A_next
    row_bound = (np.abs(Tm) @ np.abs(A_inf)).max(axis=1)
    live = row_bound > 0.0           # a zero bound means an exactly zero row
    scaled = A_next[live] / row_bound[live, None]
    if scaled.shape[0] == 0:
        return A_next[:, :0]
    _, sv, Vt = np.linalg.svd(scaled, full_matrices=False)
    keep = sv > sv[0] * max(scaled.shape) * np.finfo(float).eps
    if keep.sum() == q:
        return A_next
    return A_next @ Vt[keep].T


class _UnivariateStep(NamedTuple):
    """One observation of the diffuse-phase pass, as the exact initial
    smoother reads it back. ``z`` and ``v`` are those of the observation
    after the rotation onto the eigenvectors of H."""
    z: np.ndarray
    v: float
    F_star: float
    M_star: np.ndarray                  # P_* z
    F_inf: float = 0.0                  # z' P_inf z
    M_inf: Optional[np.ndarray] = None  # P_inf z; None for a non-diffuse step


def _next_observation(
    Z_u: np.ndarray,
    h_diag: np.ndarray,
    remaining: list,
    P_curr: np.ndarray,
    A_curr: np.ndarray,
) -> Optional[int]:
    """The observation of the period to process next, or None when no
    remaining one carries diffuse information.

    The order does not change the exact result, but a diffuse step that
    barely loads the direction it resolves leaves a large ``P_*`` for the
    next observation to cancel, and the smoother's expansion in 1/kappa then
    cancels terms of order 1/F_inf^2. Among the remaining observations that
    carry diffuse information (the cut-off of :func:`_kalman_diffuse_update`),
    take the one with the largest ``F_inf / F_*``, a ratio free of the units
    of y, of the states and of the scale of ``A``; ties go to the earlier
    one."""
    if A_curr.shape[1] == 0:
        return None
    Z_r = Z_u[remaining]
    W = Z_r @ A_curr                          # rows (A'z_k)'
    F_inf = np.einsum("ij,ij->i", W, W)
    B = np.abs(Z_r) @ np.abs(A_curr)
    diffuse = F_inf > _DIFFUSE_TOL * np.einsum("ij,ij->i", B, B)
    if not diffuse.any():
        return None
    F_star = np.einsum("ij,jk,ik->i", Z_r, P_curr, Z_r) + h_diag[remaining]
    score = np.full(len(remaining), -1.0)
    pos = diffuse & (F_star > 0.0)
    score[pos] = F_inf[pos] / F_star[pos]
    score[diffuse & ~pos] = np.inf
    return remaining[int(np.argmax(score))]


def _kalman_diffuse_update(
    a_t: np.ndarray,
    P_t: np.ndarray,
    A_inf: np.ndarray,
    y_t: np.ndarray,
    obs: np.ndarray,
    Z_t: np.ndarray,
    d_t: np.ndarray,
    H_t: np.ndarray,
    Tm: np.ndarray,
    c: np.ndarray,
    RQR: np.ndarray,
    n: int,
    log2pi: float,
    P_size: np.ndarray,
    steps: Optional[list] = None,
    singular_steps: Optional[list] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """One period of the exact-diffuse filter. If ``steps`` is a list, a
    :class:`_UnivariateStep` is appended to it for each observation. The
    (rotated) observations whose innovation variance is zero up to rounding are
    appended to ``singular_steps``. ``P_size`` is as in :func:`_observation_size`."""
    n_obs = Z_t.shape[0]
    a_curr = a_t.copy()
    P_curr = P_t.copy()
    A_curr = A_inf.copy()
    ll_t = 0.0
    # Observations are processed one at a time (Durbin-Koopman 2012, §6.4),
    # which needs uncorrelated measurement errors: rotate the period onto
    # the eigenvectors of H_t. The rotation is orthogonal, so the
    # likelihood needs no Jacobian term.
    y_dm = y_t[obs] - d_t
    if np.count_nonzero(H_t - np.diag(np.diag(H_t))):
        h_diag, U = np.linalg.eigh(H_t)
        h_diag = np.maximum(h_diag, 0.0)
        Z_u, y_u = U.T @ Z_t, U.T @ y_dm
    else:
        h_diag, Z_u, y_u = np.diag(H_t), Z_t, y_dm
    # The rotated errors are independent, so the observations may be taken
    # in any order; see _next_observation for the one used.
    remaining = list(range(n_obs))
    while remaining:
        k_next = _next_observation(Z_u, h_diag, remaining, P_curr, A_curr)
        if k_next is None:
            # Standard steps leave A unchanged, so no later observation of
            # the period can carry diffuse information: take the rest in the
            # given order without rescoring.
            batch, remaining = remaining, []
        else:
            remaining.remove(k_next)
            batch = [k_next]
        for k in batch:
            z_k = Z_u[k]                          # (m,)
            v_k = float(y_u[k] - z_k @ a_curr)
            w_k = A_curr.T @ z_k                  # (q,)
            F_inf_k = float(w_k @ w_k)
            F_star_k = float(z_k @ P_curr @ z_k + h_diag[k])
            M_star = P_curr @ z_k                 # (m,)
            bound = np.abs(A_curr).T @ np.abs(z_k)
            if F_inf_k > _DIFFUSE_TOL * float(bound @ bound):
                # Diffuse update (Koopman-Durbin eq. 5.18):
                # P_* <- P_* + F_* K0 K0' - K0 M_*' - M_* K0'.
                M_inf = A_curr @ w_k              # (m,)
                if steps is not None:
                    steps.append(_UnivariateStep(z_k, v_k, F_star_k, M_star, F_inf_k, M_inf))
                K0 = M_inf / F_inf_k
                a_curr = a_curr + K0 * v_k
                P_curr = P_curr + F_star_k * np.outer(K0, K0) \
                          - np.outer(K0, M_star) \
                          - np.outer(M_star, K0)
                # P_inf - M_inf M_inf' / F_inf = A (I - w w' / w'w) A': keep
                # the orthogonal complement of w in the factor's column space.
                Q_w, _ = np.linalg.qr(w_k[:, None], mode="complete")
                A_curr = A_curr @ Q_w[:, 1:]
                ll_t += -0.5 * (log2pi + np.log(F_inf_k))
            else:
                if _variance_at_rounding_level(F_star_k, z_k, P_t, float(h_diag[k])):
                    if singular_steps is not None:
                        singular_steps.append(k)
                    F_star_k = max(F_star_k, _SINGULAR_F_FLOOR * float(_observation_size(
                        z_k[None], h_diag[k:k + 1], np.maximum(P_size, np.diag(P_curr)))[0]))
                if steps is not None:
                    steps.append(_UnivariateStep(z_k, v_k, F_star_k, M_star))
                K = M_star / F_star_k
                a_curr = a_curr + K * v_k
                P_curr = P_curr - np.outer(K, M_star)
                ll_t += -0.5 * (log2pi + np.log(F_star_k)
                                 + v_k * v_k / F_star_k)
    a_filt_t = a_curr
    P_filt_t = P_curr
    a_pred_next = Tm @ a_curr + c
    P_pred_next = Tm @ P_curr @ Tm.T + RQR
    A_inf_next = _propagate_A_inf(Tm, A_curr)

    innov_t = np.full(n, np.nan)
    innov_t[obs] = y_t[obs] - Z_t @ a_t - d_t

    return a_filt_t, P_filt_t, a_pred_next, P_pred_next, A_inf_next, ll_t, innov_t


def _variance_at_rounding_level(
    variance: float, z: np.ndarray, P: np.ndarray, h: float,
) -> bool:
    """Whether a conditional innovation variance is zero up to rounding.

    ``variance`` is what is left of ``z' P z + h`` after the other observations of the
    period are known. Rounding in it is bounded by a multiple of eps ``|z|' |P| |z| + h``.
    """
    bound = float(np.abs(z) @ np.abs(P) @ np.abs(z)) + abs(h)
    return bool(variance <= 10.0 * len(z) * np.finfo(float).eps * bound)


#: Variance given to the directions in which an innovation covariance is singular, relative
#: to the size of the terms it is computed from: above rounding, and otherwise arbitrary.
#: Data that contradict the singular relation lose about eps / floor of the disagreement.
_SINGULAR_F_FLOOR = 1e-11


def _observation_size(Z: np.ndarray, h: np.ndarray, P_size: np.ndarray) -> np.ndarray:
    """Size of the terms each variance ``z' P z + h`` is computed from.

    ``P_size`` is the diagonal of the state covariance before the update that may have
    cancelled it: a state known exactly has a variance that is rounding in those terms, not
    zero. One for an observation with no variance at all.
    """
    size = (np.abs(Z) @ np.sqrt(np.maximum(P_size, 0.0))) ** 2 + np.abs(h)
    return np.where(size > 0.0, size, 1.0)


def _innovation_factor(
    F: np.ndarray, Z: np.ndarray, P: np.ndarray, H: np.ndarray, P_size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """``(F, Cholesky factor, singular)`` of an innovation covariance ``F = Z P Z' + H``.

    A singular ``F`` is returned with its null directions given a small variance and the
    others left alone, all relative to the size of each series (:func:`_observation_size`).
    A ridge ``1e-10 I`` would depend on the units of the data: material measurement error
    for series in small units, below rounding for series in large ones.
    """
    try:
        chol = np.linalg.cholesky(F)
        # A squared pivot is the variance of an observation given the ones before it in
        # the period. Cholesky can succeed on an exactly singular F by rounding alone.
        pivots = chol.diagonal() ** 2
        small = np.flatnonzero(pivots < 1e-9 * F.diagonal())
        if not any(_variance_at_rounding_level(float(pivots[k]), Z[k], P, float(H[k, k]))
                   for k in small):
            return F, chol, False
    except np.linalg.LinAlgError:
        pass
    root = np.sqrt(_observation_size(Z, np.diag(H), np.maximum(P_size, np.diag(P))))
    units = np.outer(root, root)
    w, V = np.linalg.eigh(0.5 * (F + F.T) / units)
    if not w[0] > -1e-9:
        # Indefinite, or not finite: raises, naming the smallest eigenvalue.
        return F, safe_cholesky(F, name="kalman filter F"), True
    F = (V * np.maximum(w, _SINGULAR_F_FLOOR)) @ V.T * units
    F = 0.5 * (F + F.T)
    return F, np.linalg.cholesky(F), True


def _covariance_rank(cov: np.ndarray) -> int:
    """Rank of a covariance matrix with every series in units of its own standard deviation.

    A series in millions does not hide one in fractions, as the rank of ``cov`` itself does.
    """
    size = np.sqrt(np.maximum(np.diag(cov), 0.0))
    size[size == 0.0] = 1.0
    return int(np.linalg.matrix_rank(cov / np.outer(size, size)))


def _singular_innovation_message(caller: str, periods: np.ndarray, n_periods: int) -> str:
    return (
        f"{caller}: the innovation covariance F_t is singular in {len(periods)} of "
        f"{n_periods} periods (first at t = {int(periods[0])}): given the past, some "
        "observable is an exact linear combination of the others, or is known exactly. The "
        "model has no likelihood for such data. F_t was regularised to go on, so "
        "loglik is not a log-likelihood, and unless the data satisfy the exact relation the "
        "filtered and smoothed states are not meaningful either. Add measurement error (a "
        "positive definite H), add shocks, or drop observables."
    )


def _warn_singular_innovations(caller: str, out: dict, n_periods: int, stacklevel: int) -> None:
    """Turn the internal ``singular_periods`` entry of a filter dict into a warning."""
    periods = out.pop("singular_periods")
    if len(periods):
        warnings.warn(_singular_innovation_message(caller, periods, n_periods),
                      UserWarning, stacklevel=stacklevel + 1)


def _kalman_standard_update(
    a_t: np.ndarray,
    P_t: np.ndarray,
    y_t: np.ndarray,
    obs: np.ndarray | None,
    Z_t: np.ndarray,
    d_t: np.ndarray,
    H_t: np.ndarray,
    Tm: np.ndarray,
    c: np.ndarray,
    RQR: np.ndarray,
    n: int,
    m: int,
    log2pi: float,
    P_size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           float, bool, np.ndarray]:
    n_obs = Z_t.shape[0]
    v = (y_t - Z_t @ a_t - d_t) if obs is None else (y_t[obs] - Z_t @ a_t - d_t)
    F = Z_t @ P_t @ Z_t.T + H_t
    F, F_chol, singular = _innovation_factor(F, Z_t, P_t, H_t, P_size)
    Zt_Pt = Z_t @ P_t.T
    P_Zt = Zt_Pt.T
    F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
    F_inv_Zt = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Zt_Pt))
    K = Tm @ F_inv_Zt.T

    a_filt_t = a_t + P_Zt @ F_inv_v
    P_filt_t = P_t - P_Zt @ F_inv_Zt
    a_pred_next = Tm @ a_t + c + K @ v
    P_unconditional = Tm @ P_t @ Tm.T + RQR
    P_pred_next = P_unconditional - (Tm @ P_Zt) @ K.T

    if obs is None or n_obs == n:
        innov_full = v
        F_full = F
        K_full = K
    else:
        innov_full = np.full(n, np.nan)
        innov_full[obs] = v
        F_full = np.zeros((n, n))
        F_full[np.ix_(obs, obs)] = F
        K_full = np.zeros((m, n))
        K_full[:, obs] = K

    log_det = 2.0 * np.sum(np.log(np.diag(F_chol)))
    ll_t = -0.5 * (n_obs * log2pi + log_det + v @ F_inv_v)

    return (a_filt_t, P_filt_t, a_pred_next, P_pred_next, innov_full, F_full, K_full, ll_t,
            singular, P_unconditional.diagonal())


# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------
def kalman_filter(
    y: np.ndarray,
    model: StateSpaceModel,
    a0: Optional[np.ndarray] = None,
    P0: Optional[np.ndarray] = None,
    diffuse_scale: float = 1e6,
    diffuse_states: Optional[list] = None,
) -> dict:
    """Run the Kalman filter on y (shape (T, n)).

    NaN entries in y are treated as missing.

    Parameters
    ----------
    a0 : initial state mean. Defaults to zeros.
    P0 : initial state covariance. Defaults to ``diffuse_scale * I_m``
         (approximately diffuse). Pass ``diffuse_states=[...]`` for the
         exact-diffuse initialisation of those state indices instead.

    Returns
    -------
    dict with
        a_pred : (T+1, m) — one-step-ahead state means
        P_pred : (T+1, m, m) — one-step-ahead state covariances
        a_filt : (T, m)     — filtered state means
        P_filt : (T, m, m)  — filtered state covariances
        innov  : (T, n)     — innovations (NaN where y missing)
        F      : (T, n, n)  — innovation covariances
        K      : (T, m, n)  — Kalman gains
        loglik : float       — sum of period-by-period log-likelihoods

    Warns
    -----
    UserWarning
        If the innovation covariance ``F_t`` is singular in some period. The recursion
        continues with ``F_t`` regularised, but ``loglik`` is then not a log-likelihood:
        a model with more observables than shocks and measurement errors cannot generate
        the data.
    """
    out = _kalman_filter(y, model, a0, P0, diffuse_scale, diffuse_states)
    _warn_singular_innovations("kalman_filter", out, len(out["a_filt"]), stacklevel=2)
    return out


def _kalman_filter(
    y: np.ndarray,
    model: StateSpaceModel,
    a0: Optional[np.ndarray],
    P0: Optional[np.ndarray],
    diffuse_scale: float,
    diffuse_states: Optional[list],
    diffuse_record: Optional[list] = None,
) -> dict:
    """:func:`kalman_filter`. If ``diffuse_record`` is a list, one entry
    ``(A_inf_t, steps_t)`` is appended to it for each period of the diffuse
    phase, which is a prefix of the sample: the factor of the diffuse part
    ``A_inf_t A_inf_t'`` of the predicted covariance entering period t, and
    the period's :class:`_UnivariateStep` records (none for a fully missing
    period). Those periods store no ``F`` / ``K``."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T_obs, n = y.shape
    m = model.T.shape[0]
    Tm, Z, R, Q, H = model.T, model.Z, model.R, model.Q, model.H
    c, d = model.c, model.d
    assert R is not None, "StateSpaceModel.R must not be None after __post_init__"
    assert c is not None, "StateSpaceModel.c must not be None after __post_init__"
    assert d is not None, "StateSpaceModel.d must not be None after __post_init__"
    RQR = R @ Q @ R.T

    if a0 is None:
        a0 = np.zeros(m)
    if P0 is None:
        P0 = diffuse_scale * np.eye(m)

    # Exact-diffuse initialisation (Koopman-Durbin 2003), with the
    # observations processed one at a time while it lasts (Durbin-Koopman
    # 2012, §6.4). ``diffuse_states`` lists the indices
    # of α whose prior is diffuse (infinite variance). We carry the
    # diffuse part exactly, as P_inf = A_inf A_inf' (see _DIFFUSE_TOL);
    # once all diffuse directions are pinned down by data, A_inf has no
    # columns left and the standard recursion takes over.
    if diffuse_states is None:
        diffuse_indices = []
    else:
        diffuse_indices = list(diffuse_states)
    use_exact_diffuse = bool(diffuse_indices)
    A_inf = np.zeros((m, 0))
    if use_exact_diffuse:
        # Replace the diffuse rows/cols of P0 with finite zeros and put
        # the unit "infinity weight" into P_inf instead.
        P0 = P0.copy()
        for i in diffuse_indices:
            for j in range(m):
                P0[i, j] = 0.0
                P0[j, i] = 0.0
        A_inf = np.eye(m)[:, sorted(set(diffuse_indices))]

    a_pred = np.zeros((T_obs + 1, m))
    P_pred = np.zeros((T_obs + 1, m, m))
    a_filt = np.zeros((T_obs, m))
    P_filt = np.zeros((T_obs, m, m))
    innov = np.full((T_obs, n), np.nan)
    F_arr = np.zeros((T_obs, n, n))
    K_arr = np.zeros((T_obs, m, n))

    a_pred[0] = a0
    P_pred[0] = P0
    loglik = 0.0
    log2pi = np.log(2.0 * np.pi)
    singular_periods: list[int] = []
    # Size of the terms the diagonal of P_pred[t] was computed from (_observation_size).
    P_size = np.diag(P_pred[0])

    has_nans = bool(np.isnan(y).any())
    if not has_nans and A_inf.shape[1] == 0:
        Z_t, d_t, H_t = Z, d, H
        for t in range(T_obs):
            a_t = a_pred[t]
            P_t = P_pred[t]
            y_t = y[t]
            (
                a_filt[t],
                P_filt[t],
                a_pred[t + 1],
                P_pred[t + 1],
                innov[t],
                F_arr[t],
                K_arr[t],
                ll_t,
                singular,
                P_size,
            ) = _kalman_standard_update(
                a_t, P_t, y_t, None, Z_t, d_t, H_t, Tm, c, RQR, n, m, log2pi, P_size
            )
            loglik += ll_t
            if singular:
                singular_periods.append(t)
    else:
        for t in range(T_obs):
            a_t = a_pred[t]
            P_t = P_pred[t]
            y_t = y[t]
            obs = ~np.isnan(y_t)
            n_obs = int(obs.sum())
            if n_obs == 0:
                a_filt[t] = a_t
                P_filt[t] = P_t
                a_pred[t + 1] = Tm @ a_t + c
                P_pred[t + 1] = Tm @ P_t @ Tm.T + RQR
                P_size = np.diag(P_pred[t + 1])
                if A_inf.shape[1]:
                    if diffuse_record is not None:
                        diffuse_record.append((A_inf, []))
                    # The diffuse part moves with the state too.
                    A_inf = _propagate_A_inf(Tm, A_inf)
                continue

            Z_t = Z[obs]
            d_t = d[obs]
            H_t = H[np.ix_(obs, obs)]

            # ---- Exact-diffuse path: process this period one obs at a time ----
            if A_inf.shape[1]:
                steps: Optional[list] = None
                singular_steps: list[int] = []
                if diffuse_record is not None:
                    steps = []
                    diffuse_record.append((A_inf, steps))
                (
                    a_filt[t],
                    P_filt[t],
                    a_pred[t + 1],
                    P_pred[t + 1],
                    A_inf,
                    ll_t,
                    innov[t],
                ) = _kalman_diffuse_update(
                    a_t, P_t, A_inf, y_t, obs, Z_t, d_t, H_t, Tm, c, RQR, n, log2pi,
                    P_size, steps, singular_steps,
                )
                # A diffuse step can also enlarge the finite part.
                P_size = np.maximum(np.diag(Tm @ P_t @ Tm.T + RQR), np.diag(P_pred[t + 1]))
                loglik += ll_t
                if singular_steps:
                    singular_periods.append(t)
                # F and K stay zero here: the period has no multivariate F
                # and K. The smoother reads the univariate steps instead.
                continue

            # ---- Standard non-diffuse update ----
            (
                a_filt[t],
                P_filt[t],
                a_pred[t + 1],
                P_pred[t + 1],
                innov[t],
                F_arr[t],
                K_arr[t],
                ll_t,
                singular,
                P_size,
            ) = _kalman_standard_update(
                a_t, P_t, y_t, obs, Z_t, d_t, H_t, Tm, c, RQR, n, m, log2pi, P_size
            )
            loglik += ll_t
            if singular:
                singular_periods.append(t)

    return {
        "a_pred": a_pred,
        "P_pred": P_pred,
        "a_filt": a_filt,
        "P_filt": P_filt,
        "innov": innov,
        "F": F_arr,
        "K": K_arr,
        "loglik": float(loglik),
        "singular_periods": np.array(singular_periods, dtype=int),
    }


# ---------------------------------------------------------------------------
# Fixed-interval state smoother (state means + covariances)
# ---------------------------------------------------------------------------
def _exact_initial_smoother(
    a_pred: np.ndarray,
    P_pred: np.ndarray,
    diffuse_record: list,
    Tm: np.ndarray,
    r: np.ndarray,
    N: np.ndarray,
    a_sm: np.ndarray,
    P_sm: np.ndarray,
) -> None:
    """Fill ``a_sm[t]``, ``P_sm[t]`` for the periods of the diffuse phase with
    the exact initial smoother (Durbin and Koopman 2012, §5.3), run backwards
    over the filter's observation-by-observation steps. ``(r, N)`` are the
    standard recursion's values at the first period after the phase; the
    terms of order 1/kappa and 1/kappa^2 start at zero there.

    Each step expands ``r = r0 + r1/kappa`` and
    ``N = N0 + N1/kappa + N2/kappa^2`` for the prior covariance
    ``kappa P_inf + P_*`` as kappa -> infinity. With ``K0 = M_inf / F_inf``,
    ``K1 = (M_* - K0 F_*) / F_inf``, ``L0 = I - K0 z'`` and ``L1 = -K1 z'``:

        r0 <- L0' r0
        r1 <- z v / F_inf + L0' r1 + L1' r0
        N0 <- L0' N0 L0
        N1 <- z z' / F_inf + L0' N1 L0 + L1' N0 L0 + L0' N0 L1
        N2 <- -z z' F_* / F_inf^2 + L0' N2 L0 + L0' N1 L1 + L1' N1 L0 + L1' N0 L1

    (N2 leaves out the terms in the 1/kappa^2 part of the gain, which vanish
    between the P_inf factors of V.) A non-diffuse step (F_inf = 0) applies its ordinary gain to r0 and N0 and
    carries r1, N1, N2 through ``L = I - M_* z' / F_*``. Then
    ``a_hat = a + P_* r0 + P_inf r1`` and
    ``V = P_* - P_* N0 P_* - P_inf N1 P_* - P_* N1 P_inf - P_inf N2 P_inf``.
    """
    m = Tm.shape[0]
    eye = np.eye(m)
    r0, N0 = r, N
    r1 = np.zeros(m)
    N1 = np.zeros((m, m))
    N2 = np.zeros((m, m))
    for t in range(len(diffuse_record) - 1, -1, -1):
        A_inf_t, steps = diffuse_record[t]
        P_inf_t = A_inf_t @ A_inf_t.T
        # Back through the transition from period t to period t+1.
        r0, r1 = Tm.T @ r0, Tm.T @ r1
        N0, N1, N2 = Tm.T @ N0 @ Tm, Tm.T @ N1 @ Tm, Tm.T @ N2 @ Tm
        for st in reversed(steps):
            zz = np.outer(st.z, st.z)
            if st.M_inf is None:
                L = eye - np.outer(st.M_star / st.F_star, st.z)
                r0 = st.z * (st.v / st.F_star) + L.T @ r0
                r1 = L.T @ r1
                N0 = zz / st.F_star + L.T @ N0 @ L
                N1 = L.T @ N1 @ L
                N2 = L.T @ N2 @ L
                continue
            K0 = st.M_inf / st.F_inf
            K1 = (st.M_star - K0 * st.F_star) / st.F_inf
            L0 = eye - np.outer(K0, st.z)
            L1 = -np.outer(K1, st.z)
            N2 = (-st.F_star / st.F_inf ** 2) * zz + L0.T @ N2 @ L0 \
                + L0.T @ N1 @ L1 + L1.T @ N1 @ L0 + L1.T @ N0 @ L1
            N1 = zz / st.F_inf + L0.T @ N1 @ L0 + L1.T @ N0 @ L0 + L0.T @ N0 @ L1
            N0 = L0.T @ N0 @ L0
            r1 = st.z * (st.v / st.F_inf) + L0.T @ r1 + L1.T @ r0
            r0 = L0.T @ r0
        P_star = P_pred[t]
        a_sm[t] = a_pred[t] + P_star @ r0 + P_inf_t @ r1
        P_inf_N1_P_star = P_inf_t @ N1 @ P_star
        P_sm[t] = (P_star - P_star @ N0 @ P_star - P_inf_N1_P_star
                   - P_inf_N1_P_star.T - P_inf_t @ N2 @ P_inf_t)


def kalman_smoother(
    y: np.ndarray,
    model: StateSpaceModel,
    a0: Optional[np.ndarray] = None,
    P0: Optional[np.ndarray] = None,
    diffuse_scale: float = 1e6,
    diffuse_states: Optional[list] = None,
) -> dict:
    """Filter then smooth. Returns filter dict augmented with
    ``a_smooth`` (T, m) and ``P_smooth`` (T, m, m). Warns like
    :func:`kalman_filter` when an innovation covariance is singular.

    The smoother is the Durbin-Koopman backward recursion (Durbin and Koopman,
    *Time Series Analysis by State Space Methods*, 2nd ed., section 4.4):

        r_{t-1} = Z_t' F_t^{-1} v_t + L_t' r_t,          L_t = T - K_t Z_t
        N_{t-1} = Z_t' F_t^{-1} Z_t + L_t' N_t L_t
        a_smooth_t = a_t + P_t r_{t-1},   P_smooth_t = P_t - P_t N_{t-1} P_t

    with ``r_T = 0``, ``N_T = 0``, ``(a_t, P_t)`` the one-step predictions and
    ``Z_t``, ``F_t``, ``K_t`` restricted to the entries observed at ``t``; a
    period with nothing observed reduces to ``r_{t-1} = T' r_t``,
    ``N_{t-1} = T' N_t T``. It inverts only ``F_t``, which the filter has
    already factored, never ``P_t``.

    It replaces the Rauch-Tung-Striebel form, whose gain
    ``P_filt_t T' P_{t+1}^{-1}`` was built from ``pinv(P_{t+1})``. The two are
    algebraically identical, but whenever the state carries the structural
    innovation (DSGE models filtered on ``[x_t; u_t]``) ``P_{t+1}`` is
    rank-deficient by construction, and on a small RBC its smallest singular
    value sat at pinv's default cutoff: whether that direction was kept was
    decided by last-bit differences in the SVD, so the first smoothed period
    differed by ~1e-6 between LAPACK builds and the interior by ~1e-8.

    Periods handled by the exact-diffuse initialisation (``diffuse_states``)
    carry no standard ``F_t`` / ``K_t``, and their ``P_pred`` / ``P_filt``
    hold only the finite part of the covariance. Over that initial stretch
    the recursion continues as the exact initial smoother of Durbin and
    Koopman (2012, §5.3), run over the filter's observation-by-observation
    steps (see :func:`_exact_initial_smoother`). A diffuse direction that
    the data never resolve has no proper smoothed distribution, and its
    smoothed moments are not meaningful.
    """
    out = _kalman_smoother(y, model, a0, P0, diffuse_scale, diffuse_states)
    _warn_singular_innovations("kalman_smoother", out, len(out["a_filt"]), stacklevel=2)
    return out


def _kalman_smoother(
    y: np.ndarray,
    model: StateSpaceModel,
    a0: Optional[np.ndarray] = None,
    P0: Optional[np.ndarray] = None,
    diffuse_scale: float = 1e6,
    diffuse_states: Optional[list] = None,
) -> dict:
    """:func:`kalman_smoother` without the warning; the dict has ``singular_periods``."""
    diffuse_record: list = []
    out = _kalman_filter(y, model, a0, P0, diffuse_scale, diffuse_states,
                         diffuse_record)
    a_pred = out["a_pred"]
    P_pred = out["P_pred"]
    a_filt = out["a_filt"]
    P_filt = out["P_filt"]
    innov = out["innov"]
    F_arr = out["F"]
    K_arr = out["K"]
    Tm, Z = model.T, model.Z

    T_obs, m = a_filt.shape
    a_sm = np.zeros_like(a_filt)
    P_sm = np.zeros_like(P_filt)

    # The exact-diffuse periods are an initial stretch: once P_inf has
    # collapsed it stays zero.
    n_diffuse = len(diffuse_record)

    r = np.zeros(m)
    N = np.zeros((m, m))
    for t in range(T_obs - 1, n_diffuse - 1, -1):
        obs = ~np.isnan(innov[t])
        if obs.any():
            Z_t = Z[obs]
            v_t = innov[t][obs]
            K_t = K_arr[t][:, obs]
            # The same factor the filter used: it stores F after any ridge it
            # had to add, and Cholesky is deterministic in its input.
            F_chol = np.linalg.cholesky(F_arr[t][np.ix_(obs, obs)])
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v_t))
            F_inv_Z = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Z_t))
            L_t = Tm - K_t @ Z_t
            r = Z_t.T @ F_inv_v + L_t.T @ r
            N = Z_t.T @ F_inv_Z + L_t.T @ N @ L_t
        else:
            r = Tm.T @ r
            N = Tm.T @ N @ Tm
        a_sm[t] = a_pred[t] + P_pred[t] @ r
        P_sm[t] = P_pred[t] - P_pred[t] @ N @ P_pred[t]

    # (r, N) are now the values at period n_diffuse, where the terms of the
    # exact initial smoother in 1/kappa start at zero.
    if n_diffuse:
        _exact_initial_smoother(a_pred, P_pred, diffuse_record, Tm, r, N,
                                a_sm, P_sm)

    out["a_smooth"] = a_sm
    out["P_smooth"] = P_sm
    return out


# ---------------------------------------------------------------------------
# Simulation smoother (Durbin-Koopman 2002)
# ---------------------------------------------------------------------------
def simulation_smoother(
    y: np.ndarray,
    model: StateSpaceModel,
    rng: Optional[np.random.Generator] = None,
    a0: Optional[np.ndarray] = None,
    P0: Optional[np.ndarray] = None,
    diffuse_scale: float = 1e6,
) -> np.ndarray:
    """One draw from p(alpha_{1:T} | y_{1:T}) via Durbin-Koopman.

    Algorithm:
      1. Simulate alpha+, y+ from the model with the same dimensions as y.
      2. Run the smoother on ``y - y+`` **with the intercepts and the initial
         mean set to zero**, to get the linear part of E[alpha | y - y+].
      3. Output alpha+ + a_hat.

    Step 2's zeroing is load-bearing, and it used to zero only ``a0``. Every
    recursion in :func:`kalman_filter` and :func:`kalman_smoother` is jointly
    linear in ``(y, a0, c, d)``, so the smoother is an affine map
    ``a_hat(y) = A y + b`` whose gains depend on the second moments alone. The
    Durbin-Koopman identity is
    ``alpha_tilde = a_hat(y) + [alpha+ - a_hat(y+)] = alpha+ + A(y - y+)``:
    the offset ``b`` cancels between the two smoothing passes, so the single
    pass on ``y*`` must evaluate the *homogeneous* model. Passing the original
    ``model`` added ``b`` back a second time and shifted every draw by the whole
    intercept — on a local level with ``d = 5`` the draws sat exactly ``-5.0``
    from the posterior mean at every ``t``, against a Monte Carlo standard
    error of 0.012.

    The generation loop below correctly keeps ``c`` and ``d``: they cancel in
    the difference, and only the covariance structure of ``(alpha+, y+)``
    matters. Where ``c`` and ``d`` are both zero the result is bit-identical to
    before.
    """
    if rng is None:
        rng = np.random.default_rng()
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T_obs, n = y.shape
    m = model.T.shape[0]
    Tm, Z, R, Q, H = model.T, model.Z, model.R, model.Q, model.H
    c, d = model.c, model.d
    assert R is not None, "StateSpaceModel.R must not be None after __post_init__"
    assert c is not None, "StateSpaceModel.c must not be None after __post_init__"
    assert d is not None, "StateSpaceModel.d must not be None after __post_init__"
    r = Q.shape[0]

    a_plus = np.zeros((T_obs, m))
    y_plus = np.zeros((T_obs, n))
    if a0 is None:
        a0 = np.zeros(m)
    if P0 is None:
        P0 = diffuse_scale * np.eye(m)
    L0 = safe_cholesky(P0 + 1e-10 * np.eye(m),
                        name="simulation smoother P0")
    a_curr = a0 + L0 @ rng.standard_normal(m)
    LQ = safe_cholesky(Q + 1e-12 * np.eye(r),
                        name="simulation smoother Q")
    LH = safe_cholesky(H + 1e-12 * np.eye(n),
                        name="simulation smoother H")

    for t in range(T_obs):
        eps = LH @ rng.standard_normal(n)
        y_plus[t] = Z @ a_curr + d + eps
        eta = LQ @ rng.standard_normal(r)
        a_next = Tm @ a_curr + c + R @ eta
        a_plus[t] = a_curr
        a_curr = a_next

    y_star = y - y_plus
    # y* has already differenced away every deterministic term, so the pass
    # below must run the homogeneous model: zero intercepts as well as a zero
    # initial mean. See the docstring for why.
    model_zero = StateSpaceModel(T=Tm, Z=Z, Q=Q, H=H, R=R,
                                 c=np.zeros(m), d=np.zeros(n))
    out = kalman_smoother(y_star, model_zero, a0=np.zeros(m), P0=P0,
                          diffuse_scale=diffuse_scale)
    return a_plus + out["a_smooth"]


__all__ = [
    "StateSpaceModel",
    "kalman_filter",
    "kalman_smoother",
    "simulation_smoother",
]
