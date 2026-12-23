"""Rubio-Ramirez-Waggoner-Zha sign-restriction SVAR.

Each draw takes one VAR from the reduced-form posterior and one Haar-uniform
rotation, so the reported bands contain estimation uncertainty as well as the
width of the identified set (Uhlig 2005; Rubio-Ramirez, Waggoner and Zha 2010).

Acceptance: at each specified horizon, the sign of the impulse response of each
variable to the target shock (column 0 after rotation) must match the prior.
Entries set to 0 in the restriction vector are unrestricted.
"""

from __future__ import annotations

import numpy as np
from numpy.random import default_rng

from ..._linalg import safe_cholesky
from ..estimate import estimate_var
from ..irf import irf as compute_irf
from ._niw import draw_niw, niw_posterior, posterior_stream, split_coefficients
from ._results import SignRestrictionResult


def _draw_orthogonal(n: int, rng) -> np.ndarray:
    """Haar-uniform draw from O(n) via QR of a Gaussian matrix."""
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    # Fix signs so that Q is unique (Diagonal of R positive)
    D = np.diag(np.sign(np.diag(R)))
    return Q @ D


def _check_signs(ir: np.ndarray, restrictions: dict) -> bool:
    # ir shape: (H+1, n, n). Target shock is column (axis-2 index) 0.
    for h, sign_vec in restrictions.items():
        for i, s in enumerate(sign_vec):
            if s == 0:
                continue
            if np.sign(ir[h, i, 0]) != s:
                return False
    return True


def sign_restriction_svar(
    Y: np.ndarray,
    *,
    p: int | None = None,
    horizon: int = 20,
    restrictions: dict,
    n_draws: int = 2000,
    ci: float = 0.9,
    seed: int = 0,
    lags: int | None = None,
    bayes_draws: bool = True,
) -> SignRestrictionResult:
    """Sign-restricted SVAR: posterior bands for the shock in column 0.

    Parameters
    ----------
    Y : array-like, shape (T, n)
        Data, rows time-ordered.
    p : int, optional
        Lag order (default 2).
    horizon : int, default 20
        Largest impulse-response horizon.
    restrictions : dict
        ``{h: [s_0, ..., s_{n-1}]}``: the keys are horizons and ``s_i`` in
        ``{-1, 0, +1}`` restricts the response of variable ``i`` to shock 0 at
        horizon ``h`` (0 = unrestricted).
    n_draws : int, default 2000
        Number of candidate draws. ``n_accepted`` of them satisfy every
        restriction and form the band.
    ci : float, default 0.9
        Central probability of the pointwise band across accepted draws.
    seed : int, default 0
        Random seed.
    lags : int, optional
        Alias for ``p``.
    bayes_draws : bool, default True
        ``True`` draws the coefficients and the covariance from the conjugate
        Normal-inverse-Wishart posterior (diffuse prior) before each rotation.
        The band is then a pointwise posterior credible band: it narrows with
        the sample, down to the width of the identified set. The posterior is
        not truncated to stable VARs.

        ``False`` holds the VAR at its OLS estimate and draws rotations only.
        The result is a set of quantiles *within the estimated identified set*
        under the uniform prior on rotations. It ignores estimation error, so
        it is not a confidence or credible band.

    Returns
    -------
    SignRestrictionResult

    Raises
    ------
    RuntimeError
        If no draw satisfies the restrictions.
    ValueError
        If ``bayes_draws=True`` and the sample is too short for the posterior.

    Notes
    -----
    The uniform prior on rotations is not updated by the data, so the shape of
    the band inside the identified set reflects that prior whatever the sample
    size. :func:`puremacro.var.identify.sign_robust.gk_robust_bands` reports
    bounds that do not depend on it.

    References
    ----------
    Uhlig, H. (2005). What are the effects of monetary policy on output?
        Results from an agnostic identification procedure. Journal of Monetary
        Economics 52(2), 381-419.
    Rubio-Ramirez, J.F., Waggoner, D.F. and Zha, T. (2010). Structural vector
        autoregressions: theory of identification and algorithms for inference.
        Review of Economic Studies 77(2), 665-696.
    """
    if lags is not None:
        p = lags
    if p is None:
        p = 2
    rng = default_rng(seed)
    Y_arr = np.asarray(Y, dtype=float, order="C")
    A_list, _, Sigma, _, X = estimate_var(Y_arr, p)
    P = safe_cholesky(Sigma, name="sign_restriction_svar")
    n = Sigma.shape[0]
    if bayes_draws:
        post = niw_posterior(X, Y_arr[p:], p=p, name="sign_restriction_svar")
        rng_post = posterior_stream(seed)

    has_impact = 0 in restrictions
    impact_restr = restrictions[0] if has_impact else None
    remaining_restr = {h: v for h, v in restrictions.items() if h != 0}

    batch_size = min(1000, n_draws)
    accepted = []
    for start in range(0, n_draws, batch_size):
        cur_batch = min(batch_size, n_draws - start)
        A = rng.standard_normal((cur_batch, n, n))
        Q, R_mat = np.linalg.qr(A)
        d = np.diagonal(R_mat, axis1=-2, axis2=-1)
        signs = np.where(d >= 0, 1.0, -1.0)[:, None, :]
        Q = Q * signs
        if bayes_draws:
            coef, P_draws = draw_niw(post, cur_batch, rng_post)
            B_batch = P_draws @ Q
        else:
            B_batch = P @ Q  # shape (cur_batch, n, n)

        mask = np.ones(cur_batch, dtype=bool)
        if has_impact and impact_restr is not None:
            for i, s in enumerate(impact_restr):
                if s != 0:
                    mask &= (np.sign(B_batch[:, i, 0]) == s)

        for k in np.flatnonzero(mask):
            A_k = split_coefficients(coef[k], p) if bayes_draws else A_list
            ir = compute_irf(A_k, B_batch[k], horizon)  # (H+1, n, n)
            if not remaining_restr or _check_signs(ir, remaining_restr):
                accepted.append(ir)

    if len(accepted) == 0:
        raise RuntimeError(
            f"No draws satisfied the sign restrictions out of {n_draws}. "
            "Try relaxing the prior or increasing n_draws."
        )
    draws = np.stack(accepted, axis=0)  # (n_accepted, H+1, n, n)
    lo_q = (1 - ci) / 2
    hi_q = 1 - lo_q
    return SignRestrictionResult(
        irf_median=np.median(draws, axis=0),
        irf_lower=np.quantile(draws, lo_q, axis=0),
        irf_upper=np.quantile(draws, hi_q, axis=0),
        n_draws=n_draws,
        n_accepted=len(accepted),
        ci=ci,
        bayes_draws=bool(bayes_draws),
    )
