"""Draws from the reduced-form VAR posterior under a diffuse prior.

With ``y_t = B' x_t + u_t``, ``u_t ~ N(0, Sigma)`` and the Jeffreys prior
``p(B, Sigma) proportional to |Sigma|^{-(n+1)/2}``, the posterior is conjugate:

    Sigma | Y        ~ inverse-Wishart(S, T_eff - k)
    vec(B) | Sigma,Y ~ N(vec(B_ols), Sigma kron (X'X)^{-1})

where ``S`` is the OLS residual cross-product and ``k`` the number of
regressors per equation. This is the reduced-form posterior of Uhlig (2005) and
of Rubio-Ramirez, Waggoner and Zha (2010); it is not truncated to stable VARs.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..._linalg import safe_cholesky, scaled_lstsq


class NIWPosterior(NamedTuple):
    """Parameters of the Normal-inverse-Wishart posterior of a VAR(p)."""

    B_hat: np.ndarray      # (1 + n p, n), constant in row 0, then lag 1 .. lag p
    L_S: np.ndarray        # Cholesky factor of the residual cross-product S
    L_XtX_inv: np.ndarray  # Cholesky factor of (X'X)^{-1}
    df: int                # T_eff - k
    n: int
    p: int


def chol_xtx_inverse(X: np.ndarray, *, name: str) -> np.ndarray:
    """Lower Cholesky factor of ``(X'X)^{-1}``.

    Works from the QR factorization of ``X`` with unit-norm columns, never from
    ``X'X``: levels with a near-unit root, or a rate in decimals next to a level
    in thousands, square into a matrix that looks singular.
    """
    scale = np.linalg.norm(X, axis=0)
    R = np.linalg.qr(X / np.where(scale > 0, scale, 1.0), mode="r")
    pivots = np.abs(np.diag(R))
    if pivots.min() < 1e-12 * pivots.max():
        raise np.linalg.LinAlgError(
            f"{name}: the VAR regressors are collinear, so the coefficient posterior "
            "does not exist. Drop the redundant variable or use fewer lags."
        )
    # (X'X)^{-1} = D^{-1} R^{-1} R^{-T} D^{-1}; a QR of R^{-T} gives its triangular root.
    L = np.asarray(np.linalg.qr(np.linalg.inv(R).T, mode="r")).T
    return L * np.where(np.diag(L) >= 0, 1.0, -1.0) / scale[:, None]


def niw_posterior(X: np.ndarray, Y_dep: np.ndarray, *, p: int, name: str) -> NIWPosterior:
    """Posterior parameters from the design matrix of :func:`estimate_var`."""
    n = Y_dep.shape[1]
    k = X.shape[1]
    df = Y_dep.shape[0] - k
    if df < n:
        raise ValueError(
            f"{name}: the sample is too short for the posterior of a VAR with "
            f"{k} regressors per equation and {n} variables (T - p - k = {df} < n). "
            "Use fewer lags or more observations."
        )
    B_hat = scaled_lstsq(X, Y_dep)
    U = Y_dep - X @ B_hat
    return NIWPosterior(
        B_hat=B_hat,
        L_S=safe_cholesky(U.T @ U, name=f"{name} (residual cross-product)"),
        L_XtX_inv=chol_xtx_inverse(X, name=name),
        df=df,
        n=n,
        p=p,
    )


def posterior_stream(seed) -> np.random.Generator:
    """Generator for the reduced-form draws, independent of ``default_rng(seed)``.

    The rotations then do not depend on whether the reduced form is drawn. A
    ``Generator`` passed as the seed serves both; a ``SeedSequence`` is left as
    it was, so passing it again repeats the draws.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    seq = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    # The first child of `seq`. `seq.spawn` returns the same one but counts it.
    child = np.random.SeedSequence(
        seq.entropy, spawn_key=(*seq.spawn_key, 0), pool_size=seq.pool_size
    )
    return np.random.default_rng(child)


def draw_niw(
    post: NIWPosterior, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``size`` independent posterior draws.

    Returns
    -------
    B : ndarray, shape (size, 1 + n p, n)
        Coefficient draws with the layout of ``post.B_hat``.
    P : ndarray, shape (size, n, n)
        Lower Cholesky factors of the covariance draws, ``Sigma = P P'``.
    """
    n = post.n
    # Bartlett factor of a Wishart(I, df) draw: chi-square roots on the
    # diagonal, standard normals below it.
    bartlett = np.tril(rng.standard_normal((size, n, n)), k=-1)
    bartlett[:, np.arange(n), np.arange(n)] = np.sqrt(
        rng.chisquare(post.df - np.arange(n), size=(size, n))
    )
    # F = L_S A^{-T} satisfies F F' = L_S (A A')^{-1} L_S', an inverse-Wishart(S, df) draw.
    F = np.swapaxes(np.linalg.solve(bartlett, np.broadcast_to(post.L_S.T, (size, n, n))), -1, -2)
    P = np.linalg.cholesky(F @ np.swapaxes(F, -1, -2))
    Z = rng.standard_normal((size, post.B_hat.shape[0], n))
    B = post.B_hat + post.L_XtX_inv @ Z @ np.swapaxes(P, -1, -2)
    return B, P


def split_coefficients(B: np.ndarray, p: int) -> list[np.ndarray]:
    """``[A_1, ..., A_p]`` from one coefficient block ``(1 + n p, n)``."""
    n = B.shape[1]
    return [B[1 + lag * n : 1 + (lag + 1) * n].T for lag in range(p)]
