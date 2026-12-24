"""The Gaussian likelihood of a linear state space, without a filter.

With ``y_t = Z s_t`` and ``s_t = T s_{t-1} + R e_t`` all the observations are jointly
normal, and their covariance matrix has a closed form. ``estimate`` starts the filter of a
model with a unit root from a variance of 1e6, for the state before the sample and for the
shocks of the first period; a stationary model starts from its unconditional covariance.
Either is a term ``X d``, ``d`` standard normal, next to the shocks proper, ``C w``. The
density of ``C w + X d`` is written so that 1e6 is never added to a small variance: it is
good to 1e-9 where the filter is good to 1e-6.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov, solve_triangular


def _whitened(y, Z, T, R, sd, stationary):
    """``diag(L)``, ``L^{-1} X`` and ``L^{-1} y`` with ``L L' = C C'``."""
    y, sd = np.asarray(y, dtype=float), np.asarray(sd, dtype=float)
    n, p = y.shape
    k = len(sd)
    powers = [np.eye(len(T))]
    for _ in range(n):
        powers.append(powers[-1] @ T)
    responses = np.array([Z @ P @ R for P in powers[:n]])       # of y_{t+j} to e_t
    C = np.zeros((n * p, n * k))
    for t in range(n):
        C[t * p:, t * k:(t + 1) * k] = (responses[:n - t] * sd).reshape(-1, k)
    before = np.vstack([Z @ P for P in powers[1:]])             # of y_t to s_0
    if stationary:
        values, vectors = np.linalg.eigh(solve_discrete_lyapunov(T, R @ np.diag(sd ** 2) @ R.T))
        X = before @ (vectors * np.sqrt(np.maximum(values, 0.0)))
    else:
        X = np.hstack([1e3 * before, responses.reshape(-1, k) * np.sqrt(1e6 - sd ** 2)])
    L = cholesky(C @ C.T, lower=True)
    W = solve_triangular(L, np.column_stack([X, y.ravel()]), lower=True)
    return np.diag(L), W[:, :-1], W[:, -1]


def _log_density(diagonal, W, w):
    """``log N(y; 0, L (I + W W') L')``, with the part of ``w`` along ``W`` taken apart."""
    U, s, _ = np.linalg.svd(W, full_matrices=False)
    keep = s > 1e-10 * s.max()
    U, s = U[:, keep], s[keep]
    along = U.T @ w
    rest = w - U @ along
    return -0.5 * (len(w) * math.log(2.0 * math.pi) + 2.0 * np.log(diagonal).sum()
                   + np.log1p(s ** 2).sum() + rest @ rest + (along ** 2 / (1.0 + s ** 2)).sum())


def log_density(y, Z, T, R, sd, stationary=False):
    """``log p(y_1, ..., y_n)``; ``y`` is ``(n, p)`` and ``sd`` the standard deviations of ``e``."""
    return _log_density(*_whitened(y, Z, T, R, sd, stationary))


def log_densities(y, Z, T, R, sd, stationary=False):
    """``log p(y_t | y_1, ..., y_{t-1})`` for every ``t``."""
    diagonal, W, w = _whitened(y, Z, T, R, sd, stationary)
    p = np.asarray(y).shape[1]
    joint = [_log_density(diagonal[:m], W[:m], w[:m]) for m in range(p, len(w) + 1, p)]
    return np.diff(joint, prepend=0.0)
