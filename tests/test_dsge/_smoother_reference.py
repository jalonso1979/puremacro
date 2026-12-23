"""Independent answers for the smoother, the forecast and the decomposition.

Two references are used.

* Dynare 7.2 (``tests/fixtures/dynare_smoother``): ``calib_smoother``,
  ``shock_decomposition`` and ``forecast`` on a three-equation New Keynesian
  model, once with measurement error and a missing observation and once with a
  random-walk trend under ``diffuse_filter``. The ``.mod`` files there are the
  ones Dynare ran.
* Dense Gaussian conditioning, written out in :func:`dense_posterior`: with
  ``x_0``, ``u_1 .. u_T`` and the measurement errors stacked, every smoothed
  quantity is a linear regression on the stacked data. No Kalman recursion.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro.dsge import build, load_mod

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "dynare_smoother"
# The fixtures carry 13 significant digits.
TOL = dict(rtol=0, atol=1e-10)


def model_text(name: str) -> str:
    """The model part of a fixture: everything up to its ``varobs`` line, minus
    the measurement-error declaration, which the tests pass explicitly."""
    lines = []
    for line in (FIXTURES / f"{name}.mod").read_text().splitlines():
        if line.startswith("var dy; stderr"):
            continue
        lines.append(line)
        if line.startswith("varobs"):
            break
    return "\n".join(lines) + "\n"


def load(name: str):
    with warnings.catch_warnings():
        # The unit root is the point of one of the models.
        warnings.simplefilter("ignore")
        model = load_mod(model_text(name))
    ref = json.loads((FIXTURES / f"{name}.json").read_text())
    return model, pd.read_csv(FIXTURES / f"{name}_data.csv"), ref


ME = {"measurement_error": {"dy": 0.3}}
CASES = [("nk_measurement_error", ME), ("nk_unit_root", {})]


def dense_posterior(model, data, *, intercept, Q=None, me=None, horizon=0):
    """``(E[x_0|y], E[U|y], E[v_{T+h}|y], sd[v_{T+h}|y])`` by dense conditioning.

    ``model`` is stationary; ``x_0`` has the Lyapunov covariance. ``intercept``
    maps each variable to its constant in the measurement equation.
    """
    from puremacro.dsge.decomposition import _extract_companion_matrices

    A, B, C, D, _, variables, shocks, states, Q0 = _extract_companion_matrices(model)
    Q = Q0 if Q is None else np.asarray(Q)
    n_s, n_u, n_t = len(states), len(shocks), len(data)
    total = n_t + horizon
    # v_t = const + C A^t x_0 + D u_t + sum_{k<t} C A^{t-1-k} B u_k
    rows = np.zeros((total, len(variables), n_s + total * n_u))
    Ax = np.eye(n_s)
    lead = []                                    # C A^j B
    for t in range(total):
        rows[t, :, :n_s] = C @ Ax
        rows[t, :, n_s + t * n_u:n_s + (t + 1) * n_u] = D
        for k in range(t):
            rows[t, :, n_s + k * n_u:n_s + (k + 1) * n_u] = lead[t - 1 - k]
        lead.append(C @ Ax @ B)
        Ax = Ax @ A
    prior = scipy.linalg.block_diag(
        scipy.linalg.solve_discrete_lyapunov(A, B @ Q @ B.T), *([Q] * total))
    obs = [variables.index(v) for v in data.columns]
    const = np.array([intercept[v] for v in variables])
    M = rows[:n_t][:, obs].reshape(n_t * len(obs), -1)
    y = (data.to_numpy() - const[obs]).ravel()
    R = np.tile([(me or {}).get(v, 0.0) ** 2 for v in data.columns], n_t)
    keep = np.isfinite(y)
    M, y, R = M[keep], y[keep], R[keep]
    S = M @ prior @ M.T + np.diag(R)
    gain = np.linalg.solve(S, M @ prior).T
    post = gain @ y
    cov = prior - gain @ M @ prior
    F = rows[n_t:].reshape(horizon * len(variables), rows.shape[2])
    mean = const + (F @ post).reshape(horizon, len(variables))
    sd = np.sqrt(np.einsum("ij,jk,ik->i", F, cov, F)).reshape(horizon, len(variables))
    return (post[:n_s], post[n_s:].reshape(total, n_u)[:n_t],
            pd.DataFrame(mean, columns=variables), pd.DataFrame(sd, columns=variables))


def levels(model):
    return {v: float(model.steady_state[v]) for v in model.variables}


def growth_model():
    """Log utility, full depreciation: c = (1 - ab) z k^a, k' = ab z k^a."""
    def eqs(xp, x, e, p):
        return [
            1 / x.c - p.beta * (p.alpha * xp.z * xp.k ** (p.alpha - 1)) / xp.c,
            x.c + xp.k - x.z * x.k ** p.alpha,
            xp.z - x.z ** p.rho * np.exp(e.eps),
        ]
    return build(eqs, variables=["c", "k", "z"], states=["k", "z"], shocks=["eps"],
                 params=dict(alpha=0.33, beta=0.98, rho=0.9), guess=dict(c=0.5, k=0.1, z=1.0))


def growth_log_path(eps, alpha=0.33, beta=0.98, rho=0.9):
    """Exact log solution, state dated as build() dates it (k_t, z_t enter t)."""
    ab = alpha * beta
    k, z = np.log(ab) / (1 - alpha), 0.0
    out = []
    for e in eps:
        out.append([np.log(1 - ab) + z + alpha * k, k, z])
        k, z = np.log(ab) + z + alpha * k, rho * z + e
    return pd.DataFrame(out, columns=["c", "k", "z"])
