r"""Exact analytical likelihood score and parameter sensitivity engine for linear DSGE models.

Computes exact analytical gradients of the log-likelihood function:
    \nabla_\theta \ln L(Y \mid \theta)
via implicit state-space differentiation and single-pass forward Kalman score recursion,
strictly under the zero-dependency Pyodide four-package contract (numpy, scipy, pandas, matplotlib).

Mathematical Foundations
-------------------------
1. Parameter Sensitivity of Equilibrium Decision Rules:
   Given structural equations around steady state:
       A_+(\theta) G(\theta)^2 + A_0(\theta) G(\theta) + A_-(\theta) = 0
       (A_0(\theta) + A_+(\theta) G(\theta)) N(\theta) + B_u(\theta) = 0
   Differentiating with respect to parameter \theta_j yields the generalized Sylvester system:
       \hat{A} \frac{\partial G}{\partial \theta_j} + A_+ \frac{\partial G}{\partial \theta_j} G = D_j
   where \hat{A} = A_0 + A_+ G and D_j = - ( \frac{\partial A_+}{\partial \theta_j} G^2 + \frac{\partial A_0}{\partial \theta_j} G + \frac{\partial A_-}{\partial \theta_j} ).
   Solved via complex Schur triangular back-substitution in O(N^3) flops.

   The innovation loading derivative follows directly:
       \frac{\partial N}{\partial \theta_j} = - \hat{A}^{-1} [ ( \frac{\partial A_0}{\partial \theta_j} + \frac{\partial A_+}{\partial \theta_j} G + A_+ \frac{\partial G}{\partial \theta_j} ) N + \frac{\partial B_u}{\partial \theta_j} ]

2. Stationary Unconditional Covariance Sensitivity:
   Differentiating the discrete Lyapunov equation P_0 = T P_0 T' + R Q R':
       \frac{\partial P_0}{\partial \theta_j} - T \frac{\partial P_0}{\partial \theta_j} T' = \frac{\partial T}{\partial \theta_j} P_0 T' + T P_0 (\frac{\partial T}{\partial \theta_j})' + \frac{\partial (R Q R')}{\partial \theta_j}
   solved via scipy.linalg.solve_discrete_lyapunov.

3. Single-Pass Forward Kalman Score Recursion:
   For observations y_t with forecast errors v_t = y_t - Z a_{t|t-1} - d and covariances F_t = Z P_{t|t-1} Z' + H:
       \frac{\partial \ln L}{\partial \theta_j} = -0.5 \sum_{t=1}^{T_{obs}} [ \operatorname{tr}(F_t^{-1} \frac{\partial F_t}{\partial \theta_j}) + 2 v_t' F_t^{-1} \frac{\partial v_t}{\partial \theta_j} - (F_t^{-1} v_t)' \frac{\partial F_t}{\partial \theta_j} (F_t^{-1} v_t) ]
   propagating (\frac{\partial a_{t|t-1}}{\partial \theta_j}, \frac{\partial P_{t|t-1}}{\partial \theta_j}) forward alongside the filter.
"""

from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro.dsge.priors import grad_log_prior, log_prior
from puremacro.reports import _df_to_latex, _df_to_markdown, _df_to_typst
from puremacro.state_space import (
    StateSpaceModel,
    _DIFFUSE_TOL,
    _next_observation,
    _propagate_A_inf,
)


# ---------------------------------------------------------------------------
# Generalized Sylvester Solver
# ---------------------------------------------------------------------------

def solve_sylvester_generalized(
    A_hat: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
) -> np.ndarray:
    r"""Solve the generalized Sylvester matrix equation \hat{A} X + B X C = D.

    Parameters
    ----------
    A_hat : np.ndarray of shape (N, N)
        Leading coefficient matrix, typically (A_0 + A_+ G).
    B : np.ndarray of shape (N, N)
        Intermediate coefficient matrix, typically A_+.
    C : np.ndarray of shape (M, M)
        Right multiplier matrix with stable eigenvalues (e.g. state transition G).
    D : np.ndarray of shape (N, M) or batched (K, N, M)
        Right-hand side matrix or batch of K right-hand side matrices.

    Returns
    -------
    X : np.ndarray of shape (N, M) or batched (K, N, M)
        Solution matrix satisfying \hat{A} X + B X C = D.

    Notes
    -----
    Computes the complex Schur decomposition of C:
        C = U_c T_c U_c^H
    where T_c is upper triangular and U_c is unitary.
    Transforming \tilde{X} = X U_c and \tilde{D} = D U_c leads to:
        \hat{A} \tilde{X} + B \tilde{X} T_c = \tilde{D}
    Because T_c is upper triangular, column k of \tilde{X} satisfies:
        (\hat{A} + (T_c)_{k, k} B) \tilde{X}_{:, k} = \tilde{D}_{:, k} - B \sum_{m < k} \tilde{X}_{:, m} (T_c)_{m, k}
    which is solved column-by-column by triangular back-substitution.
    """
    A_hat = np.asarray(A_hat, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)

    is_batched = (D.ndim == 3)
    if not is_batched:
        D_batch = D[np.newaxis, :, :]
    else:
        D_batch = D

    K_batch, N, M = D_batch.shape
    if M == 0 or N == 0:
        res = np.zeros_like(D)
        return res

    if np.all(C == 0.0):
        # Degenerates to A_hat X = D
        X_batch = np.zeros_like(D_batch)
        for k in range(K_batch):
            try:
                X_batch[k] = np.linalg.solve(A_hat, D_batch[k])
            except np.linalg.LinAlgError:
                X_batch[k] = np.linalg.lstsq(A_hat, D_batch[k], rcond=None)[0]
        return X_batch if is_batched else X_batch[0]

    # Complex Schur decomposition of C: C = U_c @ T_c @ U_c^H
    T_c, U_c = scipy.linalg.schur(C, output="complex")

    # Transform RHS: \tilde{D} = D @ U_c
    D_tilde = np.zeros((K_batch, N, M), dtype=complex)
    for b in range(K_batch):
        D_tilde[b] = D_batch[b] @ U_c

    X_tilde = np.zeros((K_batch, N, M), dtype=complex)

    # Solve column by column k = 0, ..., M - 1
    for k in range(M):
        diag_val = T_c[k, k]
        M_k = A_hat + diag_val * B

        # Factorize M_k once for all K batch elements
        try:
            lu, piv = scipy.linalg.lu_factor(M_k)
            use_lu = True
        except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
            use_lu = False

        for b in range(K_batch):
            rhs_k = D_tilde[b, :, k].copy()
            if k > 0:
                # Subtraction of lower column couplings
                prev_couplings = X_tilde[b, :, :k] @ T_c[:k, k]
                rhs_k -= B @ prev_couplings

            if use_lu:
                sol_k = scipy.linalg.lu_solve((lu, piv), rhs_k)
            else:
                try:
                    sol_k = np.linalg.solve(M_k, rhs_k)
                except np.linalg.LinAlgError:
                    sol_k = np.linalg.lstsq(M_k, rhs_k, rcond=None)[0]

            X_tilde[b, :, k] = sol_k

    # Back-transform: X = Re(\tilde{X} @ U_c^H)
    X_out = np.zeros((K_batch, N, M), dtype=float)
    U_c_H = U_c.conj().T
    for b in range(K_batch):
        X_out[b] = np.real(X_tilde[b] @ U_c_H)

    return X_out if is_batched else X_out[0]


def sylvester_order2_tangent(
    A_hat: np.ndarray,
    B: np.ndarray,
    G: np.ndarray,
    D_xx: np.ndarray,
    *,
    dA_hat: np.ndarray,
    dB: np.ndarray,
    dG: np.ndarray,
    dD_xx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Solve second-order Sylvester equation $A_{\text{hat}} X + B X (G \otimes G) = D_{xx}$ and its parameter tangents.

    Parameters
    ----------
    A_hat, B : np.ndarray of shape (N, N)
        Leading and forward Sylvester coefficient matrices.
    G : np.ndarray of shape (n_s, n_s)
        First-order state transition matrix.
    D_xx : np.ndarray of shape (N, n_s * n_s)
        Second-order right-hand side matrix.
    dA_hat, dB : np.ndarray of shape (P, N, N)
        Parameter sensitivities of `A_hat` and `B`.
    dG : np.ndarray of shape (P, n_s, n_s)
        Parameter sensitivities of `G`.
    dD_xx : np.ndarray of shape (P, N, n_s * n_s)
        Parameter sensitivities of `D_xx`.

    Returns
    -------
    X_xx : np.ndarray of shape (N, n_s * n_s)
        Primal second-order decision-rule matrix.
    dX_xx : np.ndarray of shape (P, N, n_s * n_s)
        Exact analytical parameter derivatives $\partial X_{xx} / \partial \theta$.
    """
    A_hat = np.asarray(A_hat, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    D_xx = np.asarray(D_xx, dtype=float)
    dA_hat = np.asarray(dA_hat, dtype=float)
    dB = np.asarray(dB, dtype=float)
    dG = np.asarray(dG, dtype=float)
    dD_xx = np.asarray(dD_xx, dtype=float)

    C = np.kron(G, G)
    X_xx = solve_sylvester_generalized(A_hat, B, C, D_xx)

    P = dG.shape[0]
    M = C.shape[0]
    N = A_hat.shape[0]
    XC = X_xx @ C
    BX = B @ X_xx

    rhs_batch = np.zeros((P, N, M), dtype=float)
    for p in range(P):
        dC_p = np.kron(dG[p], G) + np.kron(G, dG[p])
        rhs_batch[p] = (
            dD_xx[p]
            - dA_hat[p] @ X_xx
            - dB[p] @ XC
            - BX @ dC_p
        )

    dX_xx = solve_sylvester_generalized(A_hat, B, C, rhs_batch)
    if dX_xx.ndim == 2:
        dX_xx = dX_xx[np.newaxis, :, :]
    return X_xx, dX_xx



# ---------------------------------------------------------------------------
# StateSpaceSensitivity Container
# ---------------------------------------------------------------------------

@dataclass
class StateSpaceSensitivity:
    """Analytical parameter sensitivities of time-invariant state-space matrices."""

    dT: np.ndarray
    dZ: np.ndarray
    dR: np.ndarray
    dQ: np.ndarray
    dH: np.ndarray
    dc: np.ndarray
    dd: np.ndarray
    da0: np.ndarray | None = None
    dP0: np.ndarray | None = None


class StateSpaceSensitivities(dict[str, StateSpaceSensitivity]):
    """``{parameter: StateSpaceSensitivity}``, with the state space they belong to.

    Returned by :func:`build_state_space_sensitivities`. It is a plain
    ``dict`` (iteration, indexing and ``kalman_score`` are unchanged) that
    also carries

    - ``state_space``: the :class:`~puremacro.state_space.StateSpaceModel`
      whose matrices the sensitivities differentiate, to be passed to
      :func:`kalman_score` with them;
    - ``model``: the solved model that state space was built from. For a
      ``build_dynare`` / ``load_mod`` model whose calibration sets a lag
      coefficient to 0 this is the model re-solved on the re-solve state set
      (:func:`puremacro.dsge.dynare._resolve_states`), which has more states
      than the model passed in; a state space built from the original model
      does not match the sensitivities.
    """

    state_space: StateSpaceModel | None = None
    model: Any = None


def _check_sensitivity_shapes(model: StateSpaceModel, sens_list: Sequence[Any], names: Sequence[str]) -> None:
    """Raise a named ``ValueError`` when a sensitivity does not match ``model``."""
    m = int(np.shape(model.T)[0])
    expected = {
        "dT": np.shape(model.T),
        "dZ": np.shape(model.Z),
        "dR": np.shape(model.R) if model.R is not None else (m, m),
        "dQ": np.shape(model.Q),
        "dH": np.shape(model.H),
    }
    for nm, s in zip(names, sens_list):
        for field_name, shape in expected.items():
            got = np.shape(getattr(s, field_name))
            if got != shape:
                raise ValueError(
                    f"kalman_score: the sensitivity of {nm!r} has {field_name} of shape "
                    f"{got}, but the state space has {field_name[1:]} of shape {shape} "
                    f"(m = {m} states). The sensitivities and the state space must come "
                    "from the same solved model: build_state_space_sensitivities "
                    "re-solves a build_dynare/load_mod model on its re-solve state set "
                    "(every variable that enters with a lag, including lags calibrated "
                    "to 0), which can have more states than the model passed in. Use "
                    "the state space it returns with them (sens.state_space), or build "
                    "the state space from sens.model."
                )
        for field_name, size in (("dc", m), ("dd", int(np.shape(model.Z)[0]))):
            got = np.size(getattr(s, field_name))
            if got != size:
                raise ValueError(
                    f"kalman_score: the sensitivity of {nm!r} has {field_name} of size "
                    f"{got}, but the state space needs {size}. The sensitivities and the "
                    "state space must come from the same solved model (see "
                    "build_state_space_sensitivities: sens.state_space / sens.model)."
                )


# ---------------------------------------------------------------------------
# Forward Kalman Score Recursion
# ---------------------------------------------------------------------------

def _decouple_diffuse_sensitivities(
    ssm: StateSpaceModel,
    sensitivities: Mapping[str, StateSpaceSensitivity] | Sequence[StateSpaceSensitivity],
    *,
    lik_init: str | int = "exact_diffuse",
    unit_root_tol: float = 1e-8,
    harvey_scale_factor: float = 1e7,
    diffuse_filter: bool = False,
) -> tuple[StateSpaceModel, list[int], StateSpaceSensitivities | list[StateSpaceSensitivity]]:
    r"""Project state-space matrices and sensitivities onto the Schur-Sylvester diffuse basis.

    At $\theta_0$, let $S_0 = Q_s \begin{bmatrix} I_q & X \\ 0 & I_{m-q} \end{bmatrix}$
    from :func:`_build_diffuse_dsge_ssm`. For each parameter tangent $\mathrm{d}T^{(j)}$,
    let $G = S_0^{-1} \mathrm{d}T^{(j)} S_0$ and solve the two non-singular Sylvester equations:
        $A_{22} Y_{21} - Y_{21} A_{11} = -G_{21}$,
        $A_{11} Y_{12} - Y_{12} A_{22} = -G_{12}$,
    with $M^{(j)} = S_0^{-1} \mathrm{d}S^{(j)} = \begin{bmatrix} -X Y_{21} & Y_{12} \\ Y_{21} & 0 \end{bmatrix}$.
    Setting $M_{11} = -X Y_{21}$ keeps $S_{:, :q}(\theta)$ orthonormal to first order
    ($\mathrm{d}\hat{P}_{\infty,0} = 0$) while maintaining exact block-diagonality of $\hat{T}(\theta)$.
    """
    from puremacro.dsge._ordered_unit_roots import _build_diffuse_dsge_ssm

    ssm_hat, diffuse_states, S_0 = _build_diffuse_dsge_ssm(
        ssm,
        lik_init=lik_init,
        unit_root_tol=unit_root_tol,
        harvey_scale_factor=harvey_scale_factor,
        diffuse_filter=diffuse_filter,
    )
    is_mapping = isinstance(sensitivities, Mapping)
    if isinstance(sensitivities, Mapping):
        items = list(sensitivities.items())
    else:
        items = [(f"#{i}", s) for i, s in enumerate(sensitivities)]

    T_0 = np.asarray(ssm.T, dtype=float)
    Q_0 = np.asarray(ssm.Q, dtype=float)
    m = T_0.shape[0]
    eye_m = np.eye(m)
    info = getattr(ssm_hat, "_schur_info", None)
    S_inv = getattr(ssm_hat, "_S_inv", eye_m)
    a0_hat = np.asarray(getattr(ssm_hat, "_a0", np.zeros(m)), dtype=float)
    P0_hat = np.asarray(getattr(ssm_hat, "_P0", np.zeros((m, m))), dtype=float)

    out_map = StateSpaceSensitivities()
    out_map.state_space = ssm_hat
    out_map.model = getattr(sensitivities, "model", None)
    out_list: list[StateSpaceSensitivity] = []

    for nm, s in items:
        dT = np.asarray(s.dT, dtype=float)
        dZ = np.asarray(s.dZ, dtype=float)
        dR = np.asarray(s.dR, dtype=float)
        dQ = np.asarray(s.dQ, dtype=float)
        dH = np.asarray(s.dH, dtype=float)
        dc = np.asarray(s.dc, dtype=float).ravel()
        dd = np.asarray(s.dd, dtype=float).ravel()

        if info is None:
            # harvey_kappa: P0 = kappa * I_m (constant w.r.t. theta)
            dP0 = np.zeros((m, m))
            da0 = np.zeros(m)
            if np.any(ssm.c != 0.0) and np.any(a0_hat != 0.0):
                try:
                    da0 = np.linalg.solve(eye_m - T_0, dT @ a0_hat + dc)
                except np.linalg.LinAlgError:
                    da0 = np.zeros(m)
            s_hat = StateSpaceSensitivity(
                dT=dT.copy(), dZ=dZ.copy(), dR=dR.copy(),
                dQ=dQ.copy(), dH=dH.copy(), dc=dc.copy(), dd=dd.copy(),
                da0=da0, dP0=dP0,
            )
        elif int(info["q"]) == 0:
            R_0 = np.asarray(ssm.R, dtype=float)
            dRQR = dR @ Q_0 @ R_0.T + R_0 @ dQ @ R_0.T + R_0 @ Q_0 @ dR.T
            rhs_dP = dT @ P0_hat @ T_0.T + T_0 @ P0_hat @ dT.T + dRQR
            dP_sol = scipy.linalg.solve_discrete_lyapunov(T_0, rhs_dP)
            dP0 = 0.5 * (dP_sol + dP_sol.T)
            da0 = np.zeros(m)
            if np.any(ssm.c != 0.0) or np.any(dc != 0.0):
                try:
                    da0 = np.linalg.solve(eye_m - T_0, dT @ a0_hat + dc)
                except np.linalg.LinAlgError:
                    da0 = np.zeros(m)
            s_hat = StateSpaceSensitivity(
                dT=dT.copy(), dZ=dZ.copy(), dR=dR.copy(),
                dQ=dQ.copy(), dH=dH.copy(), dc=dc.copy(), dd=dd.copy(),
                da0=da0, dP0=dP0,
            )
        elif int(info["q"]) == m:
            if info.get("fallback_full_diffuse"):
                Q_s = np.asarray(info["Q_s"], dtype=float)
                s_hat = StateSpaceSensitivity(
                    dT=Q_s.T @ dT @ Q_s,
                    dZ=dZ @ Q_s,
                    dR=Q_s.T @ dR,
                    dQ=dQ.copy(),
                    dH=dH.copy(),
                    dc=Q_s.T @ dc,
                    dd=dd.copy(),
                    da0=np.zeros(m),
                    dP0=np.zeros((m, m)),
                )
            else:
                s_hat = StateSpaceSensitivity(
                    dT=dT.copy(), dZ=dZ.copy(), dR=dR.copy(),
                    dQ=dQ.copy(), dH=dH.copy(), dc=dc.copy(), dd=dd.copy(),
                    da0=np.zeros(m), dP0=np.zeros((m, m)),
                )
        else:
            q = int(info["q"])
            X = np.asarray(info["X"], dtype=float)
            A_11 = np.asarray(info["T_11"], dtype=float)
            A_22 = np.asarray(info["T_22"], dtype=float)
            P_22 = np.asarray(info["P_22"], dtype=float)
            a0_2 = np.asarray(info["a0_2"], dtype=float)

            G = S_inv @ dT @ S_0
            G_11 = G[:q, :q]
            G_12 = G[:q, q:]
            G_21 = G[q:, :q]
            G_22 = G[q:, q:]

            if np.any(G_21 != 0.0):
                Y_21 = scipy.linalg.solve_sylvester(A_22, -A_11, -G_21)
            else:
                Y_21 = np.zeros_like(G_21)

            if np.any(G_12 != 0.0):
                Y_12 = scipy.linalg.solve_sylvester(A_11, -A_22, -G_12)
            else:
                Y_12 = np.zeros_like(G_12)

            M = np.zeros((m, m))
            M[:q, :q] = -X @ Y_21
            M[:q, q:] = Y_12
            M[q:, :q] = Y_21

            dT_hat = np.zeros((m, m))
            dT_hat[:q, :q] = G_11 + A_11 @ M[:q, :q] - M[:q, :q] @ A_11
            dT_hat[q:, q:] = G_22

            Z_hat_0 = np.asarray(ssm_hat.Z, dtype=float)
            R_hat_0 = np.asarray(ssm_hat.R, dtype=float)
            c_hat_0 = np.asarray(ssm_hat.c, dtype=float).ravel()

            dZ_hat = dZ @ S_0 + Z_hat_0 @ M
            dR_hat = S_inv @ dR - M @ R_hat_0
            dc_hat = S_inv @ dc - M @ c_hat_0

            R_2 = R_hat_0[q:, :]
            dR_2 = dR_hat[q:, :]
            dRQR_22 = dR_2 @ Q_0 @ R_2.T + R_2 @ dQ @ R_2.T + R_2 @ Q_0 @ dR_2.T
            rhs_22 = dT_hat[q:, q:] @ P_22 @ A_22.T + A_22 @ P_22 @ dT_hat[q:, q:].T + dRQR_22
            dP_22 = scipy.linalg.solve_discrete_lyapunov(A_22, rhs_22)
            dP_22 = 0.5 * (dP_22 + dP_22.T)

            dP0_hat = np.zeros((m, m))
            dP0_hat[q:, q:] = dP_22

            da0_hat = np.zeros(m)
            if np.any(c_hat_0[q:] != 0.0) or np.any(dc_hat[q:] != 0.0):
                try:
                    da0_hat[q:] = np.linalg.solve(
                        np.eye(m - q) - A_22,
                        dT_hat[q:, q:] @ a0_2 + dc_hat[q:],
                    )
                except np.linalg.LinAlgError:
                    da0_hat[q:] = 0.0

            s_hat = StateSpaceSensitivity(
                dT=dT_hat, dZ=dZ_hat, dR=dR_hat,
                dQ=dQ.copy(), dH=dH.copy(), dc=dc_hat, dd=dd.copy(),
                da0=da0_hat, dP0=dP0_hat,
            )

        out_map[nm] = s_hat
        out_list.append(s_hat)

    return ssm_hat, diffuse_states, (out_map if is_mapping else out_list)


def kalman_score(
    y: np.ndarray,
    model: StateSpaceModel,
    sensitivities: Mapping[str, StateSpaceSensitivity] | Sequence[StateSpaceSensitivity],
    a0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    *,
    presample: int = 0,
    diffuse_states: Sequence[int] | None = None,
    dP_inf_0: Sequence[np.ndarray] | Mapping[str, np.ndarray] | None = None,
) -> tuple[float, np.ndarray]:
    r"""Compute exact analytical log-likelihood and score vector \nabla_\theta \ln L.

    Supports both standard multivariate stationary/fixed-(a0, P0) filtering and
    exact Koopman-Durbin univariate diffuse filtering (`diffuse_states`), with
    optional `presample` conditioning periods.

    Parameters
    ----------
    y : np.ndarray of shape (T_obs, n_y)
        Observed series matrix. NaN entries indicate missing values.
    model : StateSpaceModel
        Baseline state space model containing T, Z, R, Q, H, c, d.
    sensitivities : Mapping[str, StateSpaceSensitivity] or Sequence[StateSpaceSensitivity]
        Parameter sensitivity derivatives of state-space matrices.
    a0 : np.ndarray of shape (m,), optional
        Initial state mean. If None, initialized from stationary mean (or zeros if diffuse).
    P0 : np.ndarray of shape (m, m), optional
        Initial state covariance. If None, initialized from Lyapunov solution (or zeros if diffuse).
    presample : int, default 0
        Number of leading conditioning periods excluded from the scored log-likelihood and gradient.
    diffuse_states : Sequence[int], optional
        Indices of diffuse unit-root states initialized with infinite variance via Koopman-Durbin.
    dP_inf_0 : Sequence[np.ndarray] or Mapping[str, np.ndarray], optional
        Initial parameter derivatives of $P_{\infty,0}$ (defaults to zeros).

    Returns
    -------
    loglik : float
        Log-likelihood value \ln L(Y \mid \theta) over scored periods `t >= presample`.
    score : np.ndarray of shape (K,)
        Analytical gradient vector \nabla_\theta \ln L(Y \mid \theta) over scored periods `t >= presample`.
    """
    if isinstance(y, StateSpaceModel) and not isinstance(model, StateSpaceModel):
        y, model = model, y  # type: ignore[assignment]

    y_mat = np.asarray(y, dtype=float)
    if y_mat.ndim != 2:
        raise ValueError(f"y must be a 2-D array of shape (T_obs, n_y); got {y_mat.shape}")

    T_obs, n_y = y_mat.shape
    presample = int(presample)
    if presample < 0 or (T_obs > 0 and presample >= T_obs):
        raise ValueError(f"kalman_score: presample must lie in [0, {max(T_obs - 1, 0)}]; got {presample}")

    T_mat = np.asarray(model.T, dtype=float)
    Z_mat = np.asarray(model.Z, dtype=float)
    R_mat = np.asarray(model.R, dtype=float)
    Q_mat = np.asarray(model.Q, dtype=float)
    H_mat = np.asarray(model.H, dtype=float)
    c_vec = np.asarray(model.c, dtype=float).ravel()
    d_vec = np.asarray(model.d, dtype=float).ravel()

    m = T_mat.shape[0]

    if isinstance(sensitivities, Mapping):
        sens_list = list(sensitivities.values())
        sens_names = [str(k) for k in sensitivities.keys()]
    else:
        sens_list = list(sensitivities)
        sens_names = [f"#{i}" for i in range(len(sens_list))]
    _check_sensitivity_shapes(model, sens_list, sens_names)

    K = len(sens_list)
    score = np.zeros(K, dtype=float)

    diffuse_indices = sorted(set(int(idx) for idx in diffuse_states)) if diffuse_states else []
    use_exact_diffuse = bool(diffuse_indices)

    # Initial unconditional covariance P0 and mean a0
    RQR = R_mat @ Q_mat @ R_mat.T
    if P0 is None:
        if hasattr(model, "_P0") and getattr(model, "_P0") is not None:
            P_curr = np.asarray(getattr(model, "_P0"), dtype=float).copy()
        elif use_exact_diffuse:
            P_curr = np.zeros((m, m))
        else:
            try:
                P_curr = scipy.linalg.solve_discrete_lyapunov(T_mat, RQR)
                P_curr = 0.5 * (P_curr + P_curr.T)
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError, ValueError, Exception):
                P_curr = np.eye(m) * 1e6
    else:
        P_curr = np.asarray(P0, dtype=float).copy()

    if a0 is None:
        if hasattr(model, "_a0") and getattr(model, "_a0") is not None:
            a_curr = np.asarray(getattr(model, "_a0"), dtype=float).copy()
        elif use_exact_diffuse:
            a_curr = np.zeros(m)
        elif np.any(c_vec != 0.0):
            try:
                a_curr = np.linalg.solve(np.eye(m) - T_mat, c_vec)
            except np.linalg.LinAlgError:
                a_curr = np.zeros(m)
        else:
            a_curr = np.zeros(m)
    else:
        a_curr = np.asarray(a0, dtype=float).copy()

    # Initialize da0 and dP0 for each parameter
    da_curr = [np.zeros(m) for _ in range(K)]
    dP_curr = [np.zeros((m, m)) for _ in range(K)]

    for j, s in enumerate(sens_list):
        if s.da0 is not None:
            da_curr[j] = np.asarray(s.da0, dtype=float).copy()
        elif a0 is None and not use_exact_diffuse:
            if np.any(s.dT != 0.0) or np.any(s.dc != 0.0):
                try:
                    da_curr[j] = np.linalg.solve(
                        np.eye(m) - T_mat, s.dT @ a_curr + s.dc
                    )
                except np.linalg.LinAlgError:
                    da_curr[j] = np.zeros(m)

        if s.dP0 is not None:
            dP_curr[j] = np.asarray(s.dP0, dtype=float).copy()
        elif P0 is None and not use_exact_diffuse:
            dRQR = (
                s.dR @ Q_mat @ R_mat.T
                + R_mat @ s.dQ @ R_mat.T
                + R_mat @ Q_mat @ s.dR.T
            )
            rhs_dP = s.dT @ P_curr @ T_mat.T + T_mat @ P_curr @ s.dT.T + dRQR
            try:
                dP_sol = scipy.linalg.solve_discrete_lyapunov(T_mat, rhs_dP)
                dP_curr[j] = 0.5 * (dP_sol + dP_sol.T)
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError, ValueError, Exception):
                dP_curr[j] = np.zeros((m, m))

    A_inf = np.zeros((m, 0))
    dP_inf_curr = [np.zeros((m, m)) for _ in range(K)]
    if use_exact_diffuse:
        for i_d in diffuse_indices:
            P_curr[i_d, :] = 0.0
            P_curr[:, i_d] = 0.0
            for j in range(K):
                dP_curr[j][i_d, :] = 0.0
                dP_curr[j][:, i_d] = 0.0
        A_inf = np.eye(m)[:, diffuse_indices]
        if dP_inf_0 is not None:
            if isinstance(dP_inf_0, Mapping):
                for j, nm in enumerate(sens_names):
                    if nm in dP_inf_0:
                        dP_inf_curr[j] = np.asarray(dP_inf_0[nm], dtype=float).copy()
            else:
                for j, mat in enumerate(dP_inf_0):
                    dP_inf_curr[j] = np.asarray(mat, dtype=float).copy()

    log2pi = math.log(2.0 * math.pi)
    loglik = 0.0

    # Sequential forward filter and sensitivity recursion
    for t in range(T_obs):
        y_t = y_mat[t]
        obs = np.isfinite(y_t)
        n_obs = int(np.sum(obs))

        if n_obs == 0:
            # Completely missing period: propagate forward without update
            P_inf_prev = A_inf @ A_inf.T if A_inf.shape[1] > 0 else None
            a_next = T_mat @ a_curr + c_vec
            P_next = T_mat @ P_curr @ T_mat.T + RQR
            P_next = 0.5 * (P_next + P_next.T)

            for j, s in enumerate(sens_list):
                dRQR_j = (
                    s.dR @ Q_mat @ R_mat.T
                    + R_mat @ s.dQ @ R_mat.T
                    + R_mat @ Q_mat @ s.dR.T
                )
                da_curr[j] = s.dT @ a_curr + T_mat @ da_curr[j] + s.dc
                dP_curr[j] = (
                    s.dT @ P_curr @ T_mat.T
                    + T_mat @ dP_curr[j] @ T_mat.T
                    + T_mat @ P_curr @ s.dT.T
                    + dRQR_j
                )
                dP_curr[j] = 0.5 * (dP_curr[j] + dP_curr[j].T)
                if P_inf_prev is not None:
                    dP_inf_next = (
                        s.dT @ P_inf_prev @ T_mat.T
                        + T_mat @ dP_inf_curr[j] @ T_mat.T
                        + T_mat @ P_inf_prev @ s.dT.T
                    )
                    dP_inf_curr[j] = 0.5 * (dP_inf_next + dP_inf_next.T)

            if A_inf.shape[1] > 0:
                A_inf = _propagate_A_inf(T_mat, A_inf)
            a_curr = a_next
            P_curr = P_next
            continue

        # Sub-select active observables for period t
        if n_obs == n_y:
            y_obs = y_t
            Z_t = Z_mat
            d_t = d_vec
            H_t = H_mat
        else:
            y_obs = y_t[obs]
            Z_t = Z_mat[obs, :]
            d_t = d_vec[obs]
            H_t = H_mat[np.ix_(obs, obs)]

        # Exact Koopman-Durbin univariate diffuse step while A_inf has active columns
        if A_inf.shape[1] > 0:
            a_u = a_curr.copy()
            P_u = P_curr.copy()
            A_u = A_inf.copy()
            da_u = [arr.copy() for arr in da_curr]
            dP_u = [arr.copy() for arr in dP_curr]
            dP_inf_u = [arr.copy() for arr in dP_inf_curr]

            y_dm = y_obs - d_t
            has_offdiag_H = bool(np.count_nonzero(H_t - np.diag(np.diag(H_t))))
            dZ_u: list[np.ndarray] = []
            dy_u: list[np.ndarray] = []
            dh_u: list[np.ndarray] = []

            if has_offdiag_H:
                h_raw, U_h = np.linalg.eigh(H_t)
                h_diag = np.maximum(h_raw, 0.0)
                Z_u = U_h.T @ Z_t
                y_u = U_h.T @ y_dm
                diff_h = h_raw[None, :] - h_raw[:, None]
                safe_mask = np.abs(diff_h) > 1e-12
                safe_denom = np.where(safe_mask, diff_h, 1.0)

                for s in sens_list:
                    if n_obs == n_y:
                        dZ_j, dd_j, dH_j = s.dZ, s.dd, s.dH
                    else:
                        dZ_j = s.dZ[obs, :]
                        dd_j = s.dd[obs]
                        dH_j = s.dH[np.ix_(obs, obs)]
                    M_H = U_h.T @ dH_j @ U_h
                    dh_j = np.where(h_raw >= 0.0, np.diag(M_H), 0.0)
                    Omega = np.where(safe_mask, M_H / safe_denom, 0.0)
                    np.fill_diagonal(Omega, 0.0)
                    dZ_u.append(-Omega @ Z_u + U_h.T @ dZ_j)
                    dy_u.append(-Omega @ y_u - U_h.T @ dd_j)
                    dh_u.append(dh_j)
            else:
                h_diag = np.diag(H_t)
                Z_u = Z_t
                y_u = y_dm
                for s in sens_list:
                    if n_obs == n_y:
                        dZ_j, dd_j, dH_j = s.dZ, s.dd, s.dH
                    else:
                        dZ_j = s.dZ[obs, :]
                        dd_j = s.dd[obs]
                        dH_j = s.dH[np.ix_(obs, obs)]
                    dZ_u.append(dZ_j)
                    dy_u.append(-dd_j)
                    dh_u.append(np.diag(dH_j))

            remaining = list(range(n_obs))
            while remaining:
                k_next = _next_observation(Z_u, h_diag, remaining, P_u, A_u)
                if k_next is None:
                    batch, remaining = remaining, []
                else:
                    remaining.remove(k_next)
                    batch = [k_next]

                for k in batch:
                    z_k = Z_u[k]
                    v_k = float(y_u[k] - z_k @ a_u)
                    w_k = A_u.T @ z_k
                    F_inf_k = float(w_k @ w_k)
                    F_star_k = float(z_k @ P_u @ z_k + h_diag[k])
                    M_star = P_u @ z_k
                    bound = np.abs(A_u).T @ np.abs(z_k)
                    P_inf_mat = A_u @ A_u.T

                    if F_inf_k > _DIFFUSE_TOL * float(bound @ bound):
                        M_inf = A_u @ w_k
                        K0 = M_inf / F_inf_k
                        K0_K0T = np.outer(K0, K0)
                        if t >= presample:
                            loglik += -0.5 * (log2pi + math.log(F_inf_k))

                        for j in range(K):
                            dz_k = dZ_u[j][k]
                            dv_k = float(dy_u[j][k] - dz_k @ a_u - z_k @ da_u[j])
                            dM_inf = dP_inf_u[j] @ z_k + P_inf_mat @ dz_k
                            dF_inf = float(2.0 * (dz_k @ M_inf) + z_k @ dP_inf_u[j] @ z_k)
                            dM_star = dP_u[j] @ z_k + P_u @ dz_k
                            dF_star = float(2.0 * (dz_k @ M_star) + z_k @ dP_u[j] @ z_k + dh_u[j][k])
                            dK0 = (dM_inf - K0 * dF_inf) / F_inf_k

                            if t >= presample:
                                score[j] += -0.5 * (dF_inf / F_inf_k)

                            da_u[j] = da_u[j] + dK0 * v_k + K0 * dv_k
                            dK0_K0T = np.outer(dK0, K0) + np.outer(K0, dK0)
                            dK0_Mstar = np.outer(dK0, M_star) + np.outer(K0, dM_star)
                            dP_new = (
                                dP_u[j]
                                + dF_star * K0_K0T
                                + F_star_k * dK0_K0T
                                - dK0_Mstar
                                - dK0_Mstar.T
                            )
                            dP_u[j] = 0.5 * (dP_new + dP_new.T)
                            dK0_Minf = np.outer(dK0, M_inf) + np.outer(K0, dM_inf)
                            dP_inf_u[j] = dP_inf_u[j] - 0.5 * (dK0_Minf + dK0_Minf.T)

                        a_u = a_u + K0 * v_k
                        P_u = (
                            P_u
                            + F_star_k * K0_K0T
                            - np.outer(K0, M_star)
                            - np.outer(M_star, K0)
                        )
                        Q_w, _ = np.linalg.qr(w_k[:, None], mode="complete")
                        A_u = A_u @ Q_w[:, 1:]
                    else:
                        clamped = F_star_k <= 0.0
                        F_eff = 1e-10 if clamped else F_star_k
                        K_s = M_star / F_eff
                        if t >= presample:
                            loglik += -0.5 * (log2pi + math.log(F_eff) + (v_k * v_k) / F_eff)

                        for j in range(K):
                            dz_k = dZ_u[j][k]
                            dv_k = float(dy_u[j][k] - dz_k @ a_u - z_k @ da_u[j])
                            dM_star = dP_u[j] @ z_k + P_u @ dz_k
                            dF_star = (
                                0.0
                                if clamped
                                else float(2.0 * (dz_k @ M_star) + z_k @ dP_u[j] @ z_k + dh_u[j][k])
                            )
                            dK_s = (dM_star - K_s * dF_star) / F_eff

                            if t >= presample:
                                score[j] += -0.5 * (
                                    dF_star / F_eff
                                    + (2.0 * v_k * dv_k * F_eff - (v_k * v_k) * dF_star)
                                    / (F_eff * F_eff)
                                )

                            da_u[j] = da_u[j] + dK_s * v_k + K_s * dv_k
                            dK_Mstar = np.outer(dK_s, M_star) + np.outer(K_s, dM_star)
                            dP_u[j] = dP_u[j] - 0.5 * (dK_Mstar + dK_Mstar.T)

                        a_u = a_u + K_s * v_k
                        P_u = P_u - np.outer(K_s, M_star)

            # End-of-period prediction step from filtered diffuse state
            P_inf_filt = A_u @ A_u.T
            for j, s in enumerate(sens_list):
                dRQR_j = (
                    s.dR @ Q_mat @ R_mat.T
                    + R_mat @ s.dQ @ R_mat.T
                    + R_mat @ Q_mat @ s.dR.T
                )
                da_curr[j] = s.dT @ a_u + T_mat @ da_u[j] + s.dc
                dP_next_j = (
                    s.dT @ P_u @ T_mat.T
                    + T_mat @ dP_u[j] @ T_mat.T
                    + T_mat @ P_u @ s.dT.T
                    + dRQR_j
                )
                dP_curr[j] = 0.5 * (dP_next_j + dP_next_j.T)
                dP_inf_next = (
                    s.dT @ P_inf_filt @ T_mat.T
                    + T_mat @ dP_inf_u[j] @ T_mat.T
                    + T_mat @ P_inf_filt @ s.dT.T
                )
                dP_inf_curr[j] = 0.5 * (dP_inf_next + dP_inf_next.T)

            a_curr = T_mat @ a_u + c_vec
            P_curr = T_mat @ P_u @ T_mat.T + RQR
            P_curr = 0.5 * (P_curr + P_curr.T)
            A_inf = _propagate_A_inf(T_mat, A_u)
            continue

        # Baseline forecast error and covariance
        v = y_obs - Z_t @ a_curr - d_t
        F = Z_t @ P_curr @ Z_t.T + H_t
        F = 0.5 * (F + F.T)

        try:
            F_chol = np.linalg.cholesky(F)
            log_det = 2.0 * np.sum(np.log(np.diag(F_chol)))
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv = np.linalg.inv(F)
        except np.linalg.LinAlgError:
            F = F + 1e-10 * np.eye(n_obs)
            F_chol = scipy.linalg.cholesky(F, lower=True)
            log_det = 2.0 * np.sum(np.log(np.diag(F_chol)))
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv = np.linalg.inv(F)

        quad_form = float(v @ F_inv_v)
        ll_t = -0.5 * (n_obs * log2pi + log_det + quad_form)
        if t >= presample:
            loglik += ll_t

        M_t = T_mat @ P_curr @ Z_t.T
        K_t = M_t @ F_inv
        L_t = T_mat - K_t @ Z_t

        # Pre-allocate containers for step t+1 sensitivities
        da_next = [np.zeros(m) for _ in range(K)]
        dP_next = [np.zeros((m, m)) for _ in range(K)]

        # Parameter gradient updates
        for j, s in enumerate(sens_list):
            if n_obs == n_y:
                dZ_t = s.dZ
                dd_t = s.dd
                dH_t = s.dH
            else:
                dZ_t = s.dZ[obs, :]
                dd_t = s.dd[obs]
                dH_t = s.dH[np.ix_(obs, obs)]

            dv_j = -dZ_t @ a_curr - Z_t @ da_curr[j] - dd_t
            dF_j = dZ_t @ P_curr @ Z_t.T + Z_t @ dP_curr[j] @ Z_t.T + Z_t @ P_curr @ dZ_t.T + dH_t
            dF_j = 0.5 * (dF_j + dF_j.T)

            # Likelihood score contribution at t:
            # dll_t = -0.5 * [ tr(F^{-1} dF) + 2 dv' F^{-1} v - (F^{-1} v)' dF (F^{-1} v) ]
            tr_term = float(np.sum(F_inv * dF_j))  # equivalent to trace(F_inv @ dF_j)
            grad_v_term = 2.0 * float(dv_j @ F_inv_v)
            grad_F_term = float(F_inv_v @ dF_j @ F_inv_v)

            dll_j = -0.5 * (tr_term + grad_v_term - grad_F_term)
            if t >= presample:
                score[j] += dll_j

            # Sensitivities of Kalman gain and closed-loop transition
            dM_j = s.dT @ P_curr @ Z_t.T + T_mat @ dP_curr[j] @ Z_t.T + T_mat @ P_curr @ dZ_t.T
            dK_j = (dM_j - K_t @ dF_j) @ F_inv
            dL_j = s.dT - dK_j @ Z_t - K_t @ dZ_t

            dRQR_j = (
                s.dR @ Q_mat @ R_mat.T
                + R_mat @ s.dQ @ R_mat.T
                + R_mat @ Q_mat @ s.dR.T
            )

            # Joseph-stabilized covariance sensitivity update
            da_next[j] = s.dT @ a_curr + T_mat @ da_curr[j] + s.dc + dK_j @ v + K_t @ dv_j
            dP_next[j] = (
                dL_j @ P_curr @ L_t.T
                + L_t @ dP_curr[j] @ L_t.T
                + L_t @ P_curr @ dL_j.T
                + dK_j @ H_t @ K_t.T
                + K_t @ dH_t @ K_t.T
                + K_t @ H_t @ dK_j.T
                + dRQR_j
            )
            dP_next[j] = 0.5 * (dP_next[j] + dP_next[j].T)

        # Update baseline filter state and covariance for t+1
        a_curr = T_mat @ a_curr + c_vec + K_t @ v
        P_curr = L_t @ P_curr @ L_t.T + K_t @ H_t @ K_t.T + RQR
        P_curr = 0.5 * (P_curr + P_curr.T)

        da_curr = da_next
        dP_curr = dP_next

    return float(loglik), score


# ---------------------------------------------------------------------------
# Decision Rules and State Space Sensitivity Builder
# ---------------------------------------------------------------------------

def _topological_param_assignments(param_assignments: Mapping[str, Any] | None) -> list[tuple[str, Any]]:
    """Order top-level parameter assignment AST expressions so dependencies precede dependents."""
    if not param_assignments:
        return []
    keys = list(param_assignments.keys())
    key_set = set(keys)
    visited: set[str] = set()
    temp: set[str] = set()
    ordered: list[tuple[str, Any]] = []

    def visit(k: str) -> None:
        if k in visited or k in temp:
            return
        temp.add(k)
        expr = param_assignments[k]
        deps = expr.parameters() if hasattr(expr, "parameters") else set()
        for dep in keys:
            if dep != k and dep in deps and dep in key_set:
                visit(dep)
        temp.discard(k)
        visited.add(k)
        ordered.append((k, expr))

    for k in keys:
        visit(k)
    return ordered


def _propagate_dependent_params(
    base_params: Mapping[str, float],
    overrides: Mapping[str, float] | None,
    param_assignments: Mapping[str, Any] | None,
    *,
    pinned: set[str] | None = None,
) -> dict[str, float]:
    """Propagate parameter overrides through topological `dag.param_assignments`."""
    merged = {str(k): float(v) for k, v in base_params.items()}
    tainted: set[str] = set()
    if overrides:
        for k, v in overrides.items():
            ks = str(k)
            fv = float(v)
            if ks not in merged or fv != merged[ks]:
                tainted.add(ks)
            merged[ks] = fv
    if pinned:
        tainted.update(str(k) for k in pinned)
    pinned_set = {str(k) for k in pinned} if pinned is not None else set(tainted)
    if not param_assignments or not tainted:
        return merged

    for lhs, expr in _topological_param_assignments(param_assignments):
        if lhs in pinned_set:
            continue
        deps = expr.parameters() if hasattr(expr, "parameters") else set()
        if deps & tainted:
            merged[lhs] = float(expr.eval({}, merged))
            tainted.add(lhs)
    return merged


def _dependent_param_tangents(
    params_dict: Mapping[str, float],
    param_name: str,
    param_assignments: Mapping[str, Any] | None,
    *,
    pinned: set[str] | None = None,
) -> dict[str, float]:
    r"""Total derivative chain rule $\mathrm{d}\phi_k / \mathrm{d}\theta_j$ over `param_assignments`."""
    dphi: dict[str, float] = {str(k): 0.0 for k in params_dict}
    if param_name not in dphi:
        return dphi
    dphi[param_name] = 1.0
    if not param_assignments:
        return dphi
    pinned_set = ({str(k) for k in pinned} if pinned is not None else set()) | {param_name}

    for lhs, expr in _topological_param_assignments(param_assignments):
        if lhs in pinned_set:
            continue
        deps = expr.parameters() if hasattr(expr, "parameters") else set()
        active_deps = [p for p in deps if dphi.get(p, 0.0) != 0.0]
        if not active_deps:
            continue
        total = 0.0
        for p in active_deps:
            try:
                partial = float(expr.diff_param(p).eval({}, params_dict))
            except Exception:
                hp = max(1e-7, 1e-6 * abs(float(params_dict.get(p, 0.0))))
                p_up = dict(params_dict); p_up[p] = float(params_dict[p]) + hp
                p_dn = dict(params_dict); p_dn[p] = float(params_dict[p]) - hp
                partial = (float(expr.eval({}, p_up)) - float(expr.eval({}, p_dn))) / (2.0 * hp)
            total += partial * dphi[p]
        dphi[lhs] = total
    return dphi


def _re_solve_model(
    model: Any,
    params: dict,
    previous_ss: Mapping[str, float] | None = None,
    *,
    shock_cov: np.ndarray | None = None,
    pinned_params: set[str] | None = None,
) -> Any:
    """Re-solve a DSGE model at perturbed parameter values.

    Propagates topological ``dag.param_assignments`` and goes through the shared
    re-solves (:func:`puremacro.dsge.dynare._resolve_dynare_model`,
    :func:`puremacro.dsge.dynare._resolve_parsed_dag_model`,
    :func:`puremacro.dsge.build._resolve_build_model`).
    """
    dag = getattr(model, "_dag", None)
    base_params = dict(
        getattr(model, "_params", None)
        or getattr(model, "parameter_values", None)
        or (getattr(dag, "parameter_values", None) if dag is not None else None)
        or {}
    )
    param_assignments = getattr(dag, "param_assignments", None) if dag is not None else getattr(model, "param_assignments", None)
    eff_params = _propagate_dependent_params(
        base_params, params, param_assignments, pinned=pinned_params,
    )

    if getattr(model, "_dynare_equations", None) is not None:
        from puremacro.dsge.dynare import _resolve_dynare_model

        return _resolve_dynare_model(
            model, eff_params, strict=False, previous_ss=previous_ss, shock_cov=shock_cov,
        )
    elif hasattr(model, "compile_equations") and hasattr(model, "variables") and getattr(model, "_equations", None) is None:
        from puremacro.dsge.dynare import _resolve_parsed_dag_model

        return _resolve_parsed_dag_model(
            model, eff_params, strict=False, shock_cov=shock_cov,
        )
    elif getattr(model, "_equations", None) is not None:
        if hasattr(model, "solve") and getattr(model, "_dag", None) is not None:
            # NonlinearModel from read_mod
            from puremacro.dsge.dynare import _resolve_parsed_dag_model

            return _resolve_parsed_dag_model(
                model._dag, eff_params, strict=False, shock_cov=shock_cov,
            )
        from puremacro.dsge.build import _resolve_build_model

        return _resolve_build_model(model, eff_params, strict=False, previous_ss=previous_ss, shock_cov=shock_cov)
    return model


def _steady_state_derivative(
    model: Any,
    params: Mapping[str, float],
    param_name: str,
    h: float,
    *,
    param_tangents: Mapping[str, float] | None = None,
) -> np.ndarray | None:
    r"""``d ys / d theta`` by the implicit function theorem, or ``None``.

    Applies the dependent-parameter chain rule ``param_tangents`` when top-level
    ``param_assignments`` depend on ``param_name``.
    """
    from puremacro.dsge.build import _Vec, _jacobian

    variables = list(model.variables)
    shocks = list(model.shocks)
    ys = np.asarray(pd.Series(model.steady_state).reindex(variables), dtype=float)
    if not np.all(np.isfinite(ys)) or param_name not in params:
        return None
    dyn = getattr(model, "_dynare_equations", None)
    klein = getattr(model, "_equations", None)
    if dyn is None and klein is None:
        return None
    names = list(params)
    base_vals = [float(params[k]) for k in names]

    tagged = getattr(dyn, "_static_equations", None)

    def static(y, par_values):
        dtype = np.asarray(y).dtype
        y_v = _Vec(variables, y)
        e_v = _Vec(shocks, np.zeros(len(shocks), dtype=dtype), "shock")
        p_v = _Vec(names, par_values, "parameter")
        if tagged is not None:
            return tagged(y_v, y_v, y_v, e_v, p_v)
        if dyn is not None:
            return dyn(y_v, y_v, y_v, e_v, p_v)
        return klein(y_v, y_v, e_v, p_v)

    if param_tangents is not None:
        up = [base_vals[i] + h * float(param_tangents.get(nm, 0.0)) for i, nm in enumerate(names)]
        dn = [base_vals[i] - h * float(param_tangents.get(nm, 0.0)) for i, nm in enumerate(names)]
    else:
        j = names.index(param_name)
        up = list(base_vals); up[j] += h
        dn = list(base_vals); dn[j] -= h

    with np.errstate(all="ignore"):
        f_theta = (np.asarray(static(ys, up), dtype=float)
                   - np.asarray(static(ys, dn), dtype=float)) / (2.0 * h)
    if f_theta.shape != (len(variables),) or not np.all(np.isfinite(f_theta)):
        return None
    if not np.any(f_theta):
        return np.zeros(len(variables))

    c0 = getattr(model, "_A_plus", None)
    c1 = getattr(model, "_A_0", None)
    c2 = getattr(model, "_A_minus", None)
    if tagged is None and dyn is not None and c0 is not None and c1 is not None and c2 is not None:
        J = np.asarray(c0 + c1 + c2, dtype=np.float64)
    else:
        with np.errstate(all="ignore"):
            J = np.asarray(_jacobian(lambda y: static(y, base_vals), ys, len(variables),
                                    getattr(model, "method", "complex")), dtype=np.float64)
    if J.shape != (len(variables), len(variables)) or not np.all(np.isfinite(J)):
        return None
    sv = np.linalg.svd(J, compute_uv=False)
    if sv.size == 0 or not (sv[-1] > 1e-10 * sv[0]):
        return None
    dys = -np.linalg.solve(J, f_theta)
    return dys if np.all(np.isfinite(dys)) else None


def _decision_rule_and_ss_derivatives(
    model: Any,
    param_name: str,
    *,
    pinned_params: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Decision-rule, steady-state and optional shock covariance derivatives."""
    params_dict = dict(getattr(model, "_params", {}) or getattr(model, "params", {}) or {})
    computed = getattr(model, "calibrated_parameters", ())
    if param_name in computed:
        raise ValueError(f"{param_name} is computed by steady_state_model. Differentiate its inputs.")
    if computed and param_name not in params_dict:
        raise ValueError(f"Unknown calibration input {param_name!r}")
    if getattr(model, "_dynare_equations", None) is not None:
        from puremacro.dsge.dynare import _resolve_states

        if tuple(model.states) != tuple(_resolve_states(model)):
            model = _re_solve_model(model, params_dict, pinned_params=pinned_params)
            params_dict = dict(getattr(model, "_params", {}) or params_dict)
    theta_0 = float(params_dict.get(param_name, 0.0))
    h = max(1e-6, 1e-5 * abs(theta_0))

    dag = getattr(model, "_dag", None)
    param_assignments = getattr(dag, "param_assignments", None) if dag is not None else None
    eff_pinned = (set(pinned_params) if pinned_params else set()) | {param_name}
    dphi = _dependent_param_tangents(
        params_dict, param_name, param_assignments, pinned=eff_pinned,
    )

    variables = list(model.variables)
    states = list(model.states)
    shocks = list(model.shocks)
    state_idx = [variables.index(s) for s in states]

    # 1. Steady-state sensitivity via Implicit Function Theorem
    try:
        dys_ift = None if computed else _steady_state_derivative(
            model, params_dict, param_name, h, param_tangents=dphi,
        )
    except Exception:
        dys_ift = None
    dys = np.asarray(dys_ift, dtype=float) if dys_ift is not None else np.zeros(len(variables))

    p_plus = _propagate_dependent_params(
        params_dict, {param_name: theta_0 + h}, param_assignments, pinned=eff_pinned,
    )
    p_minus = _propagate_dependent_params(
        params_dict, {param_name: theta_0 - h}, param_assignments, pinned=eff_pinned,
    )

    # 2. Analytical Sylvester differentiation if lead-lag equations are available
    if (getattr(model, "_dynare_equations", None) is not None
            and dys_ift is not None
            and getattr(model, "method", "complex") == "complex"):
        from puremacro.dsge.occbin import _differentiate_dynare_eqs

        ys0 = np.asarray(pd.Series(model.steady_state).reindex(variables), dtype=float)
        ss_plus = ys0 + h * dys
        ss_minus = ys0 - h * dys

        Ap_p, A0_p, Am_p, Bu_p, _, _, _, _ = _differentiate_dynare_eqs(
            model._dynare_equations, variables, shocks, p_plus, ss_plus
        )
        Ap_m, A0_m, Am_m, Bu_m, _, _, _, _ = _differentiate_dynare_eqs(
            model._dynare_equations, variables, shocks, p_minus, ss_minus
        )

        dA_plus = (Ap_p - Ap_m) / (2.0 * h)
        dA_0 = (A0_p - A0_m) / (2.0 * h)
        dA_minus = (Am_p - Am_m) / (2.0 * h)
        dA_minus_s = dA_minus[:, state_idx]
        dB_u = (Bu_p - Bu_m) / (2.0 * h)

        A_plus = np.asarray(model._A_plus, dtype=float)
        A_0 = np.asarray(model._A_0, dtype=float)

        F = np.asarray(model.dynare_dr.ghx, dtype=float)
        L = np.asarray(model.dynare_dr.ghu, dtype=float)
        G = F[state_idx, :]
        N = L[state_idx, :]

        # State selector matrix P_s such that G = P_s @ F
        P_s = np.zeros((len(states), len(variables)))
        for i, s in enumerate(states):
            P_s[i, variables.index(s)] = 1.0

        A_hat = A_0 + A_plus @ F @ P_s
        B = A_plus
        C = G
        D = - (dA_plus @ F @ G + dA_0 @ F + dA_minus_s)

        # Solve Sylvester equation for dF = dghx
        dF = solve_sylvester_generalized(A_hat, B, C, D)

        # Solve linear system for dL = dghu
        R_u = - (dA_plus @ F @ N + A_plus @ dF @ N + dA_0 @ L + dB_u)
        try:
            dL = np.linalg.solve(A_hat, R_u)
        except np.linalg.LinAlgError:
            dL = np.linalg.lstsq(A_hat, R_u, rcond=None)[0]

        # Check if declared shocks_config depends on parameters via dag
        dQ_dep = None
        if dag is not None and any(dag.shocks_config.get(k) for k in ("stderrs", "variances", "covariances", "correlations")):
            from puremacro.dsge.model import _evaluate_covariance

            q_p = _evaluate_covariance(dag.shocks_config, shocks, p_plus, getattr(model, "_shock_cov", None))
            q_m = _evaluate_covariance(dag.shocks_config, shocks, p_minus, getattr(model, "_shock_cov", None))
            diff_q = (q_p - q_m) / (2.0 * h)
            if np.any(diff_q != 0.0):
                dQ_dep = diff_q

        return dF, dL, dys, dQ_dep

    # 3. Re-solve when the static derivative is unavailable, or when the
    # model requires finite differences (e.g. non-holomorphic equations).
    prev_plus = prev_minus = None
    if dys_ift is not None:
        ys0 = np.asarray(pd.Series(model.steady_state).reindex(variables), dtype=float)
        prev_plus = dict(zip(variables, ys0 + h * dys))
        prev_minus = dict(zip(variables, ys0 - h * dys))
    m_plus = _re_solve_model(model, p_plus, previous_ss=prev_plus, pinned_params=eff_pinned)
    m_minus = _re_solve_model(model, p_minus, previous_ss=prev_minus, pinned_params=eff_pinned)
    dQ = None
    if computed:
        if not m_plus.is_determinate or not m_minus.is_determinate or m_plus.states != m_minus.states:
            raise ValueError(f"No common determinate solution near calibration input {param_name!r}")
        if m_plus._shock_cov is not None and m_minus._shock_cov is not None:
            dQ = (m_plus._shock_cov - m_minus._shock_cov) / (2.0 * h)
    if dys_ift is None:
        dys = (
            np.asarray(pd.Series(m_plus.steady_state).reindex(variables), dtype=float)
            - np.asarray(pd.Series(m_minus.steady_state).reindex(variables), dtype=float)
        ) / (2.0 * h)
    if hasattr(m_plus, "dynare_dr") and m_plus.dynare_dr is not None:
        ghx_p = np.asarray(m_plus.dynare_dr.ghx, dtype=float)
        ghx_m = np.asarray(m_minus.dynare_dr.ghx, dtype=float)
        ghu_p = np.asarray(m_plus.dynare_dr.ghu, dtype=float)
        ghu_m = np.asarray(m_minus.dynare_dr.ghu, dtype=float)
        return (ghx_p - ghx_m) / (2.0 * h), (ghu_p - ghu_m) / (2.0 * h), dys, dQ

    if hasattr(m_plus, "solution") and hasattr(m_plus.solution, "G"):
        G_p = np.asarray(m_plus.solution.G, dtype=float)
        G_m = np.asarray(m_minus.solution.G, dtype=float)
        N_p = np.asarray(m_plus.solution.N, dtype=float)
        N_m = np.asarray(m_minus.solution.N, dtype=float)
        return (G_p - G_m) / (2.0 * h), (N_p - N_m) / (2.0 * h), dys, dQ

    raise ValueError("Model does not expose decision rules.")


def compute_decision_rule_derivatives(
    model: Any,
    param_name: str,
    h_eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute analytical parameter derivatives of decision rules \frac{\partial ghx}{\partial \theta} and \frac{\partial ghu}{\partial \theta}.

    Parameters
    ----------
    model : LinearModel
        The solved first-order DSGE model.
    param_name : str
        The structural parameter name to differentiate.
    h_eps : float, default 1e-7
        Probe step for differentiation.

    Returns
    -------
    dghx : np.ndarray of shape (N_var, N_states)
        Derivative \frac{\partial ghx}{\partial \theta}.
    dghu : np.ndarray of shape (N_var, N_shocks)
        Derivative \frac{\partial ghu}{\partial \theta}.

    Notes
    -----
    For regular complex-step models the policy derivative is obtained from
    a generalized Sylvester equation; its structural matrix derivatives
    use central parameter differences and an implicit steady-state derivative.
    Other models, including those with parameters computed by
    ``steady_state_model``, are re-solved at ``theta +- h``. Differentiate
    calibration inputs to account for their effect on all outputs. A ``build_dynare`` /
    ``load_mod`` model uses the re-solve state set
    (:func:`puremacro.dsge.dynare._resolve_states`): the
    model's states plus every variable that enters with a lag. ``N_states``
    is the size of that set, which exceeds ``len(model.states)`` when a lag
    coefficient is 0 at the calibration; the derivative with respect to that
    coefficient is then non-zero, as it must be. ``h_eps`` is unused (the
    step is ``max(1e-6, 1e-5 |theta|)``) and kept for backward compatibility.
    """
    dghx, dghu, _, _ = _decision_rule_and_ss_derivatives(model, param_name)
    return dghx, dghu


def _parse_noise_param_spec(
    name: str,
    shocks: Sequence[str],
    obs: Sequence[str],
    model: Any = None,
) -> tuple[str | None, tuple[str, ...]]:
    """Classify `SE_*`, `ME_*`, `CORR_*`, or `stderr_*` noise parameter names."""
    ep = getattr(model, "_estimated_params", None) if model is not None else None
    if ep is None and model is not None:
        ep = getattr(model, "estimated_params", None)
    for spec in getattr(ep, "specs", ()) or ():
        if str(spec.name) == name and spec.kind != "param":
            return str(spec.kind), tuple(spec.target)

    if name.startswith("ME_") and name[3:] in obs:
        return "stderr_obs", (name[3:],)
    if name.startswith("SE_") and name[3:] in shocks:
        return "stderr_shock", (name[3:],)
    if name.startswith("stderr_") and name[7:] in obs:
        return "stderr_obs", (name[7:],)
    if name.startswith("stderr_") and name[7:] in shocks:
        return "stderr_shock", (name[7:],)
    if name.startswith("CORR_"):
        rest = name[5:]
        for s1 in shocks:
            if rest.startswith(s1 + "_"):
                s2 = rest[len(s1) + 1:]
                if s2 in shocks and s2 != s1:
                    return "corr_shock", (s1, s2)
        for o1 in obs:
            if rest.startswith(o1 + "_"):
                o2 = rest[len(o1) + 1:]
                if o2 in obs and o2 != o1:
                    return "corr_obs", (o1, o2)
    return None, ()


def build_state_space_sensitivities(
    model: Any,
    varobs: Sequence[str],
    param_names: Sequence[str],
    shock_cov: np.ndarray | None = None,
    measurement_errors: Mapping[str, float] | np.ndarray | None = None,
    *,
    loglinear: bool = False,
    prefilter: bool = False,
    pinned_params: set[str] | None = None,
) -> StateSpaceSensitivities:
    r"""Build StateSpaceSensitivity objects for structural, shock-scale, ME, and correlation parameters."""
    from puremacro.dsge.observation import make_state_space_from_varobs

    if getattr(model, "_dynare_equations", None) is not None:
        from puremacro.dsge.dynare import _resolve_states

        if tuple(model.states) != tuple(_resolve_states(model)):
            model = _re_solve_model(
                model,
                dict(getattr(model, "_params", None) or {}),
                shock_cov=shock_cov,
                pinned_params=pinned_params,
            )

    obs = list(varobs)
    n_obs = len(obs)
    shocks = list(model.shocks)
    n_e = len(shocks)
    states = list(model.states)
    n_s = len(states)
    variables = list(model.variables)
    m_dim = n_s + n_e

    me_arg: Any = measurement_errors
    H_override: np.ndarray | None = None
    if isinstance(measurement_errors, np.ndarray) and measurement_errors.ndim == 2:
        H_override = np.asarray(measurement_errors, dtype=float)
        me_arg = None

    raw_ssm = make_state_space_from_varobs(
        model, obs, shock_cov=shock_cov, measurement_error=me_arg, prefilter=False,
    )
    if H_override is not None:
        raw_ssm.H = H_override.copy()

    Z_raw = np.asarray(raw_ssm.Z, dtype=float).copy()
    d_raw = np.asarray(raw_ssm.d, dtype=float).copy()

    if loglinear:
        ys_obs = np.array([float(model.steady_state[o]) for o in obs], dtype=float)
        if np.any(~np.isfinite(ys_obs)) or np.any(ys_obs <= 0.0):
            raise ValueError("loglinear=True requires strictly positive finite steady states for varobs")
        Z_eff = Z_raw / ys_obs[:, None]
        d_eff = np.zeros(n_obs) if prefilter else np.log(ys_obs)
        base_ssm = StateSpaceModel(
            T=raw_ssm.T, Z=Z_eff, Q=raw_ssm.Q, H=raw_ssm.H,
            R=raw_ssm.R, c=raw_ssm.c, d=d_eff,
        )
    elif prefilter:
        base_ssm = StateSpaceModel(
            T=raw_ssm.T, Z=Z_raw, Q=raw_ssm.Q, H=raw_ssm.H,
            R=raw_ssm.R, c=raw_ssm.c, d=np.zeros(n_obs),
        )
    else:
        base_ssm = raw_ssm

    sens_dict = StateSpaceSensitivities()
    sens_dict.state_space = base_ssm
    sens_dict.model = model

    known_params = set(getattr(model, "_params", None) or getattr(model, "params", None) or {})
    structural_pinned = (set(pinned_params) if pinned_params else set()) | (set(param_names) & known_params)

    for name in param_names:
        dT = np.zeros((m_dim, m_dim))
        dZ = np.zeros((n_obs, m_dim))
        dR = np.zeros((m_dim, n_e))
        dQ = np.zeros((n_e, n_e))
        dH = np.zeros((n_obs, n_obs))
        dc = np.zeros(m_dim)
        dd = np.zeros(n_obs)

        kind, target = (None, ()) if name in known_params else _parse_noise_param_spec(name, shocks, obs, model)

        # Case 1: Measurement error standard deviation (ME_<obs> or stderr_<obs>)
        if kind == "stderr_obs":
            obs_nm = target[0]
            k = obs.index(obs_nm)
            if isinstance(measurement_errors, Mapping) and obs_nm in measurement_errors:
                sigma_me = float(measurement_errors[obs_nm])
            else:
                sigma_me = math.sqrt(max(float(base_ssm.H[k, k]), 0.0))
            dH[k, k] = 2.0 * sigma_me
            if sigma_me > 0.0:
                for l_idx in range(n_obs):
                    if l_idx != k and base_ssm.H[k, l_idx] != 0.0:
                        dH[k, l_idx] = dH[l_idx, k] = float(base_ssm.H[k, l_idx]) / sigma_me
            sens_dict[name] = StateSpaceSensitivity(
                dT=dT, dZ=dZ, dR=dR, dQ=dQ, dH=dH, dc=dc, dd=dd
            )
            continue

        # Case 2: Shock standard deviation (SE_<shock> or stderr_<shock>)
        if kind == "stderr_shock":
            sh_nm = target[0]
            k = shocks.index(sh_nm)
            sigma_s = math.sqrt(max(float(base_ssm.Q[k, k]), 0.0))
            dQ[k, k] = 2.0 * sigma_s
            if sigma_s > 0.0:
                for l_idx in range(n_e):
                    if l_idx != k and base_ssm.Q[k, l_idx] != 0.0:
                        dQ[k, l_idx] = dQ[l_idx, k] = float(base_ssm.Q[k, l_idx]) / sigma_s
            sens_dict[name] = StateSpaceSensitivity(
                dT=dT, dZ=dZ, dR=dR, dQ=dQ, dH=dH, dc=dc, dd=dd
            )
            continue

        # Case 3: Shock correlation (CORR_<s1>_<s2>)
        if kind == "corr_shock":
            i_s, j_s = shocks.index(target[0]), shocks.index(target[1])
            sig_i = math.sqrt(max(float(base_ssm.Q[i_s, i_s]), 0.0))
            sig_j = math.sqrt(max(float(base_ssm.Q[j_s, j_s]), 0.0))
            dQ[i_s, j_s] = dQ[j_s, i_s] = sig_i * sig_j
            sens_dict[name] = StateSpaceSensitivity(
                dT=dT, dZ=dZ, dR=dR, dQ=dQ, dH=dH, dc=dc, dd=dd
            )
            continue

        # Case 4: Measurement-error correlation (CORR_<o1>_<o2>)
        if kind == "corr_obs":
            i_o, j_o = obs.index(target[0]), obs.index(target[1])
            sig_i = math.sqrt(max(float(base_ssm.H[i_o, i_o]), 0.0))
            sig_j = math.sqrt(max(float(base_ssm.H[j_o, j_o]), 0.0))
            dH[i_o, j_o] = dH[j_o, i_o] = sig_i * sig_j
            sens_dict[name] = StateSpaceSensitivity(
                dT=dT, dZ=dZ, dR=dR, dQ=dQ, dH=dH, dc=dc, dd=dd
            )
            continue

        # Case 5: Structural parameter
        dghx, dghu, dys, d_cov = _decision_rule_and_ss_derivatives(
            model, name, pinned_params=structural_pinned,
        )
        if shock_cov is None and d_cov is not None:
            dQ = d_cov

        state_indices = [variables.index(s) for s in states]
        obs_indices = [variables.index(o) for o in obs]

        dT[:n_s, :n_s] = dghx[state_indices, :]
        dT[:n_s, n_s:] = dghu[state_indices, :]

        dZ_raw = np.zeros((n_obs, m_dim))
        dZ_raw[:, :n_s] = dghx[obs_indices, :]
        dZ_raw[:, n_s:] = dghu[obs_indices, :]

        units = getattr(model, "units", {}) or {}
        ys = np.asarray(
            pd.Series(model.steady_state).reindex(variables), dtype=float
        )
        if loglinear:
            for k, r in enumerate(obs_indices):
                yk = float(ys[r])
                dyk = float(dys[r])
                dZ[k, :] = (dZ_raw[k, :] * yk - Z_raw[k, :] * dyk) / (yk * yk)
                dd[k] = 0.0 if prefilter else (dyk / yk)
        else:
            dZ = dZ_raw
            if not prefilter:
                for k, (o, r) in enumerate(zip(obs, obs_indices)):
                    if units.get(o, "level") == "log":
                        dd[k] = dys[r] / ys[r] if ys[r] > 0 else 0.0
                    else:
                        dd[k] = dys[r]

        sens_dict[name] = StateSpaceSensitivity(
            dT=dT, dZ=dZ, dR=dR, dQ=dQ, dH=dH, dc=dc, dd=dd
        )

    return sens_dict


# ---------------------------------------------------------------------------
# Diagnostics and Result Containers
# ---------------------------------------------------------------------------

@dataclass
class ScoreDiagnosticsResult(_TabularResultMixin):
    """Diagnostic report for analytical likelihood gradients against numerical verification."""

    loglik: float
    gradient: np.ndarray
    param_names: tuple[str, ...]
    elapsed_sec: float
    verification_df: pd.DataFrame | None = None

    def verify_numerical_gradient(
        self,
        y: np.ndarray,
        ssm_func: Callable[[dict], StateSpaceModel],
        base_params: dict,
        h: float = 1e-6,
    ) -> pd.DataFrame:
        """Compare analytical gradient against 5-point central finite differences."""
        names = self.param_names
        K = len(names)
        records = []

        for i, nm in enumerate(names):
            val0 = float(base_params[nm])
            step = max(h, h * abs(val0))

            def eval_ll(delta: float) -> float:
                p = dict(base_params)
                p[nm] = val0 + delta
                ssm = ssm_func(p)
                from puremacro.state_space import kalman_filter
                R = np.asarray(ssm.R, dtype=float)
                RQR = R @ ssm.Q @ R.T
                P0 = scipy.linalg.solve_discrete_lyapunov(ssm.T, RQR)
                a0 = np.linalg.solve(np.eye(ssm.T.shape[0]) - ssm.T, np.asarray(ssm.c, dtype=float))
                out = kalman_filter(y, ssm, a0=a0, P0=P0)
                return float(out["loglik"])

            f_p2 = eval_ll(2 * step)
            f_p1 = eval_ll(step)
            f_m1 = eval_ll(-step)
            f_m2 = eval_ll(-2 * step)

            fd_score = (-f_p2 + 8 * f_p1 - 8 * f_m1 + f_m2) / (12 * step)
            an_score = float(self.gradient[i])

            abs_err = abs(an_score - fd_score)
            rel_err = abs_err / max(1.0, abs(fd_score))
            passed = rel_err < 1e-4 or abs_err < 1e-5

            records.append({
                "parameter": nm,
                "analytical": an_score,
                "numerical_fd": fd_score,
                "abs_error": abs_err,
                "rel_error": rel_err,
                "status": "PASS" if passed else "WARN",
            })

        df = pd.DataFrame(records)
        self.verification_df = df
        return df

    def to_markdown(self) -> str:
        """Format score diagnostics as a clean Markdown table."""
        if self.verification_df is not None:
            return _df_to_markdown(self.verification_df, digits=6)
        df = pd.DataFrame({
            "parameter": list(self.param_names),
            "score": list(self.gradient),
        })
        return _df_to_markdown(df, digits=6)

    def to_latex(self) -> str:
        """Format score diagnostics as LaTeX tabular."""
        df = self.verification_df if self.verification_df is not None else pd.DataFrame({
            "parameter": list(self.param_names),
            "score": list(self.gradient),
        })
        return _df_to_latex(df, digits=6)

    def to_typst(self) -> str:
        """Format score diagnostics as Typst table."""
        df = self.verification_df if self.verification_df is not None else pd.DataFrame({
            "parameter": list(self.param_names),
            "score": list(self.gradient),
        })
        return _df_to_typst(df, digits=6)


# ---------------------------------------------------------------------------
# Combined Posterior and Analytical Gradient Evaluator
# ---------------------------------------------------------------------------

def log_posterior_and_gradient(
    vec: np.ndarray,
    names: Sequence[str],
    model_template: Any,
    y_data: np.ndarray,
    varobs: Sequence[str],
    priors: dict,
    fixed_params: dict | None = None,
    *,
    presample: int = 0,
    lik_init: str | int = "stationary",
    loglinear: bool = False,
    prefilter: bool = False,
    measurement_errors: Mapping[str, float] | np.ndarray | None = None,
    diffuse_scale: float = 10.0,
    harvey_scale_factor: float = 1e7,
    diffuse_filter: bool = False,
) -> tuple[float, np.ndarray]:
    r"""Evaluate combined log-posterior \ln p(\theta \mid Y) and analytical gradient \nabla_\theta \ln p(\theta \mid Y)."""
    base_params = dict(
        getattr(model_template, "_params", None)
        or getattr(model_template, "parameter_values", None)
        or {}
    )
    shocks = list(getattr(model_template, "shocks", ()) or ())
    obs = list(varobs)

    conflicts = set(getattr(model_template, "calibrated_parameters", ())).intersection(
        set(names).union(fixed_params or {})
    )
    if conflicts:
        raise ValueError(
            f"Parameters computed by steady_state_model cannot be estimated or fixed: {sorted(conflicts)}"
        )

    # Validate parameter names (structural + SE_*/ME_*/CORR_*, and stderr_* when priors are supplied)
    unsupported: list[str] = []
    noise_specs: dict[str, tuple[str, tuple[str, ...]]] = {}
    for nm in names:
        if nm in base_params:
            continue
        if not priors and nm.startswith("stderr_"):
            unsupported.append(nm)
            continue
        kind, target = _parse_noise_param_spec(nm, shocks, obs, model_template)
        if kind is None:
            unsupported.append(nm)
        else:
            noise_specs[nm] = (kind, target)

    if unsupported:
        raise ValueError(
            "log_posterior_and_gradient supports structural parameters only; "
            f"unsupported names: {sorted(unsupported)}. Use model.estimate for noise "
            "scale or correlation parameters."
        )

    all_draw_values: dict[str, float] = dict(base_params)
    if fixed_params:
        for k, v in fixed_params.items():
            all_draw_values[str(k)] = float(v)
    for nm, v in zip(names, vec):
        all_draw_values[str(nm)] = float(v)

    # 1. Log-prior and prior gradient
    if priors:
        lp = log_prior(all_draw_values, priors)
        if not math.isfinite(lp):
            return -math.inf, np.zeros(len(names))
        g_prior = grad_log_prior(vec, priors, names)
    else:
        lp = 0.0
        g_prior = np.zeros(len(names), dtype=float)

    # Split structural parameters vs shock/measurement covariances
    structural_overrides: dict[str, float] = {}
    se_shocks: dict[str, float] = {}
    corr_shocks: dict[tuple[str, str], float] = {}
    me_obs: dict[str, float] = {}
    if isinstance(measurement_errors, Mapping):
        me_obs.update({str(k): float(v) for k, v in measurement_errors.items()})
    corr_obs: dict[tuple[str, str], float] = {}

    active_inputs = dict(fixed_params or {})
    for nm, v in zip(names, vec):
        active_inputs[str(nm)] = float(v)

    for nm, val in active_inputs.items():
        fval = float(val)
        if nm in base_params:
            structural_overrides[nm] = fval
            continue
        kind, target = noise_specs.get(nm) or _parse_noise_param_spec(nm, shocks, obs, model_template)
        if kind == "stderr_shock":
            if fval < 0.0:
                return -math.inf, np.zeros(len(names))
            se_shocks[target[0]] = fval
        elif kind == "stderr_obs":
            if fval < 0.0:
                return -math.inf, np.zeros(len(names))
            me_obs[target[0]] = fval
        elif kind == "corr_shock":
            if not (-1.0 < fval < 1.0):
                return -math.inf, np.zeros(len(names))
            corr_shocks[(target[0], target[1])] = fval
        elif kind == "corr_obs":
            if not (-1.0 < fval < 1.0):
                return -math.inf, np.zeros(len(names))
            corr_obs[(target[0], target[1])] = fval

    # Build Q override if shock scales/correlations are estimated or fixed
    cov_Q: np.ndarray | None = None
    if se_shocks or corr_shocks:
        n_e = len(shocks)
        base_Q = getattr(model_template, "_shock_cov", None)
        if base_Q is None:
            base_Q = getattr(model_template, "shock_cov", None)
        Q_mat = np.eye(n_e) if base_Q is None else np.array(base_Q, dtype=float, copy=True)
        Q_mat = 0.5 * (Q_mat + Q_mat.T)
        sd_e = np.sqrt(np.clip(np.diag(Q_mat), 0.0, None))
        with np.errstate(all="ignore"):
            denom = np.outer(sd_e, sd_e)
            C_e = np.where(denom > 0.0, Q_mat / denom, np.eye(n_e))
        np.fill_diagonal(C_e, 1.0)
        for sh_nm, s_val in se_shocks.items():
            sd_e[shocks.index(sh_nm)] = s_val
        for (s1, s2), r_val in corr_shocks.items():
            i1, i2 = shocks.index(s1), shocks.index(s2)
            C_e[i1, i2] = C_e[i2, i1] = r_val
        if n_e > 0:
            try:
                np.linalg.cholesky(C_e)
            except np.linalg.LinAlgError:
                return -math.inf, np.zeros(len(names))
        cov_Q = np.outer(sd_e, sd_e) * C_e
        cov_Q = 0.5 * (cov_Q + cov_Q.T)

    # Build H override if measurement error scales/correlations are active
    me_arg: Mapping[str, float] | np.ndarray | None = measurement_errors
    if corr_obs:
        n_o = len(obs)
        if isinstance(measurement_errors, np.ndarray) and measurement_errors.ndim == 2:
            H_base = np.array(measurement_errors, dtype=float, copy=True)
        else:
            sd0 = np.array([float(me_obs.get(o, 0.0)) for o in obs], dtype=float)
            H_base = np.diag(sd0 ** 2)
        sd_o = np.sqrt(np.clip(np.diag(H_base), 0.0, None))
        with np.errstate(all="ignore"):
            denom_o = np.outer(sd_o, sd_o)
            C_o = np.where(denom_o > 0.0, H_base / denom_o, np.eye(n_o))
        np.fill_diagonal(C_o, 1.0)
        for o_nm, s_val in me_obs.items():
            sd_o[obs.index(o_nm)] = s_val
        for (o1, o2), r_val in corr_obs.items():
            i1, i2 = obs.index(o1), obs.index(o2)
            C_o[i1, i2] = C_o[i2, i1] = r_val
        try:
            np.linalg.cholesky(C_o)
        except np.linalg.LinAlgError:
            return -math.inf, np.zeros(len(names))
        H_mat = np.outer(sd_o, sd_o) * C_o
        me_arg = 0.5 * (H_mat + H_mat.T)
    elif me_obs:
        me_arg = me_obs

    pinned_structural = set(structural_overrides.keys())

    # 2. Re-solve model at current parameters
    try:
        m_curr = _re_solve_model(
            model_template,
            structural_overrides,
            shock_cov=cov_Q,
            pinned_params=pinned_structural,
        )
        if not getattr(m_curr, "is_determinate", True):
            return -math.inf, np.zeros(len(names))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        return -math.inf, np.zeros(len(names))

    # 3. Build state-space and sensitivities, and evaluate Kalman score
    try:
        sens = build_state_space_sensitivities(
            m_curr,
            varobs,
            names,
            shock_cov=cov_Q,
            measurement_errors=me_arg,
            loglinear=loglinear,
            prefilter=prefilter,
            pinned_params=pinned_structural,
        )
        ssm = sens.state_space
        assert ssm is not None

        eff_mode = "exact_diffuse" if diffuse_filter else lik_init
        if eff_mode == "diffuse":
            # Match estimate.py: stationary models use diffuse_scale * I, unit-root models use exact_diffuse
            eigvals = np.linalg.eigvals(ssm.T)
            rho = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
            if math.isfinite(rho) and rho < 1.0 - 1e-8:
                m_dim = ssm.T.shape[0]
                P0_fixed = float(diffuse_scale) * np.eye(m_dim)
                assert ssm.c is not None
                a0_fixed = (
                    np.linalg.solve(np.eye(m_dim) - ssm.T, ssm.c)
                    if np.any(ssm.c != 0.0)
                    else np.zeros(m_dim)
                )
                for s_item in sens.values():
                    s_item.dP0 = np.zeros((m_dim, m_dim))
                    if np.any(ssm.c != 0.0) or np.any(s_item.dc != 0.0):
                        s_item.da0 = np.linalg.solve(
                            np.eye(m_dim) - ssm.T, s_item.dT @ a0_fixed + s_item.dc,
                        )
                    else:
                        s_item.da0 = np.zeros(m_dim)
                ll, g_ll = kalman_score(
                    y_data, ssm, sens, a0=a0_fixed, P0=P0_fixed, presample=presample,
                )
            else:
                ssm_hat, diff_states, sens_hat = _decouple_diffuse_sensitivities(
                    ssm, sens, lik_init="exact_diffuse",
                )
                ll, g_ll = kalman_score(
                    y_data, ssm_hat, sens_hat,
                    a0=ssm_hat._a0, P0=ssm_hat._P0,
                    presample=presample, diffuse_states=diff_states,
                )
        elif eff_mode == "stationary":
            eigvals = np.linalg.eigvals(ssm.T)
            rho = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
            if math.isfinite(rho) and rho < 1.0 - 1e-8:
                ll, g_ll = kalman_score(y_data, ssm, sens, presample=presample)
            else:
                ssm_hat, diff_states, sens_hat = _decouple_diffuse_sensitivities(
                    ssm, sens, lik_init="exact_diffuse",
                )
                ll, g_ll = kalman_score(
                    y_data, ssm_hat, sens_hat,
                    a0=ssm_hat._a0, P0=ssm_hat._P0,
                    presample=presample, diffuse_states=diff_states,
                )
        else:
            ssm_hat, diff_states, sens_hat = _decouple_diffuse_sensitivities(
                ssm,
                sens,
                lik_init=eff_mode,
                harvey_scale_factor=harvey_scale_factor,
                diffuse_filter=diffuse_filter,
            )
            ll, g_ll = kalman_score(
                y_data, ssm_hat, sens_hat,
                a0=ssm_hat._a0, P0=ssm_hat._P0,
                presample=presample, diffuse_states=diff_states,
            )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
        return -math.inf, np.zeros(len(names))

    if not math.isfinite(ll) or not np.all(np.isfinite(g_ll)):
        return -math.inf, np.zeros(len(names))

    total_log_post = float(ll + lp)
    total_grad = g_ll + g_prior

    return total_log_post, total_grad
