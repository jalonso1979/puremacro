"""Analytical first-order stoch_simul and exact Schur-Sylvester diffuse state-space decoupling."""
from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.linalg import schur

from ..state_space import StateSpaceModel, _kalman_filter, kalman_filter, kalman_smoother
from ._moments import conditional_fevd, first_order_moments
from ._reporting import check_irf_names
from ._results import StochSimulResult, TheoreticalMomentsResult
from .steady import StructuralSingularityError, _ALLOW_SINGULAR


_VALID_LIK_INIT = (
    1, 2, 3, "1", "2", "3",
    "stationary", "diffuse", "harvey_kappa", "exact_diffuse", "full_diffuse", "auto",
)


def _build_diffuse_dsge_ssm(
    ssm: StateSpaceModel,
    *,
    lik_init: str | int = "exact_diffuse",
    unit_root_tol: float = 1e-8,
    harvey_scale_factor: float = 1e7,
    diffuse_filter: bool = False,
) -> tuple[StateSpaceModel, list[int], np.ndarray]:
    """Decouple nonstationary and stationary DSGE state blocks via real Schur + Sylvester.

    Returns ``(ssm_hat, diffuse_states, S)`` where ``alpha_t = S @ alpha_hat_t``,
    ``diffuse_states`` indexes the leading unit/nonstationary block in ``ssm_hat``,
    and ``ssm_hat`` carries ``._a0``, ``._P0``, ``._S``, ``._S_inv``, and ``._schur_info``
    for zero-edit exact Koopman-Durbin filtering/smoothing in ``puremacro.state_space``.
    """
    if isinstance(lik_init, bool) or lik_init not in _VALID_LIK_INIT:
        raise ValueError(
            f"Unsupported lik_init={lik_init!r}; expected 1, 2, 3, 'stationary', "
            "'harvey_kappa', 'diffuse', 'exact_diffuse', 'full_diffuse', or 'auto'."
        )
    mode = "exact_diffuse" if diffuse_filter else lik_init
    if mode in (1, "1"):
        mode = "stationary"
    elif mode in (2, "2"):
        mode = "harvey_kappa"
    elif mode in (3, "3", "diffuse"):
        mode = "exact_diffuse"

    T = np.asarray(ssm.T, dtype=float)
    Z = np.asarray(ssm.Z, dtype=float)
    R = np.asarray(ssm.R, dtype=float)
    Q = np.asarray(ssm.Q, dtype=float)
    H = np.asarray(ssm.H, dtype=float)
    c = np.asarray(ssm.c, dtype=float).ravel()
    d = np.asarray(ssm.d, dtype=float).ravel()
    m = T.shape[0]
    eye_m = np.eye(m)

    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(Z))
            and np.all(np.isfinite(R)) and np.all(np.isfinite(Q))
            and np.all(np.isfinite(H)) and np.all(np.isfinite(c))
            and np.all(np.isfinite(d))):
        raise ValueError("State-space matrices contain non-finite entries.")

    if mode == "stationary":
        eigvals = np.linalg.eigvals(T)
        rho = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
        if not math.isfinite(rho) or rho >= 1.0 - unit_root_tol:
            raise ValueError("lik_init=1 requires a stationary transition and finite covariance")
        RQR = R @ Q @ R.T
        P0 = scipy.linalg.solve_discrete_lyapunov(T, RQR)
        P0 = 0.5 * (P0 + P0.T)
        resid = float(np.max(np.abs(P0 - T @ P0 @ T.T - RQR))) if m else 0.0
        scale = max(1.0, float(np.max(np.abs(P0)))) if m else 1.0
        if not np.all(np.isfinite(P0)) or resid > 1e-6 * scale:
            raise ValueError("lik_init=1 requires a stationary transition and finite covariance")
        a0 = np.linalg.solve(eye_m - T, c) if np.any(c != 0.0) else np.zeros(m)
        if not np.all(np.isfinite(a0)):
            raise ValueError("lik_init=1 requires a stationary transition and finite covariance")
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = a0
        ssm_out._P0 = P0
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = {
            "q": 0, "Q_s": eye_m, "X": np.zeros((0, m)),
            "T_11": np.zeros((0, 0)), "T_22": T, "P_22": P0, "a0_2": a0,
        }
        return ssm_out, [], eye_m

    if mode == "harvey_kappa":
        kappa = float(harvey_scale_factor)
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError(f"Harvey_scale_factor must be positive and finite, got {harvey_scale_factor!r}")
        P0 = kappa * eye_m
        a0 = np.zeros(m)
        if np.any(c != 0.0):
            try:
                eigvals = np.linalg.eigvals(T)
                if eigvals.size == 0 or float(np.max(np.abs(eigvals))) < 1.0 - unit_root_tol:
                    cand_a0 = np.linalg.solve(eye_m - T, c)
                    if np.all(np.isfinite(cand_a0)):
                        a0 = cand_a0
            except np.linalg.LinAlgError:
                pass
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = a0
        ssm_out._P0 = P0
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = None
        return ssm_out, [], eye_m

    if mode == "full_diffuse":
        a0 = np.zeros(m)
        P0 = np.zeros((m, m))
        diffuse_states = list(range(m))
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = a0
        ssm_out._P0 = P0
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = {
            "q": m, "Q_s": eye_m, "X": np.zeros((m, 0)),
            "T_11": T, "T_22": np.zeros((0, 0)),
            "P_22": np.zeros((0, 0)), "a0_2": np.zeros(0),
        }
        return ssm_out, diffuse_states, eye_m

    # mode in ("exact_diffuse", "auto"): Orthogonal Real Schur + Sylvester block decoupling
    if m == 0:
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = np.zeros(0)
        ssm_out._P0 = np.zeros((0, 0))
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = {
            "q": 0, "Q_s": eye_m, "X": np.zeros((0, 0)),
            "T_11": np.zeros((0, 0)), "T_22": T, "P_22": np.zeros((0, 0)), "a0_2": np.zeros(0),
        }
        return ssm_out, [], eye_m

    T_s, Q_s, q_raw = schur(
        T,
        output="real",
        sort=lambda re_part, im_part: np.hypot(re_part, im_part) >= 1.0 - unit_root_tol,
    )
    q = int(q_raw)

    # A double unit root with one eigenvector can split by O(sqrt(eps))
    # under an O(eps) perturbation. Splitting its Jordan chain across the
    # Sylvester equation would make the change of basis nearly singular.
    # Check the isolated pair's trace and backward error before regrouping.
    if 0 < q < m:
        eps = np.finfo(float).eps
        radius = 4 * math.sqrt(eps)
        diagonal = np.diag(T_s)
        regroup = []
        for root in (1.0, -1.0):
            if not (np.any(abs(diagonal[:q] - root) < radius)
                    and np.any(abs(diagonal[q:] - root) < radius)):
                continue
            pair, _, count = schur(
                T, output="real",
                sort=lambda real, imag: imag == 0 and abs(real - root) < radius,
            )
            if count != 2:
                continue
            delta = pair[:2, :2] - root * np.eye(2)
            rounding = 8 * m * eps * max(1.0, float(np.linalg.norm(T, ord=1)))
            if abs(np.trace(delta)) <= rounding and scipy.linalg.svdvals(delta)[-1] <= rounding:
                regroup.append(root)
        if regroup:
            T_s, Q_s, q_raw = schur(
                T, output="real",
                sort=lambda real, imag: (
                    np.hypot(real, imag) >= 1.0 - unit_root_tol
                    or (imag == 0 and any(abs(real - r) < radius for r in regroup))
                ),
            )
            q = int(q_raw)

    if q == 0:
        RQR = R @ Q @ R.T
        P0 = scipy.linalg.solve_discrete_lyapunov(T, RQR)
        P0 = 0.5 * (P0 + P0.T)
        a0 = np.linalg.solve(eye_m - T, c) if np.any(c != 0.0) else np.zeros(m)
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = a0
        ssm_out._P0 = P0
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = {
            "q": 0, "Q_s": eye_m, "X": np.zeros((0, m)),
            "T_11": np.zeros((0, 0)), "T_22": T, "P_22": P0, "a0_2": a0,
        }
        return ssm_out, [], eye_m

    if q == m:
        a0 = np.zeros(m)
        P0 = np.zeros((m, m))
        diffuse_states = list(range(m))
        ssm_out = StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        ssm_out._a0 = a0
        ssm_out._P0 = P0
        ssm_out._S = eye_m
        ssm_out._S_inv = eye_m
        ssm_out._schur_info = {
            "q": m, "Q_s": eye_m, "X": np.zeros((m, 0)),
            "T_11": T, "T_22": np.zeros((0, 0)),
            "P_22": np.zeros((0, 0)), "a0_2": np.zeros(0),
        }
        return ssm_out, diffuse_states, eye_m

    # Mixed 0 < q < m: block-diagonalize via Sylvester equation T_11 X - X T_22 = -T_12
    T_11 = T_s[:q, :q]
    T_12 = T_s[:q, q:]
    T_22 = T_s[q:, q:]
    n_s2 = m - q

    sylvester_ok = True
    if float(np.linalg.norm(T_12, ord="fro")) > 0.0:
        try:
            X = scipy.linalg.solve_sylvester(T_11, -T_22, -T_12)
            sylv_res = float(np.linalg.norm(T_11 @ X - X @ T_22 + T_12, ord="fro"))
            sylv_scale = max(1.0, float(np.linalg.norm(T_12, ord="fro")))
            if not np.all(np.isfinite(X)) or sylv_res > 1e-6 * sylv_scale:
                sylvester_ok = False
        except (np.linalg.LinAlgError, scipy.linalg.LinAlgError, ValueError):
            sylvester_ok = False
            X = np.zeros((q, n_s2))
    else:
        X = np.zeros((q, n_s2))

    if not sylvester_ok:
        # Fallback to orthogonal Schur basis with all states diffuse
        S = Q_s
        S_inv = Q_s.T
        ssm_hat = StateSpaceModel(
            T=T_s, Z=Z @ S, Q=Q, H=H, R=S_inv @ R, c=S_inv @ c, d=d,
        )
        ssm_hat._a0 = np.zeros(m)
        ssm_hat._P0 = np.zeros((m, m))
        ssm_hat._S = S
        ssm_hat._S_inv = S_inv
        ssm_hat._schur_info = {
            "q": m, "Q_s": Q_s, "X": np.zeros((m, 0)),
            "T_11": T_s, "T_22": np.zeros((0, 0)),
            "P_22": np.zeros((0, 0)), "a0_2": np.zeros(0),
            "fallback_full_diffuse": True,
        }
        return ssm_hat, list(range(m)), S

    U_x = np.eye(m)
    U_x[:q, q:] = X
    U_x_inv = np.eye(m)
    U_x_inv[:q, q:] = -X

    S = Q_s @ U_x
    S_inv = U_x_inv @ Q_s.T

    T_hat = np.zeros((m, m))
    T_hat[:q, :q] = T_11
    T_hat[q:, q:] = T_22
    Z_hat = Z @ S
    R_hat = S_inv @ R
    c_hat = S_inv @ c

    R_2 = R_hat[q:, :]
    RQR_22 = R_2 @ Q @ R_2.T
    RQR_22 = 0.5 * (RQR_22 + RQR_22.T)
    P_22 = scipy.linalg.solve_discrete_lyapunov(T_22, RQR_22)
    P_22 = 0.5 * (P_22 + P_22.T)
    if not np.all(np.isfinite(P_22)):
        raise ValueError("Failed to solve stationary Lyapunov block in diffuse DSGE decomposition.")

    c_2 = c_hat[q:]
    if np.any(c_2 != 0.0):
        a0_2 = np.linalg.solve(np.eye(n_s2) - T_22, c_2)
    else:
        a0_2 = np.zeros(n_s2)

    P0_hat = np.zeros((m, m))
    P0_hat[q:, q:] = P_22
    a0_hat = np.zeros(m)
    a0_hat[q:] = a0_2
    diffuse_states = list(range(q))

    ssm_hat = StateSpaceModel(T=T_hat, Z=Z_hat, Q=Q, H=H, R=R_hat, c=c_hat, d=d)
    ssm_hat._a0 = a0_hat
    ssm_hat._P0 = P0_hat
    ssm_hat._S = S
    ssm_hat._S_inv = S_inv
    ssm_hat._schur_info = {
        "q": q, "Q_s": Q_s, "X": X,
        "T_11": T_11, "T_22": T_22, "P_22": P_22, "a0_2": a0_2,
    }
    return ssm_hat, diffuse_states, S


def _period_loglikes(
    kf_out: dict[str, Any],
    y: np.ndarray,
    diffuse_record: Sequence[Any] | None = None,
) -> np.ndarray:
    """Exact period-by-period log-likelihood contributions across diffuse and standard phases."""
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    T_obs = y_arr.shape[0]
    rec = kf_out.get("diffuse_record") if diffuse_record is None else diffuse_record
    n_diffuse = len(rec) if rec is not None else 0
    log2pi = math.log(2.0 * math.pi)
    scores = np.zeros(T_obs, dtype=float)

    for t in range(n_diffuse):
        assert rec is not None
        _, steps_t = rec[t]
        ll_t = 0.0
        for st in steps_t:
            if st.M_inf is not None:
                ll_t += -0.5 * (log2pi + math.log(float(st.F_inf)))
            else:
                f_star = float(st.F_star)
                v_val = float(st.v)
                ll_t += -0.5 * (log2pi + math.log(f_star) + (v_val * v_val) / f_star)
        scores[t] = ll_t

    F_arr = kf_out["F"]
    innov = kf_out["innov"]
    for t in range(n_diffuse, T_obs):
        obs = ~np.isnan(y_arr[t])
        n_obs = int(np.sum(obs))
        if n_obs == 0:
            scores[t] = 0.0
            continue
        F_t = F_arr[t][np.ix_(obs, obs)]
        v_t = innov[t][obs]
        F_chol = np.linalg.cholesky(F_t)
        white = np.linalg.solve(F_chol, v_t)
        logdet = 2.0 * float(np.sum(np.log(np.diag(F_chol))))
        scores[t] = -0.5 * (n_obs * log2pi + logdet + float(white @ white))

    return scores


def _run_diffuse_dsge_filter(
    y: np.ndarray,
    ssm: StateSpaceModel,
    *,
    lik_init: str | int = "exact_diffuse",
    unit_root_tol: float = 1e-8,
    harvey_scale_factor: float = 1e7,
    diffuse_filter: bool = False,
    smooth: bool = False,
) -> dict[str, Any]:
    """Run exact Schur-Sylvester diffuse Kalman filter/smoother and rotate states back."""
    ssm_hat, diffuse_states, S = _build_diffuse_dsge_ssm(
        ssm,
        lik_init=lik_init,
        unit_root_tol=unit_root_tol,
        harvey_scale_factor=harvey_scale_factor,
        diffuse_filter=diffuse_filter,
    )
    a0_hat = getattr(ssm_hat, "_a0", None)
    P0_hat = getattr(ssm_hat, "_P0", None)
    diff_arg = diffuse_states if diffuse_states else None

    diffuse_record: list = []
    out = _kalman_filter(
        y, ssm_hat, a0_hat, P0_hat, 1e6, diff_arg, diffuse_record,
    )
    if smooth:
        sm_out = kalman_smoother(
            y, ssm_hat, a0=a0_hat, P0=P0_hat, diffuse_states=diff_arg,
        )
        out["a_smooth"] = sm_out["a_smooth"]
        out["P_smooth"] = sm_out["P_smooth"]

    out["diffuse_record"] = diffuse_record
    out["period_loglik"] = _period_loglikes(out, y, diffuse_record)

    # Save decoupled terminal prediction state for holdout forecasting if needed
    out["ssm_hat"] = ssm_hat
    out["S"] = S
    out["diffuse_states"] = diffuse_states

    is_identity = np.array_equal(S, np.eye(S.shape[0]))
    if not is_identity:
        out["a_pred_hat"] = out["a_pred"]
        out["P_pred_hat"] = out["P_pred"]
        out["a_pred"] = out["a_pred"] @ S.T
        out["P_pred"] = np.einsum("ia,tab,jb->tij", S, out["P_pred"], S)
        out["a_filt"] = out["a_filt"] @ S.T
        out["P_filt"] = np.einsum("ia,tab,jb->tij", S, out["P_filt"], S)
        if "a_smooth" in out:
            out["a_smooth"] = out["a_smooth"] @ S.T
            out["P_smooth"] = np.einsum("ia,tab,jb->tij", S, out["P_smooth"], S)

    return out


def _check_reference(spec, analytical):
    original = set(spec.variables) - spec._dag.auxiliary_variables.keys()
    if (analytical is None or not original.issubset(spec._dag.steady_state_model or {})
            or not np.all(np.abs(spec.static_residuals(analytical)) <= 1e-12)):
        raise ValueError("Nonlinear unit root requires a complete, verified steady_state_model "
                         "or external steady-state normalization")


def ordered_first_order(spec, options, sigma, analytical, *, variables=()):
    """Keep the declared reference level for a homogeneous nominal system."""
    normalized = False
    try:
        model = spec.solve(order=1)
    except StructuralSingularityError:
        if _ALLOW_SINGULAR.get() is False:
            raise
        # A nonlinear price level requires an explicit normalization. Never
        # select a point from an initval, a partial block or a failed solve.
        reference = spec.guess
        if not spec._dag.is_linear:
            _check_reference(spec, analytical)
            reference = analytical
        model = spec.solve(order=1, steady_state=reference)
        normalized = True

    return ordered_solved_first_order(model, options, sigma, normalized=normalized,
                                      analytical=analytical, spec=spec, variables=variables)


def ordered_solved_first_order(model, options, sigma, *, variables=(), normalized=False, analytical=None, spec=None):
    """Ordered first-order commands only. Standalone moments remain strict."""
    if options["order"] != 1 or options["periods"] != 0 or options["hp_filter"] is not None:
        raise ValueError("Expected an unfiltered first-order command with periods=0")
    ar, irf = int(options["ar"]), int(options["irf"])
    eigenvalues = np.linalg.eigvals(model.solution.G)
    roots = np.abs(eigenvalues)
    if np.any(roots > 1 + 1e-10):
        raise ValueError("Explosive dynamics in first-order stoch_simul")
    if not np.any(roots >= 1 - 1e-10):
        if normalized:
            raise ValueError("Static singularity without a nominal unit root")
        result = model.stoch_simul(order=1, irf=irf, ar=ar, pruning=options["pruning"], sigma=sigma)
        return result._with_irf_display(options, model, sigma, variables)
    if np.any((roots >= 1 - 1e-7) & (roots < 1 - 1e-10)):
        raise ValueError("Cannot separate a near-stationary root from a unit root")
    if spec is not None and not spec._dag.is_linear and np.any(abs(eigenvalues - 1) <= 1e-10):
        # Even if a numerical solve succeeds, the chosen point on a continuum
        # must not depend on a solver's unreported choice of the nominal scale.
        _check_reference(spec, analytical)
    # Numerical solves can drift along a continuum of nominal steady states.
    # Retain a verified analytical normalization for nonlinear models as well.
    if spec is not None and not normalized and analytical is not None and not np.array_equal(
        model.steady_state.to_numpy(), [analytical[v] for v in model.variables]
    ):
        if np.max(np.abs(spec.static_residuals(analytical))) <= 1e-12:
            model = spec.solve(order=1, steady_state=analytical)
    dr = model.decision_rules()
    impulses = model._ordered_impulses(sigma)
    moments = _partial_moments(model, sigma, impulses, ar)
    responses = {}
    if irf:
        check_irf_names(model.variables, model.shocks)
        for j, name in enumerate(model.shocks):
            frame = model._impulse_frame(irf, impulses[:, j])
            if not np.isfinite(frame.to_numpy()).all():
                raise ValueError(f"Nonfinite response to {name}")
            for variable in model.variables:
                responses[f"{variable}_{name}"] = frame[variable]
    result = StochSimulResult(dr=dr, theoretical_moments=moments, simulated_moments=None,
                              irfs=responses, order=1, variable_names=tuple(model.variables),
                              shock_names=tuple(model.shocks))
    return result._with_irf_display(options, model, sigma, variables)


def _partial_moments(model, sigma, impulses, ar):
    """Use the autonomous stable Schur block for variables orthogonal to unit roots."""
    names = list(model.variables)
    shocks = list(model.shocks)
    G, N, C, D = model._dynare_companion()

    def unit(real, imag):
        return np.hypot(real, imag) >= 1 - 1e-10

    T, Q, n = schur(G, output="real", sort=unit)
    U = Q[:, n:]
    # Dynare 7.2 th_autocovariances tests the loadings on the leading columns.
    # This also handles stationary linear combinations of trending variables.
    if n == 0 or np.any(np.abs(np.linalg.eigvals(T)) > 1 + 1e-10):
        raise ValueError("Expected a nonexplosive model with at least one unit root")
    scale = np.linalg.norm(np.column_stack([C, D]), axis=1)
    valid = np.all(np.abs(C @ Q[:, :n]) <= 1e-11 * np.minimum(1., scale[:, None]), axis=1)
    unavailable = [v for v, ok in zip(names, valid) if not ok]
    warnings.warn("Unit root. Unconditional moments and infinite-horizon variance "
                  "shares are NaN for " + ", ".join(unavailable), RuntimeWarning, stacklevel=3)

    A, B, H = T[n:, n:], U.T @ N, C @ U
    _, cov, gammas = first_order_moments(A, B, H, D, model._shock_covariance(sigma), ar)
    # With an inactive innovation, roundoff can leak through a decoupled
    # block. Bound that leakage in each series' units and at the smallest
    # active shock scale. An absolute variance cutoff loses small shocks.
    sd = np.linalg.norm(impulses, axis=0)
    floor = (100 * len(G) * np.finfo(float).eps * scale * min(sd[sd > 0], default=0.))**2
    inert = valid & (np.diag(cov) <= floor)
    for matrix in [cov, *gammas]:
        matrix[inert, :] = 0.
        matrix[:, inert] = 0.
        matrix[~valid, :] = np.nan
        matrix[:, ~valid] = np.nan
    var = np.diag(cov)
    means = np.where(valid, model.steady_state.loc[names].to_numpy(), np.nan)
    summary = pd.DataFrame({"Mean": means, "Std.Dev.": np.sqrt(np.maximum(0., var)),
                            "Variance": var}, index=names)
    divisor = np.outer(summary["Std.Dev."], summary["Std.Dev."])
    divisor[divisor == 0] = np.nan

    def cor(matrix):
        return pd.DataFrame(np.clip(matrix / divisor, -1., 1.), index=names, columns=names)

    correlation, matrices = cor(cov), [cor(g) for g in gammas]
    autocorr = pd.DataFrame({f"Lag {k}": np.diag(m) for k, m in enumerate(matrices, 1)},
                            index=names)

    # Finite-horizon forecast errors are well defined even for a random walk.
    finite = model.fevd(horizons=(1, 4, 8, 16, 32), sigma=sigma)
    infinity = conditional_fevd(A, B @ impulses, H, D @ impulses, np.ones(len(shocks)),
                                [None], names, shocks, warn=False) * 100.
    finite.loc[finite.index.get_level_values(0).isin(np.array(names)[inert]), :] = np.nan
    infinity.loc[~(var > 0), :] = np.nan
    fevd = pd.concat([finite, infinity])
    return TheoreticalMomentsResult(moments=summary, covariance=pd.DataFrame(cov, index=names, columns=names),
                                    correlation=correlation, autocorr=autocorr, fevd=fevd,
                                    autocorr_matrices=matrices)
