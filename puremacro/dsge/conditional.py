"""Waggoner & Zha (1999) conditional forecasting for linear DSGE models.

Enforces target paths on selected endogenous variables by inverting designated
structural shocks. On the mean path the uncontrolled shocks are zero. In the
bands and the simulated paths they keep their own distribution, and the
controlled shocks adjust in every draw so that the targets still hold.
"""
from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.stats import norm

from .._warnings import _caller_stacklevel
from ._results import ConditionalForecastResult

__all__ = ["conditional_forecast", "ConditionalForecastResult"]


def conditional_forecast(
    model: Any,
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
) -> ConditionalForecastResult:
    """Compute conditional forecast using Waggoner & Zha (1999) shock inversion.

    Parameters
    ----------
    model : LinearModel
        Solved first-order DSGE model.
    conditions : Mapping[str, Sequence[float | None]] or None
        Target paths for endogenous variables. Each value is a sequence of target
        values starting at horizon h=1. Use None or NaN for unconstrained periods.
        Targets are values of the variable itself, also when the model is
        log-linear (the default of :func:`~puremacro.dsge.build`): 10% above
        the steady state is ``1.10 * model.steady_state["c"]``.
    target_paths : Mapping[str, Sequence[float | None]] or None
        Alias for conditions.
    horizon : int, optional
        Forecast horizon. Defaults to 12 or maximum condition length.
    controlled_shocks : Sequence[str], optional
        Shocks allowed to adjust to hit target paths. If None, defaults to all
        shocks declared in the model.
    x0 : ndarray, pandas.Series or dict, optional
        State at the forecast origin, in the deviations the model works in (log
        deviations for a log-linear model). Defaults to 0 (steady state). To
        continue a sample, pass ``model.smoother(data).terminal_state``.
    shock_cov : ndarray, optional
        Shock covariance matrix. If None, uses model._shock_cov or identity.
    method : {"covariance_weighted", "minimum_energy"}
        Inversion method. "covariance_weighted" weights shocks by Sigma_U;
        "minimum_energy" minimizes Euclidean 2-norm.
    exact : bool, default True
        If True, raises ValueError when constraints cannot be met exactly.
        If False, solves least-squares and emits warning.
    ci : float or tuple of float, optional
        Confidence level(s) for analytical bands (e.g. 0.90 or (0.68, 0.95)).
    n_sims : int, default 0
        Number of stochastic simulation replications. If > 0, draws Monte Carlo
        paths consistent with conditions.
    seed : int, default 0
        Random seed for stochastic simulation.

    Returns
    -------
    ConditionalForecastResult

    Notes
    -----
    The forecast is dated as :meth:`~puremacro.dsge.LinearModel.irf` and
    ``simulate`` date the model's variables: horizon ``h`` is row ``h - 1`` of
    an impulse response, so ``model.simulate(periods=horizon,
    shocks=result.shocks, burn=0, initial_state=x0)`` returns the same path in
    deviations (log deviations for a log-unit variable). ``simulate`` takes
    ``x0`` as an array in the order of ``model.states``, not as a mapping.
    Forecast, baseline, bands and simulated paths are values of the variables:
    ``ss + d``, or ``ss * exp(d)`` for a variable with ``units[name] == "log"``.
    (:meth:`~puremacro.dsge.LinearModel.forecast` reports such a variable in
    logs.)

    The bands and the simulated paths belong to the experiment of the mean
    path. All shocks are drawn from their distribution; then the controlled
    ones are moved by the adjustment that ``method`` selects until every target
    holds. With all shocks controlled and ``method="covariance_weighted"`` this
    is the conditional distribution of Waggoner and Zha (1999). With a strict
    subset, the other shocks stay as uncertain as they are in an unconditional
    forecast. Dynare's ``conditional_forecast`` runs the same experiment within
    the condition window and sets the controlled shocks to zero after it; here
    they are random again, so later bands are somewhat wider. The state ``x0``
    is taken as known.
    """
    # 1. Resolve conditions alias
    if conditions is None:
        conditions = target_paths if target_paths is not None else {}
    cond_dict: dict[str, list[float | None]] = {}
    for c_k, c_v in conditions.items():
        cond_dict[str(c_k)] = [None if x is None or np.isnan(x) else float(x) for x in c_v]

    # Count total active restrictions
    active_restrs = []
    for var_name, path in cond_dict.items():
        for h_idx, target_val in enumerate(path):
            if target_val is not None:
                active_restrs.append((var_name, h_idx + 1, target_val))

    # 2. Determine horizon
    max_cond_h = max([h for _, h, _ in active_restrs], default=1)
    if horizon is None:
        H = max(12, max_cond_h)
    else:
        H = int(horizon)
        if H < max_cond_h:
            raise ValueError(f"horizon={H} is shorter than the maximum target horizon {max_cond_h}")

    # 3. Model variables and shocks
    model_vars = list(getattr(model, "variables", []))
    model_shocks = list(getattr(model, "shocks", []))
    n_v = len(model_vars)
    n_u = len(model_shocks)

    for r_var, _, _ in active_restrs:
        if r_var not in model_vars:
            raise KeyError(f"Target variable '{r_var}' not declared in model.variables: {model_vars}")

    # 4. Resolve controlled shocks
    if controlled_shocks is None:
        ctrl_shocks = list(model_shocks)
    else:
        ctrl_shocks = list(controlled_shocks)

    if len(ctrl_shocks) == 0 and len(active_restrs) > 0:
        raise ValueError("Cannot enforce target conditions with empty controlled_shocks")

    for s in ctrl_shocks:
        if s not in model_shocks:
            raise KeyError(f"Controlled shock '{s}' not in model.shocks: {model_shocks}")

    ctrl_idx = [model_shocks.index(s) for s in ctrl_shocks]
    n_ctrl = len(ctrl_idx)

    # 5. State space x_{h+1} = G x_h + N u_h, v_h = C x_h + D u_h, with v_h
    # dated as irf() and simulate() date it (Dynare or Klein timing).
    G = np.asarray(model.solution.G, dtype=float)
    N = np.asarray(model.solution.N, dtype=float)
    order_vars = list(model.states) + list(model.controls)
    idx = [order_vars.index(v) for v in model_vars]
    if hasattr(model, "_reported_loadings"):
        M_x, M_u = model._reported_loadings()
    else:
        n_x = G.shape[0]
        M_x = np.vstack([np.eye(n_x), np.asarray(model.solution.F, dtype=float)])
        M_u = np.vstack([np.zeros((n_x, n_u)), np.asarray(model.solution.L, dtype=float)])
    C = np.asarray(M_x, dtype=float)[idx]
    D = np.asarray(M_u, dtype=float)[idx]

    n_s = G.shape[0]

    # Initial state s0
    if isinstance(x0, pd.Series):
        x0 = x0.to_dict()
    if x0 is None:
        s0 = np.zeros(n_s)
    elif isinstance(x0, Mapping):
        s0 = np.zeros(n_s)
        ignored = [k for k in x0 if k not in model.states]
        if ignored:
            warnings.warn(
                f"conditional_forecast: x0 names {ignored}, which are not states "
                f"of the model and have no effect. States: {list(model.states)}.",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
        for st_name, val in x0.items():
            if st_name in model.states:
                s0[model.states.index(st_name)] = float(val)
    elif isinstance(x0, np.ndarray):
        s0 = np.asarray(x0, dtype=float).flatten()
        if s0.shape != (n_s,):
            raise ValueError(
                f"x0 must have one entry per model state {list(model.states)}; "
                f"got {s0.shape[0]} entries."
            )
    else:
        raise TypeError(f"Unsupported type for x0: {type(x0).__name__}")

    # Steady state vector and units: v = ss + d, or ss * exp(d) in logs.
    ss_series = getattr(model, "steady_state", None)
    if ss_series is not None:
        ss_vec = np.array([float(ss_series[v]) for v in model_vars])
    else:
        ss_vec = np.zeros(n_v)
    units = getattr(model, "units", None) or {}
    in_logs = np.array([units.get(v, "level") == "log" for v in model_vars], dtype=bool)

    def to_values(dev: np.ndarray) -> np.ndarray:
        out = ss_vec + dev
        if in_logs.any():
            out[..., in_logs] = ss_vec[in_logs] * np.exp(dev[..., in_logs])
        return out

    def target_deviation(v_idx: int, value: float) -> float:
        if not in_logs[v_idx]:
            return value - float(ss_vec[v_idx])
        if value <= 0.0:
            raise ValueError(
                f"Target {value!r} for '{model_vars[v_idx]}' is not positive, but the "
                "model is log-linear in it. Targets are values of the variable, not "
                "logs or deviations."
            )
        return float(np.log(value / ss_vec[v_idx]))

    # 6. Compute impulse response matrices Psi_k (k = 0, ..., H-1)
    Psi = [D.copy()]
    CG = C.copy()
    for k in range(1, H):
        Psi.append(CG @ N)
        CG = CG @ G

    # 7. Compute baseline trajectory (zero future shocks), in deviations
    baseline_dev = np.zeros((H, n_v))
    s_curr = s0.copy()
    for h in range(H):
        baseline_dev[h, :] = C @ s_curr
        s_curr = G @ s_curr

    # 8. Assemble constraint matrix A and deviation vector b
    K = len(active_restrs)
    A = np.zeros((K, H * n_ctrl))
    b = np.zeros(K)

    for row_idx, (v_name, h_val, target_val) in enumerate(active_restrs):
        v_idx = model_vars.index(v_name)
        b[row_idx] = target_deviation(v_idx, target_val) - baseline_dev[h_val - 1, v_idx]
        # Impacts from shocks in periods s = 1 ... h_val
        for s in range(1, h_val + 1):
            lag = h_val - s
            # Loading of shock on variable v_name at lag (h_val - s)
            psi_block = Psi[lag][v_idx, ctrl_idx]
            col_start = (s - 1) * n_ctrl
            col_end = s * n_ctrl
            A[row_idx, col_start:col_end] = psi_block

    # 9. Diagnostics on restriction matrix A
    # Check for zero rows (zero impact of controlled shocks on target)
    for row_idx, (v_name, h_val, _) in enumerate(active_restrs):
        row_norm = np.linalg.norm(A[row_idx, :])
        if row_norm < 1e-12:
            predetermined = (
                " It is a predetermined state in this model: a shock at horizon h moves "
                "it from h + 1 on."
                if getattr(model, "timing", None) == "klein" and v_name in model.states else ""
            )
            raise ValueError(
                f"Controlled shocks {ctrl_shocks} have zero impact on target variable "
                f"'{v_name}' at horizon {h_val}.{predetermined}"
            )

    # Shock covariance Sigma_U
    if shock_cov is not None:
        sigma_mat = np.asarray(shock_cov, dtype=float)
    elif getattr(model, "_shock_cov", None) is not None:
        sigma_mat = np.asarray(model._shock_cov, dtype=float)
    else:
        sigma_mat = np.eye(n_u)

    # 10. Shock inversion: u = gain @ b, for the controlled shocks stacked by
    # period. The bands use the same gain.
    gain: np.ndarray = np.zeros((H * n_ctrl, K))
    weighted = method == "covariance_weighted"
    if K > 0:
        rank_A = int(np.sum(scipy.linalg.svdvals(A) > 1e-11))
        pinv_A = np.linalg.pinv(A, rcond=1e-12)
        proj_err = float(np.max(np.abs(b - A @ (pinv_A @ b))))
        if (rank_A < K or K > H * n_ctrl) and proj_err > 1e-7:
            if exact:
                raise ValueError(
                    f"Target path cannot be achieved with selected shocks: "
                    f"system has rank {rank_A} < {K} restrictions, residual error {proj_err:.3e}."
                )
            warnings.warn(
                f"Target conditions cannot be met exactly (rank {rank_A} < {K}); "
                f"returning least-squares approximation (error {proj_err:.3e}).",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )

        gain = pinv_A
        if weighted:
            # W = Sigma_ctrl A', period by period (Sigma is the same in each).
            sigma_ctrl = sigma_mat[np.ix_(ctrl_idx, ctrl_idx)]
            W = np.zeros((H * n_ctrl, K))
            for s in range(H):
                block = slice(s * n_ctrl, (s + 1) * n_ctrl)
                W[block, :] = sigma_ctrl @ A[:, block].T
            try:
                gain = W @ np.linalg.pinv(A @ W, rcond=1e-12)
                res_norm = float(np.max(np.abs(A @ (gain @ b) - b)))
                if res_norm > 1e-7 and exact and proj_err <= 1e-7:
                    # Fall back to minimum energy
                    gain, weighted = pinv_A, False
            except np.linalg.LinAlgError:
                gain, weighted = pinv_A, False

    u_star = gain @ b
    miss = np.abs(A @ u_star - b)
    if exact and K > 0 and float(np.max(miss)) > 1e-7:
        raise ValueError(
            f"Target path could not be satisfied to required precision (max residual {np.max(miss):.3e})."
        )

    # 11. Full structural shock matrix (H, n_u)
    full_shocks = np.zeros((H, n_u))
    full_shocks[:, ctrl_idx] = u_star.reshape(H, n_ctrl)

    # 12. Forecast: v_h = baseline_h + sum_{s=1}^h Psi_{h-s} u_s
    forecast_dev = baseline_dev.copy()
    for h in range(1, H + 1):
        for s in range(1, h + 1):
            forecast_dev[h - 1, :] += Psi[h - s] @ full_shocks[s - 1, :]

    # 13. Values of the variables
    h_index = pd.RangeIndex(1, H + 1, name="horizon")
    forecast_df = pd.DataFrame(to_values(forecast_dev), index=h_index, columns=model_vars)
    baseline_df = pd.DataFrame(to_values(baseline_dev), index=h_index, columns=model_vars)
    shocks_df = pd.DataFrame(full_shocks, index=h_index, columns=model_shocks)

    # 14. Analytical credible bands & stochastic simulation
    bands_dict: dict[str, pd.DataFrame] | None = None
    if ci is not None or n_sims > 0:
        # Full dynamic loading matrix R_full: (H * n_v, H * n_u)
        R_full = np.zeros((H * n_v, H * n_u))
        for h in range(1, H + 1):
            row_st = (h - 1) * n_v
            row_en = h * n_v
            for s in range(1, h + 1):
                col_st = (s - 1) * n_u
                col_en = s * n_u
                R_full[row_st:row_en, col_st:col_en] = Psi[h - s]

        # Prior covariance Sigma_total: H * n_u x H * n_u
        Sigma_total = np.kron(np.eye(H), sigma_mat)

        # Build full restriction matrix A_full: K x (H * n_u)
        A_full = np.zeros((K, H * n_u))
        for row_idx, (v_name, h_val, _) in enumerate(active_restrs):
            v_idx = model_vars.index(v_name)
            for s in range(1, h_val + 1):
                lag = h_val - s
                A_full[row_idx, (s - 1) * n_u : s * n_u] = Psi[lag][v_idx, :]

        if K > 0 and not (weighted and n_ctrl == n_u):
            # Draw every shock e ~ N(0, Sigma_total), then move the controlled
            # ones by gain (b - A_full e): u = (I - E gain A_full) e + E gain b,
            # with E placing the controlled shocks in the full vector.
            pos = [s * n_u + c for s in range(H) for c in ctrl_idx]
            M = np.eye(H * n_u)
            M[pos, :] -= gain @ A_full
            Sigma_U_cond = M @ Sigma_total @ M.T
        else:
            # Every shock adjusts by its covariance: the same rule reduces to
            # Waggoner-Zha (1999) Theorem 1,
            # Sigma_total - Sigma_total A_full^T (A_full Sigma_total A_full^T)^{-1} A_full Sigma_total
            W_full = Sigma_total @ A_full.T
            M_pinv = np.linalg.pinv(A_full @ W_full, rcond=1e-12) if K > 0 else np.zeros((0, 0))
            Sigma_U_cond = Sigma_total - W_full @ M_pinv @ W_full.T
        Sigma_U_cond = 0.5 * (Sigma_U_cond + Sigma_U_cond.T)

        # Variance of endogenous variables:
        # Var(V | cond) = R_full @ Sigma_{U|cond} @ R_full^T
        Var_V_cond = R_full @ Sigma_U_cond @ R_full.T
        diag_var = np.maximum(0.0, np.diag(Var_V_cond))
        sd_V_cond = np.sqrt(diag_var).reshape(H, n_v)

        # A target that holds in every draw has variance identically 0.0; one
        # the controlled shocks cannot keep keeps the uncertainty it has.
        left = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A_full, Sigma_U_cond, A_full), 0.0))
        before = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A_full, Sigma_total, A_full), 0.0))
        held = (miss <= 1e-7) & (left <= 1e-6 * before)
        for (v_name, h_val, _), ok in zip(active_restrs, held):
            if ok:
                sd_V_cond[h_val - 1, model_vars.index(v_name)] = 0.0
        loose = [f"{v}@h={h}" for (v, h, _), ok, m_i in zip(active_restrs, held, miss)
                 if not ok and m_i <= 1e-7]
        if loose:
            warnings.warn(
                f"conditional_forecast: {loose} hold on the mean path, but the "
                f"controlled shocks {ctrl_shocks} cannot keep them when the other "
                "shocks move, so their bands are not degenerate. Control as many "
                "shocks as there are independent targets per period.",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )

        bands_dict = {}
        ci_levels = [ci] if isinstance(ci, (int, float)) else (list(ci) if ci is not None else [0.68, 0.90, 0.95])
        for level in ci_levels:
            lvl = float(level)
            alpha_tail = (1.0 - lvl) / 2.0
            z_crit = float(norm.ppf(1.0 - alpha_tail))
            tag = f"{int(round(lvl * 100))}"
            # exp() is monotone, so the band of a log-unit variable is the
            # transformed band of its log deviation.
            low_df = pd.DataFrame(
                to_values(forecast_dev - z_crit * sd_V_cond), index=h_index, columns=model_vars)
            up_df = pd.DataFrame(
                to_values(forecast_dev + z_crit * sd_V_cond), index=h_index, columns=model_vars)
            bands_dict[f"lower_{tag}"] = low_df
            bands_dict[f"upper_{tag}"] = up_df
            if abs(lvl - (ci_levels[0] if isinstance(ci, (int, float)) else 0.90)) < 1e-4 or len(ci_levels) == 1:
                bands_dict["lower"] = low_df
                bands_dict["upper"] = up_df

        sim_paths = None
        if n_sims > 0:
            rng_sim = np.random.default_rng(seed)
            evals, evecs = np.linalg.eigh(Sigma_U_cond)
            # Relative cut: shock variances can be far below 1e-11.
            evals_pos = np.where(evals > 1e-12 * max(float(evals.max()), 0.0), evals, 0.0)
            L = evecs @ np.diag(np.sqrt(evals_pos))
            z = rng_sim.standard_normal((n_sims, H * n_u))
            draws_u = full_shocks.reshape(1, H * n_u) + z @ L.T
            draws_v = baseline_dev.reshape(1, H * n_v) + draws_u @ R_full.T
            sim_paths = to_values(draws_v.reshape(n_sims, H, n_v))
            for (v_name, h_val, t_val), ok in zip(active_restrs, held):
                if ok:
                    sim_paths[:, h_val - 1, model_vars.index(v_name)] = t_val
    else:
        sim_paths = None

    return ConditionalForecastResult(
        forecast=forecast_df,
        baseline=baseline_df,
        shocks=shocks_df,
        conditions=cond_dict,
        controlled_shocks=tuple(ctrl_shocks),
        bands=bands_dict,
        variable_names=tuple(model_vars),
        shock_names=tuple(model_shocks),
        horizon=H,
        simulations=sim_paths,
    )
