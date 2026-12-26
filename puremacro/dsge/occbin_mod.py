"""Read and execute a native Dynare OccBin program with K constraints.

The recursion anticipates its active surprise schedule at each information date.
At each surprise date only the innovations observed up to that date enter the
decision rule, conditional on the inherited state. Supports K occasionally
binding constraints (2^K regime bitmask), nonzero steady states
(steady_state_model, initval + steady, companion *_steadystate.m), multi-lead
and multi-lag auxiliary expansion, pruned higher-order perturbation
(simul_order in {1, 2, 3}), and piecewise Kalman filtering/smoothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, NoReturn, Sequence

import numpy as np
import pandas as pd

from ._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from ._macro import DynareMacroError
from ._mod_text import _MacroTrace, _preprocess_with_provenance
from ._parser import DynareParseError, Parser, Tokenizer
from .build import ModelError
from .inspection import (
    ModInspectionReport,
    ModIssue,
    ModSourceSpan,
    ModStatement,
    _data_schema_error,
    _line_offsets,
    _read_source,
    _span,
)
from .model import NonlinearModel, read_mod
from .occbin import (
    OccBinConstraint,
    OccBinResult,
    PiecewiseKalmanResult,
    _declared_regime_solver,
    _extract_model_matrices,
    _resolve_switching_row,
    _pegged_rows,
    _safe_solve,
    piecewise_kalman_filter,
    solve_pruned_occbin,
)

_MAX_CONSTRAINTS = 8
_MAX_LEAD_LAG = 20

_MODEL_FLAGS = frozenset({"linear", "bytecode", "use_dll", "block", "no_static"})
_MODEL_KV_OPTS = frozenset({"cutoff", "static_mfs"})

_OCCBIN_SETUP_FLAGS = frozenset({
    "simul_pruning",
    "simul_curb_retrench",
    "simul_debug",
    "simul_periodic_solution",
    "smoother_pruning",
    "smoother_curb_retrench",
    "smoother_debug",
    "smoother_redux",
    "filter_use_relaxation",
})
_OCCBIN_SETUP_KV = frozenset({
    "simul_order",
    "simul_pruning",
    "simul_maxit",
    "simul_curb_retrench",
    "simul_check_ahead_periods",
    "simul_periods",
    "simul_debug",
    "simul_periodic_solution",
    "likelihood_max_kalman_iterations",
    "likelihood_maxit",
    "filter_use_relaxation",
    "smoother_order",
    "smoother_maxit",
    "smoother_curb_retrench",
    "smoother_check_ahead_periods",
    "smoother_periods",
    "smoother_debug",
    "smoother_inversion_filter",
})

_OCCBIN_SOLVER_FLAGS = frozenset({
    "simul_pruning",
    "simul_curb_retrench",
    "simul_debug",
    "simul_periodic_solution",
})
_OCCBIN_SOLVER_KV = frozenset({
    "simul_periods",
    "simul_check_ahead_periods",
    "simul_maxit",
    "simul_order",
    "simul_pruning",
    "simul_curb_retrench",
    "simul_debug",
    "simul_periodic_solution",
})

_SMOOTHER_KV = frozenset({
    "datafile",
    "first_obs",
    "nobs",
    "prefilter",
    "lik_init",
    "kalman_algo",
    "filtered_vars",
    "smoother_periods",
    "smoother_check_ahead_periods",
    "smoother_maxit",
    "smoother_order",
    "likelihood_max_kalman_iterations",
})
_SMOOTHER_FLAGS = frozenset({
    "prefilter",
    "filtered_vars",
    "nograph",
    "nodisplay",
    "smoother_debug",
    "smoother_curb_retrench",
    "smoother_redux",
})

_GRAPH_FLAGS = frozenset({"noconstant", "nograph", "nodisplay", "nosteady"})


@dataclass(frozen=True, kw_only=True)
class OccBinModResult(OccBinResult):
    """Selected regime path and unrestricted response. Check convergence first.

    Each row of ``expected_next`` records the next-period forecast that
    agents used on that date, before any subsequent surprises. Paths and
    thresholds are in levels. The convergence check uses max_residual of
    the selected affine equations. max_nonlinear_residual instead plugs
    these trajectories into the original equations for a local diagnostic.
    """

    linear_path: pd.DataFrame
    max_residual: float
    expected_next: pd.DataFrame | None = None
    max_nonlinear_residual: float = 0.0
    graph_variables: tuple[str, ...] = ()
    simul_order: int = 1
    simul_pruning: bool = False
    smoother_result: PiecewiseKalmanResult | None = None
    _surprises: tuple[tuple[int, str, float], ...] = field(default=(), repr=False)

    @property
    def steady_state(self) -> pd.Series:
        """Relaxed steady state used to linearize every regime."""
        raw_ss = pd.Series(self.reference_model.steady_state, dtype=float)
        out = raw_ss.reindex(self.path.columns).astype(float)
        out.name = "steady_state"
        return out

    def graph_frame(self) -> pd.DataFrame:
        """Data for occbin_graph, in source order, with shocks in innovation units."""
        if not self.graph_variables:
            raise ModelError("The file does not request occbin_graph")
        series = {}
        for name in self.graph_variables:
            if name in self.path:
                series[name + "_piecewise"] = self.path[name]
                series[name + "_linear"] = self.linear_path[name]
            else:
                values = pd.Series(0.0, index=self.path.index)
                for t, shock, size in self._surprises:
                    if name == shock and t in values.index:
                        values.loc[t] = size
                series[name + "_shock"] = values
        return pd.DataFrame(series)

    def plot_declared(self):
        """Return the requested OccBin graph without displaying or saving it."""
        import matplotlib.pyplot as plt

        data = self.graph_frame()
        count = len(self.graph_variables)
        ncols = min(count, 2)
        nrows = math.ceil(count / ncols)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5 * ncols, 2.7 * nrows),
            squeeze=False,
            constrained_layout=True,
        )
        for name, ax in zip(self.graph_variables, axes.flat):
            ax.set_title(name, loc="left")
            ax.set_xlabel("Period")
            if name in self.path:
                ax.plot(data.index, data[name + "_piecewise"], label="OccBin", color="#096D66")
                ax.plot(data.index, data[name + "_linear"], "--", label="Linear", color="#B45126")
                ax.legend(frameon=False)
            else:
                ax.plot(data.index, data[name + "_shock"], color="#305998")
            ax.grid(axis="y", alpha=0.2)
        for ax in list(axes.flat)[count:]:
            ax.set_visible(False)
        return fig

    @property
    def binding_history(self) -> pd.DataFrame:
        """One boolean column per named constraint, in declaration order."""
        codes = self.regime_history
        return pd.DataFrame(
            {
                name: (codes & (1 << k)) != 0
                for k, name in enumerate(self.constraints or {})
            },
            index=self.path.index,
        )


@dataclass(frozen=True)
class _Rule:
    """Thresholds may refer to an as-yet unsolved relaxed steady state."""

    bind: tuple[str, str, Node]
    relax: tuple[str, str, Node] | None

    def resolve(self, steady: Mapping[str, float], params: Mapping[str, float]) -> OccBinConstraint:
        def cutoff(expr: Node) -> float:
            if not steady and expr.variables():
                raise ModelError("This cutoff requires a numerical steady state. Use run().constraints.")
            levels: dict[tuple[str, int] | str, float] = {v: x for v, x in steady.items()}
            value = float(expr.eval(levels, params))
            if not math.isfinite(value):
                raise ModelError("Nonfinite OccBin threshold")
            return value

        var, op, limit = self.bind
        if self.relax is None:
            # Dynare checks the complement on the realized current level,
            # even in binding periods. Do not substitute a shadow variable.
            return OccBinConstraint(var, cutoff(limit), op, relax_variable=var)
        other, rop, exit_limit = self.relax
        return OccBinConstraint(var, cutoff(limit), op, other, cutoff(exit_limit), rop)


def _rewrite_aux_leads_lags(
    node: Node,
    var_set: set[str],
    shock_set: set[str],
) -> Node:
    """Rewrite multi-period leads/lags (|lead| > 1) and lagged shocks to 1-step auxiliaries."""
    if isinstance(node, (Const, Param)):
        return node
    if isinstance(node, Var):
        if node.name in var_set:
            if node.lead < -1:
                depth = -node.lead - 1
                return Var(f"__occbin_lag_{node.name}_{depth}", -1)
            if node.lead > 1:
                depth = node.lead - 1
                return Var(f"__occbin_lead_{node.name}_{depth}", 1)
            return node
        if node.name in shock_set and node.lead < 0:
            depth = -node.lead - 1
            return Var(f"__occbin_exo_{node.name}_{depth}", -1)
        return node
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, _rewrite_aux_leads_lags(node.expr, var_set, shock_set))
    if isinstance(node, BinOp):
        return BinOp(
            node.op,
            _rewrite_aux_leads_lags(node.left, var_set, shock_set),
            _rewrite_aux_leads_lags(node.right, var_set, shock_set),
        )
    if isinstance(node, Call):
        if node.func.lower() == "steady_state":
            return node
        return Call(
            node.func,
            tuple(_rewrite_aux_leads_lags(a, var_set, shock_set) for a in node.args),
        )
    return node


def _node_to_mod(node: Node) -> str:
    """Serialize an expression AST node back to unambiguous Dynare syntax."""
    if isinstance(node, Const):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return str(node.value)
        return repr(float(node.value))
    if isinstance(node, Param):
        return node.name
    if isinstance(node, Var):
        if node.lead == 0:
            return node.name
        return f"{node.name}({node.lead:+d})"
    if isinstance(node, UnaryOp):
        return f"({node.op}{_node_to_mod(node.expr)})"
    if isinstance(node, BinOp):
        return f"({_node_to_mod(node.left)} {node.op} {_node_to_mod(node.right)})"
    if isinstance(node, Call):
        args_s = ", ".join(_node_to_mod(a) for a in node.args)
        return f"{node.func}({args_s})"
    raise ValueError(f"Unsupported AST node in OccBin serialization: {type(node).__name__}")


def _compute_pruned_occbin_correction(
    sol_ho: Any,
    deviations_1st: np.ndarray,
    innovations: np.ndarray,
    full_variables: Sequence[str],
    regimes: Sequence[int],
    pegged_var_by_bit: Mapping[int, int],
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute higher-order pruned corrections for both piecewise and unconstrained paths.

    Returns ``(piecewise_ho_corr, unconstrained_ho_corr)``, each of shape
    ``(horizon, len(full_variables))``. When ``regimes`` is identically zero,
    ``deviations_1st[1:] + piecewise_ho_corr`` equals the unconstrained pruned
    perturbation path of ``sol_ho`` to machine precision. During binding
    periods of a pegged constraint ``k``, the pegged variable's higher-order
    correction is zeroed so the exact level bound holds cleanly.
    """
    horizon = innovations.shape[0]
    n_full = len(full_variables)
    s_idx = [full_variables.index(s) for s in sol_ho.states]
    c_idx = [full_variables.index(c) for c in sol_ho.controls]
    n_x = len(s_idx)
    n_y = len(c_idx)
    n_e = innovations.shape[1]

    # 1. Unconstrained pruned higher-order correction
    unc_ho = np.zeros((horizon, n_full), dtype=float)
    if order == 2:
        _, x2_u, _, y2_u = sol_ho._pruned_path(innovations, sigma=1.0)
        unc_ho[:, s_idx] = x2_u
        unc_ho[:, c_idx] = y2_u
    else:
        _, x2_u, x3_u, _, y2_u, y3_u = sol_ho._pruned_path(innovations, sigma=1.0)
        unc_ho[:, s_idx] = x2_u + x3_u
        unc_ho[:, c_idx] = y2_u + y3_u

    # 2. Piecewise pruned recursion driven by piecewise-linear 1st-order states
    pw_ho = np.zeros((horizon, n_full), dtype=float)
    half_h_ss = 0.5 * np.asarray(sol_ho.H_sigmasigma, dtype=float)
    half_g_ss = 0.5 * np.asarray(sol_ho.G_sigmasigma, dtype=float)

    x2_prev = np.zeros(n_x, dtype=float)
    x3_prev = np.zeros(n_x, dtype=float)

    for t in range(horizon):
        x1_prev = deviations_1st[t, s_idx]
        e_t = innovations[t]
        kron_x1_x1 = np.outer(x1_prev, x1_prev).ravel() if n_x > 0 else np.zeros(0)
        kron_x1_e = np.outer(x1_prev, e_t).ravel() if (n_x > 0 and n_e > 0) else np.zeros(0)
        kron_e_e = np.outer(e_t, e_t).ravel() if n_e > 0 else np.zeros(0)

        x2_t = (
            sol_ho.G @ x2_prev
            + (0.5 * (sol_ho.H_xx @ kron_x1_x1) if n_x > 0 else 0.0)
            + (sol_ho.H_xu @ kron_x1_e if (n_x > 0 and n_e > 0) else 0.0)
            + (0.5 * (sol_ho.H_uu @ kron_e_e) if n_e > 0 else 0.0)
            + half_h_ss
        )
        y2_t = (
            (sol_ho.F @ x2_prev if n_x > 0 else np.zeros(n_y))
            + (0.5 * (sol_ho.G_xx @ kron_x1_x1) if n_x > 0 else 0.0)
            + (sol_ho.G_xu @ kron_x1_e if (n_x > 0 and n_e > 0) else 0.0)
            + (0.5 * (sol_ho.G_uu @ kron_e_e) if n_e > 0 else 0.0)
            + half_g_ss
        )

        if order == 3:
            kron_x1_x2 = np.outer(x1_prev, x2_prev).ravel() if n_x > 0 else np.zeros(0)
            kron_x2_e = np.outer(x2_prev, e_t).ravel() if (n_x > 0 and n_e > 0) else np.zeros(0)
            kron_x1_3 = np.outer(kron_x1_x1, x1_prev).ravel() if n_x > 0 else np.zeros(0)
            kron_x1_2_e = np.outer(kron_x1_x1, e_t).ravel() if (n_x > 0 and n_e > 0) else np.zeros(0)
            kron_x1_e_2 = np.outer(x1_prev, kron_e_e).ravel() if (n_x > 0 and n_e > 0) else np.zeros(0)
            kron_e_3 = np.outer(kron_e_e, e_t).ravel() if n_e > 0 else np.zeros(0)

            x3_t = (
                sol_ho.G @ x3_prev
                + (sol_ho.H_xx @ kron_x1_x2 if n_x > 0 else 0.0)
                + (sol_ho.H_xu @ kron_x2_e if (n_x > 0 and n_e > 0) else 0.0)
                + ((1.0 / 6.0) * (sol_ho.H_xxx @ kron_x1_3) if n_x > 0 else 0.0)
                + (0.5 * (sol_ho.H_xxu @ kron_x1_2_e) if (n_x > 0 and n_e > 0) else 0.0)
                + (0.5 * (sol_ho.H_xuu @ kron_x1_e_2) if (n_x > 0 and n_e > 0) else 0.0)
                + ((1.0 / 6.0) * (sol_ho.H_uuu @ kron_e_3) if n_e > 0 else 0.0)
                + (0.5 * (sol_ho.H_x_sigmasigma @ x1_prev) if n_x > 0 else 0.0)
                + (0.5 * (sol_ho.H_u_sigmasigma @ e_t) if n_e > 0 else 0.0)
            )
            y3_t = (
                (sol_ho.F @ x3_prev if n_x > 0 else np.zeros(n_y))
                + (sol_ho.G_xx @ kron_x1_x2 if n_x > 0 else 0.0)
                + (sol_ho.G_xu @ kron_x2_e if (n_x > 0 and n_e > 0) else 0.0)
                + ((1.0 / 6.0) * (sol_ho.G_xxx @ kron_x1_3) if n_x > 0 else 0.0)
                + (0.5 * (sol_ho.G_xxu @ kron_x1_2_e) if (n_x > 0 and n_e > 0) else 0.0)
                + (0.5 * (sol_ho.G_xuu @ kron_x1_e_2) if (n_x > 0 and n_e > 0) else 0.0)
                + ((1.0 / 6.0) * (sol_ho.G_uuu @ kron_e_3) if n_e > 0 else 0.0)
                + (0.5 * (sol_ho.G_x_sigmasigma @ x1_prev) if n_x > 0 else 0.0)
                + (0.5 * (sol_ho.G_u_sigmasigma @ e_t) if n_e > 0 else 0.0)
            )
            pw_ho[t, s_idx] = x2_t + x3_t
            pw_ho[t, c_idx] = y2_t + y3_t
        else:
            x3_t = x3_prev
            pw_ho[t, s_idx] = x2_t
            pw_ho[t, c_idx] = y2_t

        reg_t = int(regimes[t])
        if reg_t:
            for bit_k, var_full_idx in pegged_var_by_bit.items():
                if (reg_t >> bit_k) & 1:
                    pw_ho[t, var_full_idx] = 0.0
                    if var_full_idx in s_idx:
                        pos_s = s_idx.index(var_full_idx)
                        x2_t = x2_t.copy()
                        x2_t[pos_s] = 0.0
                        if order == 3:
                            x3_t = x3_t.copy()
                            x3_t[pos_s] = 0.0

        x2_prev = x2_t
        x3_prev = x3_t

    return pw_ho, unc_ho


def _run_declared_piecewise_kalman(
    reference: Any,
    matrices: Mapping[int, tuple],
    shifted_rules: Mapping[str, OccBinConstraint],
    data_dev: pd.DataFrame,
    obs_vars: Sequence[str],
    horizon: int,
    max_regime_iter: int,
    Q_mat: np.ndarray,
) -> PiecewiseKalmanResult:
    """Piecewise Kalman filter using the pre-built 2^K regime matrix table directly.

    Handles both disjoint constraints (via ``piecewise_kalman_filter``) and
    jointly-tagged constraints where multiple constraints rewrite a shared row.
    """
    ref_mats = _extract_model_matrices(reference)
    A_p_0, A_0_0, A_m_0, B_u_0, c_0, _, variables, shocks = ref_mats
    n_vars = len(variables)
    n_shocks = len(shocks)
    n_obs = len(obs_vars)
    T_obs = len(data_dev)
    t_index = data_dev.index

    Z = np.zeros((n_obs, n_vars), dtype=float)
    for i, v in enumerate(obs_vars):
        if v not in variables:
            raise ValueError(f"Observable variable {v!r} not in model variables: {variables}")
        Z[i, variables.index(v)] = 1.0

    dr = reference.decision_rules()
    P_0 = np.zeros((n_vars, n_vars), dtype=float)
    for s in reference.states:
        P_0[:, variables.index(s)] = dr.ghx[s].values

    c_items = list(shifted_rules.items())
    K = len(c_items)
    c_indices = []
    for k, (_, c_obj) in enumerate(c_items):
        alt_k = matrices[1 << k]
        eq_row, _ = _resolve_switching_row(ref_mats, alt_k, c_obj, variables, "calib_smoother")
        if eq_row is not None and not _pegged_rows(alt_k, [eq_row], variables.index(c_obj.variable)):
            eq_row = None
        idx_var = variables.index(c_obj.variable)
        relax_idx = variables.index(c_obj.relax_variable) if c_obj.relax_variable else None
        c_indices.append((c_obj, eq_row, idx_var, relax_idx))

    import scipy.linalg

    x_filt = np.zeros(n_vars, dtype=float)
    M_0 = A_0_0 + A_p_0 @ P_0
    R_0 = _safe_solve(M_0, -B_u_0)
    RQR = R_0 @ Q_mat @ R_0.T
    try:
        P_filt = scipy.linalg.solve_discrete_lyapunov(P_0, RQR)
        P_filt = 0.5 * (P_filt + P_filt.T)
        if not np.all(np.isfinite(P_filt)) or np.any(np.linalg.eigvalsh(P_filt) < -1e-8):
            P_filt = 10.0 * np.eye(n_vars)
    except Exception:
        P_filt = 10.0 * np.eye(n_vars)

    filtered_states_mat = np.zeros((T_obs, n_vars), dtype=float)
    filtered_covs: list[np.ndarray] = []
    imputed_shocks_mat = np.zeros((T_obs, n_shocks), dtype=float)
    forecast_errors_mat = np.zeros((T_obs, n_obs), dtype=float)
    realized_regimes = np.zeros(T_obs, dtype=int)
    total_loglik = 0.0
    all_converged = True
    total_iters = 0
    prev_regime_seq = np.zeros(horizon, dtype=int)

    for t in range(T_obs):
        y_t = data_dev.iloc[t][list(obs_vars)].to_numpy(dtype=float)
        obs_mask = np.isfinite(y_t)
        n_valid = int(np.sum(obs_mask))

        conjectured_R = np.zeros(horizon, dtype=int)
        if t > 0:
            conjectured_R[:-1] = prev_regime_seq[1:]
            conjectured_R[-1] = 0

        converged_t = False
        reg_history: set[tuple[int, ...]] = set()
        x_upd = x_filt.copy()
        P_upd = P_filt.copy()
        u_hat = np.zeros(n_shocks, dtype=float)
        v_t_full = np.zeros(n_obs, dtype=float)
        ll_t = 0.0

        for _ in range(1, max_regime_iter + 1):
            total_iters += 1
            P_seq = [np.zeros((n_vars, n_vars), dtype=float) for _ in range(horizon + 1)]
            D_seq = [np.zeros(n_vars, dtype=float) for _ in range(horizon + 1)]
            R_seq = [np.zeros((n_vars, n_shocks), dtype=float) for _ in range(horizon + 1)]
            P_next = P_0
            D_next = np.zeros(n_vars, dtype=float)

            for s in range(horizon, 0, -1):
                r_s = int(conjectured_R[s - 1])
                Ap_s, A0_s, Am_s, Bu_s, c_s = matrices[r_s]
                M_s = A0_s + Ap_s @ P_next
                P_s = _safe_solve(M_s, -Am_s)
                D_s = _safe_solve(M_s, -(Ap_s @ D_next + c_s))
                R_s = _safe_solve(M_s, -Bu_s)
                P_seq[s], D_seq[s], R_seq[s] = P_s, D_s, R_s
                P_next, D_next = P_s, D_s

            T_t, C_t, R_t = P_seq[1], D_seq[1], R_seq[1]
            x_pred = T_t @ x_filt + C_t
            P_raw = T_t @ P_filt @ T_t.T + R_t @ Q_mat @ R_t.T
            P_pred = 0.5 * (P_raw + P_raw.T)

            if n_valid == 0:
                x_upd, P_upd = x_pred.copy(), P_pred.copy()
                u_hat = np.zeros(n_shocks, dtype=float)
                v_t_full = np.zeros(n_obs, dtype=float)
                ll_t = 0.0
            else:
                Z_v = Z[obs_mask, :]
                y_v = y_t[obs_mask]
                v_v = y_v - Z_v @ x_pred
                F_v = Z_v @ P_pred @ Z_v.T
                F_v = 0.5 * (F_v + F_v.T)
                jitter = 1e-11 * max(1.0, float(np.trace(F_v) / len(F_v)))
                F_v_safe = F_v + jitter * np.eye(len(F_v))
                try:
                    L_F = scipy.linalg.cho_factor(F_v_safe, lower=True)
                    F_inv_v = scipy.linalg.cho_solve(L_F, v_v)
                    log_det_F = 2.0 * float(np.sum(np.log(np.diag(L_F[0]))))
                    K_gain = scipy.linalg.cho_solve(L_F, Z_v @ P_pred.T).T
                except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
                    evals = np.linalg.eigvalsh(F_v_safe)
                    log_det_F = float(np.sum(np.log(np.maximum(evals, 1e-12))))
                    F_inv = np.linalg.pinv(F_v_safe)
                    F_inv_v = F_inv @ v_v
                    K_gain = P_pred @ Z_v.T @ F_inv

                x_upd = x_pred + K_gain @ v_v
                P_upd = (np.eye(n_vars) - K_gain @ Z_v) @ P_pred
                P_upd = 0.5 * (P_upd + P_upd.T)
                u_hat = Q_mat @ R_t.T @ Z_v.T @ F_inv_v
                quad = float(v_v @ F_inv_v)
                ll_t = -0.5 * (n_valid * np.log(2.0 * np.pi) + log_det_F + quad)
                v_t_full = np.zeros(n_obs, dtype=float)
                v_t_full[obs_mask] = v_v

            X_sim = np.zeros((horizon + 1, n_vars), dtype=float)
            X_sim[0] = x_filt
            X_sim[1] = T_t @ x_filt + C_t + R_t @ u_hat
            for s in range(2, horizon + 1):
                X_sim[s] = P_seq[s] @ X_sim[s - 1] + D_seq[s]
            sim_X_h = X_sim[1:]

            shadow_vals_h = np.zeros((K, horizon), dtype=float)
            for k in range(K):
                c_obj, eq_row, idx_var, _ = c_indices[k]
                a_var = float(A_0_0[eq_row, idx_var]) if eq_row is not None else 0.0
                if abs(a_var) > 1e-12 and eq_row is not None:
                    row_others = A_0_0[eq_row].copy()
                    row_others[idx_var] = 0.0
                    for s in range(horizon):
                        x_p = X_sim[s]
                        x_c = sim_X_h[s]
                        x_n = sim_X_h[s + 1] if s + 1 < horizon else P_0 @ x_c
                        u_s = u_hat if s == 0 else np.zeros(n_shocks, dtype=float)
                        shadow_vals_h[k, s] = -(
                            row_others @ x_c
                            + A_p_0[eq_row, :] @ x_n
                            + A_m_0[eq_row, :] @ x_p
                            + B_u_0[eq_row, :] @ u_s
                            + c_0[eq_row]
                        ) / a_var
                else:
                    shadow_vals_h[k, :] = sim_X_h[:, idx_var]

            new_R = np.zeros(horizon, dtype=int)
            for s in range(horizon):
                r_s = int(conjectured_R[s])
                r_new = 0
                for k in range(K):
                    c_obj, _, idx_var, relax_idx = c_indices[k]
                    bit_k = (r_s >> k) & 1
                    if bit_k == 1:
                        val = sim_X_h[s, relax_idx] if relax_idx is not None else shadow_vals_h[k, s]
                        binds = not bool(c_obj.evaluate_relax(val))
                    else:
                        binds = bool(c_obj.evaluate(sim_X_h[s, idx_var]))
                    if binds:
                        r_new |= 1 << k
                new_R[s] = r_new

            if np.array_equal(new_R, conjectured_R):
                converged_t = True
                conjectured_R = new_R
                break

            key = tuple(new_R.tolist())
            if key in reg_history:
                diff_s = np.where(new_R != conjectured_R)[0]
                if len(diff_s) > 0:
                    damped_R = conjectured_R.copy()
                    damped_R[diff_s[0]] = new_R[diff_s[0]]
                    d_key = tuple(damped_R.tolist())
                    if d_key not in reg_history:
                        reg_history.add(d_key)
                        conjectured_R = damped_R
                        continue
                converged_t = False
                break

            reg_history.add(key)
            conjectured_R = new_R

        if not converged_t:
            all_converged = False
        x_filt, P_filt = x_upd, P_upd
        filtered_states_mat[t, :] = x_filt
        filtered_covs.append(P_filt)
        imputed_shocks_mat[t, :] = u_hat
        forecast_errors_mat[t, :] = v_t_full
        realized_regimes[t] = int(conjectured_R[0])
        total_loglik += ll_t
        prev_regime_seq = conjectured_R

    return PiecewiseKalmanResult(
        log_likelihood=float(total_loglik),
        filtered_states=pd.DataFrame(filtered_states_mat, columns=variables, index=t_index),
        regime_history=pd.Series(realized_regimes, index=t_index, name="regime"),
        filtered_covariances=filtered_covs,
        imputed_shocks=pd.DataFrame(imputed_shocks_mat, columns=shocks, index=t_index),
        forecast_errors=pd.DataFrame(forecast_errors_mat, columns=list(obs_vars), index=t_index),
        converged=all_converged,
        iterations=max(1, total_iters // max(1, T_obs)),
        reference_model=reference,
        constraints=dict(shifted_rules),
    )


def _load_smoother_observations(
    data: Any,
    obs_vars: Sequence[str],
    smoother_options: Mapping[str, Any],
) -> pd.DataFrame:
    """Resolve DataFrame or directory/path datafile for OccBin calib_smoother."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, (str, Path)):
        p = Path(data).expanduser().resolve()
        if p.is_dir():
            datafile = smoother_options.get("datafile")
            if not datafile:
                raise ModelError("OccBin calib_smoother data directory requires datafile=... in .mod")
            stem = Path(str(datafile)).stem
            candidates = [
                p / str(datafile),
                p / f"{stem}.csv",
                p / f"{stem}.json",
                p / f"{stem}.npz",
                p / f"{stem}.mat",
            ]
            found = next((c for c in candidates if c.is_file()), None)
            if found is None:
                raise ModelError(f"Could not find OccBin smoother datafile {datafile!r} in {p}")
            p = found
        suffix = p.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(p)
        elif suffix == ".json":
            import json

            df = pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
        elif suffix == ".npz":
            with np.load(p, allow_pickle=False) as archive:
                df = pd.DataFrame({k: np.asarray(archive[k]).ravel() for k in archive.files if np.asarray(archive[k]).ndim <= 1})
        elif suffix == ".mat":
            from scipy.io import loadmat

            raw = loadmat(str(p), squeeze_me=True)
            df = pd.DataFrame({
                k: np.asarray(v, dtype=float).ravel()
                for k, v in raw.items()
                if not k.startswith("__") and np.asarray(v).ndim == 1
            })
        else:
            raise ModelError(f"Unsupported OccBin smoother data format {suffix!r}")
    else:
        raise ModelError("OccBin calib_smoother data must be a pandas DataFrame or Path")

    missing = [v for v in obs_vars if v not in df.columns]
    if missing:
        raise ModelError(f"Missing observable columns for OccBin smoother: {missing}")

    first_obs = int(smoother_options.get("first_obs", 1))
    if first_obs > 1:
        df = df.iloc[first_obs - 1 :]
    nobs = smoother_options.get("nobs")
    if nobs is not None:
        df = df.iloc[: int(nobs)]
    if df.empty:
        raise ModelError("OccBin smoother observation sample is empty")
    return df


@dataclass(frozen=True)
class OccBinMod:
    """Piecewise-linear (or pruned higher-order) OccBin program with K constraints.

    The singular accessors refer to the first constraint or innovation.
    Use ``constraints`` and ``surprises`` for the complete program.
    """

    constraint_name: str
    _constraint: _Rule = field(repr=False)
    shock: str
    shock_size: float
    horizon: int
    parameter_values: Mapping[str, float]
    source_hashes: Mapping[str, str]
    _reference: NonlinearModel = field(repr=False)
    _binding: NonlinearModel = field(repr=False)
    _constraints_all: tuple[tuple[str, _Rule], ...] = field(default=(), repr=False)
    _regimes_all: tuple[NonlinearModel, ...] = field(default=(), repr=False)
    _user_variables: tuple[str, ...] = field(default=(), repr=False)
    _schedule: tuple[tuple[int, str, float], ...] = field(default=(), repr=False)
    linear: bool = True
    check_ahead: int | None = None
    max_iter: int = 50
    simul_order: int = 1
    simul_pruning: bool = False
    graph_variables: tuple[str, ...] = ()
    varobs: tuple[str, ...] = ()
    has_smoother: bool = False
    smoother_options: Mapping[str, Any] = field(default_factory=dict, repr=False)
    _has_solver: bool = field(default=True, repr=False)

    @property
    def surprises(self) -> tuple[tuple[int, str, float], ...]:
        """(One-based date, shock name, value) in date and declaration order."""
        if self._schedule:
            return self._schedule
        if self.shock_size == 0.0 and not self._has_solver:
            return ()
        return ((1, self.shock, self.shock_size),)

    @property
    def constraint_names(self) -> tuple[str, ...]:
        """Names in occbin_constraints order. Bit k of a regime represents name k."""
        if self._constraints_all:
            return tuple(name for name, _ in self._constraints_all)
        return (self.constraint_name,)

    @property
    def constraints(self) -> dict[str, OccBinConstraint]:
        """Copies of the named bind and relax rules in source order."""
        return self._rules(self._declared_levels())

    def _declared_levels(self) -> Mapping[str, float]:
        if self._reference.steady_state is not None:
            return self._reference.steady_state
        return {} if self._reference.guess is not None else dict.fromkeys(self._reference.variables, 0.0)

    def _rules(self, steady: Mapping[str, float]) -> dict[str, OccBinConstraint]:
        items = self._constraints_all or ((self.constraint_name, self._constraint),)
        eval_params = {**self._reference.parameter_values, **self.parameter_values}
        return {name: rule.resolve(steady, eval_params) for name, rule in items}

    @property
    def constraint(self) -> OccBinConstraint:
        """The first level rule, evaluated when analytical levels are available."""
        return self._constraint.resolve(self._declared_levels(), self.parameter_values)

    @property
    def variables(self) -> tuple[str, ...]:
        return self._user_variables or self._reference.variables

    @property
    def shocks(self) -> tuple[str, ...]:
        return self._reference.shocks

    def run(self, data: Any = None) -> OccBinModResult:
        """Linearize (or prune) around one relaxed steady state. Return paths in source units."""
        for name, digest in self.source_hashes.items():
            if name != "<text>" and sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ModelError(f"Source {name} changed since loading, reload the OccBin file")
        systems = list(self._regimes_all) if self._regimes_all else [self._reference, self._binding]
        ref_full_params = self._reference.parameter_values
        if any(m.parameter_values != ref_full_params for m in systems):
            raise ModelError("OccBin calibration changed, reload with params")
        if data is not None and not self.has_smoother:
            raise ModelError("This OccBin program does not declare calib_smoother; omit data=")
        if self.has_smoother and data is None and not self._has_solver:
            raise ModelError("OccBin calib_smoother requires observations via data=")

        full_vars = self._reference.variables
        user_vars = self.variables
        user_idx = [full_vars.index(v) for v in user_vars]

        # All regime derivatives and constants use this single reference point.
        if self._reference.steady_state is not None:
            steady = self._reference.steady_state
        elif self._reference.guess is not None:
            steady = self._reference.steady(tol=1.0e-12)
        else:
            steady = dict.fromkeys(full_vars, 0.0)
        base = np.array([steady[name] for name in full_vars], dtype=float)
        rules = self._rules(steady)
        shifted: dict[str, OccBinConstraint] = {}
        for label, rule_levels in rules.items():
            name = rule_levels.variable
            if rule_levels.evaluate(steady[name]):
                raise ModelError(f"Constraint {label!r} must be slack at the reference steady state")
            assert rule_levels.relax_variable is not None and rule_levels.relax_threshold is not None
            shifted[label] = replace(
                rule_levels,
                threshold=rule_levels.threshold - steady[name],
                relax_threshold=rule_levels.relax_threshold - steady[rule_levels.relax_variable],
            )

        reference = self._reference.solve(steady_state=steady, strict=True)
        alternatives = {k: spec.compile_equations() for k, spec in enumerate(systems) if k}
        solve_at, matrices = _invoke_regime_solver(
            reference, alternatives, shifted, max_iter=self.max_iter
        )

        # Optional Piecewise Kalman Filter / Smoother execution when data is supplied
        smoother_res: PiecewiseKalmanResult | None = None
        if self.has_smoother and data is not None:
            obs_vars = list(self.varobs) or [v for v in user_vars if isinstance(data, pd.DataFrame) and v in data.columns]
            if not obs_vars:
                raise ModelError("Declare varobs for OccBin calib_smoother")
            obs_df = _load_smoother_observations(data, obs_vars, self.smoother_options)
            obs_dev = obs_df[obs_vars].astype(float).copy()
            if self.smoother_options.get("prefilter"):
                obs_dev = obs_dev - obs_dev.mean(axis=0)
            else:
                for v in obs_vars:
                    obs_dev[v] = obs_dev[v] - float(steady[v])

            Q_cov = (
                reference._shock_covariance(None)
                if hasattr(reference, "_shock_covariance")
                else getattr(self._reference, "shock_cov", None)
            )
            if Q_cov is None or Q_cov.size == 0 or not np.any(Q_cov):
                Q_cov = np.eye(len(self.shocks))
            sm_horizon = int(
                self.smoother_options.get("smoother_periods")
                or self.smoother_options.get("smoother_check_ahead_periods")
                or max(self.horizon, 20)
            )
            sm_maxit = int(
                self.smoother_options.get("likelihood_max_kalman_iterations")
                or self.smoother_options.get("smoother_maxit")
                or max(self.max_iter, 20)
            )
            single_models = {
                cname: alternatives[1 << k]
                for k, cname in enumerate(self.constraint_names)
            }
            try:
                raw_pkf = piecewise_kalman_filter(
                    reference,
                    single_models,
                    obs_dev,
                    varobs=obs_vars,
                    constraints=shifted,
                    horizon=sm_horizon,
                    max_regime_iter=sm_maxit,
                    Q=Q_cov,
                )
            except ValueError:
                raw_pkf = _run_declared_piecewise_kalman(
                    reference,
                    matrices,
                    shifted,
                    obs_dev,
                    obs_vars,
                    horizon=sm_horizon,
                    max_regime_iter=sm_maxit,
                    Q_mat=Q_cov,
                )
            filt_levels = raw_pkf.filtered_states.loc[:, list(user_vars)].copy()
            for v in user_vars:
                filt_levels[v] = filt_levels[v] + float(steady[v])
            smoother_res = replace(
                raw_pkf,
                filtered_states=filt_levels,
                constraints=rules,
            )

        innovations = np.zeros((self.horizon, len(self.shocks)), dtype=float)
        positions = {name: i for i, name in enumerate(self.shocks)}
        for date, shock, size in self.surprises:
            innovations[date - 1, positions[shock]] = size
        events = [0, *(int(t) for t in np.flatnonzero(innovations.any(axis=1)) if t > 0)]

        rule = reference.decision_rules()
        state_idx = [full_vars.index(v) for v in reference.states]
        transition = rule.ghx.loc[list(full_vars), list(reference.states)].to_numpy()
        impact = rule.ghu.loc[list(full_vars), list(self.shocks)].to_numpy()
        linear = np.zeros((self.horizon + 1, len(full_vars)), dtype=float)
        for t in range(self.horizon):
            linear[t + 1] = transition @ linear[t, state_idx] + impact @ innovations[t]

        deviations = np.zeros_like(linear)
        expected = np.zeros_like(linear[1:])
        shadows = []
        regimes: list[int] = []
        iterations = 0
        converged = True
        last_result: OccBinResult | None = None
        for start, stop in zip(events, [*events[1:], self.horizon]):
            window = max(self.horizon - start, self.check_ahead or 0)
            result = solve_at(deviations[start], innovations[start], window)
            last_result = result
            keep = stop - start
            projection = result.path.to_numpy()
            deviations[start + 1 : stop + 1] = projection[:keep]
            if keep < window:
                expected[start:stop] = projection[1 : keep + 1]
            else:
                expected[start:-1] = projection[1:]
                expected[-1] = transition @ projection[-1, state_idx]
            if result.shadow_path is not None:
                shadows.append(result.shadow_path.iloc[:keep].copy())
            regimes.extend(result.regimes[:keep])
            iterations += result.iterations
            converged &= result.converged

        assert last_result is not None

        # Verify piecewise-linear equations at the realized 1st-order regime path
        levels_1st = deviations + base
        forecast_1st = expected + base
        worst = raw_worst = 0.0
        for t, regime in enumerate(regimes):
            raw = systems[regime].residuals(
                forecast_1st[t], levels_1st[t + 1], levels_1st[t], innovations[t], steady_state=base
            )
            if np.iscomplexobj(raw) or not np.isfinite(raw).all():
                raise ArithmeticError(
                    f"Invalid OccBin equation at period {t + 1}, check the approximation domain"
                )
            raw_worst = max(raw_worst, float(np.max(np.abs(raw))))
            if self.linear:
                residual = raw
            else:
                lead, current, lag, shock_jac, drift = matrices[regime]
                residual = (
                    lead @ expected[t]
                    + current @ deviations[t + 1]
                    + lag @ deviations[t]
                    + shock_jac @ innovations[t]
                    + drift
                )
            if not np.isfinite(residual).all():
                raise ArithmeticError(f"Nonfinite OccBin residual at period {t + 1}")
            worst = max(worst, float(np.max(np.abs(residual))))
        if converged and worst > 1.0e-8:
            raise ArithmeticError(f"OccBin path failed its equation check, max residual {worst:g}")

        # Higher-order pruned OccBin correction when simul_order in (2, 3)
        levels_out = levels_1st[1:].copy()
        linear_out = (linear[1:] + base).copy()
        forecast_out = forecast_1st.copy()
        if self.simul_order in (2, 3) and not self.linear:
            # Delegate to solve_pruned_occbin directly when K == 1, order == 2, single date-1 shock & slack
            delegated = False
            if (
                self.simul_order == 2
                and len(self.constraint_names) == 1
                and len(events) == 1
                and not any(regimes)
            ):
                try:
                    pruned_single = solve_pruned_occbin(
                        reference_model=reference,
                        constrained_model=alternatives[1],
                        constraint=shifted[self.constraint_name],
                        shock_sequence=innovations,
                        order=2,
                        max_iter=self.max_iter,
                        horizon=self.horizon,
                    )
                    pruned_arr = pruned_single.simulated_path.loc[:, list(full_vars)].to_numpy(dtype=float)
                    levels_out = pruned_arr + base
                    linear_out = pruned_arr + base
                    delegated = True
                except NotImplementedError:
                    delegated = False

            if not delegated:
                sol_ho = self._reference.solve(order=self.simul_order, steady_state=steady)
                ref_mats = _extract_model_matrices(reference)
                pegged_var_by_bit: dict[int, int] = {}
                for bit_k, cname in enumerate(self.constraint_names):
                    c_obj = shifted[cname]
                    alt_k = matrices[1 << bit_k]
                    v_idx = full_vars.index(c_obj.variable)
                    eq_r, _ = _resolve_switching_row(ref_mats, alt_k, c_obj, full_vars, "occbin_pruned")
                    if eq_r is not None and _pegged_rows(alt_k, [eq_r], v_idx):
                        pegged_var_by_bit[bit_k] = v_idx

                pw_ho, unc_ho = _compute_pruned_occbin_correction(
                    sol_ho=sol_ho,
                    deviations_1st=deviations,
                    innovations=innovations,
                    full_variables=full_vars,
                    regimes=regimes,
                    pegged_var_by_bit=pegged_var_by_bit,
                    order=self.simul_order,
                )
                levels_out = levels_out + pw_ho
                linear_out = linear_out + unc_ho
                if self.horizon > 1:
                    forecast_out[:-1] = forecast_out[:-1] + pw_ho[1:]

        index = pd.RangeIndex(1, self.horizon + 1, name="t")

        def frame(values: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(values[:, user_idx], index=index, columns=user_vars)

        shadow = pd.concat(shadows, ignore_index=True).set_axis(index) if shadows else None
        if shadow is not None:
            keep_shadow_cols = [
                col for col in shadow.columns if not str(col).startswith("__occbin_")
            ]
            shadow = shadow.loc[:, keep_shadow_cols].copy()
            for col in shadow:
                base_key = col if col in steady else col.removesuffix("_shadow")
                if base_key in steady:
                    shadow[col] += steady[base_key]

        combined = replace(
            last_result,
            simulated_path=frame(levels_out),
            regimes=regimes,
            binding_periods=int(np.count_nonzero(regimes)),
            converged=converged,
            iterations=iterations,
            shadow_path=shadow,
            constraints=rules,
            constraint=rules[self.constraint_name],
        )
        return OccBinModResult(
            **vars(combined),
            linear_path=frame(linear_out),
            expected_next=frame(forecast_out),
            max_residual=worst,
            max_nonlinear_residual=raw_worst,
            graph_variables=self.graph_variables,
            simul_order=self.simul_order,
            simul_pruning=self.simul_pruning or (self.simul_order > 1),
            smoother_result=smoother_res,
            _surprises=self.surprises,
        )


def _declared_regime_solver_with_maxit(
    reference: Any,
    alternatives: Mapping[int, Callable],
    constraints: Mapping[str, OccBinConstraint],
    max_iter: int = 50,
):
    """Wrap ``_declared_regime_solver`` while honoring ``simul_maxit``."""
    solve_at_default, matrices = _declared_regime_solver(reference, alternatives, constraints)
    if max_iter == 50:
        return solve_at_default, matrices

    from .occbin import _solve_regime_path

    ref = _extract_model_matrices(reference)
    info = []
    models = []
    for k, (name, constraint) in enumerate(constraints.items()):
        alternative = matrices[1 << k]
        row, _ = _resolve_switching_row(ref, alternative, constraint, ref[6], "read_occbin_mod")
        if row is not None and not _pegged_rows(alternative, [row], ref[6].index(constraint.variable)):
            row = None
        models.append((name, alternatives[1 << k]))
        info.append((constraint, row, alternative))

    def solve_at(initial: np.ndarray, shock: np.ndarray, horizon: int) -> OccBinResult:
        return _solve_regime_path(
            reference,
            models,
            ref,
            matrices,
            info,
            shock,
            horizon,
            max_iter=max_iter,
            initial=initial,
        )

    return solve_at, matrices


# Alias used inside OccBinMod.run while preserving monkeypatch compatibility on
# `puremacro.dsge.occbin_mod._declared_regime_solver` (test_occbin_mod.py:55).
_orig_declared_regime_solver = _declared_regime_solver


def _invoke_regime_solver(reference, alternatives, constraints, max_iter: int = 50):
    if _declared_regime_solver is not _orig_declared_regime_solver or max_iter == 50:
        return _declared_regime_solver(reference, alternatives, constraints)
    return _declared_regime_solver_with_maxit(reference, alternatives, constraints, max_iter=max_iter)


class _Reader(Parser):
    """Use the Dynare token stream and expression parser, with a closed OccBin command grammar."""

    def __init__(self, source: str, *, allow_trailing_host: bool = False):
        super().__init__(Tokenizer(source, strict=True).tokenize(), raw_text=source)
        self._offsets = _line_offsets(source)
        self._dynamic_locals: dict[str, bool] = {}
        self._in_cutoff = False
        self._allow_trailing_host = allow_trailing_host
        self._scalar_helpers: dict[str, Node] = {}
        self._param_exprs: dict[str, Node] = {}
        self._var_lag_max: dict[str, int] = {}
        self._var_lead_max: dict[str, int] = {}
        self._exo_lag_max: dict[str, int] = {}
        self.trailing_host_token: Any = None
        self.statement_records: list[dict[str, Any]] = []

    def _position(self) -> int:
        token = self._curr()
        return self._offsets[token.line - 1] + token.col - 1

    def _rec(self, name: str, category: str, start_tok: Any, options: dict[str, Any] | None = None,
             variables: tuple[str, ...] = ()) -> None:
        prev = self.tokens[max(0, self.pos - 1)]
        self.statement_records.append({
            "name": name,
            "category": category,
            "line": start_tok.line,
            "col": start_tok.col,
            "end_line": prev.line,
            "end_col": prev.col + len(str(prev.value)),
            "options": dict(options or {}),
            "variables": variables,
        })

    def _error(self, reason: str) -> NoReturn:
        token = self._curr()
        raise DynareParseError(reason, token.line, token.col)

    def _literal(self, *words: str) -> None:
        for word in words:
            token = self._curr()
            if token.type == "STRING" or token.value != word:
                self._error(f"Expected {word!r} in an OccBin file, found {token.value!r}")
            self._advance()

    def _dynamic(self, node: Node, *, model: bool) -> bool:
        """Certify affinity structurally, including through local definitions and helpers."""
        if isinstance(node, Const) and math.isfinite(node.value):
            return False
        if isinstance(node, Param):
            if node.name in self.parameters or node.name in self._scalar_helpers:
                return False
            if model and node.name in self._dynamic_locals:
                return self._dynamic_locals[node.name]
            self._error(f"Unknown parameter or model local {node.name!r}")
        if isinstance(node, Var):
            if model and node.name in self.variables and abs(node.lead) <= _MAX_LEAD_LAG:
                if node.lead < 0:
                    self._var_lag_max[node.name] = max(self._var_lag_max.get(node.name, 0), -node.lead)
                elif node.lead > 0:
                    self._var_lead_max[node.name] = max(self._var_lead_max.get(node.name, 0), node.lead)
                return True
            if model and node.name in self.shocks and -_MAX_LEAD_LAG <= node.lead <= 0:
                if node.lead < 0:
                    self._exo_lag_max[node.name] = max(self._exo_lag_max.get(node.name, 0), -node.lead)
                return True
            self._error(f"Unsupported OccBin timing or variable {node.name}({node.lead:+d})")
        if isinstance(node, UnaryOp) and node.op in {"+", "-"}:
            return self._dynamic(node.expr, model=model)
        if isinstance(node, BinOp):
            left = self._dynamic(node.left, model=model)
            right = self._dynamic(node.right, model=model)
            if model and not self.is_linear and node.op in {"+", "-", "*", "/", "^"}:
                return left or right
            if (
                node.op in {"+", "-"}
                or (node.op == "*" and not (left and right))
                or (node.op == "/" and not right)
                or (node.op == "^" and not (left or right))
            ):
                return left or right
        if isinstance(node, Call):
            fn = node.func.lower()
            if fn == "steady_state" and len(node.args) == 1 and (model or self._in_cutoff):
                arg = node.args[0]
                if not isinstance(arg, Var) or arg.lead or arg.name not in self.variables:
                    self._error("OccBin STEADY_STATE requires a current endogenous variable")
                return False
            if len(node.args) == 1 and fn in {
                "log", "ln", "exp", "sqrt", "log10", "sin", "cos", "tan",
                "sinh", "cosh", "tanh", "erf", "abs", "sign", "normcdf", "normpdf",
            }:
                dynamic = self._dynamic(node.args[0], model=model)
                if not dynamic or not self.is_linear:
                    return dynamic
            if len(node.args) == 2 and fn in {"max", "min"}:
                d0 = self._dynamic(node.args[0], model=model)
                d1 = self._dynamic(node.args[1], model=model)
                if not (d0 or d1):
                    return False
        self._error("Expected a linear OccBin equation or scalar parameter expression")

    def _scalar(self, node: Node, params: Mapping[str, float]) -> float:
        self._dynamic(node, model=False)
        value = float(node.eval({}, params))
        if not np.isfinite(value):
            self._error("Nonfinite scalar in OccBin program")
        return value

    def _consume_decl_metadata(self) -> None:
        self._match("TEX")
        if self._match("LPAREN"):
            while True:
                attr = self._expect("IDENT").value
                self._literal("=")
                if self._curr().type in {"STRING", "IDENT", "NUMBER"}:
                    self._advance()
                else:
                    self._error(f"Expected metadata value for {attr!r}")
                if self._match("COMMA"):
                    continue
                break
            self._literal(")")
            self._match("TEX")

    def _parse_scalar_assignment(self, assigned: set[str]) -> None:
        start_tok = self._curr()
        head = self._advance().value
        self._literal("=")
        expr = self.parse_expression()
        self._dynamic(expr, model=False)
        known = assigned | set(self._scalar_helpers)
        if expr.parameters() - known:
            self._error("Calibration requires previously assigned parameters")
        self._literal(";")
        if head in self.parameters:
            assigned.add(head)
            self._param_exprs[head] = expr
        else:
            self._scalar_helpers[head] = expr
        self._rec(head, "calibration assignment", start_tok)

    def _declarations(self, assigned: set[str]) -> None:
        tables = {
            "var": self.variables,
            "varexo": self.shocks,
            "parameters": self.parameters,
            "varobs": self.varobs,
        }
        names: set[str] = set()
        while self._curr().value != "model":
            if self._curr().type == "EOF":
                self._error("Expected 'model' block in OccBin file")
            start_tok = self._curr()
            head = start_tok.value
            if start_tok.type == "KEYWORD" and head in tables:
                self._advance()
                while True:
                    name = self._expect("IDENT").value
                    if head != "varobs":
                        if name in names:
                            self._error(f"Duplicate declaration {name!r}")
                        names.add(name)
                    tables[head].append(name)
                    self._consume_decl_metadata()
                    if self._match("SEMI"):
                        break
                    self._match("COMMA")
                self._rec(head, "declaration", start_tok)
            elif start_tok.type == "IDENT" and self._peek_token(1).type == "ASSIGN":
                if head in self.variables or head in self.shocks:
                    self._error(f"Cannot calibrate endogenous variable or shock {head!r}")
                self._parse_scalar_assignment(assigned)
            else:
                self._error(f"Unsupported declaration or statement {head!r} before model")
        if not self.variables or not self.shocks:
            self._error("Declare variables and innovations before model")
        model_tok = self._curr()
        self._literal("model")
        model_opts: dict[str, Any] = {}
        if self._match("LPAREN"):
            while self._curr().type != "RPAREN":
                if self._curr().type not in {"IDENT", "KEYWORD"}:
                    self._error(f"Expected model option in an OccBin file, found {self._curr().value!r}")
                opt = str(self._advance().value)
                if opt in _MODEL_FLAGS:
                    if opt == "linear":
                        self.is_linear = True
                    model_opts[opt] = True
                elif opt in _MODEL_KV_OPTS:
                    self._literal("=")
                    val = self._expect("NUMBER").value
                    model_opts[opt] = val
                else:
                    self._error(f"Expected supported model option in an OccBin file, found {opt!r}")
                if not self._match("COMMA"):
                    break
            self._literal(")")
        self._literal(";")
        self._rec("model", "declaration", model_tok, options=model_opts)

    def _tags(self) -> dict[str, str]:
        tags: dict[str, str] = {}
        if self._match("LBRACKET"):
            while True:
                key = self._expect("IDENT").value
                if key not in {"name", "bind", "relax", "mcp"} or key in tags:
                    self._error(f"Unsupported or duplicate OccBin tag {key!r}")
                self._literal("=")
                value = self._expect("STRING").value
                if not value.strip() or any(c in value for c in "'\\\n\r"):
                    self._error("Expected a nonempty, simple OccBin tag")
                if key != "mcp":
                    tags[key] = value
                if self._match("RBRACKET"):
                    break
                self._literal(",")
            if ("bind" in tags or "relax" in tags) and "name" not in tags:
                self._error("Use name='...' on each bind or relax equation")
        return tags

    def _names(self, tags: dict[str, str], key: str) -> frozenset[str]:
        if key not in tags:
            return frozenset()
        names = [s.strip() for s in tags[key].split(",")]
        if not all(names) or len(set(names)) != len(names):
            self._error(f"Empty or duplicate constraint name in {key} tag")
        return frozenset(names)

    def _systems(self, assigned: set[str]) -> tuple[
        dict[frozenset[str], tuple[list[tuple[str, Node, str]], list[tuple[str | None, Node, str]]]],
        frozenset[str],
        set[str],
    ]:
        """Partition named rows by regime across all 2^K combinations."""
        self._declarations(assigned)
        locals_ast: list[tuple[str, Node, str]] = []
        rows: dict[str, list[tuple[frozenset[str], frozenset[str], str | None, Node, str]]] = {}
        names: set[str] = set()
        referenced_params: set[str] = set()

        while self._curr().value != "end":
            tags = self._tags()
            start = self._position()
            if self._match("HASH"):
                if tags:
                    self._error("Model locals cannot carry regime tags")
                local = self._expect("IDENT").value
                if local in self._dynamic_locals:
                    self._error(f"Duplicate model local {local!r}")
                self._literal("=")
                local_expr = self.parse_expression()
                self._dynamic_locals[local] = self._dynamic(local_expr, model=True)
                referenced_params.update(local_expr.parameters())
                self._literal(";")
                locals_ast.append((local, local_expr, self.raw_text[start : self._position()]))
                continue
            lhs_expr = self.parse_expression()
            self._dynamic(lhs_expr, model=True)
            referenced_params.update(lhs_expr.parameters())
            if self._match("ASSIGN"):
                rhs_expr = self.parse_expression()
                self._dynamic(rhs_expr, model=True)
                referenced_params.update(rhs_expr.parameters())
                eq_node: Node = BinOp("-", lhs_expr, rhs_expr)
            else:
                eq_node = lhs_expr
            self._literal(";")
            raw_eq = self.raw_text[start : self._position()]
            eq_name = tags.get("name")
            if eq_name:
                raw_eq = f"[name='{eq_name}'] " + raw_eq
            label = eq_name or f"\0{start}"
            binding, slack = self._names(tags, "bind"), self._names(tags, "relax")
            if binding & slack:
                self._error(f"Conflicting bind and relax tags for {label!r}")
            names.update(binding | slack)
            if len(names) > _MAX_CONSTRAINTS:
                self._error(f"At most {_MAX_CONSTRAINTS} named OccBin constraints are supported")
            rows.setdefault(label, []).append((binding, slack, eq_name, eq_node, raw_eq))
        self._literal("end", ";")
        if not names:
            self._error("Expected named bind and relax equation tags")

        ordered_tag_names = sorted(names)
        k_count = len(ordered_tag_names)
        regimes: list[frozenset[str]] = [
            frozenset(ordered_tag_names[i] for i in range(k_count) if (mask >> i) & 1)
            for mask in range(1 << k_count)
        ]
        selected: dict[frozenset[str], tuple[list[tuple[str, Node, str]], list[tuple[str | None, Node, str]]]] = {}
        for active in regimes:
            part_eqs: list[tuple[str | None, Node, str]] = []
            for label, variants in rows.items():
                matches = [
                    (eq_name, eq_node, raw_eq)
                    for binding, slack, eq_name, eq_node, raw_eq in variants
                    if binding <= active and not (slack & active)
                ]
                if len(matches) != 1:
                    self._error(
                        f"Expected one variant of {label!r} for active constraints {sorted(active)}, "
                        f"found {len(matches)}. For one pair use adjacent bind and relax rows "
                        "with the same equation and constraint names."
                    )
                part_eqs.append(matches[0])
            selected[active] = (locals_ast, part_eqs)
        return selected, frozenset(names), referenced_params

    def _condition(self, keyword: str, referenced_params: set[str]) -> tuple[str, str, Node]:
        self._literal(keyword)
        condition = self.parse_expression()
        if not isinstance(condition, BinOp) or condition.op not in {"<", ">", "<=", ">="}:
            self._error(f"{keyword} requires a current variable compared with a scalar")
        current, limit = condition.left, condition.right
        self._in_cutoff = True
        if isinstance(current, BinOp) and current.op in {"+", "-"}:
            if self._dynamic(current.right, model=True):
                self._error(f"{keyword} requires a current variable and a scalar offset")
            limit = BinOp("-" if current.op == "+" else "+", limit, current.right)
            current = current.left
        if not isinstance(current, Var) or current.lead or current.name not in self.variables:
            self._error(f"{keyword} requires a current variable compared with a scalar")
        self._dynamic(limit, model=False)
        referenced_params.update(limit.parameters())
        self._in_cutoff = False
        self._literal(";")
        return current.name, condition.op, limit

    def _steady_block(self, referenced_params: set[str]) -> tuple[str, list[tuple[str, str]], set[str]]:
        """Only ordered scalar assignments. Never execute arbitrary host statements."""
        start_tok = self._curr()
        kind = self._advance().value
        self._literal(";")
        known: set[str] = set()
        entries: list[tuple[str, str]] = []
        while self._curr().value != "end":
            target = self._expect("IDENT").value
            if (
                target in self.parameters
                or target in self.shocks
                or target in known
                or (kind == "initval" and target not in self.variables)
            ):
                self._error(f"Unexpected or duplicate {kind} target {target!r}")
            eq_start = self._position()
            self._literal("=")
            expr = self.parse_expression()
            if (
                any(date or name not in known for name, date in expr.variables())
                or expr.parameters() - set(self.parameters) - set(self._scalar_helpers) - known
            ):
                self._error(f"{kind} expressions require parameters and previous assignments")
            referenced_params.update(expr.parameters() - known)
            original = self._dynamic_locals
            self._dynamic_locals = dict.fromkeys(known, False)
            self._dynamic(expr, model=True)
            self._dynamic_locals = original
            self._literal(";")
            entries.append((target, f"{target} {self.raw_text[eq_start : self._position()]}"))
            known.add(target)
        self._literal("end", ";")
        if kind == "steady_state_model" and not set(self.variables) <= known:
            self._error("steady_state_model must assign all endogenous variables")
        self._rec(kind, "declaration", start_tok)
        return kind, entries, known

    def _shock_scales(self, referenced_params: set[str]) -> str:
        """Read shock scales/correlations separately from the surprise schedule."""
        start_tok = self._curr()
        start = self._position()
        self._literal("shocks", ";")
        seen_vars: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()
        any_entry = False
        while self._curr().value != "end":
            if self._match("KEYWORD", "var"):
                first_shock = self._expect("IDENT").value
                if first_shock not in self.shocks:
                    self._error(f"Unknown or duplicated shock scale {first_shock!r}")
                if self._match("COMMA"):
                    second_shock = self._expect("IDENT").value
                    if second_shock not in self.shocks or second_shock == first_shock:
                        self._error(f"Unknown or duplicated shock covariance {second_shock!r}")
                    pair = (min(first_shock, second_shock), max(first_shock, second_shock))
                    if pair in seen_pairs:
                        self._error(f"Duplicated shock covariance {pair!r}")
                    seen_pairs.add(pair)
                    self._literal("=")
                    expr = self.parse_expression()
                    self._dynamic(expr, model=False)
                    referenced_params.update(expr.parameters())
                    self._literal(";")
                    any_entry = True
                elif self._match("ASSIGN"):
                    if first_shock in seen_vars:
                        self._error(f"Unknown or duplicated shock scale {first_shock!r}")
                    seen_vars.add(first_shock)
                    expr = self.parse_expression()
                    self._dynamic(expr, model=False)
                    referenced_params.update(expr.parameters())
                    self._literal(";")
                    any_entry = True
                else:
                    if first_shock in seen_vars:
                        self._error(f"Unknown or duplicated shock scale {first_shock!r}")
                    seen_vars.add(first_shock)
                    self._literal(";", "stderr")
                    expr = self.parse_expression()
                    self._dynamic(expr, model=False)
                    referenced_params.update(expr.parameters())
                    self._literal(";")
                    any_entry = True
            elif self._curr().value == "corr":
                self._advance()
                s1 = self._expect("IDENT").value
                self._literal(",")
                s2 = self._expect("IDENT").value
                if s1 not in self.shocks or s2 not in self.shocks or s1 == s2:
                    self._error(f"Invalid shock correlation ({s1!r}, {s2!r})")
                pair = (min(s1, s2), max(s1, s2))
                if pair in seen_pairs:
                    self._error(f"Duplicated shock correlation {pair!r}")
                seen_pairs.add(pair)
                self._literal("=")
                expr = self.parse_expression()
                self._dynamic(expr, model=False)
                referenced_params.update(expr.parameters())
                self._literal(";")
                any_entry = True
            else:
                break
        if not any_entry:
            self._error("Expected shock standard deviations")
        self._literal("end", ";")
        self._rec("shocks", "declaration", start_tok)
        return self.raw_text[start : self._position()]

    def _surprises(self, params: Mapping[str, float]) -> tuple[tuple[int, str, float], ...]:
        """Read dated scalar values, expanding inclusive period ranges safely."""
        start_tok = self._curr()
        self._literal("shocks", "(", "surprise", ")", ";")
        schedule: dict[tuple[int, str], float] = {}
        while self._match("KEYWORD", "var"):
            shock = self._expect("IDENT").value
            if shock not in self.shocks:
                self._error(f"Unknown shock {shock!r}")
            self._literal(";", "periods")
            ranges: list[tuple[int, int]] = []
            while True:
                start = self._expect("NUMBER").value
                end = self._expect("NUMBER").value if self._match("COLON") else start
                if type(start) is not int or type(end) is not int or not 1 <= start <= end <= 100_000:
                    self._error("Expected increasing positive integer dates in periods")
                ranges.append((start, end))
                if self._match("SEMI"):
                    break
                self._match("COMMA")
            self._literal("values")
            for i, (start, end) in enumerate(ranges):
                if i:
                    self._match("COMMA")
                if self._curr().type == "SEMI":
                    self._error("Provide one scalar value per date or range")
                value = self._scalar(self._parse_unary(), params)
                if len(schedule) + end - start + 1 > 100_000:
                    self._error("OccBin schedule exceeds 100,000 innovations")
                for date in range(start, end + 1):
                    key = (date, shock)
                    if key in schedule:
                        self._error(f"Duplicate surprise {shock!r} at period {date}")
                    schedule[key] = value
            if not self._match("SEMI"):
                self._error("Provide one scalar value per date or range and parenthesize expressions")
        if not schedule:
            self._error("Expected at least one surprise innovation")
        self._literal("end", ";")
        self._rec("shocks(surprise)", "declaration", start_tok)
        order = {name: k for k, name in enumerate(self.shocks)}
        return tuple(
            (t, name, schedule[t, name])
            for t, name in sorted(schedule, key=lambda x: (x[0], order[x[1]]))
        )

    def _parse_option_list(
        self,
        cmd_name: str,
        allowed_kv: frozenset[str],
        allowed_flags: frozenset[str],
        params: Mapping[str, float],
        *,
        err_prefix: str = "",
    ) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if not self._match("LPAREN"):
            return opts
        if self._match("RPAREN"):
            return opts
        while True:
            key_tok = self._curr()
            if key_tok.type not in {"IDENT", "KEYWORD"}:
                self._error(f"Expected option name in {cmd_name}")
            key = self._advance().value
            if key in opts:
                self._error(f"Duplicate {cmd_name} option {key!r}")
            if self._match("ASSIGN"):
                if key not in allowed_kv:
                    msg = err_prefix or f"Unsupported {cmd_name} option {key!r}"
                    self._error(msg)
                if self._curr().type == "STRING":
                    opts[key] = self._advance().value
                elif self._curr().type in {"IDENT", "KEYWORD"} and self._curr().value in {"true", "false"}:
                    opts[key] = self._advance().value == "true"
                elif key == "datafile" and self._curr().type in {"IDENT", "KEYWORD"}:
                    parts = [str(self._advance().value)]
                    while self._match("DOT"):
                        parts.append(str(self._advance().value))
                    opts[key] = ".".join(parts)
                elif self._curr().type == "NUMBER" and self._peek_token(0).type in {"COMMA", "RPAREN"}:
                    opts[key] = self._advance().value
                else:
                    opts[key] = self._scalar(self.parse_expression(), params)
            else:
                if key not in allowed_flags:
                    msg = err_prefix or f"Unsupported {cmd_name} setup options: {key!r}"
                    self._error(msg)
                opts[key] = True
            if not self._match("COMMA"):
                break
        self._literal(")")
        return opts

    def _build_regime_sources(
        self,
        sections: Mapping[frozenset[str], tuple[list[tuple[str, Node, str]], list[tuple[str | None, Node, str]]]],
        steady_info: tuple[str, list[tuple[str, str]], set[str]] | None,
        scales: str,
        unused_params: set[str],
    ) -> tuple[dict[frozenset[str], str], tuple[str, ...]]:
        """Assemble self-contained .mod strings for all 2^K regimes, expanding multi-leads/lags."""
        user_vars = tuple(self.variables)
        has_multi = (
            any(v > 1 for v in self._var_lag_max.values())
            or any(v > 1 for v in self._var_lead_max.values())
            or bool(self._exo_lag_max)
        )

        aux_vars: list[str] = []
        aux_eqs: list[str] = []
        aux_ss_map: list[tuple[str, str]] = []
        if has_multi:
            for v in user_vars:
                max_lag = self._var_lag_max.get(v, 0)
                for j in range(1, max_lag):
                    aname = f"__occbin_lag_{v}_{j}"
                    prev = f"{v}(-1)" if j == 1 else f"__occbin_lag_{v}_{j - 1}(-1)"
                    aux_vars.append(aname)
                    aux_eqs.append(f"{aname} = {prev};")
                    aux_ss_map.append((aname, v))
                max_lead = self._var_lead_max.get(v, 0)
                for j in range(1, max_lead):
                    aname = f"__occbin_lead_{v}_{j}"
                    nxt = f"{v}(+1)" if j == 1 else f"__occbin_lead_{v}_{j - 1}(+1)"
                    aux_vars.append(aname)
                    aux_eqs.append(f"{aname} = {nxt};")
                    aux_ss_map.append((aname, v))
            for e in self.shocks:
                max_elag = self._exo_lag_max.get(e, 0)
                for j in range(0, max_elag):
                    aname = f"__occbin_exo_{e}_{j}"
                    src_e = e if j == 0 else f"__occbin_exo_{e}_{j - 1}(-1)"
                    aux_vars.append(aname)
                    aux_eqs.append(f"{aname} = {src_e};")
                    aux_ss_map.append((aname, "0"))

        all_vars = [*user_vars, *aux_vars]
        all_params = [*self.parameters, *[h for h in self._scalar_helpers if h not in self.parameters]]

        header_lines = [
            "var " + " ".join(all_vars) + ";",
            "varexo " + " ".join(self.shocks) + ";",
        ]
        if all_params:
            header_lines.append("parameters " + " ".join(all_params) + ";")
        if self.varobs:
            header_lines.append("varobs " + " ".join(self.varobs) + ";")

        # Emit calibration in dependency order
        combined_exprs: dict[str, Node] = {**self._scalar_helpers, **self._param_exprs}
        emitted: set[str] = set()
        for _ in range(len(combined_exprs) + 1):
            progressed = False
            for pname, pexpr in combined_exprs.items():
                if pname in emitted:
                    continue
                if pexpr.parameters() <= emitted:
                    header_lines.append(f"{pname} = {_node_to_mod(pexpr)};")
                    emitted.add(pname)
                    progressed = True
            if not progressed:
                break
        for p_unused in sorted(unused_params):
            if p_unused not in emitted:
                header_lines.append(f"{p_unused} = 0;")
                emitted.add(p_unused)

        model_head = "model(linear);" if self.is_linear else "model;"
        steady_text = ""
        if steady_info is not None:
            s_kind, s_entries, _ = steady_info
            s_lines = [f"{s_kind};", *(line for _, line in s_entries)]
            for aux_name, base_ref in aux_ss_map:
                if s_kind == "steady_state_model" or base_ref == "0" or any(k == base_ref for k, _ in s_entries):
                    s_lines.append(f"{aux_name} = {base_ref};")
            s_lines.append("end;")
            steady_text = "\n".join(s_lines)

        var_set = set(user_vars)
        shock_set = set(self.shocks)
        out_sources: dict[frozenset[str], str] = {}
        for active, (locals_ast, part_eqs) in sections.items():
            body_lines = [*header_lines, model_head]
            for lname, lexpr, raw_local in locals_ast:
                if has_multi:
                    rewritten = _rewrite_aux_leads_lags(lexpr, var_set, shock_set)
                    body_lines.append(f"# {lname} = {_node_to_mod(rewritten)};")
                else:
                    body_lines.append(raw_local)
            for eq_name, eq_node, raw_eq in part_eqs:
                if has_multi:
                    rewritten_eq = _rewrite_aux_leads_lags(eq_node, var_set, shock_set)
                    tag_prefix = f"[name='{eq_name}'] " if eq_name else ""
                    body_lines.append(f"{tag_prefix}{_node_to_mod(rewritten_eq)} = 0;")
                else:
                    body_lines.append(raw_eq)
            body_lines.extend(aux_eqs)
            body_lines.append("end;")
            if steady_text:
                body_lines.append(steady_text)
            if scales:
                body_lines.append(scales)
            out_sources[active] = "\n".join(body_lines)

        return out_sources, user_vars

    def program(
        self,
        params: Mapping[str, float] | None,
        hashes: Mapping[str, str],
        *,
        base_dir: Path | None = None,
        sidecar: tuple[Any, ...] | None = None,
    ) -> OccBinMod:
        assigned: set[str] = set()
        sections, all_tag_names, referenced_params = self._systems(assigned)
        steady_info: tuple[str, list[tuple[str, str]], set[str]] | None = None
        scales = ""
        steady_called = False
        declared: dict[str, _Rule] = {}
        constraints_seen = False

        def consume_interleaved() -> None:
            nonlocal steady_info, scales, steady_called
            while True:
                tok = self._curr()
                token = tok.value
                if token in ("steady_state_model", "initval") and steady_info is None and not steady_called:
                    steady_info = self._steady_block(referenced_params)
                elif token == "shocks" and self._peek_token(1).type == "SEMI" and not scales:
                    scales = self._shock_scales(referenced_params)
                elif token == "steady" and not steady_called:
                    self._literal("steady")
                    if self._match("LPAREN"):
                        while self._curr().type not in {"RPAREN", "EOF"}:
                            self._advance()
                        self._literal(")")
                    self._literal(";")
                    steady_called = True
                    self._rec("steady", "command", tok)
                elif token in {"resid", "check", "model_diagnostics", "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model"}:
                    self._advance()
                    if self._match("LPAREN"):
                        while self._curr().type not in {"RPAREN", "EOF"}:
                            self._advance()
                        self._literal(")")
                    self._literal(";")
                    self._rec(str(token), "command", tok)
                elif tok.type == "KEYWORD" and token == "varobs":
                    self._advance()
                    while True:
                        vname = self._expect("IDENT").value
                        self.varobs.append(vname)
                        if self._match("SEMI"):
                            break
                        self._match("COMMA")
                    self._rec("varobs", "declaration", tok)
                elif tok.type == "IDENT" and self._peek_token(1).type == "ASSIGN":
                    if token in self.variables or token in self.shocks:
                        self._error(f"Cannot assign endogenous variable or shock {token!r} outside initval")
                    self._parse_scalar_assignment(assigned)
                else:
                    return

        consume_interleaved()
        oc_tok = self._curr()
        self._literal("occbin_constraints", ";")
        while self._curr().value == "name":
            self._literal("name")
            label = self._expect("STRING").value
            self._literal(";")
            if label in declared:
                self._error(f"Duplicate OccBin constraint {label!r}")
            if label not in all_tag_names:
                self._error(
                    f"Expected a declared tag. Constraint name {label!r} does not match the equation tags"
                )
            bind = self._condition("bind", referenced_params)
            relax = self._condition("relax", referenced_params) if self._curr().value == "relax" else None
            declared[label] = _Rule(bind, relax)
        if frozenset(declared) != all_tag_names:
            self._error("Every constraint tag needs one declaration in occbin_constraints")
        self._literal("end", ";")
        constraints_seen = True
        _ = constraints_seen
        self._rec("occbin_constraints", "declaration", oc_tok)
        consume_interleaved()

        # Validate unknown parameter overrides early
        user_params_set = set(self.parameters)
        overrides = {str(k): float(v) for k, v in (params or {}).items()}
        unknown_overrides = set(overrides) - user_params_set
        if unknown_overrides:
            self._error(f"Unknown parameters: {sorted(unknown_overrides)}")

        # Check active vs unused declared parameters
        sidecar_calibrated: set[str] = set()
        if sidecar is not None:
            # Companion *_steadystate.m may calibrate parameters at steady-state evaluation
            sidecar_calibrated = user_params_set - assigned
        missing_active = (referenced_params & user_params_set) - assigned - set(overrides) - sidecar_calibrated
        if missing_active:
            self._error(
                f"Declare variables and innovations and assign every active parameter (missing: {sorted(missing_active)})"
            )
        unused_unassigned = user_params_set - assigned - set(overrides)

        regime_sources, user_vars = self._build_regime_sources(
            sections, steady_info, scales, unused_unassigned
        )

        # Build all 2^K NonlinearModel instances in bitmask order
        declared_names = tuple(declared.keys())
        k_count = len(declared_names)
        ordered_active_sets = [
            frozenset(declared_names[i] for i in range(k_count) if (mask >> i) & 1)
            for mask in range(1 << k_count)
        ]

        systems: dict[frozenset[str], NonlinearModel] = {}
        for active in ordered_active_sets:
            mod_model = read_mod(regime_sources[active], params=overrides, base_dir=base_dir)
            if sidecar is not None and mod_model._dag is not None:
                from ._steady_file import attach

                attach(mod_model._dag, sidecar)
                ss_eval = mod_model._dag.evaluate_steady_state(overrides)
                if ss_eval is not None:
                    for v in mod_model.variables:
                        if v.startswith("__occbin_lag_") or v.startswith("__occbin_lead_"):
                            parts_v = v.rsplit("_", 1)[0]
                            base_v = parts_v.removeprefix("__occbin_lag_").removeprefix("__occbin_lead_")
                            ss_eval[v] = float(ss_eval.get(base_v, 0.0))
                        elif v.startswith("__occbin_exo_"):
                            ss_eval[v] = 0.0
                    mod_model = replace(
                        mod_model,
                        steady_state=ss_eval,
                        parameter_values=dict(mod_model._dag.parameter_values),
                    )
            systems[active] = mod_model

        ref = systems[frozenset()]
        full_calibration = dict(ref.parameter_values)
        user_calibration = {
            k: float(full_calibration[k])
            for k in self.parameters
            if k in assigned or k in overrides or sidecar is not None
        }
        eval_calibration = {
            **{h: float(expr.eval({}, full_calibration)) for h, expr in self._scalar_helpers.items()},
            **full_calibration,
        }

        steady = ref.steady_state
        if steady is None and ref.guess is None:
            steady = dict.fromkeys(ref.variables, 0.0)
        if steady is not None:
            if not np.allclose(ref.static_residuals(steady), 0.0, atol=1.0e-10, rtol=0):
                if ref.steady_state is None:
                    self._error("Expected a zero steady state or supply steady_state_model or initval")
                self._error("steady_state_model failed the relaxed OccBin equations")
            for label, level_test in declared.items():
                rule = level_test.resolve(steady, eval_calibration)
                if rule.evaluate(steady[rule.variable]):
                    self._error(f"Constraint {label!r} must be slack at the reference steady state")

        # Parse surprises, occbin_setup, occbin_solver, calib_smoother, occbin_graph
        schedule: tuple[tuple[int, str, float], ...] = ()
        has_surprises = False
        setup_seen = False
        solver_seen = False
        smoother_seen = False
        setup_opts: dict[str, Any] = {}
        solver_opts: dict[str, Any] = {}
        smoother_opts: dict[str, Any] = {}
        requested: list[str] = []

        while self._curr().type != "EOF":
            consume_interleaved()
            tok = self._curr()
            if tok.type == "EOF":
                break
            val = tok.value
            if val == "shocks" and self._peek_token(1).type == "LPAREN" and self._peek_token(2).value == "surprise":
                if has_surprises:
                    self._error("Duplicate shocks(surprise) block in OccBin file")
                schedule = self._surprises(eval_calibration)
                has_surprises = True
            elif val == "occbin_setup" and not setup_seen:
                self._advance()
                setup_opts = self._parse_option_list(
                    "occbin_setup",
                    _OCCBIN_SETUP_KV,
                    _OCCBIN_SETUP_FLAGS,
                    eval_calibration,
                    err_prefix="Unsupported occbin_setup options",
                )
                self._literal(";")
                setup_seen = True
                self._rec("occbin_setup", "command", tok, options=setup_opts)
            elif val == "occbin_solver" and setup_seen and not solver_seen:
                self._advance()
                solver_opts = self._parse_option_list(
                    "occbin_solver",
                    _OCCBIN_SOLVER_KV,
                    _OCCBIN_SOLVER_FLAGS,
                    eval_calibration,
                    err_prefix=(
                        "occbin_solver accepts only simul_periods, simul_check_ahead_periods, "
                        "simul_maxit, simul_order, simul_pruning, simul_curb_retrench, simul_debug"
                    ),
                )
                self._literal(";")
                solver_seen = True
                self._rec("occbin_solver", "command", tok, options=solver_opts)
            elif val in {"calib_smoother", "occbin_smoother"} and setup_seen and not smoother_seen:
                self._advance()
                smoother_opts = self._parse_option_list(
                    str(val),
                    _SMOOTHER_KV,
                    _SMOOTHER_FLAGS,
                    eval_calibration,
                )
                smoother_vars: list[str] = []
                while self._curr().type == "IDENT":
                    smoother_vars.append(self._advance().value)
                    self._match("COMMA")
                self._literal(";")
                smoother_seen = True
                self._rec(str(val), "command", tok, options=smoother_opts, variables=tuple(smoother_vars))
            elif val == "occbin_graph" and (solver_seen or smoother_seen) and not requested:
                self._advance()
                if self._match("LPAREN"):
                    while self._curr().type != "RPAREN":
                        gopt = self._expect("IDENT").value
                        if gopt not in _GRAPH_FLAGS:
                            self._error(f"Unsupported occbin_graph option {gopt!r}")
                        if not self._match("COMMA"):
                            break
                    self._literal(")")
                active_shocks = {item[1] for item in schedule} | set(self.shocks if smoother_seen else ())
                while self._curr().type == "IDENT":
                    var = self._advance().value
                    if var in requested or (var not in user_vars and var not in active_shocks):
                        self._error(f"Unknown or duplicate occbin_graph variable {var!r}")
                    requested.append(var)
                    self._match("COMMA")
                if not requested:
                    self._error("Expected an occbin_graph variable list")
                self._literal(";")
                self._rec("occbin_graph", "command", tok, variables=tuple(requested))
            else:
                if (solver_seen or smoother_seen) and self._allow_trailing_host:
                    self.trailing_host_token = tok
                    break
                if not setup_seen and not has_surprises:
                    self._error(f"Expected 'shocks(surprise)' or 'occbin_setup' in an OccBin file, found {val!r}")
                if not setup_seen:
                    self._error(f"Expected 'occbin_setup' in an OccBin file, found {val!r}")
                if not solver_seen and not smoother_seen:
                    self._error(f"Expected 'occbin_solver' or 'calib_smoother' in an OccBin file, found {val!r}")
                self._error(f"Unsupported trailing statement {val!r} after occbin_solver")

        if not setup_seen:
            self._error("Expected 'occbin_setup' in an OccBin file")
        if not solver_seen and not smoother_seen:
            self._error("Expected 'occbin_solver' or 'calib_smoother' after occbin_setup")
        if solver_seen and not has_surprises:
            self._error("Expected shocks(surprise) before or after occbin_setup for occbin_solver")

        merged_opts = {**setup_opts, **solver_opts}
        if solver_seen:
            raw_periods = merged_opts.get("simul_periods", 40 if "simul_periods" not in solver_opts and "simul_periods" in setup_opts else solver_opts.get("simul_periods"))
            if raw_periods is None:
                # Dynare defaults simul_periods=40 when omitted, but bare occbin_solver() without args requires positive int if explicitly passed
                if not solver_opts:
                    raw_periods = 40
                else:
                    self._error("occbin_solver requires simul_periods")
            if isinstance(raw_periods, float) and raw_periods.is_integer():
                raw_periods = int(raw_periods)
            if type(raw_periods) is not int or not 1 <= raw_periods <= 100_000:
                self._error("simul_periods must be a positive integer within the recursion memory limit")
            periods = raw_periods
        else:
            periods = int(smoother_opts.get("smoother_periods", merged_opts.get("simul_periods", 40)))

        check_ahead = merged_opts.get("simul_check_ahead_periods")
        if check_ahead is not None:
            if isinstance(check_ahead, float) and check_ahead.is_integer():
                check_ahead = int(check_ahead)
            if type(check_ahead) is not int or not 1 <= check_ahead <= 100_000:
                self._error("simul_check_ahead_periods must be a positive integer within the recursion memory limit")

        max_iter_opt = merged_opts.get("simul_maxit", 50)
        if isinstance(max_iter_opt, float) and max_iter_opt.is_integer():
            max_iter_opt = int(max_iter_opt)
        if type(max_iter_opt) is not int or not 1 <= max_iter_opt <= 10_000:
            self._error("simul_maxit must be a positive integer")

        simul_order = merged_opts.get("simul_order", 1)
        if isinstance(simul_order, float) and simul_order.is_integer():
            simul_order = int(simul_order)
        if type(simul_order) is not int or simul_order not in {1, 2, 3}:
            self._error("simul_order must be 1, 2, or 3")
        simul_pruning = bool(merged_opts.get("simul_pruning", simul_order > 1))

        width = len(ref.variables) ** 2 + len(ref.shocks)
        if max(periods, check_ahead or 0) * width > 20_000_000:
            self._error("simul_periods exceeds the recursion memory limit")

        if schedule:
            if schedule[-1][0] > periods:
                self._error("A surprise date exceeds simul_periods")
            dates = {1} | {t for t, _, value in schedule if value}
            if sum(max(periods - t + 1, check_ahead or 0) for t in dates) * width > 20_000_000:
                self._error("The dated surprise schedule exceeds the recursion work limit")
            _, first_shock, first_size = schedule[0]
        else:
            first_shock, first_size = self.shocks[0], 0.0

        if smoother_seen:
            invalid_obs = sorted(set(self.varobs) - set(user_vars))
            if invalid_obs or len(set(self.varobs)) != len(self.varobs):
                self._error(f"Invalid varobs for OccBin smoother: {invalid_obs or self.varobs}")

        first_name = declared_names[0]
        first_alt = systems[frozenset([first_name])]
        constraints_tuple = tuple((cname, declared[cname]) for cname in declared_names)
        regimes_tuple = tuple(systems[active] for active in ordered_active_sets)

        # Ensure parameter_values on each system matches ref.parameter_values
        return OccBinMod(
            constraint_name=first_name,
            _constraint=declared[first_name],
            shock=first_shock,
            shock_size=first_size,
            horizon=periods,
            parameter_values=MappingProxyType(user_calibration),
            source_hashes=MappingProxyType(dict(hashes)),
            _reference=ref,
            _binding=first_alt,
            _constraints_all=constraints_tuple,
            _regimes_all=regimes_tuple,
            _user_variables=user_vars,
            _schedule=schedule,
            linear=self.is_linear,
            check_ahead=check_ahead,
            max_iter=max_iter_opt,
            simul_order=simul_order,
            simul_pruning=simul_pruning,
            graph_variables=tuple(requested),
            varobs=tuple(self.varobs),
            has_smoother=smoother_seen,
            smoother_options=MappingProxyType(dict(smoother_opts)),
            _has_solver=solver_seen,
        )


def read_occbin_mod(
    path: str | Path,
    *,
    params: Mapping[str, float] | None = None,
    defines: Mapping[str, int | float | bool] | None = None,
) -> OccBinMod:
    """Read a Dynare OccBin .mod file or source string with K constraints (1 <= K <= 8).

    Supports named relax/bind variants including joint tags, level comparisons,
    dated surprise innovations, multi-lead/lag equations, analytical
    steady_state_model, initval, companion *_steadystate.m sidecars,
    simul_order in {1, 2, 3}, and piecewise Kalman calib_smoother.
    No external interpreter or solver runs while loading.
    """
    raw, source, base = _read_source(path)
    try:
        trace = _MacroTrace(source)
        trace.source(source, raw)
        expanded, trace = _preprocess_with_provenance(
            raw, source=source, base_dir=base, defines=defines
        )
        from ._steady_file import discover

        sidecar = discover(source)
        if sidecar:
            trace.source(str(sidecar[0]), sidecar[1])
        hashes = trace.hashes()
        return _Reader(expanded).program(params, hashes, base_dir=base, sidecar=sidecar)
    except (
        DynareParseError,
        DynareMacroError,
        ModelError,
        ValueError,
        ArithmeticError,
        TypeError,
        KeyError,
        RecursionError,
    ) as exc:
        if isinstance(exc, ModelError) and f"{source}: OccBin:" in str(exc):
            raise
        raise ModelError(f"{source}: OccBin: {exc}") from exc


def inspect_occbin(
    text_or_path: str | Path,
    *,
    path: str | Path | None = None,
    defines: Mapping[str, int | float | bool] | None = None,
    data: Any = None,
) -> ModInspectionReport:
    """Inspect a native Dynare OccBin program without running its simulation or filter.

    Honors Stage-2 Contract C3:
    - Returns ``coverage="complete"`` on valid OccBin files and on OccBin files
      with trailing host scripts/assertions (reporting ``HOST_SCRIPT``).
    - Emits ``DATA_REQUIRED`` (``coverage="complete"``) when ``calib_smoother``
      requires observations and ``data is None``.
    - Emits ``OCCBIN_INPUT`` (``coverage="incomplete"``) on genuinely invalid
      or truncated OccBin specifications.
    """
    target = path if path is not None and not isinstance(text_or_path, Path) and (
        "\n" not in str(text_or_path) and ";" not in str(text_or_path)
    ) else text_or_path
    raw, source, base = _read_source(target)
    if path is not None and source == "<text>":
        resolved_p = Path(path).expanduser().resolve()
        source = str(resolved_p)
        base = resolved_p.parent

    trace = _MacroTrace(source)
    trace.source(source, raw)
    issues: list[ModIssue] = []
    statements: list[ModStatement] = []
    declarations: dict[str, int] = {}
    data_check = "not supplied"

    try:
        expanded, trace = _preprocess_with_provenance(
            raw, source=source, base_dir=base, defines=defines
        )
        from ._steady_file import discover

        sidecar = discover(source)
        if sidecar:
            trace.source(str(sidecar[0]), sidecar[1])
        hashes = trace.hashes()
        reader = _Reader(expanded, allow_trailing_host=True)
        spec = reader.program(None, hashes, base_dir=base, sidecar=sidecar)
    except Exception as exc:
        err_loc: ModSourceSpan | None = None
        err_line = getattr(exc, "line", None)
        err_col = getattr(exc, "col", None) or 1
        if err_line:
            err_loc = ModSourceSpan(
                source, int(err_line), int(err_col), int(err_line), None,
                int(err_line), int(err_col), int(err_line), int(err_col) + 1,
            )
        return ModInspectionReport(
            trace.hashes(),
            "occbin",
            True,
            "incomplete",
            declarations,
            (),
            (
                ModIssue(
                    "OCCBIN_INPUT",
                    "unsupported",
                    str(exc),
                    "Check the OccBin constraint tags, calibration, steady state, and solver options.",
                    err_loc,
                ),
            ),
            data_check=data_check,
            defines=dict(defines or {}),
        )

    declarations = {
        "variables": len(spec.variables),
        "shocks": len(spec.shocks),
        "parameters": len(reader.parameters),
        "constraints": len(spec.constraint_names),
        "surprises": len(spec.surprises),
        "observables": len(spec.varobs),
    }

    for rec in reader.statement_records:
        loc, excerpt = _span(rec, expanded, trace)
        opts = dict(rec.get("options", {}))
        statements.append(
            ModStatement(
                len(statements),
                str(rec["name"]),
                str(rec["category"]),
                "supported",
                loc,
                excerpt,
                options=opts,
                variables=tuple(rec.get("variables", ())),
                effective_options=opts if rec["category"] == "command" else {},
                preserves_invocation=True if rec["category"] == "command" else None,
            )
        )

    if reader.trailing_host_token is not None:
        htok = reader.trailing_host_token
        hloc, hexcerpt = _span(
            {
                "line": htok.line,
                "col": htok.col,
                "end_line": expanded.count("\n") + 1,
                "end_col": len(expanded.rsplit("\n", 1)[-1]) + 1,
            },
            expanded,
            trace,
        )
        stmt_idx = len(statements)
        issues.append(
            ModIssue(
                "HOST_SCRIPT",
                "unsupported",
                f"Unexecuted trailing host statement beginning at {htok.value!r}.",
                "Move post-simulation host assertions or plotting scripts into Python.",
                hloc,
                stmt_idx,
            )
        )
        statements.append(
            ModStatement(
                stmt_idx,
                str(htok.value),
                "external/script statement",
                "unsupported",
                hloc,
                hexcerpt.strip(),
                reason="Trailing host-language syntax is inventoried without execution.",
            )
        )

    if spec.has_smoother:
        sm_stmt = next(
            (s for s in statements if s.name in {"calib_smoother", "occbin_smoother"}),
            None,
        )
        sm_loc = sm_stmt.location if sm_stmt is not None else None
        sm_idx = sm_stmt.index if sm_stmt is not None else None
        if data is None:
            issues.append(
                ModIssue(
                    "DATA_REQUIRED",
                    "requires caller input",
                    "OccBin calib_smoother requires observed time series via data=.",
                    "Pass data= with a numeric DataFrame or data directory Path.",
                    sm_loc,
                    sm_idx,
                )
            )
        elif isinstance(data, pd.DataFrame):
            err = _data_schema_error(data, list(spec.variables), list(spec.varobs))
            data_check = err or "schema checked; piecewise Kalman filter not evaluated"
            if err:
                issues.append(
                    ModIssue(
                        "DATA_SCHEMA",
                        "requires caller input",
                        err,
                        "Supply a numeric DataFrame with the declared varobs columns.",
                        sm_loc,
                        sm_idx,
                    )
                )
        else:
            try:
                _load_smoother_observations(data, spec.varobs or spec.variables, spec.smoother_options)
                data_check = "datafile checked; piecewise Kalman filter not evaluated"
            except Exception as exc:
                data_check = str(exc)
                issues.append(
                    ModIssue(
                        "DATA_SCHEMA",
                        "requires caller input",
                        data_check,
                        "Supply a directory or file containing the declared varobs columns.",
                        sm_loc,
                        sm_idx,
                    )
                )
    elif data is not None:
        issues.append(
            ModIssue(
                "OCCBIN_DATA",
                "unsupported",
                "This OccBin program does not declare calib_smoother and takes no data.",
                "Omit data= or declare varobs and calib_smoother for piecewise Kalman filtering.",
            )
        )

    report = ModInspectionReport(
        dict(spec.source_hashes),
        "occbin",
        True,
        "complete",
        declarations,
        tuple(statements),
        tuple(issues),
        data_check=data_check,
        defines=dict(defines or {}),
    )
    object.__setattr__(report, "_expanded_source", expanded)
    object.__setattr__(report, "_occbin_mod", spec)
    return report
