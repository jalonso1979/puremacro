"""Sparse implicit derivatives at converged stacked solutions (fixed, terminal-policy or active-set MCP)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

from .._numeric_contracts import readonly_array, real_scalar, real_vector
from .stacked_newton import StackedNewtonResult, StackedProblem, _mcp_date_transform

__all__ = ["StackedLinearization", "linearize_stacked"]


def _finite(value: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def _columns(value: Any, n: int, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if (raw.ndim not in (1, 2) or raw.shape[0] != n or not raw.size
            or raw.dtype.kind not in "iuf"):
        raise ValueError(f"{name} must be a real ({n},) vector or ({n}, k) matrix")
    return _finite(np.asarray(raw, dtype=float), name)


def _fresh_evaluated(
    problem: StackedProblem,
    path: np.ndarray,
    *,
    require_strict_mcp: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[tuple[str, ...], ...]]:
    """Evaluate stacked residual directly from fresh equation calls (including terminal & MCP)."""
    T, n = problem.n_periods, problem.n_vars
    R_raw = _finite(problem._stack(path), "fresh residual").reshape(T, n)
    if not problem.has_mcp:
        return R_raw.ravel(), None, None, ()
    specs = problem._mcp_specs
    smoothing = getattr(problem, "_mcp_smoothing", 0.0)
    m = len(specs)
    R_mcp = np.empty_like(R_raw)
    cv_mat = np.empty((T, m), dtype=float)
    cf_mat = np.empty((T, m), dtype=float)
    active_rows: list[tuple[str, ...]] = []
    for t in range(T):
        if require_strict_mcp:
            for v_idx, e_idx, s_sign, kind, lb_val, ub_val, _ in specs:
                val = float(path[t, v_idx])
                fe = float(R_raw[t, e_idx])
                if kind == "LOWER":
                    assert lb_val is not None
                    if math.hypot(val - lb_val, s_sign * fe) <= 1e-12:
                        raise ValueError(
                            "Nonsmooth degenerate MCP bi-active kink; strict complementarity required"
                        )
                elif kind == "UPPER":
                    assert ub_val is not None
                    if math.hypot(ub_val - val, -s_sign * fe) <= 1e-12:
                        raise ValueError(
                            "Nonsmooth degenerate MCP bi-active kink; strict complementarity required"
                        )
                elif kind == "TWO_SIDED":
                    assert lb_val is not None and ub_val is not None
                    b_s = s_sign * fe
                    if (
                        math.hypot(val - lb_val, max(0.0, b_s)) <= 1e-12
                        or math.hypot(ub_val - val, max(0.0, -b_s)) <= 1e-12
                    ):
                        raise ValueError(
                            "Nonsmooth degenerate MCP bi-active kink; strict complementarity required"
                        )
        R_mcp[t], cv_mat[t], cf_mat[t], tags_t = _mcp_date_transform(
            path[t], R_raw[t], specs, smoothing=smoothing
        )
        active_rows.append(tags_t)
    return _finite(R_mcp.ravel(), "fresh MCP residual"), cv_mat, cf_mat, tuple(active_rows)


def _solution(
    problem: StackedProblem, result: StackedNewtonResult, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, tuple[tuple[str, ...], ...]]:
    if not isinstance(problem, StackedProblem) or not isinstance(result, StackedNewtonResult):
        raise TypeError("Expected a StackedProblem and its StackedNewtonResult")
    if result.converged is not True:
        raise ValueError("A converged stacked solution is required")
    meta = result.metadata
    if bool(problem.has_mcp) != bool(meta.get("has_mcp", False)):
        raise ValueError("Solution MCP specification does not match problem")
    if problem.has_mcp and "mcp_specs" in meta and tuple(meta["mcp_specs"]) != tuple(problem._mcp_specs):
        raise ValueError("Solution MCP bounds/equations do not match problem")
    if bool(problem.has_terminal_policy) != bool(meta.get("has_terminal_policy", False)):
        raise ValueError("Solution terminal_policy status does not match problem")
    for attr in ("y_init", "y_end", "exogenous_path"):
        if attr not in meta or not np.array_equal(meta[attr], getattr(problem, attr)):
            raise ValueError(f"Solution does not match problem.{attr}")
    frame = result.path
    if (not isinstance(frame, pd.DataFrame) or result.variable_names != problem.variable_names
            or tuple(frame.columns) != problem.variable_names
            or not frame.index.equals(pd.RangeIndex(1, problem.n_periods + 1))):
        raise ValueError("Path dates or variable order do not match the problem")
    path = readonly_array(_columns(frame, problem.n_periods, "path"))
    if problem.has_terminal_policy:
        term_out = problem.terminal_value(path[-1])
        if "terminal_policy_output" in meta and not np.allclose(
            term_out, np.asarray(meta["terminal_policy_output"], dtype=float), rtol=0.0, atol=1e-12
        ):
            raise ValueError("Solution terminal_policy output does not match problem.terminal_policy")
    # Re-evaluate the original equations directly, bypassing StackedProblem's cache.
    residual, cv_mat, cf_mat, active_set = _fresh_evaluated(
        problem, path, require_strict_mcp=problem.has_mcp
    )
    norm = float(np.max(np.abs(residual)))
    if norm > tol or not math.isclose(norm, float(result.residual_norm), rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("Stale solution or residual above residual_tol")
    return path, residual, cv_mat, cf_mat, active_set


def _check_derivatives(problem: StackedProblem, path: np.ndarray,
                       residual: np.ndarray, jac: sparse.csc_matrix) -> None:
    """Compare each column to both one-sided changes in the actual equations."""
    # Equations at t only involve t-1, t and t+1. Perturb the same variable
    # every third date to check all columns in at most 6*n_vars evaluations.
    x = path.ravel()
    step = 1e-6 * np.maximum(1., np.abs(x))
    scale = _finite(abs(jac) @ step, "derivative scale")
    stride = 3 * problem.n_vars
    for i in range(min(stride, problem.n)):
        for sign in (-1, 1):
            trial = x.copy()
            trial[i::stride] += sign * step[i::stride]
            trial_res, _, _, _ = _fresh_evaluated(problem, trial.reshape(path.shape))
            change = trial_res - residual
            discrepancy = _finite(change - jac @ (trial - x), "derivative discrepancy")
            if np.any(np.abs(discrepancy) > 1e-4 * np.maximum(scale, 1e-12)):
                raise ValueError("Nonsmooth path or inconsistent Jacobian in one-sided checks")


class StackedLinearization:
    """Owned sparse Jacobian and reusable LU of a solved path.

    Build with linearize_stacked. Each date's variables or equations are
    adjacent in a flat vector. Multiple dense directions occupy columns.
    Products and solves refer to the captured point even if the model changes.
    """

    def __init__(self, problem: StackedProblem, result: StackedNewtonResult, *,
                 residual_tol: float = 1e-8, solve_tol: float = 1e-10):
        tol = real_scalar(residual_tol, "residual_tol")
        self._solve_tol = real_scalar(solve_tol, "solve_tol")
        if tol <= 0 or not 0 < self._solve_tol < 1:
            raise ValueError("Require residual_tol > 0 and 0 < solve_tol < 1")
        self._path, residual, cv_mat, cf_mat, active_set = _solution(problem, result, tol)
        self._residual_norm = float(np.max(np.abs(residual)))
        self._has_mcp = bool(problem.has_mcp)
        self._has_terminal_policy = bool(problem.has_terminal_policy)
        self._active_set = active_set
        self._n_periods = problem.n_periods
        self._n_vars = problem.n_vars
        self._mcp_e_indices = problem._mcp_e_indices.copy()
        self._mcp_cf = None if cf_mat is None else readonly_array(cf_mat)
        self._mcp_cv = None if cv_mat is None else readonly_array(cv_mat)
        if problem.has_terminal_policy:
            y_last = self._path[-1]
            yl_last = problem.y_init if problem.n_periods == 1 else self._path[-2]
            yp_last = problem.terminal_value(y_last)
            A_last_sp, _, _ = problem.sparse_blocks_at(
                yp_last, y_last, yl_last, problem.exogenous_path[-1]
            )
            self._terminal_lead_block: sparse.csr_matrix | None = A_last_sp
        else:
            self._terminal_lead_block = None
        jac = problem.stacked_jacobian(self._path.ravel())
        _finite(jac.data, "stacked Jacobian")
        try:
            self._factor = splu(jac)
        except RuntimeError as exc:
            raise ValueError("Singular stacked Jacobian or failed sparse factorization") from exc
        # Exact row dependence can leave a tiny nonzero pivot. Compare each
        # pivot to the original equation's norm, respecting SuperLU's row
        # permutations and avoiding a single cutoff across different units.
        row_size = _finite(abs(jac) @ np.ones(problem.n), "Jacobian row norms")
        pivots = _finite(np.abs(self._factor.U.diagonal()), "Jacobian pivots")
        if np.any(pivots[self._factor.perm_r] <= problem.n * np.finfo(float).eps * row_size):
            raise ValueError("Numerically singular stacked Jacobian, check variable scales")
        _check_derivatives(problem, self._path, residual, jac)
        self._jac = jac

    @property
    def has_mcp(self) -> bool:
        """True when linearized at an active-set MCP solution."""
        return self._has_mcp

    @property
    def has_terminal_policy(self) -> bool:
        """True when linearized with a state-dependent terminal policy."""
        return self._has_terminal_policy

    @property
    def active_set(self) -> tuple[tuple[str, ...], ...]:
        """Captured MCP active-set regime across dates at the linearized path."""
        return self._active_set

    @property
    def path(self) -> np.ndarray:
        """Read-only solved trajectory with shape (periods, variables)."""
        return self._path

    @property
    def n(self) -> int:
        """Number of stacked variables and equations."""
        return self._path.size

    @property
    def nnz(self) -> int:
        """Number of nonzero entries in the sparse Jacobian."""
        return int(self._jac.nnz)

    @property
    def factor_nnz(self) -> int:
        """Combined number of stored entries in L and U."""
        return int(self._factor.L.nnz + self._factor.U.nnz)

    @property
    def residual_norm(self) -> float:
        """Maximum absolute equation residual recomputed at the solution."""
        return self._residual_norm

    def jvp(self, direction: Any) -> np.ndarray:
        """Apply the path Jacobian J to one or more state directions."""
        return _finite(self._jac @ _columns(direction, self.n, "direction"), "JVP")

    def vjp(self, cotangent: Any) -> np.ndarray:
        """Apply J.T to one or more equation cotangents."""
        return _finite(self._jac.T @ _columns(cotangent, self.n, "cotangent"), "VJP")

    def solve(self, rhs: Any, *, transpose: bool = False) -> np.ndarray:
        """Solve J x = rhs or J.T x = rhs using the same sparse factorization.

        Check every equation and right-hand side against a componentwise
        backward-error tolerance in the original units.
        """
        if not isinstance(transpose, (bool, np.bool_)):
            raise ValueError("transpose must be boolean")
        values = _columns(rhs, self.n, "rhs")
        matrix = self._jac.T if transpose else self._jac
        answer = _finite(self._factor.solve(values, trans="T" if transpose else "N"), "solution")
        residual = _finite(matrix @ answer - values, "linear residual")
        scale = _finite(abs(matrix) @ np.abs(answer) + np.abs(values), "linear scale")
        if np.any(np.abs(residual) > self._solve_tol * scale):
            raise ValueError("Linear residual exceeds solve_tol")
        return answer

    def gradient(
        self,
        objective_gradient: Any,
        parameter_jacobian: Any,
        *,
        direct: Any = None,
        raw_equations: bool = False,
        terminal_parameter_jacobian: Any = None,
    ) -> np.ndarray:
        """Total derivative of a scalar objective U(Y, p) along F(Y, p) = 0.

        Supply U_Y as a length-N vector and F_p as a dense or SciPy sparse
        (N, P) matrix holding the path fixed. Optional direct is U_p at fixed
        Y, a vector of length P. When ``raw_equations=True`` on an MCP problem,
        ``parameter_jacobian`` is the parameter derivative of the raw economic
        equations ``equations_fn`` before Fischer-Burmeister transformation and
        is automatically premultiplied by the captured Clarke row multipliers.
        Optional ``terminal_parameter_jacobian`` of shape ``(n_vars, P)`` adds
        the direct parameter dependence ``d terminal_policy(y_T, p) / dp`` into
        the final period's lead block. Returns ``U_p - F_p.T @ solve(J.T, U_Y)``.
        """
        grad = real_vector(objective_gradient, "objective_gradient")
        if grad.size != self.n:
            raise ValueError(f"objective_gradient must have length {self.n}")
        if sparse.issparse(parameter_jacobian):
            raw = parameter_jacobian
        else:
            raw = np.asarray(parameter_jacobian)
        if (raw.ndim != 2 or raw.shape[0] != self.n or raw.shape[1] == 0
                or raw.dtype.kind not in "iuf"):
            raise ValueError(f"parameter_jacobian must be a real ({self.n}, P) matrix")
        n_params = int(raw.shape[1])
        if sparse.issparse(raw):
            partial: Any = sparse.csc_matrix(raw, dtype=float, copy=True)
            partial.sum_duplicates()
            _finite(partial.data, "parameter_jacobian")
        else:
            partial = _finite(np.asarray(raw, dtype=float, copy=True), "parameter_jacobian")
        if terminal_parameter_jacobian is not None:
            if not self._has_terminal_policy or self._terminal_lead_block is None:
                raise ValueError("terminal_parameter_jacobian requires a problem with terminal_policy")
            term_p = _columns(terminal_parameter_jacobian, self._n_vars, "terminal_parameter_jacobian")
            if term_p.ndim == 1:
                term_p = term_p[:, None]
            if term_p.shape != (self._n_vars, n_params):
                raise ValueError(
                    f"terminal_parameter_jacobian must have shape ({self._n_vars}, {n_params})"
                )
            term_contrib = self._terminal_lead_block @ term_p
            if sparse.issparse(partial):
                rows_last = np.repeat(
                    np.arange((self._n_periods - 1) * self._n_vars, self.n, dtype=int), n_params
                )
                cols_last = np.tile(np.arange(n_params, dtype=int), self._n_vars)
                add_mat = sparse.csc_matrix(
                    (np.asarray(term_contrib, dtype=float).ravel(), (rows_last, cols_last)),
                    shape=(self.n, n_params),
                )
                partial = (partial + add_mat).tocsc()
            else:
                partial[(self._n_periods - 1) * self._n_vars :, :] += term_contrib
        if raw_equations and self._has_mcp and self._mcp_cf is not None:
            row_mult = np.ones((self._n_periods, self._n_vars), dtype=float)
            row_mult[:, self._mcp_e_indices] = self._mcp_cf
            D_row = sparse.diags(row_mult.ravel(), 0, shape=(self.n, self.n), format="csr")
            partial = (D_row @ partial).tocsc() if sparse.issparse(partial) else (row_mult.ravel()[:, None] * partial)
        explicit = np.zeros(n_params) if direct is None else real_vector(direct, "direct")
        if explicit.size != n_params:
            raise ValueError("direct must have one entry per parameter")
        adjoint = self.solve(grad, transpose=True)
        return _finite(explicit - partial.T @ adjoint, "objective gradient")


def linearize_stacked(problem: StackedProblem, result: StackedNewtonResult, *,
                      residual_tol: float = 1e-8, solve_tol: float = 1e-10) -> StackedLinearization:
    """Factor the path Jacobian at a converged fixed, terminal-policy, or active-set MCP solution.

    The fresh maximum absolute residual must agree with the solver and be
    at most residual_tol. One-sided probes check local smoothness and consistency
    of the assembled blocks, rejecting degenerate bi-active MCP kinks.
    """
    return StackedLinearization(problem, result, residual_tol=residual_tol, solve_tol=solve_tol)
