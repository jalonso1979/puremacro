r"""Generalized Real Schur / Bartels-Stewart Sylvester solver for DSGE perturbation models.

Solves the higher-order state curvature generalized Sylvester equations:
    Order 1: A_hat X + A_+ X h_x = -K_x_ss
    Order 2: A_hat X + A_+ X (h_x \otimes h_x) = -K_xx
    Order 3: A_hat X + A_+ X (h_x \otimes h_x \otimes h_x) = -K_xxx

using the Real Schur decomposition of the state transition matrix h_x:
    h_x = U_h T_h U_h^T

where U_h is orthogonal and T_h is quasi-upper-triangular with 1x1 and 2x2 diagonal blocks.
Because h_x^{\otimes k} = U_h^{\otimes k} T_h^{\otimes k} (U_h^{\otimes k})^T, the transformed
system is block upper-triangular with small diagonal blocks of size m \in {1, 2, 4} (order 2)
or m \in {1, 2, 4, 8} (order 3) and is solved recursively level-by-level in real arithmetic
via Bartels-Stewart block back-substitution.

Units
-----
Measuring a variable in other units multiplies a column of (A_hat, A_+), a row and a column
of h_x and a mode of K by constants. In exact arithmetic the solution only changes units; in
floating point the diagonal block systems, which mix the rows and columns of h_x, look
singular once the units differ by a few orders of magnitude. Every solve therefore runs on a
balanced copy of the system: equations and variables are scaled so that the largest entries of
(A_hat, A_+) are near one, and h_x is balanced by a diagonal similarity. All factors are powers
of two, so scaling adds no rounding error. A block is treated as singular only if its scaled
matrix is, and a minimum-norm least-squares solution is returned only when it satisfies the
equations.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import scipy.linalg


@dataclass(frozen=True)
class SylvesterWorkCounts:
    """Work and conditioning statistics for a Real Schur Sylvester solve."""

    order: int
    n_vars: int
    n_states: int
    scalar_solves: int
    quasi_block_solves: int
    lu_factorizations: int
    lu_cache_hits: int
    lu_cache_misses: int
    lu_cache_evictions: int
    max_cache: int
    max_block_size: int
    back_substitutions: int
    max_block_condition: float
    min_block_rcond: float


@dataclass
class _SylvesterWorkTracker:
    order: int
    n_vars: int
    n_states: int
    max_cache: int
    scalar_solves: int = 0
    quasi_block_solves: int = 0
    lu_factorizations: int = 0
    lu_cache_hits: int = 0
    lu_cache_misses: int = 0
    lu_cache_evictions: int = 0
    max_block_size: int = 0
    back_substitutions: int = 0
    max_block_condition: float = 1.0
    min_block_rcond: float = 1.0

    def record_condition(self, cond: float) -> None:
        if not np.isfinite(cond) or cond <= 0.0:
            self.max_block_condition = float("inf")
            self.min_block_rcond = 0.0
            return
        if cond > self.max_block_condition:
            self.max_block_condition = float(cond)
        rcond = 1.0 / float(cond)
        if rcond < self.min_block_rcond:
            self.min_block_rcond = rcond

    def freeze(self) -> SylvesterWorkCounts:
        return SylvesterWorkCounts(
            order=self.order,
            n_vars=self.n_vars,
            n_states=self.n_states,
            scalar_solves=self.scalar_solves,
            quasi_block_solves=self.quasi_block_solves,
            lu_factorizations=self.lu_factorizations,
            lu_cache_hits=self.lu_cache_hits,
            lu_cache_misses=self.lu_cache_misses,
            lu_cache_evictions=self.lu_cache_evictions,
            max_cache=self.max_cache,
            max_block_size=self.max_block_size,
            back_substitutions=self.back_substitutions,
            max_block_condition=self.max_block_condition,
            min_block_rcond=self.min_block_rcond,
        )


_LAST_WORK_COUNTS: dict[int, SylvesterWorkCounts] = {}


def get_last_sylvester_work_counts(order: int | None = None) -> SylvesterWorkCounts | dict[int, SylvesterWorkCounts] | None:
    """Return the most recent Sylvester work counts (by order or all orders)."""
    if order is None:
        return dict(_LAST_WORK_COUNTS)
    return _LAST_WORK_COUNTS.get(order)


def _lu_pivot_rcond(lu: np.ndarray) -> float:
    """Fast O(n) reciprocal condition proxy from the diagonal pivots of U in LU."""
    if lu.size == 0:
        return 1.0
    diag = np.abs(np.diag(lu))
    d_max = float(np.max(diag))
    if d_max == 0.0 or not np.isfinite(d_max):
        return 0.0
    d_min = float(np.min(diag))
    return float(d_min / d_max)


def _powers_of_two(values: np.ndarray) -> np.ndarray:
    """Nearest powers of two, so that scaling by them is exact in floating point."""
    return np.ldexp(1.0, np.clip(np.rint(np.log2(values)), -500, 500).astype(int))


def _equilibrate(
    mat: np.ndarray, sweeps: int = 25, slack: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column factors ``(r, c)`` bringing the maxima of ``r[:, None] * mat * c`` near one.

    Ruiz (2001) iteration on the maximum norm, stopped once every maximum lies between
    ``1 / slack`` and ``slack``. Zero rows and columns keep the factor one.
    """
    work = np.abs(mat)
    r = np.ones(work.shape[0])
    c = np.ones(work.shape[1])
    if work.size == 0 or not np.isfinite(work).all():
        return r, c
    for sweep in range(sweeps):
        row = work.max(axis=1)
        col = work.max(axis=0)
        row[row == 0.0] = 1.0
        col[col == 0.0] = 1.0
        if max(row.max(), col.max()) <= slack and min(row.min(), col.min()) >= 1.0 / slack:
            if sweep == 0:
                return r, c
            break
        f_row = 1.0 / np.sqrt(row)
        f_col = 1.0 / np.sqrt(col)
        work *= f_row[:, None]
        work *= f_col
        r *= f_row
        c *= f_col
    return _powers_of_two(r), _powers_of_two(c)


_ROUNDING = 1e-14
"""Entries of a transition below this share of the largest one are taken for rounding error."""


def _scale_states(h_x: np.ndarray, shrink_only: bool = False) -> np.ndarray:
    """LAPACK's balancing factors, extended to states whose row or column is zero.

    LAPACK leaves such a state alone. Here it is scaled so that its remaining entries are near
    one, or, with ``shrink_only``, at most one.
    """
    _, (d, _) = scipy.linalg.matrix_balance(h_x, permute=False, separate=True)
    d = np.asarray(d, dtype=float)
    least = 1.0 if shrink_only else 0.0
    balanced = np.abs(h_x * d / d[:, None])
    row = balanced.max(axis=1)
    no_col = (balanced.max(axis=0) == 0.0) & (row > least)
    if no_col.any():
        d[no_col] *= _powers_of_two(row[no_col])
        balanced = np.abs(h_x * d / d[:, None])
    col = balanced.max(axis=0)
    no_row = (row == 0.0) & (col > least)
    if no_row.any():
        d[no_row] /= _powers_of_two(col[no_row])
    return d


def _balance_transition(h_x: np.ndarray) -> np.ndarray:
    """Factors ``d`` such that ``h_x * d / d[:, None]`` has rows and columns of comparable size.

    A solved transition holds rounding error, about 1e-18 in an ordinary model, where the exact
    entry is zero: in the column of a lagged variable that no state depends on, for instance.
    Such an entry says nothing about units, so entries below ``_ROUNDING`` times the largest one
    do not count. They are looked for before any state is enlarged, because that would turn a
    column of rounding error into one of ordinary size.
    """
    if h_x.size == 0 or not np.isfinite(h_x).all():
        return np.ones(h_x.shape[0])
    d = _scale_states(h_x, shrink_only=True)
    balanced = np.abs(h_x * d / d[:, None])
    return _scale_states(np.where(balanced > _ROUNDING * balanced.max(), h_x, 0.0))


def _balance_system(
    A_hat: np.ndarray, A_plus: np.ndarray, h_x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Balanced ``(A_hat, A_plus, h_x)`` and the factors ``(r, c, d)`` behind it.

    With R, C, D the diagonal matrices of the factors, ``A_hat X + A_+ X h_x^{\otimes k} = -K``
    is equivalent to the balanced system in ``Y = C^{-1} X D^{\otimes k}`` with right-hand side
    ``-R K D^{\otimes k}``.
    """
    r, c = _equilibrate(np.abs(A_hat) + np.abs(A_plus))
    d = _balance_transition(h_x)
    return (
        r[:, None] * A_hat * c,
        r[:, None] * A_plus * c,
        h_x * d / d[:, None],
        r, c, d,
    )


def _solve_consistent_linear(
    lhs: np.ndarray,
    rhs: np.ndarray,
    *,
    context: str,
    rtol: float = 1e-7,
    rhs_scale: np.ndarray | None = None,
    tracker: _SylvesterWorkTracker | None = None,
) -> np.ndarray:
    """Solve lhs @ x = rhs, failing explicitly if lhs is singular and the system is inconsistent.

    The system is equilibrated first, so neither the units of the unknowns nor those of the
    equations decide whether it counts as singular. A numerically singular system gets its
    minimum-norm least-squares solution (in equilibrated units) only if that solution
    satisfies the equations to the relative tolerance ``rtol``.

    ``rhs_scale`` holds, per equation, the size of the terms that were added up to form
    ``rhs`` (default: the largest entry of each row of ``rhs``). It bounds the rounding
    error of ``rhs``: a right-hand side that is pure rounding noise is not reported as
    inconsistent.
    """
    lhs_arr = np.asarray(lhs, dtype=float)
    rhs_arr = np.asarray(rhs, dtype=float)
    if not np.isfinite(lhs_arr).all() or not np.isfinite(rhs_arr).all():
        raise np.linalg.LinAlgError(f"Non-finite entries in linear system ({context})")

    n = lhs_arr.shape[0]
    if n == 0:
        return np.zeros_like(rhs_arr, dtype=float)

    r, c = _equilibrate(lhs_arr, slack=16.0)
    if np.all(r == 1.0) and np.all(c == 1.0):
        mat, b = lhs_arr, rhs_arr
    else:
        mat, b = r[:, None] * lhs_arr * c, (rhs_arr.T * r).T
    c_out = c if rhs_arr.ndim == 1 else c[:, None]

    lu, piv, info = scipy.linalg.lapack.dgetrf(mat)
    rcond_est = _lu_pivot_rcond(lu) if info == 0 else 0.0
    if tracker is not None:
        cond_est = (1.0 / rcond_est) if rcond_est > 0.0 else float("inf")
        tracker.record_condition(cond_est)

    if np.all(rhs_arr == 0.0):
        return np.zeros_like(rhs_arr, dtype=float)

    singular_rcond = max(n, 1) * np.finfo(float).eps
    lu_sol = None
    if info == 0 and rcond_est > 0.0:
        sol, solve_info = scipy.linalg.lapack.dgetrs(lu, piv, b)
        if solve_info == 0 and np.isfinite(sol).all():
            lu_sol = np.asarray(sol, dtype=float).reshape(rhs_arr.shape)
            if rcond_est >= 1e-8:
                return c_out * lu_sol
            rcond_1, con_info = scipy.linalg.lapack.dgecon(lu, float(np.linalg.norm(mat, ord=1)))
            if con_info == 0 and rcond_1 > singular_rcond:
                return c_out * lu_sol

    sol, _, rank, svals = np.linalg.lstsq(mat, b, rcond=singular_rcond)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    s_min = float(svals[-1]) if svals.size > 0 else 0.0
    cond = (s_max / s_min) if s_min > 0.0 else float("inf")
    if tracker is not None:
        tracker.record_condition(cond)

    if not np.isfinite(sol).all():
        raise np.linalg.LinAlgError(
            f"Singular linear system produced non-finite least-squares solution in {context} "
            f"(rank={int(rank)}/{n}, cond={cond:.3e})"
        )
    if rhs_scale is None:
        noise = np.abs(b).reshape(n, -1).max(axis=1)
    else:
        noise = r * np.asarray(rhs_scale, dtype=float)
    # Rounding errors of the terms behind rhs, with a margin of three orders of magnitude.
    floor = 1e3 * singular_rcond * float(noise.max())
    rhs_norm = np.abs(b).max(axis=0)

    def _satisfies(x: np.ndarray) -> bool:
        return bool(np.all(np.abs(mat @ x - b).max(axis=0) <= rtol * rhs_norm + floor))

    if _satisfies(sol):
        return c_out * np.asarray(sol, dtype=float)
    # The rank decision sits at the rounding level; keep the full solve if it fits.
    if lu_sol is not None and _satisfies(lu_sol):
        return c_out * lu_sol
    res_norm = float(np.abs(mat @ sol - b).max())
    raise np.linalg.LinAlgError(
        f"Singular inconsistent linear system in {context}: "
        f"rank={int(rank)}/{n}, cond={cond:.3e}, "
        f"residual_inf={res_norm:.3e}, rhs_inf={float(np.max(rhs_norm)):.3e} (equilibrated units)"
    )


def _schur_blocks(T: np.ndarray, tol: float = 0.0) -> list[tuple[int, int]]:
    """Partition quasi-upper-triangular Real Schur matrix T into 1x1 and 2x2 diagonal blocks.

    LAPACK sets the subdiagonal of a 1x1 block to exactly zero, and a small nonzero entry
    belongs to a complex pair whose other off-diagonal entry is large, so the default
    tolerance is zero.
    """
    n = T.shape[0]
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if i + 1 < n and abs(float(T[i + 1, i])) > tol:
            blocks.append((i, i + 2))
            i += 2
        else:
            blocks.append((i, i + 1))
            i += 1
    return blocks


def _rhs_scale(
    D_tilde: np.ndarray, W: np.ndarray, T_h: np.ndarray, order: int
) -> Callable[[], np.ndarray]:
    """Size, per equation, of the terms summed into the block right-hand sides so far.

    ``W`` is read when the returned function is called, so couplings from blocks solved
    in the meantime are included. Only singular blocks need the answer.
    """
    n_eq = D_tilde.shape[0]
    initial = np.abs(D_tilde).reshape(n_eq, -1).max(axis=1)
    coupling = float(np.linalg.norm(T_h, ord=2)) ** order

    def scale() -> np.ndarray:
        return initial + coupling * np.abs(W).reshape(n_eq, -1).max(axis=1)

    return scale


def _canonical_scalar_tau(*factors: float) -> float:
    """Compute product of scalar Schur factors in canonical sorted order for exact float cache reuse."""
    if not factors:
        return 1.0
    if len(factors) == 1:
        val = float(factors[0])
        return 0.0 if val == 0.0 else val
    if len(factors) == 2:
        val = float(factors[0]) * float(factors[1])
        return 0.0 if val == 0.0 else val
    ordered = sorted(float(f) for f in factors)
    prod = ordered[0]
    for f in ordered[1:]:
        prod = float(prod * f)
    return 0.0 if prod == 0.0 else prod


def _solve_scalar_block(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    tau: float,
    rhs: np.ndarray,
    lu_cache: OrderedDict[float, tuple[Any, Any, int, float]],
    max_cache: int,
    dgetrf: Any,
    dgetrs: Any,
    tracker: _SylvesterWorkTracker | None = None,
    rhs_scale: Callable[[], np.ndarray] | None = None,
) -> np.ndarray:
    """Solve (A_hat + tau * A_plus) x = rhs in real arithmetic with exact-key bounded LU caching."""
    key = 0.0 if tau == 0.0 else float(tau)
    if tracker is not None:
        tracker.scalar_solves += 1
        if tracker.max_block_size < 1:
            tracker.max_block_size = 1

    use_cache = max_cache > 0
    Mj: np.ndarray | None = None
    if use_cache and key in lu_cache:
        lu, piv, info, rcond_est = lu_cache[key]
        lu_cache.move_to_end(key)
        if tracker is not None:
            tracker.lu_cache_hits += 1
            cond_est = (1.0 / rcond_est) if rcond_est > 0.0 else float("inf")
            tracker.record_condition(cond_est)
    else:
        Mj = A_hat + key * A_plus
        lu, piv, info = dgetrf(Mj)
        rcond_est = _lu_pivot_rcond(lu) if info == 0 else 0.0
        if tracker is not None:
            tracker.lu_cache_misses += 1
            tracker.lu_factorizations += 1
            cond_est = (1.0 / rcond_est) if rcond_est > 0.0 else float("inf")
            tracker.record_condition(cond_est)
        if use_cache:
            if len(lu_cache) >= max_cache:
                lu_cache.popitem(last=False)
                if tracker is not None:
                    tracker.lu_cache_evictions += 1
            lu_cache[key] = (lu, piv, info, rcond_est)

    if info == 0 and rcond_est >= 1e-8:
        sol, solve_info = dgetrs(lu, piv, rhs)
        if solve_info == 0 and np.isfinite(sol).all():
            return sol

    if Mj is None:
        Mj = A_hat + key * A_plus
    return _solve_consistent_linear(
        Mj,
        rhs,
        context=f"Sylvester scalar block (tau={key:.16g})",
        rhs_scale=None if rhs_scale is None else rhs_scale(),
        tracker=tracker,
    )


def _solve_quasi_block(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    S: np.ndarray,
    D_block: np.ndarray,
    tracker: _SylvesterWorkTracker | None = None,
    rhs_scale: Callable[[], np.ndarray] | None = None,
) -> np.ndarray:
    """Solve A_hat X_B + A_plus X_B S = D_block for a small quasi-triangular block S of size m <= 8."""
    N, m = D_block.shape
    if tracker is not None:
        if m == 1:
            tracker.scalar_solves += 1
        else:
            tracker.quasi_block_solves += 1
        if m > tracker.max_block_size:
            tracker.max_block_size = m

    if m == 1:
        tau = 0.0 if float(S[0, 0]) == 0.0 else float(S[0, 0])
        Mj = A_hat + tau * A_plus
        sol_col = _solve_consistent_linear(
            Mj,
            D_block[:, 0],
            context=f"Sylvester 1x1 quasi-block (tau={tau:.16g})",
            rhs_scale=None if rhs_scale is None else rhs_scale(),
            tracker=tracker,
        )
        return sol_col[:, None]

    # Form small (N*m, N*m) real block system in column-major order:
    # (I_m \otimes A_hat + S^T \otimes A_plus) vec_F(X_B) = vec_F(D_block)
    lhs = np.kron(np.eye(m), A_hat) + np.kron(S.T, A_plus)
    rhs = D_block.reshape(N * m, order="F")
    sol_vec = _solve_consistent_linear(
        lhs,
        rhs,
        context=f"Sylvester quasi-block (m={m})",
        rhs_scale=None if rhs_scale is None else np.tile(rhs_scale(), m),
        tracker=tracker,
    )
    return sol_vec.reshape((N, m), order="F")


def solve_dense_sylvester_fallback(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_rhs: np.ndarray,
    *,
    order: int,
    max_dense_dim: int = 4096,
    max_dense_bytes: int = 128 * 1024 * 1024,
    cause: Exception | None = None,
) -> np.ndarray:
    """Solve dense Kronecker Sylvester system with explicit allocation limits and consistency checks."""
    A_hat_arr = np.asarray(A_hat, dtype=float)
    A_plus_arr = np.asarray(A_plus, dtype=float)
    h_x_arr = np.asarray(h_x, dtype=float)
    K_arr = np.asarray(K_rhs, dtype=float)

    N = int(A_hat_arr.shape[0])
    n_x = int(h_x_arr.shape[0])
    m = int(n_x**order)
    dim = N * m
    est_bytes = dim * dim * 8

    if dim > max_dense_dim or est_bytes > max_dense_bytes:
        cause_msg = f" after Schur solver failure ({type(cause).__name__}: {cause})" if cause is not None else ""
        raise np.linalg.LinAlgError(
            f"Dense order-{order} Kronecker Sylvester fallback refused{cause_msg}: "
            f"system dimension {dim}x{dim} (N={N}, n_x={n_x}, n_x^{order}={m}) requires "
            f"{est_bytes / (1024 * 1024):.1f} MiB, exceeding allocation limits "
            f"(max_dense_dim={max_dense_dim}, max_dense_bytes={max_dense_bytes / (1024 * 1024):.1f} MiB)."
        )

    if dim == 0:
        return np.zeros((N, 0), dtype=float)

    hx_kron = np.array([[1.0]], dtype=float)
    for _ in range(order):
        hx_kron = np.kron(hx_kron, h_x_arr)
    sys_mat = np.kron(np.eye(m), A_hat_arr) + np.kron(hx_kron.T, A_plus_arr)
    rhs_vec = -K_arr.reshape(-1, order="F")
    cause_ctx = f", primary cause: {cause}" if cause is not None else ""
    vec_sol = _solve_consistent_linear(
        sys_mat,
        rhs_vec,
        context=f"order-{order} dense Kronecker Sylvester fallback (N={N}, n_x={n_x}{cause_ctx})",
    )
    return np.ascontiguousarray(vec_sol.reshape((N, m), order="F"), dtype=float)


def solve_generalized_sylvester_schur(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_xx: np.ndarray,
    max_cache: int = 32,
    *,
    return_work_counts: bool = False,
) -> np.ndarray | tuple[np.ndarray, SylvesterWorkCounts]:
    r"""Solve A_hat X + A_+ X (h_x \otimes h_x) = -K_xx via Real Schur Bartels-Stewart recursion.

    Parameters
    ----------
    A_hat : np.ndarray
        Coefficient matrix on X of shape (N, N), typically (A_0 + A_+ g_x P_s).
    A_plus : np.ndarray
        Lead coefficient matrix of shape (N, N).
    h_x : np.ndarray
        First-order state transition matrix of shape (n_x, n_x).
    K_xx : np.ndarray
        Second-order right-hand side curvature matrix of shape (N, n_x^2).
    max_cache : int, default 128
        Maximum number of real LU factorizations to cache.
    return_work_counts : bool, default False
        When True, return ``(g_xx, work_counts)``.

    Returns
    -------
    g_xx : np.ndarray
        Second-order policy curvature matrix of shape (N, n_x^2).
    """
    A_hat = np.asarray(A_hat, dtype=float)
    A_plus = np.asarray(A_plus, dtype=float)
    h_x = np.asarray(h_x, dtype=float)
    K_xx = np.asarray(K_xx, dtype=float)

    N = A_hat.shape[0]
    n_x = h_x.shape[0]
    M = n_x * n_x
    tracker = _SylvesterWorkTracker(order=2, n_vars=N, n_states=n_x, max_cache=max_cache)

    if n_x == 0 or M == 0:
        out = np.zeros((N, 0), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[2] = counts
        return (out, counts) if return_work_counts else out

    if np.all(K_xx == 0.0):
        out = np.zeros((N, M), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[2] = counts
        return (out, counts) if return_work_counts else out

    if np.all(h_x == 0.0):
        rhs = -K_xx
        sol = _solve_consistent_linear(
            A_hat,
            rhs,
            context="Order-2 Sylvester with zero transition matrix (h_x = 0)",
            tracker=tracker,
        )
        tracker.scalar_solves += M
        tracker.lu_factorizations += 1
        out = np.ascontiguousarray(np.real(sol), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[2] = counts
        return (out, counts) if return_work_counts else out

    A_hat, A_plus, h_x, r, c, d = _balance_system(A_hat, A_plus, h_x)
    d_modes = np.kron(d, d)
    K_xx = r[:, None] * K_xx * d_modes

    # 1. Real Schur decomposition: h_x = U_h @ T_h @ U_h^T
    T_h, U_h = scipy.linalg.schur(h_x, output="real")
    blocks = _schur_blocks(T_h)

    # 2. Transform RHS via mode contractions without forming U_h \otimes U_h:
    # \tilde{D} = -K_xx @ (U_h \otimes U_h)
    K_tensor = (-K_xx).reshape(N, n_x, n_x)
    temp = np.tensordot(K_tensor, U_h, axes=(2, 0))
    D_tilde = np.tensordot(temp, U_h, axes=(1, 0)).transpose(0, 2, 1)
    D_tilde = np.ascontiguousarray(D_tilde, dtype=float)
    del temp

    # 3. Block-triangular Bartels-Stewart sweep
    X_tilde = np.zeros((N, n_x, n_x), dtype=float)
    W = np.zeros((N, n_x, n_x), dtype=float)  # caches A_plus @ X_tilde
    rhs_scale = _rhs_scale(D_tilde, W, T_h, 2)
    dgetrf = scipy.linalg.lapack.dgetrf
    dgetrs = scipy.linalg.lapack.dgetrs
    lu_cache: OrderedDict[float, tuple[Any, Any, int, float]] = OrderedDict()

    for i1, e1 in blocks:
        m1 = e1 - i1
        T1 = T_h[i1:e1, i1:e1]

        # Subtract Region 1 couplings (k1 < i1, all k2) in one vectorized contraction
        if i1 > 0:
            T1_off = T_h[:i1, i1:e1]
            if np.any(T1_off != 0.0):
                tmp1 = np.tensordot(W[:, :i1, :], T1_off, axes=(1, 0))  # (N, n_x, m1)
                D_tilde[:, i1:e1, :] -= np.tensordot(tmp1, T_h, axes=(1, 0))  # (N, m1, n_x)
                tracker.back_substitutions += 1

        for i2, e2 in blocks:
            m2 = e2 - i2
            T2 = T_h[i2:e2, i2:e2]

            # Subtract Region 2 couplings (k1 in [i1, e1), k2 < i2)
            if i2 > 0:
                T2_off = T_h[:i2, i2:e2]
                if np.any(T2_off != 0.0):
                    if m1 == 1 and m2 == 1:
                        D_tilde[:, i1, i2] -= float(T1[0, 0]) * (W[:, i1, :i2] @ T2_off[:, 0])
                    else:
                        tmp2 = np.tensordot(W[:, i1:e1, :i2], T1, axes=(1, 0))  # (N, i2, m1)
                        D_tilde[:, i1:e1, i2:e2] -= np.tensordot(tmp2, T2_off, axes=(1, 0))  # (N, m1, m2)
                    tracker.back_substitutions += 1

            # Solve diagonal block (b1, b2) of size m = m1 * m2 in {1, 2, 4}
            if m1 == 1 and m2 == 1:
                tau = _canonical_scalar_tau(float(T1[0, 0]), float(T2[0, 0]))
                sol = _solve_scalar_block(
                    A_hat, A_plus, tau, D_tilde[:, i1, i2],
                    lu_cache, max_cache, dgetrf, dgetrs, tracker, rhs_scale,
                )
                X_tilde[:, i1, i2] = sol
                W[:, i1, i2] = A_plus @ sol
            else:
                S = np.kron(T1, T2)
                D_blk = D_tilde[:, i1:e1, i2:e2].reshape(N, m1 * m2)
                sol_blk = _solve_quasi_block(A_hat, A_plus, S, D_blk, tracker, rhs_scale)
                X_tilde[:, i1:e1, i2:e2] = sol_blk.reshape(N, m1, m2)
                W[:, i1:e1, i2:e2] = (A_plus @ sol_blk).reshape(N, m1, m2)

    lu_cache.clear()
    del lu_cache, D_tilde, W

    # 4. Back-transform: X = \tilde{X} @ (U_h \otimes U_h)^T
    U_h_T = U_h.T
    temp_back = np.tensordot(X_tilde, U_h_T, axes=(2, 0))
    g_xx = np.tensordot(temp_back, U_h_T, axes=(1, 0)).transpose(0, 2, 1).reshape(N, M)
    out = np.ascontiguousarray(c[:, None] * g_xx / d_modes, dtype=float)
    counts = tracker.freeze()
    _LAST_WORK_COUNTS[2] = counts
    return (out, counts) if return_work_counts else out


def solve_order3_sylvester_schur(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_xxx: np.ndarray,
    max_cache: int = 64,
    *,
    return_work_counts: bool = False,
) -> np.ndarray | tuple[np.ndarray, SylvesterWorkCounts]:
    r"""Solve A_hat X + A_+ X (h_x \otimes h_x \otimes h_x) = -K_xxx via Real Schur Bartels-Stewart recursion.

    Parameters
    ----------
    A_hat : np.ndarray
        Coefficient matrix on X of shape (N, N), typically (A_0 + A_+ g_x P_s).
    A_plus : np.ndarray
        Lead coefficient matrix of shape (N, N).
    h_x : np.ndarray
        First-order state transition matrix of shape (n_x, n_x).
    K_xxx : np.ndarray
        Third-order right-hand side curvature matrix of shape (N, n_x^3).
    max_cache : int, default 128
        Maximum number of real LU factorizations to cache (< 2 MB memory).
    return_work_counts : bool, default False
        When True, return ``(g_xxx, work_counts)``.

    Returns
    -------
    g_xxx : np.ndarray
        Third-order policy curvature matrix of shape (N, n_x^3).
    """
    A_hat = np.asarray(A_hat, dtype=float)
    A_plus = np.asarray(A_plus, dtype=float)
    h_x = np.asarray(h_x, dtype=float)
    K_xxx = np.asarray(K_xxx, dtype=float)

    N = A_hat.shape[0]
    n_x = h_x.shape[0]
    M = n_x**3
    tracker = _SylvesterWorkTracker(order=3, n_vars=N, n_states=n_x, max_cache=max_cache)

    if n_x == 0 or M == 0:
        out = np.zeros((N, 0), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[3] = counts
        return (out, counts) if return_work_counts else out

    if np.all(K_xxx == 0.0):
        out = np.zeros((N, M), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[3] = counts
        return (out, counts) if return_work_counts else out

    if np.all(h_x == 0.0):
        rhs = -K_xxx
        sol = _solve_consistent_linear(
            A_hat,
            rhs,
            context="Order-3 Sylvester with zero transition matrix (h_x = 0)",
            tracker=tracker,
        )
        tracker.scalar_solves += M
        tracker.lu_factorizations += 1
        out = np.ascontiguousarray(np.real(sol), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[3] = counts
        return (out, counts) if return_work_counts else out

    A_hat, A_plus, h_x, r, c, d = _balance_system(A_hat, A_plus, h_x)
    d_modes = np.kron(np.kron(d, d), d)
    K_xxx = r[:, None] * K_xxx * d_modes

    # 1. Real Schur decomposition: h_x = U_h @ T_h @ U_h^T
    T_h, U_h = scipy.linalg.schur(h_x, output="real")
    blocks = _schur_blocks(T_h)

    # 2. Transform RHS via 3 successive real tensordot contractions without dense Kronecker
    K_tensor = (-K_xxx).reshape(N, n_x, n_x, n_x)
    temp1 = np.tensordot(K_tensor, U_h, axes=(3, 0))
    temp2 = np.tensordot(temp1, U_h, axes=(2, 0))
    D_tilde = np.tensordot(temp2, U_h, axes=(1, 0)).transpose(0, 3, 2, 1)
    D_tilde = np.ascontiguousarray(D_tilde, dtype=float)
    del temp1, temp2, K_tensor

    # 3. 3-level recursive Bartels-Stewart back-substitution in real arithmetic
    X_tilde = np.zeros((N, n_x, n_x, n_x), dtype=float)
    W = np.zeros((N, n_x, n_x, n_x), dtype=float)  # caches A_plus @ X_tilde
    rhs_scale = _rhs_scale(D_tilde, W, T_h, 3)
    dgetrf = scipy.linalg.lapack.dgetrf
    dgetrs = scipy.linalg.lapack.dgetrs
    lu_cache: OrderedDict[float, tuple[Any, Any, int, float]] = OrderedDict()

    for i1, e1 in blocks:
        m1 = e1 - i1
        T1 = T_h[i1:e1, i1:e1]

        # Level 1 coupling: k1 < i1 (contracted across all k2, k3 once per b1)
        if i1 > 0:
            T1_off = T_h[:i1, i1:e1]
            if np.any(T1_off != 0.0):
                u1 = np.tensordot(W[:, :i1, :, :], T1_off, axes=(1, 0))     # (N, n_x, n_x, m1)
                u2 = np.tensordot(u1, T_h, axes=(1, 0))                      # (N, n_x, m1, n_x)
                u3 = np.tensordot(u2, T_h, axes=(1, 0))                      # (N, m1, n_x, n_x)
                D_tilde[:, i1:e1, :, :] -= u3
                tracker.back_substitutions += 1

        for i2, e2 in blocks:
            m2 = e2 - i2
            T2 = T_h[i2:e2, i2:e2]

            # Level 2 coupling: k1 in [i1, e1), k2 < i2 (contracted across all k3 once per (b1, b2))
            if i2 > 0:
                T2_off = T_h[:i2, i2:e2]
                if np.any(T2_off != 0.0):
                    v1 = np.tensordot(W[:, i1:e1, :i2, :], T1, axes=(1, 0))  # (N, i2, n_x, m1)
                    v2 = np.tensordot(v1, T2_off, axes=(1, 0))               # (N, n_x, m1, m2)
                    v3 = np.tensordot(v2, T_h, axes=(1, 0))                  # (N, m1, m2, n_x)
                    D_tilde[:, i1:e1, i2:e2, :] -= v3
                    tracker.back_substitutions += 1

            T12 = np.kron(T1, T2) if (m1 > 1 or m2 > 1) else None
            t12_scalar = float(T1[0, 0] * T2[0, 0]) if (m1 == 1 and m2 == 1) else 0.0

            for i3, e3 in blocks:
                m3 = e3 - i3
                T3 = T_h[i3:e3, i3:e3]

                # Level 3 coupling: k1 in [i1, e1), k2 in [i2, e2), k3 < i3
                if i3 > 0:
                    T3_off = T_h[:i3, i3:e3]
                    if np.any(T3_off != 0.0):
                        if m1 == 1 and m2 == 1 and m3 == 1:
                            D_tilde[:, i1, i2, i3] -= t12_scalar * (W[:, i1, i2, :i3] @ T3_off[:, 0])
                        else:
                            w1 = np.tensordot(W[:, i1:e1, i2:e2, :i3], T1, axes=(1, 0))  # (N, m2, i3, m1)
                            w2 = np.tensordot(w1, T2, axes=(1, 0))                        # (N, i3, m1, m2)
                            w3 = np.tensordot(w2, T3_off, axes=(1, 0))                    # (N, m1, m2, m3)
                            D_tilde[:, i1:e1, i2:e2, i3:e3] -= w3
                        tracker.back_substitutions += 1

                # Solve diagonal block (b1, b2, b3) of size m = m1 * m2 * m3 in {1, 2, 4, 8}
                if m1 == 1 and m2 == 1 and m3 == 1:
                    tau = _canonical_scalar_tau(float(T1[0, 0]), float(T2[0, 0]), float(T3[0, 0]))
                    sol = _solve_scalar_block(
                        A_hat, A_plus, tau, D_tilde[:, i1, i2, i3],
                        lu_cache, max_cache, dgetrf, dgetrs, tracker, rhs_scale,
                    )
                    X_tilde[:, i1, i2, i3] = sol
                    W[:, i1, i2, i3] = A_plus @ sol
                else:
                    S = (t12_scalar * T3) if T12 is None else np.kron(T12, T3)
                    D_blk = D_tilde[:, i1:e1, i2:e2, i3:e3].reshape(N, m1 * m2 * m3)
                    sol_blk = _solve_quasi_block(A_hat, A_plus, S, D_blk, tracker, rhs_scale)
                    X_tilde[:, i1:e1, i2:e2, i3:e3] = sol_blk.reshape(N, m1, m2, m3)
                    W[:, i1:e1, i2:e2, i3:e3] = (A_plus @ sol_blk).reshape(N, m1, m2, m3)

    lu_cache.clear()
    del lu_cache, D_tilde, W

    # 4. Back-transform: X = \tilde{X} @ (U_h \otimes U_h \otimes U_h)^T
    U_h_T = U_h.T
    t1_b = np.tensordot(X_tilde, U_h_T, axes=(3, 0))
    t2_b = np.tensordot(t1_b, U_h_T, axes=(2, 0))
    t3_b = np.tensordot(t2_b, U_h_T, axes=(1, 0)).transpose(0, 3, 2, 1)
    g_xxx = t3_b.reshape(N, M)
    out = np.ascontiguousarray(c[:, None] * g_xxx / d_modes, dtype=float)
    counts = tracker.freeze()
    _LAST_WORK_COUNTS[3] = counts
    return (out, counts) if return_work_counts else out


def solve_generalized_sylvester_kronecker(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_xx: np.ndarray,
    max_cache: int = 32,
    *,
    return_work_counts: bool = False,
) -> np.ndarray | tuple[np.ndarray, SylvesterWorkCounts]:
    r"""Solve the generalized Sylvester equation A_hat X + A_+ X (h_x \otimes h_x) = -K_xx.

    Routes through :func:`solve_generalized_sylvester_schur` (Real Schur /
    Bartels-Stewart block-triangular solver).
    """
    return solve_generalized_sylvester_schur(
        A_hat, A_plus, h_x, K_xx, max_cache=max_cache, return_work_counts=return_work_counts,
    )


def solve_order3_sylvester_kronecker(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_xxx: np.ndarray,
    max_cache: int = 128,
    *,
    return_work_counts: bool = False,
) -> np.ndarray | tuple[np.ndarray, SylvesterWorkCounts]:
    r"""Solve generalized Sylvester equation A_hat X + A_+ X (h_x \otimes h_x \otimes h_x) = -K_xxx.

    Routes through :func:`solve_order3_sylvester_schur` (Real Schur /
    Bartels-Stewart block-triangular solver).
    """
    return solve_order3_sylvester_schur(
        A_hat, A_plus, h_x, K_xxx, max_cache=max_cache, return_work_counts=return_work_counts,
    )


def solve_order1_sylvester(
    A_hat: np.ndarray,
    A_plus: np.ndarray,
    h_x: np.ndarray,
    K_x_ss: np.ndarray,
    max_cache: int = 64,
    *,
    return_work_counts: bool = False,
) -> np.ndarray | tuple[np.ndarray, SylvesterWorkCounts]:
    r"""Solve generalized Sylvester equation A_hat X + A_+ X h_x = -K_x_ss.

    Solves for cross-state risk correction tensors such as g_x_sigmasigma
    via Real Schur / Bartels-Stewart block back-substitution.
    """
    A_hat = np.asarray(A_hat, dtype=float)
    A_plus = np.asarray(A_plus, dtype=float)
    h_x = np.asarray(h_x, dtype=float)
    K_x_ss = np.asarray(K_x_ss, dtype=float)

    N = A_hat.shape[0]
    n_x = h_x.shape[0]
    tracker = _SylvesterWorkTracker(order=1, n_vars=N, n_states=n_x, max_cache=max_cache)

    if n_x == 0:
        out = np.zeros((N, 0), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[1] = counts
        return (out, counts) if return_work_counts else out

    if np.all(K_x_ss == 0.0):
        out = np.zeros((N, n_x), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[1] = counts
        return (out, counts) if return_work_counts else out

    if np.all(h_x == 0.0):
        rhs = -K_x_ss
        sol = _solve_consistent_linear(
            A_hat,
            rhs,
            context="Order-1 Sylvester with zero transition matrix (h_x = 0)",
            tracker=tracker,
        )
        tracker.scalar_solves += n_x
        tracker.lu_factorizations += 1
        out = np.ascontiguousarray(np.real(sol), dtype=float)
        counts = tracker.freeze()
        _LAST_WORK_COUNTS[1] = counts
        return (out, counts) if return_work_counts else out

    A_hat, A_plus, h_x, r, c, d = _balance_system(A_hat, A_plus, h_x)
    K_x_ss = r[:, None] * K_x_ss * d

    T_h, U_h = scipy.linalg.schur(h_x, output="real")
    blocks = _schur_blocks(T_h)

    D_tilde = np.ascontiguousarray((-K_x_ss) @ U_h, dtype=float)
    X_tilde = np.zeros((N, n_x), dtype=float)
    W = np.zeros((N, n_x), dtype=float)  # caches A_plus @ X_tilde
    rhs_scale = _rhs_scale(D_tilde, W, T_h, 1)

    dgetrf = scipy.linalg.lapack.dgetrf
    dgetrs = scipy.linalg.lapack.dgetrs
    lu_cache: OrderedDict[float, tuple[Any, Any, int, float]] = OrderedDict()

    for i1, e1 in blocks:
        m1 = e1 - i1
        T1 = T_h[i1:e1, i1:e1]
        if m1 == 1:
            tau = _canonical_scalar_tau(float(T1[0, 0]))
            sol = _solve_scalar_block(
                A_hat, A_plus, tau, D_tilde[:, i1],
                lu_cache, max_cache, dgetrf, dgetrs, tracker, rhs_scale,
            )
            X_tilde[:, i1] = sol
            if e1 < n_x:
                row = T_h[i1, e1:]
                nz = np.flatnonzero(row)
                if len(nz) > 0:
                    W[:, i1] = A_plus @ sol
                    D_tilde[:, e1 + nz] -= np.outer(W[:, i1], row[nz])
                    tracker.back_substitutions += 1
        else:
            sol_blk = _solve_quasi_block(A_hat, A_plus, T1, D_tilde[:, i1:e1], tracker, rhs_scale)
            X_tilde[:, i1:e1] = sol_blk
            if e1 < n_x:
                T_off = T_h[i1:e1, e1:]
                if np.any(T_off != 0.0):
                    W[:, i1:e1] = A_plus @ sol_blk
                    D_tilde[:, e1:] -= W[:, i1:e1] @ T_off
                    tracker.back_substitutions += 1

    lu_cache.clear()
    del lu_cache, D_tilde, W

    g_x_ss = X_tilde @ U_h.T
    out = np.ascontiguousarray(c[:, None] * g_x_ss / d, dtype=float)
    counts = tracker.freeze()
    _LAST_WORK_COUNTS[1] = counts
    return (out, counts) if return_work_counts else out

