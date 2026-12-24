"""Internal linear-algebra primitives with rank-aware diagnostics.

Wraps the few ``np.linalg`` calls that show up in OLS / panel / SVAR
estimators so a singular ``X'X`` or non-PD ``Σ`` produces a message
that names *which* call failed and *why*, instead of an opaque
``LinAlgError: Singular matrix``.
"""
from __future__ import annotations

import inspect
from typing import Callable

import numpy as np


def inv_xtx(X: np.ndarray, *, name: str = "OLS") -> np.ndarray:
    """Return ``(X'X)^{-1}`` or raise a diagnostic ``LinAlgError``.

    Uses Cholesky as the singularity gate, not ``np.linalg.inv``: the
    latter happily returns garbage on near-singular matrices (the
    inverse can have entries of order 1e13 with no exception raised),
    while Cholesky fails cleanly the moment ``X'X`` ceases to be
    numerically positive definite. The inverse is then assembled from
    the triangular factor.

    On failure, reports the rank of ``X`` and the columns most aligned
    with its null space — i.e. the regressors most likely to be
    collinear.

    Parameters
    ----------
    X : (n, k) regressor matrix.
    name : caller label that gets prefixed onto the error message.
    """
    XtX = X.T @ X
    chol_failed = False
    try:
        L = np.linalg.cholesky(XtX)
    except np.linalg.LinAlgError:
        chol_failed = True

    # Cholesky on its own is too permissive — LAPACK's potrf accepts a
    # matrix whose condition number is ~1e19, which is effectively
    # singular for OLS purposes. Reject if the triangular factor is
    # poorly conditioned (cond(L)^2 = cond(X'X); 1e-7 here ≈ cond > 1e14).
    if not chol_failed:
        diag = np.abs(np.diag(L))
        if diag.min() < 1e-6 * diag.max():
            chol_failed = True

    if chol_failed:
        n_cols = X.shape[1]
        rank = int(np.linalg.matrix_rank(X))
        if rank < n_cols:
            _, s, vh = np.linalg.svd(X, full_matrices=False)
            deficit = n_cols - rank
            null_dirs = vh[-deficit:]
            loadings = np.abs(null_dirs).sum(axis=0)
            culprits = np.argsort(loadings)[::-1][:deficit].tolist()
            raise np.linalg.LinAlgError(
                f"{name}: X'X is singular (rank {rank} of {n_cols}). "
                f"Columns most aligned with the null space: {culprits}. "
                "Drop a redundant regressor or use a regularised estimator."
            )
        raise np.linalg.LinAlgError(
            f"{name}: X'X is numerically singular at full rank {rank} "
            f"(condition number ≳ 1e14). Try rescaling regressors."
        )
    # (X'X)^{-1} = L^{-T} L^{-1}, computed via triangular solves.
    eye = np.eye(L.shape[0])
    L_inv = np.linalg.solve(L, eye)
    return L_inv.T @ L_inv


def safe_cholesky(
    A: np.ndarray,
    *,
    name: str = "Cholesky",
    jitter: float = 0.0,
) -> np.ndarray:
    """Lower-triangular Cholesky factor with a diagnostic ``LinAlgError``.

    If ``jitter > 0`` the call retries once with ``A + jitter·I``. On
    final failure, reports the smallest eigenvalue of the symmetrised
    matrix so the caller can see how far from PD they are.

    The call also rejects matrices that are *numerically* singular even
    when LAPACK's ``potrf`` accepts them: if the smallest pivot of the
    factor is more than 1e-7 times the largest (equivalent to
    ``cond(A) ≳ 1e14``), the matrix is treated as non-PD. This mirrors
    ``inv_xtx``'s conditioning check and gives consumers a single
    consistent threshold across the package — see ``ARCHITECTURE.md``
    on "Diagnostic errors over silent garbage".
    """
    chol_failed = False
    L = None
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        chol_failed = True
        if jitter > 0.0:
            try:
                L = np.linalg.cholesky(A + jitter * np.eye(A.shape[0]))
                chol_failed = False
            except np.linalg.LinAlgError:
                pass

    if L is not None and not chol_failed:
        # LAPACK potrf accepts factors whose smallest pivot is ~1e-12
        # while the largest is ~1; that is effectively a singular Σ for
        # SVAR / GMM purposes. Reject when the ratio drops below 1e-7
        # (≈ cond(A) > 1e14).
        diag = np.abs(np.diag(L))
        if diag.size and diag.min() < 1e-7 * diag.max():
            chol_failed = True

    if not chol_failed:
        assert L is not None  # guarded above: chol_failed=True whenever L is None
        return L

    if A.size:
        eigs = np.linalg.eigvalsh((A + A.T) / 2.0)
        min_eig = float(eigs.min())
    else:
        min_eig = float("nan")
    raise np.linalg.LinAlgError(
        f"{name}: matrix is not positive definite "
        f"(min eigenvalue ≈ {min_eig:.3e}, shape {A.shape}). "
        "Likely causes: too few observations for the dimension, "
        "perfectly correlated variables, or a singular reduced-form Σ."
    )


def _column_norms(X: np.ndarray) -> np.ndarray:
    """Euclidean norm of each column, with one in place of zero."""
    norms = np.linalg.norm(X, axis=0)
    return np.where(norms > 0.0, norms, 1.0)


def scaled_lstsq(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``Y`` on ``X`` for regressors in any units.

    ``np.linalg.lstsq`` treats a direction as absent when its singular value is a
    rounding error of the largest one. With GDP in dollars next to a constant or an
    interest rate, that direction is the constant or the rate, and the coefficients
    are wrong without a warning. Here every column has length one in the solution.
    """
    norms = _column_norms(X)
    beta = np.linalg.lstsq(X / norms, Y, rcond=None)[0]
    return beta / (norms if beta.ndim == 1 else norms[:, None])


def scaled_inv_xtx(X: np.ndarray, *, name: str = "OLS", before: np.ndarray | None = None) -> np.ndarray:
    """``(X'X)^{-1}`` for regressors in any units.

    :func:`inv_xtx` refuses GDP in dollars next to an interest rate, because the
    condition number of ``X'X`` grows with the ratio of their units. When it refuses,
    the inverse is computed from columns of length one and scaled back. Regressors
    that are collinear, or almost, raise ``LinAlgError`` in any units.

    ``before`` holds the same columns before fixed effects or controls were taken out
    of them. A column that these explain is only rounding error in ``X``, and raises.
    """
    if before is not None:
        left = np.linalg.norm(X, axis=0) <= 1e-8 * np.linalg.norm(before, axis=0)
        if left.any():
            raise np.linalg.LinAlgError(
                f"{name}: X'X is singular. The fixed effects or the controls explain "
                f"column(s) {np.flatnonzero(left).tolist()} completely. Drop them."
            )
    try:
        return inv_xtx(X, name=name)
    except np.linalg.LinAlgError:
        norms = _column_norms(X)
    try:
        inverse = inv_xtx(X / norms, name=name)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(str(exc).replace(
            "Try rescaling regressors.",
            "Two or more regressors are almost collinear, in any units.")) from None
    return inverse / np.outer(norms, norms)


def partial_out(W: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Residuals of the columns of ``M`` regressed on ``W``, for controls in any units."""
    return M - W @ scaled_lstsq(W, M)


def scaled_pinv_xtx(X: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of ``X'X`` from columns of length one, scaled back.

    ``np.linalg.pinv(X.T @ X)`` drops the columns in small units, such as a rate next to
    GDP in dollars.
    """
    norms = _column_norms(X)
    return np.linalg.pinv((X / norms).T @ (X / norms)) / np.outer(norms, norms)


def dependent_column(X: np.ndarray, tol: float = 1e-10) -> int | None:
    """First column that is a combination of the ones before it, or None.

    ``tol`` is the distance, relative to the length of the column, below which it is
    taken as a combination of the others; it does not depend on the units.
    """
    distance = np.abs(np.diag(np.linalg.qr(X / _column_norms(X), mode="r")))
    small = np.flatnonzero(distance < tol)
    return int(small[0]) if small.size else None


__all__ = ["inv_xtx", "safe_cholesky"]


def markov_stationary_gth(P: np.ndarray) -> np.ndarray:
    """Stationary distribution of a row-stochastic matrix by GTH elimination.

    Grassmann, Taksar and Heyman (1985): Gaussian elimination on the censored chain,
    with each pivot taken as the sum of the off-diagonal probabilities instead of
    ``1 - p_kk``. Only non-negative numbers are added, so there is no cancellation and
    the result is accurate even when states communicate through probabilities far below
    machine epsilon, where the eigenvector of ``P.T`` for the eigenvalue nearest 1 is an
    arbitrary mixture (sometimes with negative entries).

    ``P`` must already be validated as square, non-negative and row-stochastic. A chain
    with one closed communicating class gets all its mass there; with several the
    stationary distribution is not unique and a ``ValueError`` names the classes.
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    A = P.copy()
    for k in range(n - 1, 0, -1):
        s = A[k, :k].sum()
        if s <= 0.0:
            return _stationary_on_closed_class(P)
        A[:k, k] /= s
        A[:k, :k] += np.outer(A[:k, k], A[k, :k])
    pi = np.zeros(n)
    pi[0] = 1.0
    for k in range(1, n):
        pi[k] = pi[:k] @ A[:k, k]
    return pi / pi.sum()


def _stationary_on_closed_class(P: np.ndarray) -> np.ndarray:
    """GTH on the unique closed class of a reducible chain; raise if there is more than one."""
    from scipy.sparse.csgraph import connected_components

    adjacency = P > 0.0
    n_comp, label = connected_components(adjacency, directed=True, connection="strong")
    closed = [c for c in range(n_comp)
              if not adjacency[np.ix_(label == c, label != c)].any()]
    if len(closed) != 1:
        groups = [np.flatnonzero(label == c).tolist() for c in closed]
        raise ValueError(
            f"stationary distribution is not unique: the chain has {len(closed)} closed "
            f"classes of states {groups}"
        )
    members = np.flatnonzero(label == closed[0])
    pi = np.zeros(P.shape[0])
    if members.size == 1:
        pi[members] = 1.0
    else:
        pi[members] = markov_stationary_gth(P[np.ix_(members, members)])
    return pi


def relative_tolerance_keyword(solver: Callable, rtol: float) -> dict[str, float]:
    """``{"rtol": rtol}`` for SciPy >= 1.12, ``{"tol": rtol}`` for the older signature.

    ``pyproject.toml`` admits SciPy 1.10, whose ``lgmres``/``gmres`` take ``tol``
    (``rtol`` was added in 1.12 and ``tol`` later removed); the signature decides.
    """
    try:
        params = inspect.signature(solver).parameters
    except (TypeError, ValueError):
        return {"rtol": rtol}
    if "rtol" in params or "tol" not in params:
        return {"rtol": rtol}
    return {"tol": rtol}
