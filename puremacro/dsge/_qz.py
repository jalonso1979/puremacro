"""Generalised Schur decomposition with a reordering that survives LAPACK.

Every QZ-based solver here (``gensys``, ``klein``) needs
the same thing: ``scipy.linalg.ordqz`` with the stable generalised eigenvalues
moved to the top-left. On some LAPACK builds that reordering fails on pencils
that are not remotely ill-conditioned:

    ValueError: Reordering of (A, B) failed because the transformed matrix
    pair (A, B) would be too far from generalized Schur form; the problem is
    very ill-conditioned.

The four-variable block-diagonal test model raises it under the OpenBLAS that
ships with the numpy 2.5 wheels, while its generalised eigenvalues are
0.5, 0.6, 1.11 and 1.18 — cleanly separated, nowhere near degenerate. The same
call succeeds against Accelerate and against the LAPACK on the CI runners, so
which models a machine can solve has been a property of its BLAS.

What isolates it is that the *real* reordering (``dtgsen``) handles the same
pencil and the same selection without complaint; only the complex one
(``ztgsen``) refuses. So a complex reordering that fails is retried in real
arithmetic. That is not a downgrade: the real generalised Schur form spans the
same deflating subspace, ``ordqz`` moves 2x2 blocks whole so a conjugate pair
is never split across the stable/unstable partition, and every consumer here
ends in ``.real`` anyway. The converse happens as well, so a real reordering
that fails is retried in complex arithmetic.

Units are the common cause of a refusal. LAPACK accepts the exchange of two
neighbouring blocks when its error is below a bound proportional to the entries
of those blocks. In a pencil whose variables are measured in units a few hundred
apart, one large coupling between a finite and an infinite root is enough to
exceed the bound, although the roots themselves are well separated. The same
large couplings cost accuracy when the exchange is accepted. ``klein_solve``
therefore brings such a pencil to comparable units first; the roots do not
depend on units. The scales come from the largest coefficients
(:func:`_largest_coefficient_scales`), because a tiny one can be the rounding of a
zero, and from all of them (:func:`_equilibration`) when that reading is not enough.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg
from numpy.linalg import LinAlgError

__all__ = ["ordqz_sorted", "DEFAULT_QZ_CRITERIUM", "qz_stable_predicate"]

DEFAULT_QZ_CRITERIUM: float = 1.0 + 1e-8
"""Largest modulus of a root that the solvers put in the stable block.

It decides which *solution* of the model is selected, so it sits just above one: an exact
unit root, whose computed modulus is one up to rounding, belongs to the stable block."""

UNIT_ROOT_TOL: float = 1e-7
"""Distance from the unit circle below which a root of a *solved* model is a unit root.

It decides which *moments* exist. A transition matrix with a root of modulus
``1 - UNIT_ROOT_TOL`` or more is treated as non-stationary by every moment routine, and
above ``1 + UNIT_ROOT_TOL`` as explosive. The band is wider than the solver's threshold
because the roots are recomputed from the transition matrix, and a repeated unit root is
only accurate to about the square root of the rounding unit."""


def solver_threshold(model: object) -> float:
    """Largest modulus that counted as stable when ``model`` was solved."""
    value = getattr(model, "_qz_criterium", None)
    if value is None:          # a copy made with dataclasses.replace
        value = getattr(getattr(model, "solution", None), "div", None)
    return DEFAULT_QZ_CRITERIUM if value is None else float(value)


def qz_stable_predicate(qz_criterium: float = DEFAULT_QZ_CRITERIUM):
    """Predicate returning True if generalised eigenvalue |beta/alpha| < qz_criterium."""
    return lambda a, b: abs(b) < qz_criterium * abs(a)

# ``SingularPencilError`` and ``_check_regular`` below are the success-path
# counterpart of ``_diagnosis``: the same "both sides vanish" test, but run on
# every solve rather than only after LAPACK has already refused to reorder.

_REORDER_FAILURE = "Reordering of (A, B) failed"


def ordqz_sorted(A, B, sort_ab, *, output: str = "real"):
    """``scipy.linalg.ordqz(A, B, sort=sort_ab)``, retried in the other arithmetic.

    Parameters
    ----------
    A, B : (n, n) array_like
        The matrix pencil.
    sort_ab : callable
        ``sort_ab(alpha, beta) -> bool``, exactly as ``ordqz`` takes it.
    output : {"real", "complex"}
        Requested arithmetic. A reordering that LAPACK refuses is retried in
        the other one.

    Returns
    -------
    (S, T, alpha, beta, Q, Z), matching ``scipy.linalg.ordqz``. After a
    fallback the arrays are those of the other arithmetic: the same deflating
    subspace in different storage.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the reordering fails in both arithmetics, which is the case where
        the conditioning complaint is real.
    """
    try:
        return scipy.linalg.ordqz(A, B, sort=sort_ab, output=output)
    except ValueError as exc:
        if _REORDER_FAILURE not in str(exc):
            raise
        refused = exc

    try:
        return scipy.linalg.ordqz(
            A, B, sort=sort_ab, output="real" if output == "complex" else "complex")
    except ValueError as exc:
        if _REORDER_FAILURE not in str(exc):
            raise
        raise LinAlgError(_diagnosis(A, B)) from refused


# Coefficients of one model rarely differ by more than this when its variables
# are in comparable units; beyond it the QZ decomposition loses the small ones.
_BALANCE_RATIO = 1e5

# The stacked pencil of a first-order solve is balanced from here on. Models that spread
# less keep their arithmetic.
_PENCIL_RATIO = 1e2

# A scaled coefficient this many powers of two below the largest of its row and of its
# column (a factor of 1e7) says nothing about the units of either.
_NEGLIGIBLE_LOG2 = 23.0


def _log_scales(logs: np.ndarray, counted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row and column shifts minimising the squares of ``logs`` over ``counted`` entries."""
    weight = counted.astype(float)
    n_row, n_col = np.maximum(weight.sum(axis=1), 1.0), np.maximum(weight.sum(axis=0), 1.0)
    row_mean, col_mean = (logs * weight).sum(axis=1) / n_row, (logs * weight).sum(axis=0) / n_col
    row, col = np.zeros(logs.shape[0]), np.zeros(logs.shape[1])
    for _ in range(100):
        row = -(row_mean + weight @ col / n_row)
        update = -(col_mean + row @ weight / n_col)
        moved = float(np.max(np.abs(update - col)))
        col = update
        if moved < 0.01:
            break
    return row, col


def _equilibration(
    *blocks: np.ndarray, ratio: float = _BALANCE_RATIO,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Row and column scales that bring the coefficients of a model close to 1.

    A variable measured in dollars or persons has coefficients many orders of
    magnitude away from a rate's. The generalised eigenvalues do not depend on
    units, but the rank and stability tests on the Schur factors do. The scales
    minimise the squared logarithms of the scaled coefficients (Curtis and Reid
    1972) and are powers of two, so applying them rounds nothing.
    ``(None, None)`` when no two scales are further apart than ``ratio``: the
    model is already balanced, and its arithmetic is then left alone.
    """
    size = np.max([np.abs(b) for b in blocks], axis=0)
    used = size > 0.0
    if not np.any(used) or not np.all(np.isfinite(size)):
        return None, None
    logs = np.log2(np.where(used, size, 1.0))
    # A coefficient that is zero in exact arithmetic can come out of the derivatives as
    # rounding (1e-14 in an ordinary model). Its logarithm would weigh as much as any other,
    # so entries far below both their row and their column, once scaled, leave the fit.
    # Started with rounding in it, the fit can instead stretch the units until 1e-17 looks
    # ordinary, so what is below the precision of both to begin with waits for the second pass.
    counted = used & (size >= np.finfo(float).eps
                      * np.minimum(size.max(axis=1)[:, None], size.max(axis=0)))
    for _ in range(10):
        row, col = _log_scales(logs, counted)
        scaled = np.where(used, logs + row[:, None] + col, -np.inf)
        largest = np.minimum(scaled.max(axis=1)[:, None], scaled.max(axis=0))
        kept = used & (scaled >= largest - _NEGLIGIBLE_LOG2)
        if np.array_equal(kept, counted):
            break
        counted = kept
    # Equations next to the identities s_t = P_s y_t, whose coefficients are 1.
    height = np.abs(row + col.mean())
    if max(np.ptp(col), np.ptp(row), height.max()) <= np.log2(ratio):
        return None, None
    return np.exp2(np.round(row)), np.exp2(np.round(col))


def _largest_coefficient_scales(
    A: np.ndarray, B: np.ndarray, ratio: float = _PENCIL_RATIO,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Row and column scales, powers of two, that bring every largest coefficient to 1.

    The scaling of Ruiz (2001). Unlike :func:`_equilibration` it does not read the small
    coefficients, so one that is the rounding of a zero cannot stretch the units of the
    others. ``(None, None)`` when no two entries would be scaled by factors further
    apart than ``ratio``.
    """
    size = np.maximum(np.abs(A), np.abs(B))
    used = size > 0.0
    if not np.any(used) or not np.all(np.isfinite(size)):
        return None, None
    logs = np.where(used, np.log2(np.where(used, size, 1.0)), -np.inf)
    row, col = np.zeros(size.shape[0]), np.zeros(size.shape[1])
    for _ in range(20):                         # each pass halves the distance to 1
        scaled = logs + row[:, None] + col
        high, wide = scaled.max(axis=1), scaled.max(axis=0)
        high, wide = np.where(np.isfinite(high), high, 0.0), np.where(np.isfinite(wide), wide, 0.0)
        if max(np.abs(high).max(), np.abs(wide).max()) < 0.1:
            break
        row -= 0.5 * high
        col -= 0.5 * wide
    if np.ptp(row) + np.ptp(col) <= np.log2(ratio):
        return None, None
    return np.exp2(np.round(row)), np.exp2(np.round(col))


class SingularPencilError(LinAlgError):
    """The pencil ``(A, B)`` is singular: ``det(A - lambda B) == 0`` for every
    ``lambda``.

    A generalised eigenvalue whose diagonal block vanishes in *both* Schur
    factors ("coincident zeros", in Sims's phrase) means the pencil has no
    well-defined spectrum, so no stable/unstable split exists and no QZ-based
    solver can answer. In a DSGE model it almost always means a variable
    appears in no equation, or two equations are linearly dependent.

    Carries ``n_singular`` (how many eigenvalues vanish) and ``n_total``.
    """

    def __init__(self, message: str, n_singular: int, n_total: int):
        self.n_singular = n_singular
        self.n_total = n_total
        super().__init__(message)


def _check_regular(S, T, *, where: str, tol: float = 1e-12) -> None:
    """Raise if the pencil behind the generalised Schur factors is singular.

    A generalised eigenvalue is the ratio of a diagonal block of ``S`` to the
    matching block of ``T``. A block that vanishes in *both* factors is not
    "eigenvalue zero" and not "eigenvalue infinity" — it is the signature of a
    *singular* pencil, where ``det(A - lambda B)`` vanishes identically and
    every lambda is an eigenvalue. Neither Klein nor gensys can classify such
    a direction as stable or unstable, and both would otherwise hand back a
    plausible-looking matrix (typically a zero row) for a variable that the
    model does not restrict at all.

    The test reads the Schur factors rather than ``ordqz``'s ``alpha`` /
    ``beta``, because LAPACK scales each ``(alpha_i, beta_i)`` pair by an
    arbitrary common factor: on SW07 one pair comes back as
    ``alpha = -0.50+1.21j, beta = 1.0e17`` while every entry of the model's
    own matrices is below 7. Magnitudes of ``alpha`` and ``beta`` are
    therefore not comparable across pairs, whereas ``S`` and ``T`` are
    unitarily equivalent to ``A`` and ``B`` and so carry their scale.

    Thresholds are relative to ``max|S|`` and ``max|T|`` so the verdict
    survives multiplying the whole system by a constant; an absolute
    threshold would fire on any model written in small enough units.

    With ``output="real"`` the factors are quasi-triangular, so the walk below
    keeps a 2x2 conjugate-pair block whole: its diagonal entries can each be
    negligible while the block itself is perfectly nonsingular.

    Parameters
    ----------
    S, T : (n, n) ndarrays
        Generalised Schur factors, as returned by ``ordqz``.
    where : str
        Name of the calling solver, quoted in the error message.
    tol : float
        Relative vanishing threshold.

    Raises
    ------
    SingularPencilError
        (a subclass of ``numpy.linalg.LinAlgError``) when at least one block
        vanishes in both factors.
    """
    S = np.asarray(S)
    T = np.asarray(T)
    n = S.shape[0]
    if n == 0:
        return
    s_scale = float(np.abs(S).max()) or 1.0
    t_scale = float(np.abs(T).max()) or 1.0
    if n > 1:
        coupled = (np.abs(np.diag(S, -1)) + np.abs(np.diag(T, -1))) > 0.0
    else:
        coupled = np.zeros(0, dtype=bool)

    n_bad = 0
    i = 0
    while i < n:
        j = i + 2 if (i + 1 < n and coupled[i]) else i + 1
        blk_s = float(np.abs(S[i:j, i:j]).max())
        blk_t = float(np.abs(T[i:j, i:j]).max())
        if blk_s <= tol * s_scale and blk_t <= tol * t_scale:
            n_bad += j - i
        i = j
    if n_bad == 0:
        return
    raise SingularPencilError(
        f"{where}: the matrix pencil (A, B) is singular — {n_bad} of {n} "
        f"generalised eigenvalues have a vanishing diagonal block in BOTH "
        f"Schur factors (|S block| <= {tol:g}*max|S| and |T block| <= "
        f"{tol:g}*max|T|), so det(A - lambda B) == 0 for every lambda. The "
        f"stable/unstable split is undefined, and the affected directions are "
        f"unrestricted by the model: every value satisfies the equations "
        f"equally well, so there is no solution to report. This normally means "
        f"a variable appears in no equation, or two equations are linearly "
        f"dependent.",
        n_bad, int(n),
    )


def _diagnosis(A, B) -> str:
    """Say whether the pencil really is degenerate, since LAPACK will not."""
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha, beta = scipy.linalg.eig(
                np.asarray(A, dtype=float), np.asarray(B, dtype=float),
                left=False, right=False, homogeneous_eigvals=True,
            )
        both_vanish = int(np.sum((np.abs(alpha) < 1e-12) & (np.abs(beta) < 1e-12)))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):      # diagnosis must never mask the failure it explains
        both_vanish = 0
    tail = (
        f" {both_vanish} eigenvalue(s) have both alpha and beta vanishing, "
        f"which leaves the stable/unstable split genuinely undefined."
        if both_vanish else
        " Its generalised eigenvalues look well separated, so this is more "
        "likely a LAPACK build problem than a property of the model."
    )
    return (
        "the generalised Schur form of this pencil could not be reordered, in "
        "complex or in real arithmetic." + tail
    )
