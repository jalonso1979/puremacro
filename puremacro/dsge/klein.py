"""Klein (2000) QZ method for linear rational-expectations models.

Solves systems of the form

    A * E_t z_{t+1} = B * z_t + C * u_t,    z_t = [x_t; y_t]

where ``x_t`` is an ``n_pre``-vector of predetermined / state variables
and ``y_t`` is an ``n_fwd``-vector of forward-looking / control
variables. Under the Blanchard-Kahn condition (number of unstable
generalised eigenvalues == n_fwd), the unique stable solution is

    x_{t+1} = G x_t + N u_t
    y_t     = F x_t + L u_t

This is a pure-numpy/scipy implementation suitable for the iPad — no
Dynare, no compiled DSGE toolbox. For canonical-form systems
(``Gamma_0 z_t = Gamma_1 z_{t-1} + Psi z_t + Pi eta_t``) reformulate
into the Klein form first.

Eigenvalue classification
~~~~~~~~~~~~~~~~~~~~~~~~~
Stability is decided by ``|β| < div |α|``, with ``div`` a keyword argument
of :func:`klein_solve` (default ``1 + 1e-8``, matching :func:`gensys` and
in the spirit of Dynare's ``qz_criterium``). The same predicate both
*orders* the QZ and *counts* the stable block, so the two can never
disagree.

Before 2.5.0 the threshold was a hard ``|β/α| < 1.0``, which classified an
exact unit root as unstable and made every unit-root model — random-walk
technology, permanent shocks, I(1) debt — unsolvable through Klein while
``gensys`` in the same package solved them. It also made the answer jump
discontinuously between ``rho = 1 - 1e-12`` (solved) and ``rho = 1.0``
(refused). Pass ``div=1.0`` to recover the old knife edge.

Admitting a unit root means the returned ``G`` is *not* stationary: it has
an eigenvalue on the unit circle, so unconditional moments do not exist.
:func:`klein_solve` emits a ``RuntimeWarning`` when that happens, rather than
letting a downstream variance decomposition quietly divide by an infinity.
The warning covers every root of the stable block with modulus above
``1 - UNIT_ROOT_TOL`` (1e-7), the same bar at which the moment routines
refuse: the computed modulus of an exact unit root falls on either side of
one, so a bar at one would warn about half of them.

Two thresholds are therefore in use, for two questions. ``div`` selects the
*solution* and defaults to ``1 + 1e-8``. ``UNIT_ROOT_TOL`` decides whether the
*moments* of that solution exist. :meth:`LinearModel.check` counts with the
``div`` the model was solved with. A repeated unit root, as in a trend whose
growth rate is itself a random walk, is only computed to about 1e-8, so it can
land above the default ``div``; pass ``qz_criterium=1.000001``, Dynare's
default, for such models.

For the SW07 model this is not an issue: the lag-state equations
(``kpf_lag(t+1) = kpf(t)``, etc.) produce inf generalised eigenvalues
(because the static control equations have ``A[row,:]=0``), not unit
eigenvalues.  The 16 inf eigenvalues count as unstable and, together
with 8 genuinely forward-looking roots (from the dynamic equations),
account for all 24 forward-looking variables.  The QZ stable block of
size 20 cleanly aligns with the 20 predetermined states.

The ``G = Z11 @ inv(S11) @ T11 @ inv(Z11)`` formula is numerically
verified to equal ``G1_x + G1_y @ F`` at machine precision for SW07
(difference < 3e-13).

Post-solve verification
~~~~~~~~~~~~~~~~~~~~~~~
Whatever the QZ returns, the pair ``(G, F)`` is checked against the
equilibrium condition it must satisfy,

    (A1 + A2 F) G = B1 + B2 F      and      (A1 + A2 F) N - B2 L = C

with the residual of each *equation* divided by that equation's own row
scale ``max|A row| + max|B row|``. The achieved value is reported on
``KleinSolution.residual``; a value above ``1e-6`` raises
:class:`KleinResidualError` rather than returning a matrix that does not
solve the model. Row scaling matters: a bar scaled by the largest entry
anywhere in the system lets a badly scaled row hide a 33%-of-row-scale
violation, which is exactly how a LAPACK accuracy loss on an
ill-conditioned pencil used to be returned as a confident answer.

Coefficients that offset each other
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
When two states move together, such as land and its value, the rule can have
coefficients in the thousands or millions whose effects cancel. The residual of
the rule, rounded to working precision, is then that rounding times the
coefficients and says nothing about its accuracy: the rule is corrected with a
residual computed in twice the working precision, and a residual no larger than
the rounding of its terms is neither refused nor reported. A ``RuntimeWarning``
says so when that rounding reaches the fourth digit of a response.

Units
~~~~~
A pencil whose variables are in very different units is decomposed in comparable
units, where the residual is also measured. One Newton step on ``(G, F)`` in the
model's own units follows every decomposition, so the accuracy of a rule does not
depend on the units of its variables.

Reference
---------
Klein, P. (2000). Using the generalised Schur form to solve a
multivariate linear rational expectations model. JEDC 24, 1405-1423.
Sims, C. A. (2002). Solving linear rational expectations models.
Computational Economics 20, 1-20.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._qz import (
    DEFAULT_QZ_CRITERIUM, UNIT_ROOT_TOL, _check_regular, _equilibration,
    _largest_coefficient_scales, ordqz_sorted,
)

# Row-scaled equilibrium-residual thresholds. Measured margins: SW07 at the
# posterior mode achieves 7e-15, and over 1300 random determinate systems the
# median is 4e-16 with a worst case of 4e-10 — so the refusal bar has three
# orders of headroom over anything the package can currently produce, while
# the 0.33 violation that a LAPACK breakdown on an ill-conditioned pencil
# produces is five orders above it.
_RESID_ROUNDING = 1e-13  # above this, try the other reading of the units too
_RESID_FALLBACK = 1e-6   # above this, re-solve F from the Sylvester equation
_RESID_WARN     = 1e-8   # above this, say so
_RESID_REFUSE   = 1e-6   # above this after the fallback, refuse to answer
_ROUNDING_WARN  = 1e-4   # relative rounding error of the responses above which to say so


@dataclass(frozen=True)
class KleinSolution:
    """Klein QZ solution.

    Attributes
    ----------
    G : (n_pre, n_pre) ndarray — state transition.
    F : (n_fwd, n_pre) ndarray — policy function (y = F x).
    N : (n_pre, n_u) ndarray   — shock loading on states (zeros if no C).
    L : (n_fwd, n_u) ndarray   — shock loading on controls (zeros if no C).
    eu : tuple[int, int]       — (existence, uniqueness) flags.
                                 (1, 1) ⇒ unique stable solution;
                                 (1, 0) ⇒ a stable solution exists but is not
                                          unique (indeterminacy);
                                 (0, 0) ⇒ no stable solution.
    eigenvalues : sorted generalised eigenvalues of (B, A) — for diagnostics.
    residual : float — largest row-scaled violation of the equilibrium
        conditions ``(A1 + A2 F) G = B1 + B2 F`` and
        ``(A1 + A2 F) N - B2 L = C`` by the returned matrices, each equation
        divided by its own scale ``max|A row| + max|B row|`` in the units of the
        decomposition and each innovation by its largest effect. 0.0 when no
        solution was computed (``eu != (1, 1)``). For a model in Dynare
        timing it refers to the stacked system the decision rules were read
        from. ``klein_solve`` refuses to return anything above 1e-6, except when
        it is only the rounding of large coefficients that offset each other.
    div : float — largest modulus that counted as a stable root (``qz_criterium``).
    """
    G: np.ndarray
    F: np.ndarray
    N: np.ndarray
    L: np.ndarray
    eu: tuple
    eigenvalues: np.ndarray
    residual: float = 0.0
    div: float = DEFAULT_QZ_CRITERIUM


def _select_stable(alpha: np.ndarray, beta: np.ndarray,
                   div: float = 1.0) -> np.ndarray:
    """Boolean array marking stable generalised eigenvalues ``|beta| < div |alpha|``.

    Written in homogeneous form rather than as ``|beta/alpha| < div`` so that
    ``alpha == 0`` (an infinite generalised eigenvalue) falls out as unstable
    without a special case and without a division. This is *the same
    expression* that ``klein_solve`` hands to ``ordqz`` as its sort predicate:
    ordering the pencil and counting the stable block must not be able to
    disagree, because the disagreement would be silent and would slice Z in
    the wrong place.
    """
    return np.abs(np.asarray(beta)) < div * np.abs(np.asarray(alpha))


def _solve_F_sylvester(
    A: np.ndarray,
    B: np.ndarray,
    G: np.ndarray,
    n_pre: int,
) -> np.ndarray:
    """Recover the policy function F from the equilibrium Sylvester equation.

    Klein's closed-form  ``F = -inv(Z22) @ Z21``  presumes the QZ stable
    block of size ``n_pre`` cleanly aligns with the predetermined
    subspace. In systems with multiple ``A[row,:] = 0`` (static-control)
    rows — most notably Smets-Wouters style models with many lag-state
    equations — the QZ ordering mixes spurious near-zero eigenvalues
    (the finite-side counterparts of the inf generalised eigenvalues)
    into the stable block, biasing the closed-form F even though
    ``cond(Z11)`` remains small. The remedy is to recover F directly
    from the equilibrium condition that any valid solution must satisfy.

    Substituting ``y_t = F x_t`` and ``x_{t+1} = G x_t`` into *every*
    equation of ``A E_t z_{t+1} = B z_t`` and collecting the ``x_t``
    terms:

        (A1 + A2 @ F) @ G  =  B1 + B2 @ F

    where ``A1 = A[:, :n_pre]`` and ``A2 = A[:, n_pre:]`` (and likewise
    for B) split the matrices by *variable*, i.e. by column. Rearranging:

        A2 @ F @ G - B2 @ F  =  B1 - A1 @ G                       (*)

    This is a generalised Sylvester equation in F. Vectorising with the
    identity ``vec(M X N) = (N^T ⊗ M) vec(X)`` gives the linear system

        (G^T ⊗ A2 − I ⊗ B2) vec(F) = vec(B1 − A1 @ G)

    of ``n * n_pre`` equations in ``n_fwd * n_pre`` unknowns — over-
    determined, and solved by ``np.linalg.lstsq``, which also absorbs a
    rank-deficient ``A2`` (the SW07 case: half the control rows are
    static, so ``A2`` has 16 zero rows).

    All ``n`` rows enter. Rows of A and B are *equations*, while the
    ``n_pre`` / ``n_fwd`` split partitions *variables*, so there is no
    general correspondence between "the last n_fwd rows" and "the
    control equations" — restricting the system to ``rows[n_pre:]``
    drops equations that constrain F and can leave it underdetermined.

    Parameters
    ----------
    A, B : (n, n) ndarrays — Klein-form coefficient matrices.
    G    : (n_pre, n_pre) ndarray — already-solved state transition.
    n_pre : int — number of predetermined variables.

    Returns
    -------
    F : (n_fwd, n_pre) ndarray — policy function such that  y_t = F x_t.

    Notes
    -----
    Ported from ``smets_wouters._solve_F_sylvester`` (puremacro 0.46.0),
    which exploited the SW07-specific static-vs-dynamic control split
    to keep the linear system block-diagonal. The generic port here
    drops that optimisation: the full ``(n_fwd * n_pre)``-by-
    ``(n_fwd * n_pre)`` system is solved as one block. The two
    formulations are mathematically equivalent — SW07 just had a
    convenient zero-pattern that made the block split cheap.
    """
    n = A.shape[0]
    n_fwd = n - n_pre

    A1 = A[:, :n_pre]
    A2 = A[:, n_pre:]
    B1 = B[:, :n_pre]
    B2 = B[:, n_pre:]

    # Vectorised form: (G^T kron A2 - I kron B2) vec(F) = vec(B1 - A1 G).
    # Fortran ordering matches np.kron's column-major vec convention.
    I_pre = np.eye(n_pre)
    M = np.kron(G.T, A2) - np.kron(I_pre, B2)          # (n*n_pre, n_fwd*n_pre)
    rhs_mat = B1 - A1 @ G                              # (n, n_pre)
    rhs = rhs_mat.flatten(order="F")

    f_vec, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    F = f_vec.reshape(n_fwd, n_pre, order="F")
    return F


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a + b`` and its rounding error, which is exact (Knuth)."""
    total = a + b
    part = total - a
    return total, (a - (total - part)) + (b - part)


def _twice_product(
    X: np.ndarray, Y: np.ndarray, start: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``X @ Y + start`` in about twice the working precision, as a sum of two matrices.

    Both factors are cut into slices of so few digits that the products of slices are exact
    (Ozaki, Ogita, Oishi and Rump 2012), and the rounding of their sum is kept.
    """
    bits = (53 - max(X.shape[1], 2).bit_length()) // 2

    def slices(rest: np.ndarray, axis: int) -> list[np.ndarray]:
        cut = []
        for _ in range(3):
            top = np.max(np.abs(rest), axis=axis, keepdims=True, initial=0.0)
            shift = np.ldexp(1.5, np.frexp(top)[1] + 52 - bits)
            cut.append((rest + shift) - shift)
            rest = rest - cut[-1]
        return [*cut, rest]

    left, right = slices(X, 1), slices(Y, 0)
    high = left[0] @ right[0]
    low = np.zeros_like(high)
    if start is not None:
        high, low = _two_sum(high, start)
    for i, j in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0)):
        high, lost = _two_sum(high, left[i] @ right[j])
        low = low + lost
    return _two_sum(high, low)


def _violation(
    A: np.ndarray, B: np.ndarray, F: np.ndarray, X: np.ndarray, target: np.ndarray,
) -> np.ndarray:
    """``(A1 + A2 F) X1 - B2 X2 - target`` with ``X = [X1; X2]``, correct although it cancels.

    A policy rule can have coefficients of a million that offset each other for the states
    the model visits. Their products are then of 1e12, and what working precision leaves of
    the difference is only the rounding of these terms.
    """
    n_pre = F.shape[1]
    lead = np.any(A[:, n_pre:] != 0.0, axis=0)
    A2 = A[:, n_pre:][:, lead]
    ahead, rest = _twice_product(F[lead], X[:n_pre])
    gap, lost = _twice_product(
        np.hstack([A[:, :n_pre], A2, -B[:, n_pre:]]), np.vstack([X[:n_pre], ahead, X[n_pre:]]),
        -target,
    )
    return gap + (lost + A2 @ rest)


def _newton_step(
    A: np.ndarray, B: np.ndarray, G: np.ndarray, F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One Newton step on ``(A1 + A2 F) G = B1 + B2 F`` from an accurate pair ``(G, F)``.

    The rounding of a decomposition in scaled units is small in those units, and
    translating the rules back can enlarge it: between two variables whose only link
    is a coefficient of 1e-12, by as much as 1e12. The errors of this step are
    proportional to the terms of each equation and do not depend on the units of the
    variables, because neither the residual nor the pivots of the LU factors do. The
    residual is computed in twice the working precision (:func:`_violation`): with large
    coefficients that offset each other, the step would otherwise add more error than it
    removes.

    With ``M = [A1 + A2 F, -B2]`` the step solves ``M X + [0, A2] X G = -R`` for
    ``X = [dG; dF]``. The series ``X = sum W^k X0 G^k`` converges, since the roots of
    ``W`` are the inverses of the unstable roots, and doubling sums it.
    """
    n_pre = G.shape[0]
    if n_pre == 0:
        return G, F
    A2, B2 = A[:, n_pre:], B[:, n_pre:]
    lead = np.any(A2 != 0.0, axis=0)
    impact = np.hstack([A[:, :n_pre] + A2 @ F, -B2])
    with np.errstate(over="ignore", invalid="ignore"):
        residual = _violation(A, B, F, np.vstack([G, F]), B[:, :n_pre])
        try:
            solved = np.linalg.solve(impact, np.hstack([residual, A2[:, lead]]))
        except np.linalg.LinAlgError:
            return G, F
        first, effect = -solved[:, :n_pre], -solved[:, n_pre:]
        # Only the variables with a lead feed back into the step.
        step, ahead, back = first[n_pre:][lead], effect[n_pre:][lead], G
        for _ in range(40):
            more = ahead @ step @ back
            step = step + more
            if np.all(np.abs(more) <= 1e-3 * np.abs(step)):
                break
            ahead, back = ahead @ ahead, back @ back
        step = first + effect @ (step @ G)
    if not np.all(np.isfinite(step)):
        return G, F
    return G + step[:n_pre], F + step[n_pre:]


def _path_violation(
    A: np.ndarray, B: np.ndarray, G: np.ndarray, F: np.ndarray, rowscale: np.ndarray,
) -> float:
    """Largest violation of an equation in the first two periods after a move of one state.

    It is relative to the size of the variables in that period. With coefficients that offset
    each other, a rule that is right to ten digits can miss the second period by a percent,
    because what is left of the coefficients by then is much smaller than they are.
    """
    rule = np.vstack([G, F])
    states = np.hstack([np.eye(G.shape[0]), G])
    with np.errstate(over="ignore", invalid="ignore"):
        gap = np.abs(_violation(A, B, F, rule, B[:, :G.shape[0]]) @ states) / rowscale
        size = np.maximum(np.max(np.abs(states), axis=0), np.max(np.abs(rule @ states), axis=0))
        error = float(np.max(gap / np.where(size > 0.0, size, 1.0), initial=0.0))
    return error if np.isfinite(error) else float("inf")


def _response_rounding(G: np.ndarray, F: np.ndarray) -> float:
    """Relative rounding error of a response computed as ``x = G x`` period by period.

    The rounding of one period enters the next multiplied by the coefficients, while the
    response itself only feels what is left after they offset each other.
    """
    if G.size == 0:
        return 0.0
    rule = np.vstack([G, F])
    size = np.maximum(np.max(np.abs(G), axis=0), np.max(np.abs(rule @ G), axis=0))
    rounding = np.max(np.abs(rule) @ (np.abs(G) @ np.abs(G)), axis=0) * np.finfo(float).eps
    return float(np.max(rounding / np.where(size > 0.0, size, 1.0)))


def _stable_path_exists(Q2: np.ndarray, B: np.ndarray, C: np.ndarray, n_pre: int) -> bool:
    """Whether some stable path follows every shock (Sims 2002, section 4).

    ``Q2`` holds the left Schur vectors of the unstable roots. From rest, the unstable
    part of the system stays at zero when ``Q2' B2 y + Q2' C u = 0``, so the jumps ``y``
    must be able to offset what the shock ``u`` adds to it. The count of the roots does
    not say this: no jump offsets a shock to a process that is itself explosive.
    """
    left, size, _ = np.linalg.svd(Q2.conj().T @ B[:, n_pre:], full_matrices=False)
    offset = left[:, size > 1e-14 * np.linalg.norm(B)]
    added = Q2.conj().T @ C
    gap = added - offset @ (offset.conj().T @ added)
    return bool(np.all(np.linalg.norm(gap, axis=0) <= 1e-9 * np.linalg.norm(C, axis=0)))


_DYNARE_QZ_CRITERIUM = 1.0 + 1e-6


def _near_unit_hint(moduli: np.ndarray, div: float) -> str:
    """Advice when a root counted as unstable is a unit root up to rounding."""
    moduli = np.asarray(moduli, dtype=float)
    near = moduli[(moduli >= div) & (moduli < _DYNARE_QZ_CRITERIUM)]
    if near.size == 0:
        return ""
    return (
        f" {near.size} of the unstable eigenvalue(s) lie within 1e-6 of the unit circle "
        f"(modulus - 1 = {np.array2string(near - 1.0, precision=2)}). A repeated unit root is "
        f"computed with an error of about 1e-8. If the model has unit roots, pass "
        f"qz_criterium=1.000001, which is Dynare's default."
    )


class BlanchardKahnError(RuntimeError):
    """Raised by :func:`klein_solve` (in ``strict=True`` mode) when the
    Blanchard-Kahn condition fails.

    Carries the offending counts and eigenvalues so the caller can
    diagnose whether the model has too few unstable roots
    (indeterminacy) or too many (no stable solution).
    """

    def __init__(self, kind: str, n_unstable: int, n_fwd: int,
                 eigenvalues: np.ndarray, div: float | None = None):
        self.kind = kind
        self.n_unstable = n_unstable
        self.n_fwd = n_fwd
        self.eigenvalues = eigenvalues
        super().__init__(
            f"Blanchard-Kahn {kind}: {n_unstable} unstable generalised "
            f"eigenvalues vs {n_fwd} forward-looking variables. "
            f"|eigvals| sorted (first 8): "
            f"{np.array2string(np.abs(eigenvalues)[:8], precision=4)}."
            + (_near_unit_hint(np.abs(eigenvalues), div)
               if div is not None and n_unstable > n_fwd else "")
        )


class KleinResidualError(RuntimeError):
    """Raised by :func:`klein_solve` when the matrices it computed do not
    satisfy the model's own equilibrium conditions.

    The Blanchard-Kahn count can be satisfied and the QZ can still break down
    — LAPACK loses accuracy on an ill-conditioned pencil, and the reordered
    Schur form no longer spans the stable deflating subspace. What comes back
    then is not a solution: it is a matrix that does not solve the equations.
    Since it cannot be made right, it is not returned.

    Carries ``residual`` (the largest row-scaled violation), ``tol`` (the bar)
    and ``row`` (the worst offending equation index).
    """

    def __init__(self, residual: float, tol: float, row: int, quantity: str):
        self.residual = float(residual)
        self.tol = float(tol)
        self.row = int(row)
        self.quantity = quantity
        super().__init__(
            f"klein_solve: the solution it computed violates the model's own "
            f"equilibrium condition. The largest row-scaled residual of "
            f"{quantity} is {residual:.3e} at equation {row} (tolerance "
            f"{tol:g}), where the residual of each equation is divided by that "
            f"equation's own scale max|A row| + max|B row|. The Blanchard-Kahn "
            f"count was satisfied, so this is a numerical breakdown of the QZ "
            f"decomposition — typically an ill-conditioned pencil, e.g. a "
            f"variable whose units differ from the rest of the model by many "
            f"orders of magnitude. Rescale the offending variable or equation "
            f"and re-solve; a matrix that does not satisfy the equations is "
            f"not returned."
        )


def klein_solve(
    A: np.ndarray,
    B: np.ndarray,
    n_pre: int,
    C: Optional[np.ndarray] = None,
    *,
    strict: bool = False,
    div: float = 1.0 + 1e-8,
    qz_criterium: float | None = None,
) -> KleinSolution:
    """Solve A E_t z_{t+1} = B z_t + C u_t via QZ decomposition.

    Parameters
    ----------
    A, B : (n, n) ndarrays — coefficient matrices.
    n_pre : int — number of predetermined variables (states); the
        remaining ``n - n_pre`` rows are forward-looking.
    C : (n, n_u) ndarray, optional — shock loading.
    strict : bool, default False
        When True, raise :class:`BlanchardKahnError` on existence
        (n_unstable > n_fwd) or uniqueness (n_unstable < n_fwd, or
        Z22 rank-deficient) failures instead of returning zero
        matrices with ``eu`` flagged. Recommended for production
        callers; the default preserves the Sims/gensys-style
        soft-failure convention used by exploratory notebooks.
    div : float, default 1 + 1e-8
        Stability threshold: a generalised eigenvalue is stable when
        ``|beta| < div * |alpha|``. The default admits an exact unit root
        into the stable block, which is what makes random-walk and other
        I(1) specifications solvable (``gensys`` uses the same convention,
        as does Dynare's ``qz_criterium``); the returned ``G`` is then
        non-stationary and a ``RuntimeWarning`` says so. Dynare's own default
        is 1.000001. Pass ``div=1.0``
        for the strict pre-2.5.0 behaviour, which classified a unit root as
        unstable.
    qz_criterium : float, optional
        Alias for div (stability threshold). If provided, overrides div.

    Returns
    -------
    KleinSolution. Inspect ``eu`` to confirm existence/uniqueness:
        eu = (1, 1) ⇒ unique stable solution.
        eu = (1, 0) ⇒ exists but indeterminate (multiple solutions);
                      too few unstable roots, or a rank-deficient Z22.
        eu = (0, 0) ⇒ no stable solution: too many unstable roots, or a
                      shock to an explosive root that no jump can offset.

    Raises
    ------
    KleinResidualError
        When the computed matrices violate the equilibrium conditions by more
        than 1e-6 row-scaled, in both the closed-form and the Sylvester path,
        and rounding of large coefficients does not explain it.
        Raised regardless of ``strict``: this is a numerical breakdown, not a
        property of the model, and there is no honest soft answer to give.
    numpy.linalg.LinAlgError
        When the pencil (A, B) is singular — some generalised eigenvalue pair
        has both alpha and beta vanishing, so a variable is restricted by no
        equation and the stable/unstable split is undefined.
    BlanchardKahnError
        Under ``strict=True``, when ``eu != (1, 1)``.
    """
    if qz_criterium is not None:
        div = float(qz_criterium)

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.zeros((A.shape[0], 0)) if C is None else np.asarray(C, dtype=float)

    # Units a few hundred apart are enough for LAPACK to refuse the reordering, or
    # to accept it at a loss of several digits, so the pencil is decomposed in
    # comparable units. The matrices cannot say whether a tiny coefficient is the
    # rounding of a zero or belongs to a variable in enormous units. The first
    # reading ignores it; the second gives it the same weight as the others, and is
    # tried when the first does not end in a unique solution, correct to rounding.
    found: list[tuple[KleinSolution, list[str], float]] = []
    refused: Exception | None = None
    for reading in (_largest_coefficient_scales(A, B), None):
        scales = reading or _equilibration(A, B, ratio=1.0)
        balanced = scales[0] is None
        try:
            found.append(_solve_in_units(A, B, C, n_pre, scales, strict=strict, div=div))
        except BlanchardKahnError as exc:
            refused = refused if isinstance(refused, BlanchardKahnError) else exc
            settled = balanced
        except (np.linalg.LinAlgError, KleinResidualError) as exc:
            refused, settled = refused or exc, False
        else:
            latest, _, unsettled = found[-1]
            settled = unsettled == 0.0 and (balanced or latest.eu == (1, 1))
        if settled:
            break
    if not found:
        assert refused is not None
        raise refused
    solution, messages, _ = min(found, key=lambda item: (item[0].eu != (1, 1), item[2]))
    for message in messages:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return solution


def _solve_in_units(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, n_pre: int,
    scales: tuple[np.ndarray | None, np.ndarray | None], *, strict: bool, div: float,
) -> tuple[KleinSolution, list[str], float]:
    """Solution with the pencil decomposed as ``rows * (A, B) * cols``, and its warnings.

    The last value is the residual of a rule that is not the rounding of the terms of each
    equation, and zero when it is. Other units may then give a smaller one.
    """
    messages: list[str] = []
    unsettled = 0.0
    n, n_u = C.shape
    n_fwd = n - n_pre
    rows, cols = scales
    if rows is not None and cols is not None:
        # The size of an equation has no meaning; the units of the variables do, and the
        # rules are translated back to them at the end. The scales are powers of two, so
        # neither translation rounds anything.
        A, B, C = rows[:, None] * A * cols, rows[:, None] * B * cols, rows[:, None] * C

    # Generalised Schur (QZ): A = Q S Z',  B = Q T Z'
    # We want stable eigenvalues at the top-left. The predicate handed to
    # ordqz here and the one `_select_stable` counts with below are the same
    # expression with the same `div`, on purpose.
    S, T, alpha, beta, Q, Z = ordqz_sorted(
        A, B, lambda a, b: abs(b) < div * abs(a),  # stable first
    )

    # A diagonal block vanishing in both Schur factors means the pencil is
    # singular: some variable is restricted by no equation at all, every value
    # of it solves the model, and F = 0 is not "the" answer — it is one of
    # infinitely many.
    _check_regular(S, T, where="klein_solve")

    # Diagnostics
    with np.errstate(divide="ignore", invalid="ignore"):
        eigvals = np.where(alpha != 0, beta / alpha, np.inf)
    eigvals_sorted = np.sort(np.abs(eigvals))
    stable_mask = _select_stable(alpha, beta, div)
    n_stable = int(np.sum(stable_mask))
    n_unstable = n - n_stable
    if not bool(np.all(stable_mask[:n_stable])):
        raise np.linalg.LinAlgError(
            "klein_solve: the QZ reordering did not put the stable generalised "
            f"eigenvalues first — {n_stable} of {n} are stable under "
            f"|beta| < {div!r}*|alpha|, but they are not the leading diagonal "
            "entries. Partitioning Z into stable/unstable blocks would take "
            "the wrong columns, so the solve is refused rather than answered "
            "from the wrong subspace." + _near_unit_hint(eigvals_sorted, div)
        )

    eu = [0, 0]
    # Blanchard-Kahn: number of unstable eigenvalues must equal n_fwd.
    #   n_unstable < n_fwd -> too few unstable roots: stable solutions exist,
    #                         but a continuum of them (indeterminacy) -> (1, 0)
    #   n_unstable > n_fwd -> no stable solution at all                -> (0, 0)
    # Before 2.5.0 both collapsed to (0, 0), contradicting this function's own
    # docstring and telling a user with an indeterminate model that their model
    # has no solution — the opposite diagnosis, and the opposite remedy.
    if n_unstable == n_fwd:
        eu[0] = 1
        # Partition Z (column-wise transformations of [x; y]):
        # Z = [[Z11, Z12], [Z21, Z22]]
        Z11 = Z[:n_pre, :n_pre]
        Z21 = Z[n_pre:, :n_pre]
        Z22 = Z[n_pre:, n_pre:]
        S11 = S[:n_pre, :n_pre]
        T11 = T[:n_pre, :n_pre]
        # Uniqueness: Z22 invertible. Z is unitary, so its blocks are judged on the
        # scale of one: relative to its own size, a 1 by 1 block is never singular.
        # The rounding of the decomposition reaches some 1e-15.
        if Z22.size > 0:
            sv = np.linalg.svd(Z22, compute_uv=False)
            tol = 1e-13
            z22_rank = int(np.sum(sv > tol))
        else:
            z22_rank = 0
        if z22_rank == n_fwd:
            eu[1] = 1
            # Policy function
            try:
                Z11_inv = np.linalg.inv(Z11)
            except np.linalg.LinAlgError:
                Z11_inv = np.linalg.pinv(Z11)
            try:
                S11_inv = np.linalg.inv(S11)
            except np.linalg.LinAlgError:
                S11_inv = np.linalg.pinv(S11)
            G = Z11 @ S11_inv @ T11 @ Z11_inv
            G = G.real
            # Policy function. The stable subspace is spanned by the
            # first n_pre columns of Z, so a point on it is x_t = Z11 s,
            # y_t = Z21 s, giving y_t = Z21 inv(Z11) x_t. This is the
            # partner of the G formula two lines up (both read the
            # solution off the same Z11-parameterised subspace); the
            # -inv(Z22) Z21 form used before 1.2.0 belongs to a
            # different partition convention and does not satisfy the
            # model's own equilibrium condition — see
            # tests/test_dsge/test_klein_analytic.py.
            F = (Z21 @ Z11_inv).real
            decomposed = G, F
            G, F = _newton_step(A, B, G, F)

            # Verify the PAIR (G, F) against the condition every solution
            # must satisfy, collecting the x_t terms of A E_t z_{t+1} = B z_t
            # after substituting y_t = F x_t and x_{t+1} = G x_t:
            #
            #   (A1 + A2 F) G = B1 + B2 F            (residual r)
            #
            # A1/A2 split A by *column* (variable), and all n rows
            # (equations) enter: there is no general correspondence
            # between "the last n_fwd rows" and "the control equations",
            # so the row-subset check used before 1.2.0 could pass an F
            # that solves nothing. If the residual is too large — the
            # degenerate case where the QZ stable block does not cleanly
            # align with the predetermined subspace, as in SW07's many
            # static-control rows — recover F from the Sylvester
            # equation instead.
            #
            # Each equation's residual is divided by that equation's OWN
            # scale, max|A row| + max|B row|. Before 2.5.0 the bar was
            # scaled by the largest entry anywhere in A or B, which is not
            # a property of the violated equation at all: on a pencil with
            # a 1e9 entry it let a violation worth 33% of its own row's
            # scale pass as "0.5 < 1500". G itself was never checked.
            #
            # A rule whose coefficients are large and offset each other leaves
            # a residual however exact it is, because it is rounded to working
            # precision. A residual that is only the rounding of the terms of
            # the equation says nothing about the rule (`_response_rounding` says
            # when that rounding matters).
            A1 = A[:, :n_pre]
            A2 = A[:, n_pre:]
            B1 = B[:, :n_pre]
            B2 = B[:, n_pre:]
            rowscale = np.abs(A).max(axis=1) + np.abs(B).max(axis=1)
            rowscale = np.where(rowscale > 0.0, rowscale, 1.0)[:, None]

            def _scaled(r: np.ndarray) -> tuple[float, int]:
                """(worst row-scaled |entry|, the row it sits in)."""
                if r.size == 0:
                    return 0.0, 0
                scaled = np.abs(r) / rowscale
                flat = int(np.argmax(scaled))
                return float(scaled.flat[flat]), flat // r.shape[1]

            def _state_resid(F_: np.ndarray) -> tuple[float, int]:
                if n_pre == 0:
                    return 0.0, 0
                return _scaled((A1 + A2 @ F_) @ G - B1 - B2 @ F_)

            def _rounding(
                F_: np.ndarray, X: np.ndarray, target: np.ndarray, gap: np.ndarray, unit: np.ndarray,
            ) -> tuple[bool, bool]:
                """Whether ``gap = (A1 + A2 F) X1 - B2 X2 - target`` is rounding of its terms.

                The second answer compares it with the ``unit`` of the equation where the terms
                are themselves rounding, in place of a zero. The rule is then right as well.
                """
                terms = (np.abs(A1) + np.abs(A2) @ np.abs(F_)) @ np.abs(X[:n_pre])
                terms += np.abs(B2) @ np.abs(X[n_pre:]) + np.abs(target)
                gap = np.abs(gap)
                return (bool(np.all(gap <= 1e-13 * terms)),
                        bool(np.all(gap <= 1e-13 * np.maximum(terms, unit))))

            residual, worst_row = _state_resid(F)
            worst_what = "(A1 + A2 F) G - B1 - B2 F"
            doubt = unsettled = 0.0
            if residual > _RESID_ROUNDING:
                # More steps help, unless the coefficients are so large that the rounding
                # of a step exceeds what it corrects.
                rules = [decomposed, (G, F)]
                for _ in range(3):
                    rules.append(_newton_step(A, B, *rules[-1]))
                verdicts = [_rounding(F_, np.vstack([G_, F_]), B1, (A1 + A2 @ F_) @ G_ - B1 - B2 @ F_,
                                      rowscale) for G_, F_ in rules]
                # With such coefficients the violation over two periods can itself be rounding,
                # and its order chance. It decides between rules that hold to rounding.
                errors = [(not right, _path_violation(A, B, *rule, rowscale))
                          for rule, (_, right) in zip(rules, verdicts)]
                best = errors.index(min(errors))
                G, F = rules[best]
                residual, worst_row = _state_resid(F)
                if residual > _RESID_ROUNDING:
                    exact, right = verdicts[best]
                    unsettled, doubt = 0.0 if exact else residual, 0.0 if right else residual
            if doubt > _RESID_FALLBACK and n_fwd > 0 and n_pre > 0:
                F_syl = _solve_F_sylvester(A, B, G, n_pre=n_pre)
                resid_syl, row_syl = _state_resid(F_syl)
                # lstsq happily returns a least-squares fit to an
                # inconsistent system, so take the fallback only when it
                # actually improves matters — and check it either way.
                if resid_syl < residual:
                    F, residual, worst_row = F_syl, resid_syl, row_syl
                    doubt = unsettled = resid_syl

            # Shock loadings. Collecting the u_t terms of the same
            # substitution (E_t y_{t+1} = F(G x_t + N u_t), so u_{t+1}
            # drops out under E_t):
            #
            #   (A1 + A2 F) N - B2 L = C
            #
            # which is n equations in the n unknowns [N; L] per shock —
            # exactly determined, and correct whether the shock enters
            # through a state transition (N), contemporaneously through
            # a control equation (L), or both. The pre-1.2.0 expressions
            # returned L = 0 for the contemporaneous case.
            if n_u > 0:
                M_shock = np.hstack([A1 + A2 @ F, -B2])

                def _loadings(rhs: np.ndarray) -> np.ndarray:
                    try:
                        return np.linalg.solve(M_shock, rhs)
                    except np.linalg.LinAlgError:
                        # Singular impact system (redundant equations): the
                        # least-squares solution is the informative answer.
                        return np.linalg.lstsq(M_shock, rhs, rcond=None)[0]

                # ...and it is only informative if it solves the system,
                # which lstsq does not promise. Check it too.
                # Each innovation is measured by its largest effect on an equation.
                impact = (np.abs(C) / rowscale).max(axis=0)
                impact = np.where(impact > 0.0, impact, 1.0)

                NL = _loadings(C)
                r_shock, row_shock = _scaled((M_shock @ NL - C) / impact)
                doubt_shock = 0.0
                if r_shock > _RESID_ROUNDING:
                    gap = _violation(A, B, F, NL, C)
                    for _ in range(3):
                        better = NL - _loadings(gap)
                        gap_better = _violation(A, B, F, better, C)
                        if not _scaled(gap_better / impact)[0] < _scaled(gap / impact)[0]:
                            break
                        NL, gap = better, gap_better
                    r_shock, row_shock = _scaled((M_shock @ NL - C) / impact)
                    if r_shock > _RESID_ROUNDING:
                        exact, right = _rounding(F, NL, C, M_shock @ NL - C, rowscale * impact)
                        unsettled = max(unsettled, 0.0 if exact else r_shock)
                        doubt_shock = 0.0 if right else r_shock
                N, L = NL[:n_pre], NL[n_pre:]
                residual = max(residual, r_shock)
                if doubt_shock > doubt:
                    doubt, worst_row = doubt_shock, row_shock
                    worst_what = "(A1 + A2 F) N - B2 L - C"
            else:
                N = np.zeros((n_pre, 0))
                L = np.zeros((n_fwd, 0))

            if doubt > _RESID_REFUSE:
                raise KleinResidualError(
                    doubt, _RESID_REFUSE, worst_row, worst_what,
                )
            if doubt > _RESID_WARN:
                messages.append(
                    f"klein_solve: the returned solution satisfies the model's "
                    f"own equilibrium condition {worst_what} = 0 only to a "
                    f"row-scaled residual of {doubt:.3e}, at equation "
                    f"{worst_row} — far above the ~1e-15 a well-conditioned "
                    f"pencil achieves. The decision rules are probably "
                    f"accurate to only a few digits. Check the scaling of the "
                    f"model's variables and equations.",
                )
            rounding = _response_rounding(G, F)
            if rounding > _ROUNDING_WARN:
                messages.append(
                    f"klein_solve: some decision rules have very large coefficients that offset "
                    f"each other, so responses, simulations and moments carry a relative rounding "
                    f"error of about {rounding:.0e}. This happens when two states always move "
                    f"together, such as a stock and its value. Write the model with only one of "
                    f"them.",
                )
            if cols is not None:
                G, N = cols[:n_pre, None] * G / cols[:n_pre], cols[:n_pre, None] * N
                F, L = cols[n_pre:, None] * F / cols[:n_pre], cols[n_pre:, None] * L

            # An admitted unit root means G is not stationary: unconditional
            # moments do not exist and any variance decomposition computed
            # from this G is meaningless. Say so. The computed modulus of an
            # exact unit root can fall below one, hence the band.
            n_unit = int(np.sum((eigvals_sorted >= 1.0 - UNIT_ROOT_TOL)
                                & (eigvals_sorted < div)))
            if n_unit:
                messages.append(
                    f"klein_solve: {n_unit} generalised eigenvalue(s) lie in "
                    f"[1 - {UNIT_ROOT_TOL:g}, div={div!r}) and were admitted to "
                    f"the stable block, so the returned state transition G has a "
                    f"root on or outside the unit circle, up to rounding. The "
                    f"solution is a valid "
                    f"non-explosive rational-expectations path, but the model "
                    f"is NOT stationary: unconditional moments, the "
                    f"unconditional variance decomposition and the Lyapunov "
                    f"variance do not exist for it. Pass div=1.0 to refuse "
                    f"such models instead.",
                )
        else:
            # Z22 rank-deficient: the count is right but the stable subspace is not a
            # graph over the states, so the solution is not unique. Whether there is one
            # at all depends on the shocks: with an explosive process among them no jump
            # keeps the model on a stable path.
            eu[0] = int(_stable_path_exists(Q[:, n_stable:], B, C, n_pre))
            residual = 0.0
            G = np.zeros((n_pre, n_pre))
            F = np.zeros((n_fwd, n_pre))
            N = np.zeros((n_pre, n_u))
            L = np.zeros((n_fwd, n_u))
    else:
        # Too FEW unstable roots is indeterminacy — stable solutions exist,
        # there is simply a continuum of them — unless a shock reaches an
        # explosive root that no jump offsets. Too many is genuine non-existence.
        eu[0] = int(n_unstable < n_fwd and _stable_path_exists(Q[:, n_stable:], B, C, n_pre))
        residual = 0.0
        G = np.zeros((n_pre, n_pre))
        F = np.zeros((n_fwd, n_pre))
        N = np.zeros((n_pre, n_u))
        L = np.zeros((n_fwd, n_u))

    if strict and tuple(eu) != (1, 1):
        if n_unstable > n_fwd:
            kind = "no stable solution"
        elif not eu[0]:
            kind = "no stable solution (a shock reaches an explosive root that no jump offsets)"
        elif n_unstable < n_fwd:
            kind = "indeterminacy"
        else:
            kind = "indeterminacy (Z22 rank-deficient)"
        raise BlanchardKahnError(kind, n_unstable, n_fwd, eigvals_sorted, div)

    return KleinSolution(
        G=G, F=F, N=N, L=L,
        eu=tuple(eu),
        eigenvalues=eigvals_sorted,
        residual=float(residual),
        div=float(div),
    ), messages, unsettled


__all__ = [
    "klein_solve", "KleinSolution", "BlanchardKahnError", "KleinResidualError",
]
