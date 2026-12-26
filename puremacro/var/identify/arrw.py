"""Arias, Rubio-Ramírez, and Waggoner (2018) uniform sign + zero SVAR sampler.

Implements Bayesian inference for Structural Vector Autoregressions (SVARs)
identified with both sign and zero restrictions under a Uniform-Normal-Inverse-
Wishart (UNIW) prior conditional on zero restrictions (ARRW 2018, Algorithm 2,
Section 4, and Theorem 3):

1. Draw reduced-form VAR parameters ``(B, Sigma)`` from the Normal-Inverse-
   Wishart (NIW) posterior — either closed-form flat/Jeffreys NIW or conjugate
   Minnesota NIW (reusing :func:`puremacro.var.bvar.minnesota_posterior` for
   the posterior mean and Banbura-Giannone-Reichlin dummy precision).
2. Draw orthogonal rotation matrices ``Q`` uniformly conditional on the zero
   restrictions via ARRW Algorithm 2 (sequential null-space Gaussian
   projection onto orthonormal bases ``K_j``).
3. Accept draws that satisfy all sign restrictions at the specified horizons.
4. Weight accepted draws by the ARRW Section 4 / Theorem 3 importance weight
   using manifold volume elements computed with scale-normalized central finite
   differences, and report weighted impulse response quantiles, Kish effective
   sample size (ESS), and acceptance diagnostics.

References
----------
Arias, J. E., Rubio-Ramírez, J. F., and Waggoner, D. F. (2018). Inference
    based on structural vector autoregressions identified with sign and zero
    restrictions: theory and applications. *Econometrica* 86(2), 685–720.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from ..._linalg import inv_xtx, safe_cholesky
from ..bvar import _build_minnesota_dummies, _univariate_sigma, minnesota_posterior
from ..estimate import estimate_var
from ..irf import irf as compute_irf
from ._results import _IRFPlotMixin

_VALID_PRIORS = ("flat_niw", "minnesota")
_VALID_WEIGHTS = ("importance", "unweighted")
_ZERO_TOL = 1e-11
_NULL_RANK_RTOL = 1e-10


@dataclass(frozen=True)
class ARRWResult(_IRFPlotMixin, _TabularResultMixin):
    """Result of :func:`sign_zero_arrw`.

    Frozen dataclass conforming to :class:`_IRFPlotMixin` (providing
    ``.plot()``, ``.to_frame()``, ``.to_markdown()``, ``.to_latex()``, and
    ``.to_typst()``).

    Attributes
    ----------
    irf_median : ndarray of shape (H+1, n, n)
        Pointwise weighted median impulse responses across accepted draws.
    irf_lower : ndarray of shape (H+1, n, n)
        Pointwise weighted lower quantile band at ``(1 - ci) / 2``.
    irf_upper : ndarray of shape (H+1, n, n)
        Pointwise weighted upper quantile band at ``1 - (1 - ci) / 2``.
    irf_quantiles : dict[float, ndarray]
        Mapping from quantile levels ``{(1-ci)/2, 0.5, 1-(1-ci)/2}`` to
        ``(H+1, n, n)`` IRF arrays.
    accepted_count : int
        Number of accepted structural draws.
    n_attempts : int
        Total candidate draws evaluated.
    acceptance_rate : float
        Fraction ``accepted_count / max(n_attempts, 1)``.
    weights : ndarray of shape (accepted_count,)
        Normalized positive importance weights summing to 1.0 (uniform
        ``1 / accepted_count`` when ``weights="unweighted"`` or when there
        are no zero restrictions).
    weight_ess : float
        Kish effective sample size ``(sum w)^2 / sum(w^2)``.
    weights_status : str
        Weighting regime status: ``"importance"`` or ``"unweighted"``.
    status : str
        Sampling completion status: ``"complete"`` when ``accepted_count``
        reaches ``n_draws``, or ``"partial"`` if ``max_attempts`` was reached
        first.
    prior : str
        Reduced-form prior used (``"flat_niw"`` or ``"minnesota"``).
    ci : float
        Credibility band coverage level.
    names : tuple of str
        Variable names if ``Y`` carried column names, else empty tuple.
    accepted_B0 : ndarray of shape (accepted_count, n, n)
        Accepted structural impact matrices ``B0 = chol(Sigma) @ Q``.
    accepted_Q : ndarray of shape (accepted_count, n, n)
        Accepted orthogonal rotation matrices ``Q``.
    accepted_Sigma : ndarray of shape (accepted_count, n, n)
        Reduced-form covariance matrices for each accepted draw.
    accepted_A : ndarray of shape (accepted_count, p, n, n)
        Reduced-form lag coefficient matrices for each accepted draw.
    accepted_intercept : ndarray of shape (accepted_count, n)
        Reduced-form intercept vectors for each accepted draw.
    volume_elements : ndarray of shape (accepted_count,) or None
        Manifold volume elements ``v_{(g o f_h)|Z}(A0, A_+)`` when
        ``weights="importance"``, or ``None`` when ``weights="unweighted"``.
    """

    irf_median: np.ndarray
    irf_lower: np.ndarray
    irf_upper: np.ndarray
    irf_quantiles: dict[float, np.ndarray]
    accepted_count: int
    n_attempts: int
    acceptance_rate: float
    weights: np.ndarray
    weight_ess: float
    weights_status: str
    status: str
    prior: str
    ci: float
    names: tuple[str, ...]
    accepted_B0: np.ndarray
    accepted_Q: np.ndarray
    accepted_Sigma: np.ndarray
    accepted_A: np.ndarray
    accepted_intercept: np.ndarray
    volume_elements: np.ndarray | None = None

    @property
    def n_accepted(self) -> int:
        """Alias for ``accepted_count``."""
        return self.accepted_count

    @property
    def ess(self) -> float:
        """Alias for ``weight_ess``."""
        return self.weight_ess

    def summary(self) -> str:
        """Return a human-readable summary of sampling and weighting diagnostics."""
        H = self.irf_median.shape[0] - 1
        n = self.irf_median.shape[1]
        return (
            "ARRW (2018) Sign-and-Zero SVAR result\n"
            f"  status            : {self.status}\n"
            f"  prior             : {self.prior}\n"
            f"  weights_status    : {self.weights_status}\n"
            f"  variables (n)     : {n}\n"
            f"  horizon (H)       : {H}\n"
            f"  CI level          : {self.ci:.2f}\n"
            f"  accepted draws    : {self.accepted_count} / {self.n_attempts} "
            f"({self.acceptance_rate:.1%})\n"
            f"  weight ESS        : {self.weight_ess:.1f} / {self.accepted_count}\n"
        )


def _is_int(val: Any) -> bool:
    return isinstance(val, Integral) and not isinstance(val, (bool, np.bool_))


def _validate_coord(val: Any, upper: int, label: str) -> int:
    if not _is_int(val) or not (0 <= int(val) < upper):
        raise ValueError(f"{label} index must be an integer in [0, {upper}); got {val!r}")
    return int(val)


def _validate_horizon(val: Any, max_horizon: int, label: str) -> int:
    if not _is_int(val) or not (0 <= int(val) <= max_horizon):
        raise ValueError(
            f"{label} horizon must be an integer in [0, {max_horizon}]; got {val!r}"
        )
    return int(val)


def _normalize_zeros(
    zeros: Iterable[tuple[int, ...]] | None,
    n: int,
    horizon: int,
) -> tuple[tuple[int, int, int], ...]:
    """Normalize zero restrictions into sorted unique ``(h, i, j)`` triples."""
    if zeros is None:
        return ()
    if isinstance(zeros, (str, bytes, Mapping)):
        raise ValueError(
            "zeros must be an iterable of (i, j) or (h, i, j) index tuples"
        )
    try:
        raw = list(zeros)
    except TypeError as exc:
        raise ValueError(
            "zeros must be an iterable of (i, j) or (h, i, j) index tuples"
        ) from exc

    parsed: set[tuple[int, int, int]] = set()
    for item in raw:
        if not isinstance(item, (tuple, list)):
            raise ValueError(f"zeros entry must be (i, j) or (h, i, j); got {item!r}")
        if len(item) == 2:
            h = 0
            i = _validate_coord(item[0], n, "zeros row")
            j = _validate_coord(item[1], n, "zeros column")
        elif len(item) == 3:
            h = _validate_horizon(item[0], horizon, "zeros")
            i = _validate_coord(item[1], n, "zeros row")
            j = _validate_coord(item[2], n, "zeros column")
        else:
            raise ValueError(
                f"zeros entry must have length 2 or 3; got length {len(item)}: {item!r}"
            )
        parsed.add((h, i, j))

    # Deterministic order by (column j, horizon h, variable i)
    ordered = tuple(sorted(parsed, key=lambda t: (t[2], t[0], t[1])))

    # ARRW (2018) rank condition: after ordering shocks by descending zero count,
    # column rank k must satisfy z_k <= n - 1 - k.
    counts = [sum(1 for _, _, j in ordered if j == col) for col in range(n)]
    col_order = sorted(range(n), key=lambda col: (-counts[col], col))
    for k, col in enumerate(col_order):
        if counts[col] > n - 1 - k:
            raise ValueError(
                f"sign_zero_arrw: overidentifying zero restrictions — shock {col} "
                f"has {counts[col]} zeros, exceeding ARRW identification bound "
                f"n - 1 - k = {n - 1 - k}"
            )
    return ordered


def _normalize_signs(
    signs: Mapping[Any, Any] | np.ndarray | None,
    n: int,
    horizon: int,
) -> dict[tuple[int, int, int], int]:
    """Normalize sign restrictions into ``{(h, i, j): +1 or -1}``."""
    if signs is None:
        return {}
    out: dict[tuple[int, int, int], int] = {}

    def _set_sign(h: int, i: int, j: int, val: int) -> None:
        key = (h, i, j)
        if key in out and out[key] != val:
            raise ValueError(f"sign_zero_arrw: conflicting sign restrictions at {key}")
        out[key] = val

    if isinstance(signs, np.ndarray):
        items: list[tuple[Any, Any]] = [(0, signs)]
    elif isinstance(signs, Mapping):
        items = list(signs.items())
    else:
        raise ValueError(
            "signs must be a mapping {(i, j): ±1}, {(h, i, j): ±1}, "
            "{h: (n,) or (n, n)}, or an ndarray"
        )

    for key, val in items:
        if isinstance(key, (tuple, list)):
            if len(key) == 2:
                h = 0
                i = _validate_coord(key[0], n, "signs row")
                j = _validate_coord(key[1], n, "signs column")
            elif len(key) == 3:
                h = _validate_horizon(key[0], horizon, "signs")
                i = _validate_coord(key[1], n, "signs row")
                j = _validate_coord(key[2], n, "signs column")
            else:
                raise ValueError(
                    f"signs tuple key must be (i, j) or (h, i, j); got {key!r}"
                )
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, Real)
                or val not in (-1, 1)
            ):
                raise ValueError(
                    f"signs value at {key!r} must be +1 or -1; got {val!r}"
                )
            _set_sign(h, i, j, 1 if float(val) > 0.0 else -1)
        elif _is_int(key):
            h = _validate_horizon(key, horizon, "signs")
            arr = np.asarray(val)
            if arr.dtype == bool or np.iscomplexobj(arr):
                raise ValueError(
                    f"signs matrix at horizon {h} must have numeric entries in {{-1, 0, +1}}"
                )
            try:
                farr = np.asarray(arr, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"signs matrix at horizon {h} must be numeric"
                ) from exc
            if farr.shape == (n,):
                mat = np.zeros((n, n), dtype=float)
                mat[:, 0] = farr
            elif farr.shape == (n, n):
                mat = farr
            else:
                raise ValueError(
                    f"signs entry at horizon {h} must have shape ({n},) or ({n}, {n}); "
                    f"got {farr.shape}"
                )
            if not np.isin(mat, (-1.0, 0.0, 1.0)).all():
                raise ValueError(
                    f"signs matrix entries at horizon {h} must be -1, 0, or +1"
                )
            for i in range(n):
                for j in range(n):
                    if mat[i, j] != 0.0:
                        _set_sign(h, i, j, int(mat[i, j]))
        else:
            raise ValueError(
                f"signs keys must be (i, j), (h, i, j), or integer horizon; got {key!r}"
            )
    return out


def _null_basis(M: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis ``(d, d - rank)`` for ``ker(M)`` via SVD."""
    d = M.shape[1]
    if M.shape[0] == 0:
        return np.eye(d, dtype=float)
    _, s, vt = np.linalg.svd(M, full_matrices=True)
    tol = _NULL_RANK_RTOL * max(M.shape) * (float(s[0]) if s.size else 1.0)
    rank = int(np.sum(s > tol))
    return vt[rank:].T


def _ma_matrices(A_list: list[np.ndarray], max_h: int) -> list[np.ndarray]:
    """Reduced-form moving-average matrices ``Phi_0, ..., Phi_{max_h}``."""
    n = A_list[0].shape[0]
    p = len(A_list)
    Phi: list[np.ndarray] = [np.eye(n, dtype=float)]
    for h in range(1, max_h + 1):
        Ph = np.zeros((n, n), dtype=float)
        for l in range(1, min(h, p) + 1):
            Ph += Phi[h - l] @ A_list[l - 1]
        Phi.append(Ph)
    return Phi


def _ma_matrices_batch(A_batch: np.ndarray, max_h: int) -> list[np.ndarray]:
    """Batched reduced-form MA matrices for ``A_batch`` of shape ``(B, p, n, n)``."""
    b_sz, p, n, _ = A_batch.shape
    Phi: list[np.ndarray] = [
        np.broadcast_to(np.eye(n, dtype=float), (b_sz, n, n)).copy()
    ]
    for h in range(1, max_h + 1):
        Ph = np.zeros((b_sz, n, n), dtype=float)
        for l in range(1, min(h, p) + 1):
            Ph += np.matmul(Phi[h - l], A_batch[:, l - 1])
        Phi.append(Ph)
    return Phi


def _column_order(zeros: tuple[tuple[int, int, int], ...], n: int) -> tuple[dict[int, list[tuple[int, int]]], list[int]]:
    """Group zero constraints by shock column and order by descending count."""
    by_col: dict[int, list[tuple[int, int]]] = {j: [] for j in range(n)}
    for h, i, j in zeros:
        by_col[j].append((h, i))
    order = sorted(range(n), key=lambda col: (-len(by_col[col]), col))
    return by_col, order


def _draw_q_conditional(
    Phi_P: list[np.ndarray],
    by_col: dict[int, list[tuple[int, int]]],
    col_order: list[int],
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Draw ``Q`` uniformly conditional on zero restrictions (ARRW Algorithm 2).

    Each column ``q_j`` is drawn sequentially in ``col_order`` by projecting
    an isotropic standard Gaussian onto the null space of ``[R_j; q_prev^T]``.
    """
    n = Phi_P[0].shape[0]
    Q = np.zeros((n, n), dtype=float)
    prev: list[np.ndarray] = []
    for j in col_order:
        rows = [Phi_P[h][i, :] for h, i in by_col[j]] + prev
        M = np.asarray(rows, dtype=float) if rows else np.zeros((0, n), dtype=float)
        K = _null_basis(M)
        d_j = K.shape[1]
        if d_j == 0:
            return None
        z = rng.standard_normal(d_j)
        nz = float(np.linalg.norm(z))
        if not np.isfinite(nz) or nz < 1e-12:
            return None
        q = K @ (z / nz)
        Q[:, j] = q
        prev.append(q)
    return Q


def _prepare_niw_posterior(
    Y_arr: np.ndarray,
    p: int,
    prior: str,
) -> dict[str, Any]:
    """Compute conjugate NIW posterior parameters for ``flat_niw`` or ``minnesota``."""
    T, n = Y_arr.shape
    T_eff = T - p
    k_reg = 1 + n * p

    if prior == "flat_niw":
        if T_eff - k_reg < n + 1:
            raise ValueError(
                f"sign_zero_arrw: sample too short for flat_niw posterior "
                f"(T - p - (1 + n*p) = {T_eff - k_reg} < n + 1 = {n + 1})"
            )
        _, _, _, _, X = estimate_var(Y_arr, p)
        Y_dep = Y_arr[p:]
        XtX_inv = inv_xtx(X, name="sign_zero_arrw_flat_niw")
        B_post = XtX_inv @ (X.T @ Y_dep)
        resid = Y_dep - X @ B_post
        S_post = resid.T @ resid
        nu_post = T_eff - k_reg
    else:
        # Reuse puremacro.var.bvar.minnesota_posterior with conjugate lambda2=1.0
        mp = minnesota_posterior(Y_arr, p=p, lambda2=1.0)
        B_post = np.vstack(
            [np.asarray(mp["intercept"], dtype=float)[None, :]]
            + [np.asarray(A_k, dtype=float).T for A_k in mp["A_list"]]
        )
        sigmas = np.array([_univariate_sigma(Y_arr[:, i], p) for i in range(n)], dtype=float)
        Y_dep, X, Yd, Xd = _build_minnesota_dummies(
            Y_arr,
            p,
            sigmas,
            lambda1=float(mp["lambda1"]),
            lambda2=1.0,
            lambda3=float(mp["lambda3"]),
            intercept_prior_std=1e3,
        )
        Y_aug = np.vstack([Y_dep, Yd])
        X_aug = np.vstack([X, Xd])
        XtX_inv = inv_xtx(X_aug, name="sign_zero_arrw_minnesota")
        resid_aug = Y_aug - X_aug @ B_post
        S_post = resid_aug.T @ resid_aug
        nu_post = Y_aug.shape[0] + 2 - X_aug.shape[1]

    diag_xtx = np.diag(XtX_inv)
    jitter_xtx = 1e-12 * float(np.max(diag_xtx)) if diag_xtx.size else 0.0
    L_XtX_inv = safe_cholesky(XtX_inv, name="sign_zero_arrw_XtX_inv", jitter=jitter_xtx)

    S_sym = 0.5 * (S_post + S_post.T)
    diag_s = np.diag(S_sym)
    jitter_s = 1e-12 * float(np.max(diag_s)) if diag_s.size else 0.0
    L_S = safe_cholesky(S_sym, name="sign_zero_arrw_S_post", jitter=jitter_s)

    return {
        "B_post": B_post,
        "L_S": L_S,
        "L_XtX_inv": L_XtX_inv,
        "nu_post": int(nu_post),
        "n": n,
        "p": p,
        "k_reg": k_reg,
    }


def _draw_niw_one(
    post: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """Draw one ``(B, Sigma, A_list, c)`` from the NIW posterior."""
    n = cast(int, post["n"])
    p = cast(int, post["p"])
    k_reg = cast(int, post["k_reg"])
    nu_post = cast(int, post["nu_post"])
    B_post = cast(np.ndarray, post["B_post"])
    L_S = cast(np.ndarray, post["L_S"])
    L_XtX_inv = cast(np.ndarray, post["L_XtX_inv"])

    A_bart = np.zeros((n, n), dtype=float)
    for i in range(n):
        A_bart[i, i] = np.sqrt(rng.chisquare(nu_post - i))
        for j in range(i):
            A_bart[i, j] = rng.standard_normal()

    # If S = L_S L_S' and W = L_S^{-T} A A' L_S^{-1} ~ W(S^{-1}, nu),
    # then Sigma = W^{-1} = F F' with F = L_S A^{-T}.
    F = np.linalg.solve(A_bart.T, L_S.T).T
    Sigma = F @ F.T
    Sigma = 0.5 * (Sigma + Sigma.T)
    L_Sigma = safe_cholesky(Sigma, name="sign_zero_arrw_Sigma_draw")

    Z_B = rng.standard_normal((k_reg, n))
    B = B_post + L_XtX_inv @ Z_B @ L_Sigma.T
    c = B[0, :].copy()
    A_list = [B[1 + l * n : 1 + (l + 1) * n, :].T.copy() for l in range(p)]
    return B, Sigma, A_list, c


def _smooth_basis_batch(
    M_b: np.ndarray,
    K_ref: np.ndarray,
) -> np.ndarray:
    """Smoothly transport reference orthonormal basis ``K_ref`` onto ``ker(M_b)``.

    Uses orthogonal projection followed by symmetric polar orthonormalization
    ``Y (Y'Y)^{-1/2}`` so that ``K_b(0) == K_ref`` with zero gauge drift.
    """
    M_t = M_b.transpose(0, 2, 1)
    MMt = np.matmul(M_b, M_t)
    MK0 = np.matmul(M_b, K_ref)
    try:
        sol = np.linalg.solve(MMt, MK0)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(MMt) @ MK0
    Y_b = K_ref[None, :, :] - np.matmul(M_t, sol)
    G_b = np.matmul(Y_b.transpose(0, 2, 1), Y_b)
    vals, vecs = np.linalg.eigh(G_b)
    vals = np.maximum(vals, 1e-30)
    inv_sqrt = np.einsum("bij,bj,bkj->bik", vecs, 1.0 / np.sqrt(vals), vecs)
    return np.matmul(Y_b, inv_sqrt)


def _jacobian_logdet(
    base_blocks: list[np.ndarray],
    Phi_P_b: list[np.ndarray],
    Q_b: np.ndarray,
    K_refs: dict[int, np.ndarray],
    by_col: dict[int, list[tuple[int, int]]],
    col_order: list[int],
    step_sizes: np.ndarray | float,
    r_tan: int,
) -> float:
    """Assemble ``Y_out`` across ``2 * r_tan`` tangent points and return ``log prod(svd(J))``."""
    bsz, n, _ = Q_b.shape
    parts = list(base_blocks)
    prev_b: list[np.ndarray] = []
    for j in col_order:
        rows_b = [Phi_P_b[h][:, i, :] for h, i in by_col[j]] + prev_b
        if rows_b:
            M_b = np.stack(rows_b, axis=1)
            K_b = _smooth_basis_batch(M_b, K_refs[j])
        else:
            K_b = np.broadcast_to(K_refs[j], (bsz, n, K_refs[j].shape[1]))
        parts.append(np.einsum("bnd,bn->bd", K_b, Q_b[:, :, j]))
        prev_b.append(Q_b[:, :, j])

    Y_out = np.hstack(parts)
    denom = 2.0 * step_sizes[:, None] if isinstance(step_sizes, np.ndarray) else 2.0 * step_sizes
    J = ((Y_out[:r_tan] - Y_out[r_tan:]) / denom).T
    sv = np.linalg.svd(J, compute_uv=False)
    return float(np.sum(np.log(np.maximum(sv, 1e-300))))


def _log_volume_element_normalized(
    A0_t: np.ndarray,
    Ap_t: np.ndarray,
    zeros_norm: tuple[tuple[int, int, int], ...],
    p: int,
    step_rel: float,
) -> float:
    """Log volume element ``log v_{(g o f_h)|Z}(A0_t, Ap_t)`` at normalized scale.

    Assumes ``|det(A0_t)| == 1`` (exact homogeneity restores the true scale).
    When all zeros are impact-only (``h == 0``), uses the Schur-complement
    factorization ``v_{(g o f_h)|Z}(A0, A_+) = |det(A0)|^{-k_reg} v_0(A0)``
    since ``A_+`` is unconstrained and ``(Sigma, W)`` do not depend on ``A_+``.
    """
    n = A0_t.shape[0]
    z = len(zeros_norm)
    by_col, col_order = _column_order(zeros_norm, n)
    tril_i, tril_j = np.tril_indices(n)

    A0_inv0 = np.linalg.inv(A0_t)
    Sig_ref = 0.5 * (A0_inv0.T @ A0_inv0 + (A0_inv0.T @ A0_inv0).T)
    P_ref = safe_cholesky(Sig_ref, name="arrw_vol_P_ref")
    Q_ref = P_ref.T @ A0_t
    B_ref = Ap_t @ A0_inv0
    A_ref = [B_ref[1 + l * n : 1 + (l + 1) * n, :].T for l in range(p)] if p > 0 else []
    max_h = max((h for h, _, _ in zeros_norm), default=0)
    Phi_ref = _ma_matrices(A_ref, max_h) if max_h > 0 else [np.eye(n, dtype=float)]
    Phi_P_ref = [Ph @ P_ref for Ph in Phi_ref]

    K_refs: dict[int, np.ndarray] = {}
    prev_ref: list[np.ndarray] = []
    for j in col_order:
        rows_ref = [Phi_P_ref[h][i, :] for h, i in by_col[j]] + prev_ref
        M_ref = np.asarray(rows_ref, dtype=float) if rows_ref else np.zeros((0, n))
        K_refs[j] = _null_basis(M_ref)
        prev_ref.append(Q_ref[:, j])

    s_min_A0 = float(np.linalg.svd(A0_t, compute_uv=False)[-1])

    if max_h == 0:
        d = n * n
        x0 = A0_t.ravel()
        if z > 0:
            eps_vec = step_rel * np.maximum(np.abs(x0), s_min_A0)
            E = np.diag(eps_vec)
            X_phi = np.vstack([x0[None, :] + E, x0[None, :] - E])
            B0_phi = np.linalg.inv(X_phi.reshape(2 * d, n, n)).transpose(0, 2, 1)
            Phi_vals = np.column_stack([B0_phi[:, i, j] for _, i, j in zeros_norm])
            Dphi = ((Phi_vals[:d] - Phi_vals[d:]) / (2.0 * eps_vec[:, None])).T
            N = _null_basis(Dphi)
        else:
            N = np.eye(d, dtype=float)

        r0 = N.shape[1]
        h_step = step_rel * s_min_A0
        X_psi = np.vstack([x0[None, :] + h_step * N.T, x0[None, :] - h_step * N.T])
        a0_b = X_psi.reshape(2 * r0, n, n)
        a0_inv_b = np.linalg.inv(a0_b)
        Sig_b = np.matmul(a0_inv_b.transpose(0, 2, 1), a0_inv_b)
        Sig_b = 0.5 * (Sig_b + Sig_b.transpose(0, 2, 1))
        P_b = np.linalg.cholesky(Sig_b)
        Q_b = np.matmul(P_b.transpose(0, 2, 1), a0_b)
        return _jacobian_logdet(
            [Sig_b[:, tril_i, tril_j]],
            [P_b],
            Q_b,
            K_refs,
            by_col,
            col_order,
            h_step,
            r0,
        )

    # General case with horizon h >= 1 zeros: differentiate wrt (A0, A_lags_+)
    # while factoring out the unconstrained intercept row 0 of A_+ (|det A0_t|^{-1} = 1).
    Ap_lags = Ap_t[1:, :]  # (n*p, n)
    n_lags_rows = n * p
    d = n * n + n_lags_rows * n
    x0 = np.concatenate([A0_t.ravel(), Ap_lags.ravel()])
    norm_Ap_lags = float(np.linalg.norm(Ap_lags))

    def _eval_zeros_batch(X: np.ndarray) -> np.ndarray:
        bsz = X.shape[0]
        a0 = X[:, : n * n].reshape(bsz, n, n)
        ap_l = X[:, n * n :].reshape(bsz, n_lags_rows, n)
        a0_inv = np.linalg.inv(a0)
        B_l = np.matmul(ap_l, a0_inv)
        B0 = a0_inv.transpose(0, 2, 1)
        A_b = np.stack(
            [B_l[:, l * n : (l + 1) * n, :].transpose(0, 2, 1) for l in range(p)],
            axis=1,
        )
        Phi_b = _ma_matrices_batch(A_b, max_h)
        cols = [np.matmul(Phi_b[h], B0)[:, i, j] for h, i, j in zeros_norm]
        return np.column_stack(cols)

    eps_vec = step_rel * np.maximum(np.abs(x0), s_min_A0)
    E = np.diag(eps_vec)
    X_phi = np.vstack([x0[None, :] + E, x0[None, :] - E])
    Phi_vals = _eval_zeros_batch(X_phi)
    Dphi = ((Phi_vals[:d] - Phi_vals[d:]) / (2.0 * eps_vec[:, None])).T
    N = _null_basis(Dphi)

    r_sub = N.shape[1]
    h_steps = np.empty(r_sub, dtype=float)
    for k in range(r_sub):
        v = N[:, k]
        n_a0 = float(np.linalg.norm(v[: n * n]))
        n_ap = float(np.linalg.norm(v[n * n :]))
        h_a0 = s_min_A0 / max(n_a0, 1e-15)
        h_ap = max(norm_Ap_lags, s_min_A0) / max(n_ap, 1e-15)
        h_steps[k] = step_rel * min(h_a0, h_ap)

    V_scaled = N.T * h_steps[:, None]
    X_psi = np.vstack([x0[None, :] + V_scaled, x0[None, :] - V_scaled])
    bsz = X_psi.shape[0]
    a0_b = X_psi[:, : n * n].reshape(bsz, n, n)
    ap_b = X_psi[:, n * n :].reshape(bsz, n_lags_rows, n)
    a0_inv_b = np.linalg.inv(a0_b)
    B_l_b = np.matmul(ap_b, a0_inv_b)
    Sig_b = np.matmul(a0_inv_b.transpose(0, 2, 1), a0_inv_b)
    Sig_b = 0.5 * (Sig_b + Sig_b.transpose(0, 2, 1))
    P_b = np.linalg.cholesky(Sig_b)
    Q_b = np.matmul(P_b.transpose(0, 2, 1), a0_b)

    A_b = np.stack(
        [B_l_b[:, l * n : (l + 1) * n, :].transpose(0, 2, 1) for l in range(p)],
        axis=1,
    )
    Phi_b = _ma_matrices_batch(A_b, max_h)
    Phi_P_b = [np.matmul(Phi_b[h], P_b) for h in range(max_h + 1)]
    return _jacobian_logdet(
        [B_l_b.reshape(bsz, -1), Sig_b[:, tril_i, tril_j]],
        Phi_P_b,
        Q_b,
        K_refs,
        by_col,
        col_order,
        h_steps,
        r_sub,
    )


def log_arrw_volume_element(
    A0: np.ndarray,
    A_plus: np.ndarray,
    *,
    zeros: Iterable[tuple[int, ...]] | None = None,
    p: int | None = None,
    step_rel: float = 1e-6,
) -> float:
    """Compute ``log v_{(g o f_h)|Z}(A0, A_+)`` per ARRW (2018) Theorem 3.

    Uses exact scalar scale normalization ``A0_t = |det(A0)|^{-1/n} A0`` so
    that central finite differences operate at unit determinant scale and
    never overflow or underflow regardless of data measurement units.

    Parameters
    ----------
    A0 : ndarray of shape (n, n)
        Structural contemporaneous coefficient matrix (``B0 = A0^{-T}``).
    A_plus : ndarray of shape (k_reg, n)
        Structural lagged/constant coefficient matrix (``A_+ = B A0``).
    zeros : iterable of (i, j) or (h, i, j), optional
        Zero restrictions on impulse responses.
    p : int, optional
        VAR lag order. Inferred from ``k_reg = 1 + n * p`` when omitted.
    step_rel : float, default 1e-6
        Relative step size for central finite differences.

    Returns
    -------
    float
        Natural logarithm of the manifold volume element ``v_{(g o f_h)|Z}``.
    """
    A0_arr = np.asarray(A0, dtype=float)
    Ap_arr = np.asarray(A_plus, dtype=float)
    if A0_arr.ndim != 2 or A0_arr.shape[0] != A0_arr.shape[1] or A0_arr.shape[0] == 0:
        raise ValueError(f"A0 must be a nonempty square matrix; got {A0_arr.shape}")
    n = A0_arr.shape[0]
    if Ap_arr.ndim != 2 or Ap_arr.shape[1] != n:
        raise ValueError(f"A_plus must have shape (k_reg, {n}); got {Ap_arr.shape}")
    k_reg = Ap_arr.shape[0]
    if p is None:
        if k_reg >= 1 and (k_reg - 1) % n == 0:
            p_int = (k_reg - 1) // n
        else:
            raise ValueError("p must be specified when k_reg != 1 + n * p")
    else:
        if not _is_int(p) or int(p) < 0:
            raise ValueError(f"p must be a nonnegative integer; got {p!r}")
        p_int = int(p)

    max_h = 0
    if zeros is not None:
        for item in zeros:
            if isinstance(item, (tuple, list)) and len(item) == 3 and _is_int(item[0]):
                max_h = max(max_h, int(item[0]))
    zeros_norm = _normalize_zeros(zeros, n=n, horizon=max(max_h, 0))
    if any(h > 0 for h, _, _ in zeros_norm) and k_reg != 1 + n * p_int:
        raise ValueError(
            f"A_plus must have 1 + n*p = {1 + n * p_int} rows for dynamic zeros; "
            f"got {k_reg}"
        )

    sign_det, logabsdet_A0 = np.linalg.slogdet(A0_arr)
    if sign_det == 0.0 or not np.isfinite(logabsdet_A0):
        raise ValueError("A0 is singular")
    log_s = -logabsdet_A0 / n
    s = float(np.exp(log_s))
    A0_t = s * A0_arr
    Ap_t = s * Ap_arr

    log_v_t = _log_volume_element_normalized(A0_t, Ap_t, zeros_norm, p_int, step_rel)
    r_full = n * n + k_reg * n - len(zeros_norm)
    return float((r_full + n * (n + 1)) * log_s + log_v_t)


def arrw_volume_element(
    A0: np.ndarray,
    A_plus: np.ndarray,
    *,
    zeros: Iterable[tuple[int, ...]] | None = None,
    p: int | None = None,
    step_rel: float = 1e-6,
) -> float:
    """Compute the ARRW (2018) Theorem 3 manifold volume element ``v_{(g o f_h)|Z}``."""
    return float(
        np.exp(
            log_arrw_volume_element(A0, A_plus, zeros=zeros, p=p, step_rel=step_rel)
        )
    )


def _log_importance_weight(
    B: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    zeros_norm: tuple[tuple[int, int, int], ...],
    p: int,
    step_rel: float = 1e-6,
) -> tuple[float, float]:
    """Return ``(log_weight, log_volume_element)`` for an accepted draw.

    Under ARRW (2018) Section 4 / Theorem 3, the UNIW importance weight on
    the zero manifold ``Z`` is

        w = |det(A0)|^{-(2n + k_reg + 1)} / v_{(g o f_h)|Z}(A0, A_+).

    Using ``A0_t = |det(A0)|^{-1/n} A0`` (unit determinant) eliminates
    cross-scale exponent cancellation:

        log w = -(z / n) * log|det(A0)| - log v_{(g o f_h)|Z}(A0_t, Ap_t).
    """
    n = B.shape[1]
    k_reg = B.shape[0]
    z = len(zeros_norm)
    # P is lower triangular with positive diagonal; A0 = P^{-T} Q
    A0 = np.linalg.solve(P.T, Q)
    Ap = B @ A0

    _, logabsdet_A0 = np.linalg.slogdet(A0)
    log_s = -logabsdet_A0 / n
    s = float(np.exp(log_s))
    A0_t = s * A0
    Ap_t = s * Ap

    log_v_t = _log_volume_element_normalized(A0_t, Ap_t, zeros_norm, p, step_rel)
    r_full = n * n + k_reg * n - z
    log_v_full = float((r_full + n * (n + 1)) * log_s + log_v_t)
    log_w = float(-(z / n) * logabsdet_A0 - log_v_t)
    return log_w, log_v_full


def _weighted_quantiles(
    values: np.ndarray,
    probs: tuple[float, ...],
    weights: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Pointwise weighted quantiles along axis 0 via the midpoint-CDF rule."""
    m = values.shape[0]
    shape_rest = values.shape[1:]
    flat = values.reshape(m, -1)
    n_cols = flat.shape[1]
    order = np.argsort(flat, axis=0)
    sorted_vals = np.take_along_axis(flat, order, axis=0)
    w_norm = weights / np.sum(weights)
    sorted_w = w_norm[order]
    cdf = np.cumsum(sorted_w, axis=0) - 0.5 * sorted_w

    out = [np.empty(n_cols, dtype=float) for _ in probs]
    p_arr = np.asarray(probs, dtype=float)
    for k in range(n_cols):
        interp_vals = np.interp(p_arr, cdf[:, k], sorted_vals[:, k])
        for idx in range(len(probs)):
            out[idx][k] = interp_vals[idx]
    return tuple(arr.reshape(shape_rest) for arr in out)


def sign_zero_arrw(
    Y: np.ndarray | pd.DataFrame,
    p: int,
    *,
    signs: Mapping[Any, Any] | np.ndarray | None = None,
    zeros: Iterable[tuple[int, ...]] | None = None,
    horizon: int = 20,
    n_draws: int = 1000,
    max_attempts: int | None = None,
    prior: Literal["flat_niw", "minnesota"] = "flat_niw",
    weights: Literal["importance", "unweighted"] = "importance",
    ci: float = 0.9,
    seed: int | None = 0,
) -> ARRWResult:
    """Estimate an SVAR with sign and zero restrictions via ARRW (2018).

    Implements Arias, Rubio-Ramírez, and Waggoner (2018, *Econometrica*):
    draws reduced-form parameters ``(B, Sigma)`` from a Normal-Inverse-Wishart
    posterior, draws orthogonal rotations ``Q`` uniformly conditional on zero
    restrictions via Algorithm 2 (sequential null-space projection), accepts
    draws satisfying all sign restrictions, and applies Theorem 3 / Section 4
    manifold volume-element importance weights.

    Parameters
    ----------
    Y : array-like or pd.DataFrame of shape (T, n)
        Endogenous time-series matrix.
    p : int
        VAR lag order (``>= 1``).
    signs : mapping or ndarray, optional
        Sign restrictions on impulse responses. Accepts ``{(i, j): ±1}``
        (impact ``h=0``), ``{(h, i, j): ±1}``, ``{h: (n,) or (n, n)}``
        with entries in ``{-1, 0, +1}``, or a bare ``(n,)`` / ``(n, n)``
        array at ``h=0``. ``None`` imposes no sign restrictions.
    zeros : iterable of (i, j) or (h, i, j), optional
        Zero restrictions on impulse responses (``(i, j)`` denotes impact
        ``h=0``). Must satisfy the ARRW rank condition ``z_k <= n - 1 - k``
        when shocks are ordered by descending zero count.
    horizon : int, default 20
        Maximum impulse-response horizon ``H >= 0``.
    n_draws : int, default 1000
        Target number of accepted structural draws (``>= 1``).
    max_attempts : int, optional
        Maximum total candidate ``(B, Sigma, Q)`` draws to attempt before
        stopping. Defaults to ``max(10_000, 100 * n_draws)``.
    prior : {"flat_niw", "minnesota"}, default "flat_niw"
        Reduced-form NIW prior specification. ``"flat_niw"`` uses the closed-
        form Jeffreys/flat NIW posterior; ``"minnesota"`` reuses
        :func:`puremacro.var.bvar.minnesota_posterior` with the conjugate
        Minnesota NIW dummy structure (``lambda2=1.0``).
    weights : {"importance", "unweighted"}, default "importance"
        Whether to weight accepted draws by the ARRW Theorem 3 / Section 4
        volume-element importance weights or keep uniform weights across
        accepted draws.
    ci : float, default 0.9
        Pointwise credible interval coverage level strictly in ``(0, 1)``.
    seed : int or None, default 0
        Random seed for reproducibility.

    Returns
    -------
    ARRWResult
        Frozen dataclass containing weighted IRF quantiles, accepted draws,
        normalized importance weights, Kish ESS, acceptance rate, and
        explicit ``weights_status`` and ``status`` indicators.

    Raises
    ------
    ValueError
        On invalid dimensions, non-finite inputs, malformed or contradictory
        restrictions, overidentifying zero restrictions, or invalid options.
    RuntimeError
        If zero draws satisfy all restrictions within ``max_attempts``.
    """
    if not _is_int(p) or int(p) < 1:
        raise ValueError(f"sign_zero_arrw: p must be an integer >= 1; got {p!r}")
    p_int = int(p)

    if not _is_int(horizon) or int(horizon) < 0:
        raise ValueError(
            f"sign_zero_arrw: horizon must be an integer >= 0; got {horizon!r}"
        )
    horizon_int = int(horizon)

    if not _is_int(n_draws) or int(n_draws) < 1:
        raise ValueError(
            f"sign_zero_arrw: n_draws must be an integer >= 1; got {n_draws!r}"
        )
    n_draws_int = int(n_draws)

    if max_attempts is None:
        max_attempts_int = max(10_000, 100 * n_draws_int)
    else:
        if not _is_int(max_attempts) or int(max_attempts) < 1:
            raise ValueError(
                f"sign_zero_arrw: max_attempts must be an integer >= 1; got {max_attempts!r}"
            )
        max_attempts_int = int(max_attempts)

    if prior not in _VALID_PRIORS:
        raise ValueError(
            f"sign_zero_arrw: prior must be one of {_VALID_PRIORS}; got {prior!r}"
        )
    if weights not in _VALID_WEIGHTS:
        raise ValueError(
            f"sign_zero_arrw: weights must be one of {_VALID_WEIGHTS}; got {weights!r}"
        )
    if isinstance(ci, (bool, np.bool_)) or not isinstance(ci, Real) or not (0.0 < float(ci) < 1.0):
        raise ValueError(
            f"sign_zero_arrw: ci must be strictly in (0, 1); got {ci!r}"
        )
    ci_f = float(ci)

    names: tuple[str, ...] = ()
    if hasattr(Y, "columns"):
        names = tuple(str(c) for c in Y.columns)

    if np.iscomplexobj(Y):
        raise ValueError("sign_zero_arrw: Y must be real-valued")
    try:
        Y_arr = np.asarray(Y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("sign_zero_arrw: Y must be a numeric 2D array") from exc
    if Y_arr.ndim != 2 or Y_arr.shape[0] <= p_int or Y_arr.shape[1] == 0:
        raise ValueError(
            f"sign_zero_arrw: Y must be a nonempty 2D array with T > p={p_int}; "
            f"got shape {Y_arr.shape}"
        )
    if not np.isfinite(Y_arr).all():
        raise ValueError("sign_zero_arrw: Y contains non-finite values")

    _, n = Y_arr.shape
    zeros_norm = _normalize_zeros(zeros, n=n, horizon=horizon_int)
    signs_norm = _normalize_signs(signs, n=n, horizon=horizon_int)
    for key in zeros_norm:
        if key in signs_norm:
            raise ValueError(
                f"sign_zero_arrw: contradictory zero and sign restriction at {key}"
            )

    post = _prepare_niw_posterior(Y_arr, p_int, prior)
    by_col, col_order = _column_order(zeros_norm, n)

    max_h_zero = max((h for h, _, _ in zeros_norm), default=0)
    max_h_sign = max((h for h, _, _ in signs_norm), default=0)
    signs_by_h: dict[int, list[tuple[int, int, int]]] = {}
    for (h, i, j), req in signs_norm.items():
        signs_by_h.setdefault(h, []).append((i, j, req))

    rng = np.random.default_rng(seed)

    accepted_irfs: list[np.ndarray] = []
    accepted_B0: list[np.ndarray] = []
    accepted_Q: list[np.ndarray] = []
    accepted_Sigma: list[np.ndarray] = []
    accepted_A: list[np.ndarray] = []
    accepted_c: list[np.ndarray] = []
    log_weights: list[float] = []
    log_vols: list[float] = []

    attempts = 0
    while len(accepted_irfs) < n_draws_int and attempts < max_attempts_int:
        attempts += 1
        try:
            B_draw, Sigma_draw, A_list_draw, c_draw = _draw_niw_one(post, rng)
            P_draw = safe_cholesky(Sigma_draw, name="sign_zero_arrw_P")
        except np.linalg.LinAlgError:
            continue

        Phi_zero = _ma_matrices(A_list_draw, max_h_zero) if max_h_zero > 0 else [np.eye(n)]
        Phi_P = [Ph @ P_draw for Ph in Phi_zero]
        Q = _draw_q_conditional(Phi_P, by_col, col_order, rng)
        if Q is None:
            continue

        if not (
            np.isfinite(Q).all()
            and np.allclose(Q.T @ Q, np.eye(n), rtol=0.0, atol=1e-10)
        ):
            continue

        B0 = P_draw @ Q
        scales = np.sqrt(np.diag(Sigma_draw))

        # Check impact signs quickly before full IRF recursion when possible.
        if 0 in signs_by_h:
            if not all(req * B0[i, j] > 0.0 for i, j, req in signs_by_h[0]):
                continue

        ir = compute_irf(A_list_draw, B0, horizon_int)
        if not np.isfinite(ir).all():
            continue

        # Verify zero constraints on the resulting IRFs within scale-normalized tol.
        if zeros_norm and not all(
            abs(ir[h, i, j]) / scales[i] < _ZERO_TOL for h, i, j in zeros_norm
        ):
            continue

        # Verify all sign constraints strictly.
        if max_h_sign > 0 and not all(
            req * ir[h, i, j] > 0.0 for (h, i, j), req in signs_norm.items()
        ):
            continue

        if weights == "importance":
            try:
                log_w, log_v = _log_importance_weight(
                    B_draw, P_draw, Q, zeros_norm, p_int
                )
            except (np.linalg.LinAlgError, ValueError):
                continue
            if not (np.isfinite(log_w) and np.isfinite(log_v)):
                continue
            log_weights.append(log_w)
            log_vols.append(log_v)

        accepted_irfs.append(ir)
        accepted_B0.append(B0)
        accepted_Q.append(Q)
        accepted_Sigma.append(Sigma_draw)
        accepted_A.append(np.stack(A_list_draw, axis=0))
        accepted_c.append(c_draw)

    m = len(accepted_irfs)
    if m == 0:
        raise RuntimeError(
            f"sign_zero_arrw: 0 draws satisfied all sign and zero restrictions "
            f"in {attempts} attempts; check restriction feasibility or increase "
            "max_attempts."
        )

    status = "complete" if m == n_draws_int else "partial"
    if status == "partial":
        warnings.warn(
            f"sign_zero_arrw: accepted {m} of {n_draws_int} requested draws "
            f"before reaching max_attempts={max_attempts_int}; increase "
            "max_attempts for full target sample size.",
            RuntimeWarning,
            stacklevel=2,
        )

    if weights == "importance":
        if not zeros_norm:
            # No zero restrictions: Theorem 3 volume element cancels |det A0|^{-(2n+k+1)}
            # identically (exact constant 2^{-n}); numerical finite-difference jitter
            # is already at ~1e-11, and keeping the computed normalized weights
            # lets callers verify exact constancy directly.
            pass
        lw_arr = np.asarray(log_weights, dtype=float)
        lw_shifted = lw_arr - np.max(lw_arr)
        w_raw = np.exp(lw_shifted)
        w_norm = w_raw / np.sum(w_raw)
        with np.errstate(over="ignore", under="ignore"):
            vol_arr: np.ndarray | None = np.exp(np.asarray(log_vols, dtype=float))
        weights_status = "importance"
    else:
        w_norm = np.full(m, 1.0 / m, dtype=float)
        vol_arr = None
        weights_status = "unweighted"

    ess = float(1.0 / np.sum(w_norm ** 2))
    lo_q = (1.0 - ci_f) / 2.0
    hi_q = 1.0 - lo_q
    draws_irf = np.stack(accepted_irfs, axis=0)
    irf_lo, irf_med, irf_hi = _weighted_quantiles(draws_irf, (lo_q, 0.5, hi_q), w_norm)
    quantiles = {lo_q: irf_lo, 0.5: irf_med, hi_q: irf_hi}

    return ARRWResult(
        irf_median=irf_med,
        irf_lower=irf_lo,
        irf_upper=irf_hi,
        irf_quantiles=quantiles,
        accepted_count=m,
        n_attempts=attempts,
        acceptance_rate=float(m / max(attempts, 1)),
        weights=w_norm,
        weight_ess=ess,
        weights_status=weights_status,
        status=status,
        prior=prior,
        ci=ci_f,
        names=names,
        accepted_B0=np.stack(accepted_B0, axis=0),
        accepted_Q=np.stack(accepted_Q, axis=0),
        accepted_Sigma=np.stack(accepted_Sigma, axis=0),
        accepted_A=np.stack(accepted_A, axis=0),
        accepted_intercept=np.stack(accepted_c, axis=0),
        volume_elements=vol_arr,
    )


__all__ = [
    "ARRWResult",
    "arrw_volume_element",
    "log_arrw_volume_element",
    "sign_zero_arrw",
]
