"""Checked stable policies and bounded Schur subspace determinacy audits for HANK."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.linalg import ordqz, solve, svd

from puremacro.solvers.diagnostics import SolverDiagnosticRecord, make_solver_diagnostic_record

__all__ = ["_solve_schur_policy", "audit_hank_subspace_determinacy"]


def _solve_schur_policy(F0: np.ndarray, F1: np.ndarray, ns: int, *,
                        output: str = "real") -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve F0 y_t + F1 E_t y_{t+1} = 0 with the first ns entries as states.

    Real Schur form retains conjugate eigenvalues in 2 by 2 blocks. Solving
    the entire stable T,S blocks is essential; their diagonals alone do not
    describe a rotating stable mode. The complex form is a comparison path.
    """
    if output not in ("real", "complex"):
        raise ValueError("schur_output must be 'real' or 'complex'")
    S, T, alpha, beta, _, Z = ordqz(-F0, F1, sort="iuc", output=output)
    with np.errstate(divide="ignore", invalid="ignore"):
        modulus = abs(alpha/beta)
    stable = int(np.sum(modulus < 1-1e-8))
    if np.isnan(modulus).any() or np.any(abs(modulus-1) < 1e-8) or stable != ns:
        raise ValueError(f"projected stochastic equilibrium fails determinacy: {stable} stable roots for {ns} states")
    Zx = Z[:ns, :ns]
    condition = float(np.linalg.cond(Zx))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError("stable Schur subspace does not identify a well-conditioned state policy")
    G = solve(Zx.T, Z[ns:, :ns].T).T
    H = solve(Zx.T, (Zx@solve(T[:ns, :ns], S[:ns, :ns])).T).T
    if not np.isfinite(G).all() or not np.isfinite(H).all():
        raise ValueError("nonfinite Schur policy")
    if max(float(abs(G.imag).max()), float(abs(H.imag).max())) > 1e-8:
        raise ValueError("non-real Schur policy")
    G, H = G.real, H.real
    stack = np.vstack([np.eye(ns), G])
    residual = float(np.max(abs(F0@stack+F1@stack@H)))
    radius = float(np.max(abs(np.linalg.eigvals(H))))
    if not np.isfinite([residual, radius]).all() or residual > 1e-8 or radius >= 1-1e-8:
        raise ValueError("projected stochastic equilibrium failed equation or stability checks")
    return H, G, dict(schur_output=output, equilibrium_residual_max_abs=residual,
                     projected_equilibrium_residual_max_abs=residual,
                     spectral_radius=radius, stable_roots=stable,
                     state_projection_condition=condition)


def _heterogeneity_pencil(system: Any, state: Any) -> tuple[Any, Any, int, list[str], dict[str, float] | None]:
    """Assemble ``L0 v_t = L1 v_{t+1}`` for a Dynare heterogeneity steady state."""
    from puremacro.dsge._heterogeneity_solver import _diff

    p = system.program
    par, ag = state.parameters, state.aggregate
    errors: dict[str, float] | None = None

    use_analytic_2a = (
        len(system.state_ids) == 2
        and p.controls == ["b", "a", "c", "Va", "Vb", "u"]
        and [t.names for t in p.terms] == [{"+Vb"}, {"+Va"}]
        and system.inputs == ["rb", "ra", "tax", "w", "N", "beta"]
        and par.get("chi2") == 2
    )
    _, A0, B0, C0, D0, P, dP = system.linearize(system.x, system.inputs)
    if use_analytic_2a:
        b, a, c, Va, Vb, _ = system.x.T
        e, b0, a0 = [v.ravel() for v in np.meshgrid(*state.grids.values(), indexing="ij")]
        ra, rb, w, N, tax = (ag[k] for k in ("ra", "rb", "w", "N", "tax"))
        k_chi, beta = par["chi1"], par["beta_ss"]
        g = (1.0 + ra) * a0
        inv = 1.0 / (g + par["chi0"])
        trade = (a - g) * inv
        dr = -(1.0 + trade) * a0 * inv
        envelope = 1.0 + k_chi * (trade + 0.5 * trade ** 2)
        mu = c ** (-1.0 / par["eis"])
        dm = -mu / (c * par["eis"])
        A, B, C, D = map(np.zeros_like, (A0, B0, C0, D0))
        A[:, 0, 2] = dm
        A[:, 1, 1] = k_chi * mu * inv
        A[:, 1, 2] = (1.0 + k_chi * trade) * dm
        B[:, 0, 0] = B[:, 1, 1] = -beta
        D[:, 0, 5] = -(P @ Vb)
        D[:, 1, 5] = -(P @ Va)
        D[:, 1, 1] = mu * k_chi * dr
        for j, grad in enumerate(dP):
            A[:, 0, j] -= beta * (grad @ Vb)
            A[:, 1, j] -= beta * (grad @ Va)
        for i, choice in enumerate((b, a)):
            active = choice <= 1e-12
            B[active, i, :] = D[active, i, :] = A[active, i, :] = 0.0
            A[active, i, i] = 1.0
        A[:, 2, 0] = A[:, 2, 2] = -1.0
        A[:, 2, 1] = -1.0 - k_chi * trade
        D[:, 2, 0] = b0
        D[:, 2, 1] = a0 * envelope
        D[:, 2, 2] = -w * N * e
        D[:, 2, 3] = (1.0 - tax) * N * e
        D[:, 2, 4] = (1.0 - tax) * w * e
        A[:, 3, 2] = -e * dm
        A[:, 3, 5] = A[:, 4, 3] = A[:, 5, 4] = 1.0
        A[:, 4, 1] = -(1.0 + ra) * k_chi * (1.0 + trade) * mu * inv
        A[:, 4, 2] = -(1.0 + ra) * envelope * dm
        D[:, 4, 1] = -mu * (envelope + (1.0 + ra) * k_chi * (1.0 + trade) * dr)
        A[:, 5, 2] = -(1.0 + rb) * dm
        D[:, 5, 0] = -mu
        C[:, 0, 4] = C[:, 1, 3] = 1.0
        errors = {
            key: float(np.max(abs(new - old) / (1.0 + abs(new))))
            for key, new, old in zip("ABCD", (A, B, C, D), (A0, B0, C0, D0))
        }
    else:
        A, B, C, D = A0, B0, C0, D0

    d = state.distribution.ravel()
    n, nx, nz, ny = len(d), len(p.controls), len(p.terms), len(p.variables)
    pivot = int(np.argmax(d))
    keep = np.arange(n) != pivot
    restore = sparse.eye(n, format="csr")[:, keep].tolil()
    restore[pivot, :] = -1.0
    restore = restore.tocsr()

    def _diag(arr: np.ndarray):
        return sparse.block_diag([sparse.coo_matrix(blk) for blk in arr], format="csr")

    selector = np.array([[v == key for v in p.variables] for key in system.inputs], dtype=float)
    forward = np.array([["+" + v == key for v in p.variables] for key in system.inputs], dtype=float)
    inputs_sol = np.linalg.solve(A, -D)
    Ry = (inputs_sol @ selector).reshape(n * nx, ny)
    Rplus = (inputs_sol @ forward).reshape(n * nx, ny)
    Rz = _diag(np.linalg.solve(A, -B)) @ sparse.kron(P, sparse.eye(nz), format="csr")
    Cz = _diag(C)
    change = sparse.csr_matrix((n, n * nx), dtype=d.dtype)
    for grad, j in zip(dP, system.state_ids):
        weights = sparse.csr_matrix((d, (np.arange(n), np.arange(n) * nx + j)), shape=(n, n * nx))
        change = change + grad.T @ weights
    change = change.tocsr()
    propagate = P.T.tocsr()[keep] @ restore

    keys = [s + name for s in ("-", "", "+") for name in p.variables] + ["@" + name for name in p.sums]
    G_mat = _diff(system.a_equations, system.aggregate_env(system.x, d), keys, 1)[0]
    lag, now, lead = np.split(G_mat[:, : 3 * ny], 3, axis=1)
    slope = G_mat[:, 3 * ny :]
    lags = lag.any(axis=0)
    lagged = np.array(p.variables)[lags].tolist()
    X = sum(
        sparse.csr_matrix(slope[:, i, None] * d[None, :]) @ sparse.eye(n * nx, format="csr")[j::nx]
        for i, j in enumerate(system.sum_ids)
    )
    W = slope @ system.x[:, system.sum_ids].T @ restore
    csr = sparse.csr_matrix
    left = sparse.bmat(
        [
            [propagate, None, None, csr((change @ Ry)[keep])],
            [None, None, None, csr(np.eye(ny)[lags])],
            [None, None, sparse.eye(n * nz), csr(-Cz @ Ry)],
            [csr(W), csr(lag[:, lags]), None, csr(now + X @ Ry)],
        ],
        format="csr",
    )
    right = sparse.bmat(
        [
            [sparse.eye(n - 1), None, -(change @ Rz)[keep], csr(-(change @ Rplus)[keep])],
            [None, sparse.eye(len(lagged)), None, None],
            [None, None, Cz @ Rz, csr(Cz @ Rplus)],
            [None, None, -X @ Rz, csr(-lead - X @ Rplus)],
        ],
        format="csr",
    )
    npre = (n - 1) + len(lagged)
    return left, right, npre, list(p.variables), errors


def _classify_generalized_pencil(
    left: Any,
    right: Any,
    n_predetermined: int,
    *,
    max_dim: int = 2000,
    variables: Sequence[str] | None = None,
    extra_evidence: Mapping[str, Any] | None = None,
) -> SolverDiagnosticRecord:
    """Bounded generalized Schur root-count and SVD initial-subspace projection audit."""
    base_ev: dict[str, Any] = dict(extra_evidence or {})
    if left.shape != right.shape or left.ndim != 2 or left.shape[0] != left.shape[1]:
        return make_solver_diagnostic_record(
            converged=False,
            stopping_reason="invalid_pencil_shape",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="invalid_state_dimensions",
            warnings=("Generalized pencil matrices must be square with identical shape.",),
            evidence={**base_ev, "shape_left": tuple(left.shape), "shape_right": tuple(right.shape)},
        )

    dim = int(left.shape[0])
    base_ev.update(system_dimension=dim, n_predetermined=int(n_predetermined), max_dim=int(max_dim))

    if dim > max_dim:
        return make_solver_diagnostic_record(
            converged=True,
            iterations=0,
            stopping_reason="dimension_limit_exceeded",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="dimension_limit_exceeded",
            warnings=(f"System dimension {dim} exceeds max_dim={max_dim}.",),
            boundary_metrics={"system_dimension": dim, "max_dim": int(max_dim)},
            evidence=base_ev,
        )

    if not (0 < n_predetermined < dim):
        return make_solver_diagnostic_record(
            converged=False,
            stopping_reason="invalid_predetermined_count",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="invalid_state_dimensions",
            warnings=(f"n_predetermined={n_predetermined} must lie strictly between 0 and {dim}.",),
            evidence=base_ev,
        )

    L_dense = left.toarray() if sparse.issparse(left) else np.asarray(left, dtype=float)
    R_dense = right.toarray() if sparse.issparse(right) else np.asarray(right, dtype=float)
    if not (np.all(np.isfinite(L_dense)) and np.all(np.isfinite(R_dense))):
        return make_solver_diagnostic_record(
            converged=False,
            stopping_reason="nonfinite_pencil",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="nonfinite_pencil",
            warnings=("Generalized pencil contains NaN or infinite entries.",),
            evidence=base_ev,
        )

    A_qz, B_qz, alpha, beta, _, Z = ordqz(L_dense, R_dense, sort="iuc", output="real")
    if not (np.all(np.isfinite(alpha)) and np.all(np.isfinite(beta))):
        return make_solver_diagnostic_record(
            converged=False,
            stopping_reason="nonfinite_qz_roots",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="nonfinite_roots",
            warnings=("Ordered QZ returned nonfinite generalized eigenvalues.",),
            evidence=base_ev,
        )

    pair_scale = np.maximum(np.abs(alpha), np.abs(beta))
    min_pair = float(np.min(pair_scale))
    if min_pair < 1e-10:
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="singular_generalized_pencil",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="singular_pencil",
            warnings=("Singular generalized pencil detected (alpha = beta = 0 mode).",),
            boundary_metrics={"min_pencil_pair_norm": min_pair},
            evidence=base_ev,
        )

    unit_gap = float(np.min(np.abs(np.abs(alpha) - np.abs(beta)) / pair_scale))
    if unit_gap <= 1e-7:
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="ambiguous_unit_root",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="unit_circle_root",
            warnings=(f"Ambiguous generalized eigenvalue near the unit circle (gap={unit_gap:.3e}).",),
            boundary_metrics={"min_unit_circle_gap": unit_gap},
            evidence=base_ev,
        )

    n_stable = int(np.sum(np.abs(alpha) < np.abs(beta)))
    if n_stable == 0:
        ev0 = {
            **base_ev,
            "n_stable": 0,
            "initial_rank": 0,
            "free_directions": 0,
            "missing_initial_directions": int(n_predetermined),
        }
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="no_stable_roots",
            solver_method="ordqz_subspace_svd",
            is_accurate=True,
            is_supported=False,
            regime="explosive_no_equilibrium",
            warnings=(f"0 stable roots for {n_predetermined} predetermined initial conditions.",),
            boundary_metrics={
                "n_stable": 0,
                "n_predetermined": int(n_predetermined),
                "initial_rank": 0,
                "free_directions": 0,
            },
            evidence=ev0,
        )

    basis = Z[:, :n_stable]
    transition = solve(B_qz[:n_stable, :n_stable], A_qz[:n_stable, :n_stable])
    if sparse.issparse(left):
        subspace_res = float(np.max(np.abs((left @ basis) - (right @ basis) @ transition)))
    else:
        subspace_res = float(np.max(np.abs(L_dense @ basis - (R_dense @ basis) @ transition)))

    _, s_vals, vh = svd(basis[:n_predetermined, :], full_matrices=True)
    if np.any((s_vals > 1e-10) & (s_vals < 1e-8)):
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="ambiguous_svd_rank",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            max_residual=subspace_res,
            residual_norm=subspace_res,
            residual_type="stable_subspace_invariant",
            accuracy_tolerance=1e-8,
            is_supported=False,
            regime="ambiguous_numerical_rank",
            warnings=("Initial-condition projection singular value lies in ambiguous (1e-10, 1e-8) band.",),
            boundary_metrics={"min_singular_value": float(s_vals[-1])},
            evidence={**base_ev, "n_stable": n_stable, "singular_values_tail": s_vals[-5:].tolist()},
        )

    initial_rank = int(np.sum(s_vals > 1e-9))
    free_directions = int(n_stable - initial_rank)
    missing_initial = int(n_predetermined - initial_rank)
    null_basis = basis @ vh[initial_rank:].T
    init_null_res = float(np.max(np.abs(null_basis[:n_predetermined]), initial=0.0))
    control_null_norm = float(np.linalg.norm(null_basis[n_predetermined:, :])) if free_directions > 0 else 0.0

    output_loading_norm = 0.0
    var_list = list(variables) if variables is not None else []
    if free_directions > 0 and var_list:
        ny = len(var_list)
        if "Y" in var_list and ny <= dim - n_predetermined:
            y_row = -ny + var_list.index("Y")
            output_loading_norm = float(np.linalg.norm(null_basis[y_row, :]))
        else:
            output_loading_norm = control_null_norm
    elif free_directions > 0:
        output_loading_norm = control_null_norm

    max_res = max(subspace_res, init_null_res)
    is_acc = bool(np.isfinite(max_res) and max_res <= 1e-8)

    metrics = {
        "n_stable": n_stable,
        "n_predetermined": int(n_predetermined),
        "initial_rank": initial_rank,
        "free_directions": free_directions,
        "missing_initial_directions": missing_initial,
        "initial_min_singular": float(s_vals[-1]) if len(s_vals) else 0.0,
        "min_unit_circle_gap": unit_gap,
        "output_loading_norm": output_loading_norm,
    }
    ev = {
        **base_ev,
        **metrics,
        "stable_subspace_residual": subspace_res,
        "initial_state_residual": init_null_res,
        "control_null_loading_norm": control_null_norm,
    }
    res_dict = {
        "stable_subspace_residual": subspace_res,
        "initial_state_residual": init_null_res,
    }

    if free_directions > 0:
        warn_msgs = [
            f"Subspace indeterminacy: {n_stable} stable Schur directions project onto initial rank "
            f"{initial_rank} ({free_directions} free stable direction(s) leave initial states fixed)."
        ]
        if missing_initial > 0:
            warn_msgs.append(
                f"Initial-state rank deficiency: {missing_initial} predetermined direction(s) lack a stable projection."
            )
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="indeterminate_stable_subspace",
            solver_method="ordqz_subspace_svd",
            tolerance=1e-9,
            is_accurate=is_acc,
            max_residual=max_res,
            residual_norm=subspace_res,
            residual_type="stable_subspace_invariant",
            accuracy_tolerance=1e-8,
            residuals=res_dict,
            is_supported=False,
            regime="indeterminate_subspace",
            warnings=tuple(warn_msgs),
            boundary_metrics=metrics,
            evidence=ev,
        )

    if missing_initial > 0:
        return make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="insufficient_stable_rank",
            solver_method="ordqz_subspace_svd",
            tolerance=1e-9,
            is_accurate=is_acc,
            max_residual=max_res,
            residual_norm=subspace_res,
            residual_type="stable_subspace_invariant",
            accuracy_tolerance=1e-8,
            residuals=res_dict,
            is_supported=False,
            regime="explosive_no_equilibrium",
            warnings=(
                f"Insufficient stable subspace rank: {n_stable} stable roots cover rank {initial_rank} "
                f"of {n_predetermined} predetermined initial states.",
            ),
            boundary_metrics=metrics,
            evidence=ev,
        )

    return make_solver_diagnostic_record(
        converged=True,
        iterations=1,
        stopping_reason="unique_stable_projection",
        solver_method="ordqz_subspace_svd",
        tolerance=1e-9,
        is_accurate=is_acc,
        max_residual=max_res,
        residual_norm=subspace_res,
        residual_type="stable_subspace_invariant",
        accuracy_tolerance=1e-8,
        residuals=res_dict,
        is_supported=True,
        regime="determinate_unique_subspace",
        warnings=(),
        boundary_metrics=metrics,
        evidence=ev,
    )


def audit_hank_subspace_determinacy(
    steady_state_or_kernel: Any,
    *,
    max_dim: int = 2000,
    distribution_rank: int | None = None,
    marginal_rank: int | None = None,
    rho: float = 0.7,
    variables: Sequence[str] | None = None,
    convention: str = "pencil",
) -> SolverDiagnosticRecord:
    """Audit bounded generalized Schur root counts and initial-condition projection rank.

    Unlike naive Blanchard-Kahn root counting (``n_stable == n_predetermined``),
    this gate computes the SVD rank ``initial_rank`` of the stable Schur basis
    projected onto the predetermined initial-state coordinates and checks
    ``free_directions = n_stable - initial_rank``. Whenever ``free_directions > 0``
    (e.g. the 2 undetermined stable directions on the 600-node two-asset HANK
    steady state), it returns a fail-closed :class:`SolverDiagnosticRecord` with
    ``regime='indeterminate_subspace'`` and ``overall_status='UNSUPPORTED_REGIME'``.

    Parameters
    ----------
    steady_state_or_kernel : Any
        Accepts:
        * A HANK steady state (:class:`TwoAssetHANKSteadyState`,
          :class:`OneAssetHANKSteadyState`, :class:`CapitalHANKSteadyState`) or
          HANK kernel implementing ``linear_residual``;
        * A solved :class:`StochasticHANKPolicy` or :class:`ReducedStochasticHANKPolicy`;
        * A Dynare heterogeneity ``.mod`` path/source string, ``ModInspectionReport``,
          or ``(system, state)`` pair from ``puremacro.dsge._heterogeneity``;
        * A generalized pencil tuple ``(L0, L1, n_predetermined[, variables])`` or
          mapping ``{'L0': ..., 'L1': ..., 'n_predetermined': ...}`` (with
          ``convention='pencil'`` for ``L0 v_t = L1 v_{t+1}`` or ``convention='residual'``
          for ``F0 v_t + F1 v_{t+1} = 0``).
    max_dim : int, default 2000
        Hard dimension ceiling enforced before dense ordered QZ factorization.
    distribution_rank : int or None, optional
        Optional distribution basis rank for steady-state/kernel inputs (``None``
        uses the full constraint-nullspace distribution on grids within ``max_dim``).
    marginal_rank : int or None, optional
        Optional marginal-value basis rank for steady-state/kernel inputs.
    rho : float, default 0.7
        Persistence of the exogenous monetary disturbance for kernel assembly.
    variables : Sequence[str], optional
        Trailing aggregate control names (used to measure ``output_loading_norm`` on ``'Y'``).
    convention : {'pencil', 'residual'}, default 'pencil'
        Sign convention when raw matrices are passed.

    Returns
    -------
    SolverDiagnosticRecord
    """
    if isinstance(max_dim, bool) or not isinstance(max_dim, (int, np.integer)) or int(max_dim) < 1:
        raise ValueError(f"max_dim must be a positive integer; got {max_dim!r}")
    max_dim_i = int(max_dim)
    if convention not in ("pencil", "residual"):
        raise ValueError(f"convention must be 'pencil' or 'residual'; got {convention!r}")

    # 1. Raw generalized pencil tuple or mapping
    if isinstance(steady_state_or_kernel, tuple):
        if len(steady_state_or_kernel) == 2 and hasattr(steady_state_or_kernel[0], "linearize"):
            sys_h, st_h = steady_state_or_kernel
            left, right, npre, vars_h, err_h = _heterogeneity_pencil(sys_h, st_h)
            return _classify_generalized_pencil(
                left, right, npre, max_dim=max_dim_i,
                variables=variables or vars_h,
                extra_evidence={"nodes": int(sys_h.size), "household_derivative_errors": err_h},
            )
        if len(steady_state_or_kernel) in (3, 4):
            m0, m1, npre = steady_state_or_kernel[:3]
            vars_tup = steady_state_or_kernel[3] if len(steady_state_or_kernel) == 4 else variables
            left = -m0 if convention == "residual" else m0
            return _classify_generalized_pencil(
                left, m1, int(npre), max_dim=max_dim_i, variables=vars_tup
            )

    if isinstance(steady_state_or_kernel, Mapping):
        if "L0" in steady_state_or_kernel and "L1" in steady_state_or_kernel:
            npre = int(steady_state_or_kernel["n_predetermined"])
            return _classify_generalized_pencil(
                steady_state_or_kernel["L0"],
                steady_state_or_kernel["L1"],
                npre,
                max_dim=max_dim_i,
                variables=steady_state_or_kernel.get("variables", variables),
            )
        if "F0" in steady_state_or_kernel and "F1" in steady_state_or_kernel:
            npre = int(steady_state_or_kernel.get("n_predetermined", steady_state_or_kernel["ns"]))
            return _classify_generalized_pencil(
                -steady_state_or_kernel["F0"],
                steady_state_or_kernel["F1"],
                npre,
                max_dim=max_dim_i,
                variables=steady_state_or_kernel.get("variables", variables),
            )

    # 2. Dynare heterogeneity .mod path / source string / ModInspectionReport
    if isinstance(steady_state_or_kernel, (str, Path)) or hasattr(
        steady_state_or_kernel, "_heterogeneity_program"
    ):
        from puremacro.dsge._heterogeneity import _steady
        from puremacro.dsge.inspection import inspect_mod

        report = (
            steady_state_or_kernel
            if hasattr(steady_state_or_kernel, "_heterogeneity_program")
            else inspect_mod(steady_state_or_kernel, ordered=True)
        )
        prog = getattr(report, "_heterogeneity_program", None)
        if prog is None or not getattr(report, "statements", ()):
            raise ValueError("Supplied .mod program does not declare a heterogeneity steady-state block")
        sys_h, st_h = _steady(prog, report.statements[0], report, None, False)
        upper_dim = int(sys_h.size - 1 + sys_h.size * len(prog.terms) + 2 * len(prog.variables))
        if upper_dim > max_dim_i:
            return make_solver_diagnostic_record(
                converged=True,
                iterations=0,
                stopping_reason="dimension_limit_exceeded",
                solver_method="ordqz_subspace_svd",
                is_accurate=False,
                is_supported=False,
                regime="dimension_limit_exceeded",
                warnings=(f"Upper generalized pencil dimension {upper_dim} exceeds max_dim={max_dim_i}.",),
                boundary_metrics={"upper_dimension": upper_dim, "max_dim": max_dim_i},
                evidence={"nodes": int(sys_h.size), "upper_dimension": upper_dim, "max_dim": max_dim_i},
            )
        left, right, npre, vars_h, err_h = _heterogeneity_pencil(sys_h, st_h)
        return _classify_generalized_pencil(
            left,
            right,
            npre,
            max_dim=max_dim_i,
            variables=variables or vars_h,
            extra_evidence={"nodes": int(sys_h.size), "household_derivative_errors": err_h},
        )

    # 3. Solved StochasticHANKPolicy or ReducedStochasticHANKPolicy
    if hasattr(steady_state_or_kernel, "_F0") and hasattr(steady_state_or_kernel, "_F1") and hasattr(
        steady_state_or_kernel, "transition"
    ):
        pol = steady_state_or_kernel
        ns = int(len(pol.transition))
        agg_names = getattr(getattr(pol, "_kernel", None), "aggregate_names", None)
        return _classify_generalized_pencil(
            -pol._F0,
            pol._F1,
            ns,
            max_dim=max_dim_i,
            variables=variables or agg_names,
            extra_evidence={"model": getattr(getattr(pol, "_kernel", None), "model", "reduced_policy")},
        )

    # 4. HANK SteadyState or Kernel
    from ._hank_one_asset_recursive import _OneAssetKernel
    from .hank_capital import CapitalHANKSteadyState, _CapitalKernel
    from .hank_recursive import _make_basis
    from .hank_reduction import _aggregate_state_names, _make_marginal_basis
    from .hank_two_asset_equilibrium import TwoAssetHANKSteadyState, _TwoAssetKernel
    from .one_asset_hank import OneAssetHANKSteadyState

    if hasattr(steady_state_or_kernel, "linear_residual"):
        kernel = steady_state_or_kernel
    elif isinstance(steady_state_or_kernel, CapitalHANKSteadyState):
        kernel = _CapitalKernel(steady_state_or_kernel)
    elif isinstance(steady_state_or_kernel, OneAssetHANKSteadyState):
        kernel = _OneAssetKernel(steady_state_or_kernel)
    elif isinstance(steady_state_or_kernel, TwoAssetHANKSteadyState):
        kernel = _TwoAssetKernel(steady_state_or_kernel)
    else:
        raise TypeError(
            "steady_state_or_kernel must be a HANK steady state, kernel, stochastic policy, "
            "heterogeneity .mod program, or (L0, L1, n_predetermined) pencil; "
            f"got {type(steady_state_or_kernel).__name__}"
        )

    na = len(_aggregate_state_names(kernel))
    nm = len(kernel.m)
    nu = len(kernel.aggregate_names)
    d_rank = (
        kernel.d.size - kernel.constraints.shape[1]
        if distribution_rank is None
        else int(distribution_rank)
    )
    m_rank = nm if marginal_rank is None else int(marginal_rank)
    anticipated_dim = int(d_rank + na + m_rank + nu)
    if anticipated_dim > max_dim_i:
        return make_solver_diagnostic_record(
            converged=True,
            iterations=0,
            stopping_reason="dimension_limit_exceeded",
            solver_method="ordqz_subspace_svd",
            is_accurate=False,
            is_supported=False,
            regime="dimension_limit_exceeded",
            warnings=(f"Anticipated Schur system dimension {anticipated_dim} exceeds max_dim={max_dim_i}.",),
            boundary_metrics={"system_dimension": anticipated_dim, "max_dim": max_dim_i},
            evidence={
                "model": getattr(kernel, "model", "hank_kernel"),
                "nodes": int(kernel.d.size),
                "system_dimension": anticipated_dim,
                "max_dim": max_dim_i,
            },
        )

    basis = _make_basis(kernel, distribution_rank, None)
    marginals = _make_marginal_basis(kernel, basis, marginal_rank, None, 48)
    ns = int(basis.rank + na)
    nr = int(marginals.rank)
    dim = int(ns + nr + nu)
    full_dim = int(ns + nm + nu)
    zero = np.zeros(full_dim, dtype=float)

    def _expand(vec: np.ndarray) -> np.ndarray:
        return np.r_[vec[:ns], marginals.vectors @ vec[ns : ns + nr], vec[-nu:]]

    def _project(vec: np.ndarray) -> np.ndarray:
        return np.r_[vec[:ns], marginals.vectors.T @ vec[ns : ns + nm], vec[-nu:]]

    F0 = np.empty((dim, dim), dtype=float)
    F1 = np.empty((dim, dim), dtype=float)
    for j in range(dim):
        unit = np.zeros(dim, dtype=float)
        unit[j] = 1.0
        direction = _expand(unit)
        F0[:, j] = _project(kernel.linear_residual(direction, zero, basis, float(rho)))
        F1[:, j] = _project(kernel.linear_residual(zero, direction, basis, float(rho)))

    return _classify_generalized_pencil(
        -F0,
        F1,
        ns,
        max_dim=max_dim_i,
        variables=variables or tuple(kernel.aggregate_names),
        extra_evidence={
            "model": getattr(kernel, "model", "hank_kernel"),
            "nodes": int(kernel.d.size),
            "distribution_rank": int(basis.rank),
            "marginal_rank": nr,
        },
    )
