"""Check local determinacy of Dynare 7.2's computed two-asset HANK example.

Run from the repository root with PYTHONPATH=. and the original
hank_two_assets_steady_state.mod. This check retains its liquid-market
equation and calibration. It does not solve or truncate a sequence Jacobian.
The dense ordered generalized Schur decomposition can take several minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from puremacro.dsge._heterogeneity import _steady
from puremacro.dsge._heterogeneity_solver import _diff
from puremacro.dsge.inspection import inspect_mod


def policy_blocks(system, state):
    """Differentiate the household equations analytically for chi2=2.

    In this case sign(deposit)*abs(deposit) is exactly deposit. The analytic
    derivatives provide an independent check of the numerical derivatives
    around low trading volume, without perturbing a binding asset choice.
    """
    p, par, ag = system.program, state.parameters, state.aggregate
    if (
        p.controls != ["b", "a", "c", "Va", "Vb", "u"]
        or [t.names for t in p.terms] != [{"+Vb"}, {"+Va"}]
        or system.inputs != ["rb", "ra", "tax", "w", "N", "beta"]
        or par["chi2"] != 2
        or system.size != 600
    ):
        raise ValueError("Expected the original computed two-asset model on its 600-node grid.")
    _, A0, B0, C0, D0, P, dP = system.linearize(system.x, system.inputs)
    b, a, c, Va, Vb, _ = system.x.T
    e, b0, a0 = [v.ravel() for v in np.meshgrid(*state.grids.values(), indexing="ij")]
    ra, rb, w, N, tax = (ag[k] for k in ("ra", "rb", "w", "N", "tax"))
    k, beta = par["chi1"], par["beta_ss"]
    g = (1 + ra) * a0
    inv = 1 / (g + par["chi0"])
    trade = (a - g) * inv
    dr = -(1 + trade) * a0 * inv
    envelope = 1 + k * (trade + 0.5 * trade**2)
    mu = c ** (-1 / par["eis"])
    dm = -mu / (c * par["eis"])
    A, B, C, D = map(np.zeros_like, (A0, B0, C0, D0))
    # Euler equations. P interpolates future asset values at today's
    # choices, so its derivative also enters today's policy block.
    A[:, 0, 2] = dm
    A[:, 1, 1] = k * mu * inv
    A[:, 1, 2] = (1 + k * trade) * dm
    B[:, 0, 0] = B[:, 1, 1] = -beta
    D[:, 0, 5] = -(P @ Vb)
    D[:, 1, 5] = -(P @ Va)
    D[:, 1, 1] = mu * k * dr
    for j, grad in enumerate(dP):
        A[:, 0, j] -= beta * (grad @ Vb)
        A[:, 1, j] -= beta * (grad @ Va)
    for i, choice in enumerate((b, a)):
        active = choice <= 1e-12
        B[active, i, :] = D[active, i, :] = A[active, i, :] = 0.0
        A[active, i, i] = 1.0
    # Budget, effective labor and envelope equations.
    A[:, 2, 0] = A[:, 2, 2] = -1
    A[:, 2, 1] = -1 - k * trade
    D[:, 2, 0] = b0
    D[:, 2, 1] = a0 * envelope
    D[:, 2, 2] = -w * N * e
    D[:, 2, 3] = (1 - tax) * N * e
    D[:, 2, 4] = (1 - tax) * w * e
    A[:, 3, 2] = -e * dm
    A[:, 3, 5] = A[:, 4, 3] = A[:, 5, 4] = 1
    A[:, 4, 1] = -(1 + ra) * k * (1 + trade) * mu * inv
    A[:, 4, 2] = -(1 + ra) * envelope * dm
    D[:, 4, 1] = -mu * (envelope + (1 + ra) * k * (1 + trade) * dr)
    A[:, 5, 2] = -(1 + rb) * dm
    D[:, 5, 0] = -mu
    C[:, 0, 4] = C[:, 1, 3] = 1
    errors = {
        key: float(np.max(abs(new - old) / (1 + abs(new))))
        for key, new, old in zip("ABCD", (A, B, C, D), (A0, B0, C0, D0))
    }
    if max(errors.values()) > 1e-5:
        raise ValueError(f"Household derivatives disagree with the analytic check {errors}")
    return A, B, C, D, P, dP, errors


def pencil(system, state):
    """Assemble L0 v[t] = L1 v[t+1] with all aggregate shocks zero."""
    p = system.program
    A, B, C, D, P, dP, errors = policy_blocks(system, state)
    d = state.distribution.ravel()
    n, nx, nz, ny = len(d), len(p.controls), len(p.terms), len(p.variables)
    pivot = np.argmax(d)
    keep = np.arange(n) != pivot
    # There are n-1 independent distribution coordinates. The omitted
    # perturbation is the negative sum of the retained perturbations.
    restore = sparse.eye(n, format="csr")[:, keep].tolil()
    restore[pivot, :] = -1.0
    restore = restore.tocsr()

    def diagonal(array):
        return sparse.block_diag([sparse.coo_matrix(block) for block in array], format="csr")

    # Eliminate current controls dx[t] = Ry y[t] + Rz z[t+1], z[t] = C dx[t].
    selector = np.array([[v == key for v in p.variables] for key in system.inputs])
    Ry = (np.linalg.solve(A, -D) @ selector).reshape(n * nx, ny)
    Rz = diagonal(np.linalg.solve(A, -B)) @ sparse.kron(P, sparse.eye(nz), format="csr")
    Cz = diagonal(C)
    # Forward distribution derivative from the same lottery.
    change = sum(
        grad.T @ sparse.csr_matrix((d, (np.arange(n), np.arange(n) * nx + j)), shape=(n, n * nx))
        for grad, j in zip(dP, system.state_ids)
    ).tocsr()
    propagate = P.T.tocsr()[keep] @ restore

    keys = [s + name for s in ("-", "", "+") for name in p.variables] + ["@" + name for name in p.sums]
    G = _diff(system.a_equations, system.aggregate_env(system.x, d), keys, 1)[0]
    lag, now, lead = np.split(G[:, : 3 * ny], 3, axis=1)
    slope = G[:, 3 * ny :]
    lags = lag.any(axis=0)
    lagged = np.array(p.variables)[lags].tolist()
    # Changes in a sum reflect both policies and the opening distribution.
    X = sum(
        sparse.csr_matrix(slope[:, i, None] * d[None, :]) @ sparse.eye(n * nx, format="csr")[j::nx]
        for i, j in enumerate(system.sum_ids)
    )
    W = slope @ system.x[:, system.sum_ids].T @ restore
    # Rows and columns have the same order: mass, lags, continuation, aggregates.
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
            [sparse.eye(n - 1), None, -(change @ Rz)[keep], None],
            [None, sparse.eye(len(lagged)), None, None],
            [None, None, Cz @ Rz, None],
            [None, None, -X @ Rz, csr(-lead)],
        ],
        format="csr",
    )
    return left, right, lagged, errors


def diagnose(path):
    report = inspect_mod(path, ordered=True)
    if report.exit_code or report.statements[0].name != "heterogeneity_compute_steady_state":
        raise ValueError("Expected the original hank_two_assets_steady_state.mod program.")
    p = report._heterogeneity_program
    system, state = _steady(p, report.statements[0], report, None, False)
    if min(state.minimum_multiplier.values()) <= 0 or state.household_residual > 1e-9:
        raise ValueError("Invalid or weakly binding steady state")
    left, right, lags, errors = pencil(system, state)
    npre = system.size - 1 + len(lags)
    ny = len(p.variables)
    # Eliminate internal states in the frequency domain. At z=1 this is
    # the stationary aggregate derivative after fixing the mass normalization.
    frequencies = {}
    for omega in (0.0, 0.001, 0.01, 0.04, 0.1):
        M = left - np.exp(1j * omega) * right
        inner = splu(M[:-ny, :-ny].tocsc()).solve(M[:-ny, -ny:].toarray())
        reduced = M[-ny:, -ny:].toarray() - M[-ny:, :-ny] @ inner
        s = linalg.svdvals(reduced)
        frequencies[str(omega)] = dict(sigma_min=float(s[-1]), condition=float(s[0] / s[-1]))
    print(f"Solving the {left.shape[0]}-dimensional generalized pencil", flush=True)
    A, B, alpha, beta, _, Z = linalg.ordqz(left.toarray(), right.toarray(), sort="iuc")
    if np.min(np.maximum(abs(alpha), abs(beta))) < 1e-10:
        raise ValueError("Unresolved singular generalized pencil")
    roots = abs(alpha[abs(beta) > 1e-10] / beta[abs(beta) > 1e-10])
    if np.min(abs(roots - 1)) < 1e-7:
        raise ValueError("Stable-root classification ambiguous")
    k = int(np.sum(abs(alpha) < abs(beta)))
    basis = Z[:, :k]
    transition = linalg.solve(B[:k, :k], A[:k, :k])
    residual = float(np.max(abs(left @ basis - (right @ basis) @ transition)))
    # Null directions in the stable subspace leave all initial states
    # unchanged. A nonzero output loading proves economic nonuniqueness.
    _, singular, vh = linalg.svd(basis[:npre, :], full_matrices=True)
    rank = int(np.sum(singular > 1e-9))
    null = basis @ vh[rank:].T
    initial_error = float(np.max(abs(null[:npre]), initial=0))
    impact = np.linalg.norm(null[-ny:], axis=1)
    output = float(impact[p.variables.index("Y")])
    if residual > 1e-8 or initial_error > 1e-8 or rank != npre or k <= rank or output < 1e-10:
        raise ValueError("Inconclusive stable-space check")
    return dict(
        input_hashes={Path(k).name: v for k, v in report.source_hashes.items()},
        household_scaled_derivative_error=errors,
        frequencies=frequencies,
        dimension=left.shape[0],
        independent_masses=system.size - 1,
        lagged_aggregates=lags,
        predetermined=npre,
        stable=k,
        largest_stable=float(max(roots[roots < 1])),
        smallest_unstable=float(min(roots[roots > 1])),
        initial_rank=rank,
        initial_min_singular=float(singular[-1]),
        free_directions=k - rank,
        stable_subspace_residual=residual,
        initial_state_residual=initial_error,
        output_loading_norm=output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.model)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
