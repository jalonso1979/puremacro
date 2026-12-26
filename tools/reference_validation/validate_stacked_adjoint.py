"""Check Ramsey spending derivatives against forward solves and nonlinear refits.

Run python -m tools.reference_validation.validate_stacked_adjoint from the
repository root. Times describe a local run. The problem has fixed boundaries
and signed net spending, with no utility beyond the final period.
"""
from __future__ import annotations

import csv
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

from puremacro.dsge import StackedProblem, linearize_stacked, solve_stacked_newton_krylov

ALPHA, BETA, DELTA = .33, .96, .10
KSS = (ALPHA / (1/BETA - 1 + DELTA))**(1/(1-ALPHA))
CSS = KSS**ALPHA - DELTA*KSS


def equations(lead, now, lag, spending):
    c, k = now
    return [1/c - BETA/lead[0] * (ALPHA*k**(ALPHA-1) + 1 - DELTA),
            k + c + spending - lag[1]**ALPHA - (1-DELTA)*lag[1]]


def transition(g):
    problem = StackedProblem(equations, [CSS, .7*KSS], [CSS, KSS], g,
                             variable_names=["c", "k"], jvp_method="complex")
    result = solve_stacked_newton_krylov(problem, tol=1e-13, jacobian_scale=1.)
    if not result.converged or np.any(result.to_numpy() <= 0):
        raise ArithmeticError("Ramsey transition failed")
    return problem, result


def utility(g):
    _, result = transition(g)
    return BETA**np.arange(len(g)) @ np.log(result.to_numpy()[:, 0])


def verify(n):
    g = .02*CSS*.96**np.arange(n)
    problem, result = transition(g)
    t0 = perf_counter()
    lin = linearize_stacked(problem, result)
    setup = perf_counter() - t0
    fy = np.zeros(lin.n)
    fy[::2] = BETA**np.arange(n) / lin.path[:, 0]
    dates = np.arange(n)
    fp = sparse.csc_matrix((np.ones(n), (2*dates+1, dates)), shape=(2*n, n))
    grad = lin.gradient(fy, fp)
    seconds = []
    for _ in range(7):
        t0 = perf_counter()
        lin.gradient(fy, fp)
        seconds.append(perf_counter() - t0)
    rng = np.random.default_rng(189 + n)
    x, z = rng.normal(size=(2, lin.n))
    gap = abs(z @ lin.jvp(x) - lin.vjp(z) @ x)
    adj = lin.solve(fy, transpose=True)
    resid = max(abs(lin.vjp(adj) - fy))
    # The dense RHS is only for validation. The adjoint above takes sparse F_g.
    forward = lin.solve(-fp.toarray())
    max_error = max(abs(grad - fy @ forward))
    # Fixed consumption at T+1 gives a nonzero terminal-capital correction.
    envelope = max(abs(grad + fy[::2] + fy[-2]*forward[-1]))
    fd = []
    for date in (0, 11, n//2-1, n-1):
        for h in (1e-4, 2e-5):
            shift = np.zeros_like(g)
            shift[date] = h
            central = (utility(g+shift) - utility(g-shift))/(2*h)
            fd.append(abs(central-grad[date]))
    if max(gap, resid, max_error, envelope) > 1e-10 or max(fd) > 1e-7:
        raise ArithmeticError(f"Derivative check failed at T={n}")
    return dict(periods=n, unknowns=lin.n, nnz=lin.nnz, factor_nnz=lin.factor_nnz,
                setup_seconds=setup, gradient_seconds_median=np.median(seconds),
                primal=lin.residual_norm, transpose_residual=resid, duality=gap,
                forward_error=max_error, envelope_error=envelope, central_error=max(fd),
                nonlinear_refits=2*len(fd), dU_dg1=grad[0], dU_dg60=grad[59], dU_dgT=grad[-1])


def main() -> None:
    rows = [verify(n) for n in (60, 120, 240, 480)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
