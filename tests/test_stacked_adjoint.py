"""Analytic and independently re-solved checks for sparse path derivatives."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from puremacro.dsge import (
    StackedLinearization, StackedProblem, linearize_stacked, solve_stacked_newton_krylov,
)


def _linear(**kwargs):
    def equations(lead, now, lag, eps):
        return now - .23 * lag - .16 * lead - eps

    opts = dict(y_init=[1.], y_end=[2.], exogenous_path=np.arange(7.),
                jvp_method="complex", variable_names=["x"])
    return StackedProblem(equations, **{**opts, **kwargs})


@pytest.fixture
def solved():
    problem = _linear()
    return problem, solve_stacked_newton_krylov(problem, tol=1e-12)


def test_jvp_vjp_and_multiple_solves_match_independent_dense_system(solved):
    lin = linearize_stacked(*solved)
    assert isinstance(lin, StackedLinearization)
    n = 7
    jac = np.eye(n) - .23 * np.eye(n, k=-1) - .16 * np.eye(n, k=1)
    assert lin.n == n and lin.nnz == 3*n - 2 and lin.factor_nnz >= lin.nnz
    assert lin.residual_norm <= 1e-12
    rhs = np.arange(7.)
    rhs[0] += .23
    rhs[-1] += .16 * 2
    np.testing.assert_allclose(lin.path[:, 0], np.linalg.solve(jac, rhs))
    rng = np.random.default_rng(5)
    v, w = rng.normal(size=(2, n))
    assert w @ lin.jvp(v) == pytest.approx(v @ lin.vjp(w))
    for x in (v, np.column_stack([v, w]), np.eye(n)):
        np.testing.assert_allclose(lin.jvp(x), jac @ x, atol=1e-14)
        np.testing.assert_allclose(lin.vjp(x), jac.T @ x, atol=1e-14)
        np.testing.assert_allclose(lin.solve(x), np.linalg.solve(jac, x), atol=1e-14)
        np.testing.assert_allclose(lin.solve(x, transpose=True), np.linalg.solve(jac.T, x), atol=1e-14)
    partials = rng.normal(size=(n, 3))
    explicit = np.array([.25, .5, 1.])
    expected = explicit - w @ np.linalg.solve(jac, partials)
    for fp in (partials, sparse.csr_matrix(partials), sparse.coo_array(partials)):
        np.testing.assert_allclose(lin.gradient(w, fp, direct=explicit), expected)
    # A single parameter remains a length-one gradient.
    np.testing.assert_allclose(lin.gradient(w, partials[:, :1]), (expected - explicit)[:1])


def test_ramsey_spending_path_against_resolves_and_terminal_identity():
    alpha, beta, delta = .33, .96, .10
    kss = (alpha / (1 / beta - 1 + delta)) ** (1 / (1-alpha))
    css = kss**alpha - delta * kss

    def equations(future, current, past, g):
        c, k = current
        return [1/c - beta / future[0] * (alpha * k**(alpha - 1) + 1 - delta),
                k + c + g - past[1]**alpha - (1 - delta) * past[1]]

    def solve(g):
        problem = StackedProblem(equations, [css, .7 * kss], [css, kss], g,
                                 jvp_method="complex", variable_names=["c", "k"])
        result = solve_stacked_newton_krylov(problem, tol=1e-13, jacobian_scale=1.)
        return problem, result

    t = 60
    discounts = beta**np.arange(t)
    g = .02 * css * .96**np.arange(t)
    lin = linearize_stacked(*solve(g))
    assert lin.nnz == 6*t - 2
    resource = np.arange(1, 2*t, 2)
    fp = sparse.csc_matrix((np.ones(t), (resource, np.arange(t))), shape=(2*t, t))
    grad_y = np.zeros(2*t)
    weights = discounts / lin.path[:, 0]
    grad_y[::2] = weights
    grad = lin.gradient(grad_y, fp)
    forward = lin.solve(-fp.toarray())
    np.testing.assert_allclose(grad, grad_y @ forward, atol=2e-14, rtol=0)
    # Euler and the differentiated resource constraints telescope. Omitting
    # continuation utility leaves a terminal capital term at finite T.
    np.testing.assert_allclose(grad, -weights - weights[-1] * forward[-1], atol=2e-13, rtol=0)
    assert abs(grad[0] + weights[0]) > 1e-5
    for j in (0, 29, 59):
        bump = np.zeros(t)
        bump[j] = 1e-4
        up = solve(g + bump)[1].to_numpy()[:, 0]
        down = solve(g - bump)[1].to_numpy()[:, 0]
        fd = discounts @ (np.log(up) - np.log(down)) / (2 * bump[j])
        assert grad[j] == pytest.approx(fd, abs=2e-8)


def test_owned_snapshot_and_fresh_residual_even_if_solver_has_cached_path():
    intercept = [1.]
    problem = StackedProblem(lambda yp, y, ym, e: y - intercept[0], [0.], [0.],
                             n_periods=3, jvp_method="complex")
    result = solve_stacked_newton_krylov(problem)
    lin = linearize_stacked(problem, result)
    with pytest.raises(ValueError):
        lin.path.setflags(write=True)
    intercept[0] = 2.
    with pytest.raises(ValueError, match="Stale|residual"):
        linearize_stacked(problem, result)
    result.path["y_0"] = 0.
    np.testing.assert_allclose(lin.path, np.ones((3, 1)))
    np.testing.assert_allclose(lin.solve(np.ones(3)), 1.)


def test_reject_ineligible_solutions_and_changed_boundaries(solved):
    p, r = solved
    for bad in (replace(r, converged=False), replace(r, path=r.path.iloc[::-1]),
                replace(r, path=r.path.rename(columns={"x": "z"})),
                replace(r, path=r.path + 1), replace(r, path=r.path * np.nan),
                replace(r, residual_norm=np.nan), replace(r, metadata={})):
        with pytest.raises(ValueError):
            linearize_stacked(p, bad)
    for other in (_linear(y_init=[2.]), _linear(y_end=[1.]),
                  _linear(exogenous_path=np.arange(7.) + 1),
                  _linear(terminal_policy=lambda y: y),
                  _linear(mcp_specs=[(0, 0, 1., "LOWER", 0., None, "x")])):
        with pytest.raises(ValueError):
            linearize_stacked(other, r)
    loose = solve_stacked_newton_krylov(p, tol=10., step_tol=None)
    assert loose.converged and loose.residual_norm > 1e-8
    with pytest.raises(ValueError, match="residual"):
        linearize_stacked(p, loose)


@pytest.mark.parametrize("equation,reason", [
    (lambda yp, y, ym, e: y * 0, "Singular"),
    (lambda yp, y, ym, e: y + .5 * np.abs(y), "Nonsmooth"),
])
def test_singular_or_kinked_at_exact_solution(equation, reason):
    p = StackedProblem(equation, [0.], [0.], n_periods=5)
    r = solve_stacked_newton_krylov(p, preconditioner=None, step_tol=None)
    with pytest.raises(ValueError, match=reason):
        linearize_stacked(p, r)


def test_inconsistent_derivative_and_poor_linear_residual(solved):
    _, result = solved
    for slope in (2., np.nan):
        wrong = _linear(blocks_fn=lambda *args: (np.zeros((1, 1)), np.array([[slope]]),
                                                  np.zeros((1, 1))))
        with pytest.raises(ValueError, match="Jacobian"):
            linearize_stacked(wrong, result)
    strict = linearize_stacked(*solved, solve_tol=1e-30)
    with pytest.raises(ValueError, match="residual"):
        strict.solve(np.arange(7.))


def test_no_broadcast_nonfinite_or_complex_derivatives(solved):
    lin = linearize_stacked(*solved)
    for bad in ([1.], np.zeros((1, 7)), np.zeros((7, 0)), np.ones(7, complex),
                np.ones(7, bool), np.full(7, np.inf)):
        for method in (lin.solve, lin.jvp, lin.vjp):
            with pytest.raises(ValueError):
                method(bad)
    with pytest.raises(ValueError, match="transpose"):
        lin.solve(np.ones(7), transpose=1)
    for bad in (np.ones(7), np.ones((6, 1)), np.empty((7, 0)), np.ones((7, 1), complex),
                np.full((7, 1), np.nan), sparse.csc_matrix([[np.inf]] * 7)):
        with pytest.raises(ValueError, match="parameter_jacobian"):
            lin.gradient(np.ones(7), bad)
    for bad in (np.ones(3), np.ones((7, 1)), np.full(7, np.nan)):
        with pytest.raises(ValueError, match="objective_gradient"):
            lin.gradient(bad, np.ones((7, 2)))
    for bad in ([1.], [1., np.inf]):
        with pytest.raises(ValueError, match="direct"):
            lin.gradient(np.ones(7), np.ones((7, 2)), direct=bad)
    for bad in (dict(residual_tol=0.), dict(solve_tol=np.nan), dict(residual_tol=True)):
        with pytest.raises(ValueError):
            linearize_stacked(*solved, **bad)


def test_singular_equations_with_roundoff_in_the_last_pivot():
    # Row two is three times row one. In floating-point SuperLU can return
    # a finite second pivot of order 1e-16 instead of a singularity error.
    matrix = np.array([[11., 3.], [33., 9.]])
    problem = StackedProblem(lambda yp, y, ym, e: matrix @ y, [0., 0.], [0., 0.],
                             n_periods=1, jvp_method="complex")
    result = solve_stacked_newton_krylov(problem, preconditioner=None, step_tol=None)
    with pytest.raises(ValueError, match="ingular"):
        linearize_stacked(problem, result)


def test_equation_scaling_keeps_gradient_in_parameter_units():
    # Six orders on either side of one. The common solution is zero.
    matrix = np.array([[2., .4], [-.3, 1.]])
    weights = np.array([1., -.5])
    fp = np.array([[.2], [.8]])
    expected = -weights @ np.linalg.solve(matrix, fp)
    for units in (np.ones(2), np.array([1e6, 1e-6]), np.array([1e-6, 1e6])):
        def equations(lead, now, lag, eps):
            return units * (matrix @ now)

        problem = StackedProblem(equations, [0., 0.], [0., 0.], n_periods=1,
                                 jvp_method="complex")
        result = solve_stacked_newton_krylov(problem, preconditioner=None, step_tol=None)
        lin = linearize_stacked(problem, result)
        np.testing.assert_allclose(lin.gradient(weights, units[:, None] * fp), expected, rtol=1e-13)
