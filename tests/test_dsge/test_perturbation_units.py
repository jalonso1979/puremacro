"""Perturbation results must not depend on the units in which a variable is measured.

Writing a model with ``B = S * b`` instead of ``b`` multiplies rows and columns of its
derivative matrices by powers of ``S``; the economics is unchanged. The reference values
below are closed forms of a linear state system with a discounted quadratic and cubic
payoff, evaluated by brute-force summation in the units ``S = 1``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import build, build_dynare, load_mod
from puremacro.dsge._moments import conditional_fevd, first_order_moments
from puremacro.dsge._sylvester import (
    solve_dense_sylvester_fallback,
    solve_generalized_sylvester_schur,
    solve_order1_sylvester,
    solve_order3_sylvester_schur,
)
from puremacro.dsge.local_accuracy import diagnose_perturbation

UNITS = (1e-6, 1e-3, 1.0, 1e3, 1e4, 1e5, 1e6)

# Oscillating pair: eigenvalues 0.7 +/- 0.4i, modulus 0.806.
A = np.array([[0.7, 0.4], [-0.4, 0.7]])
BETA = 0.95
SD = 0.02


def _oscillator(units: float) -> str:
    """``B = units * b`` and a rate ``r`` rotate; ``p`` discounts a nonlinear payoff of both."""
    return f"""
    var B r p;
    varexo e;
    parameters S beta;
    S = {units!r}; beta = {BETA};
    model;
      B/S = 0.7*B(-1)/S + 0.4*r(-1) + e;
      r = -0.4*B(-1)/S + 0.7*r(-1);
      p = beta*p(+1) + (B/S)*r + 0.5*r^2 + (B/S)^2*r;
    end;
    initval; B=0; r=0; p=0; end;
    shocks; var e; stderr {SD}; end;
    """


def _payoff_series(terms: int = 400) -> tuple[np.ndarray, np.ndarray, float]:
    """Curvature of ``p`` in the lagged state and ``E[p]``, by direct summation.

    With ``x_t = A x_{t-1} + (1, 0)' e_t`` and payoff ``q(x) = b r + r^2/2 + b^2 r``,
    ``p(x_{t-1}) = sum_j beta^j E q(x_{t+j})``. Hence ``ghxx = 2 sum_j beta^j A^{j+1}' Q A^{j+1}``
    with ``q2(x) = x' Q x``, ``ghxxx = 6 sum_j beta^j T (A^{j+1})^{kron 3}`` with ``T`` the
    symmetric tensor of ``b^2 r``, and ``E[p] = tr(Q Omega) / (1 - beta)`` because the cubic
    payoff has mean zero under Gaussian shocks.
    """
    q = np.array([[0.0, 0.5], [0.5, 0.5]])
    t = np.zeros((2, 2, 2))
    for idx in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        t[idx] = 1.0 / 3.0
    ghxx = np.zeros((2, 2))
    ghxxx = np.zeros((2, 2, 2))
    omega = np.zeros((2, 2))
    power = np.eye(2)
    for j in range(terms):
        omega += SD**2 * np.outer(power[:, 0], power[:, 0])
        power = power @ A
        ghxx += 2.0 * BETA**j * power.T @ q @ power
        ghxxx += 6.0 * BETA**j * np.einsum("abc,ai,bj,ck->ijk", t, power, power, power)
    return ghxx, ghxxx, float(np.trace(q @ omega) / (1.0 - BETA))


@pytest.mark.parametrize("units", UNITS)
def test_second_and_third_order_rules_do_not_depend_on_units(units):
    ghxx, ghxxx, mean_p = _payoff_series()
    model = load_mod(_oscillator(units))
    sol2 = model.solve(order=2)
    sol3 = model.solve(order=3)
    assert sol2.state_names == ("B", "r")
    scale = np.array([units, 1.0])

    row = list(sol2.variable_names).index("p")
    got2 = sol2.ghxx[row] * np.kron(scale, scale)
    np.testing.assert_allclose(got2, ghxx.ravel(), rtol=1e-9, atol=1e-9)
    got3 = sol3.ghxxx[row] * np.kron(np.kron(scale, scale), scale)
    np.testing.assert_allclose(got3, ghxxx.ravel(), rtol=1e-9, atol=1e-9)

    # E[p] = E[q] / (1 - beta), the discounted payoff of the ergodic distribution.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sol in (sol2, sol3):
            assert sol.ergodic_mean()["controls"]["p"] == pytest.approx(mean_p, rel=1e-8)


def _growth(units: float) -> str:
    """Growth model with capital measured in ``units`` and a discount-factor shock."""
    alpha, beta, delta = 0.33, 0.99, 0.025
    k = ((1 / beta - 1 + delta) / alpha) ** (1 / (alpha - 1))
    c = k**alpha - delta * k
    return f"""
    var K C z q;
    varexo e u;
    parameters S alpha beta delta gam;
    S = {units!r}; alpha = {alpha}; beta = {beta}; delta = {delta}; gam = 2;
    model;
      C^(-gam) = beta*C(+1)^(-gam)*(alpha*exp(z(+1))*(K/S)^(alpha-1) + 1 - delta)*exp(q);
      C + K/S = exp(z)*(K(-1)/S)^alpha + (1 - delta)*K(-1)/S;
      z = 0.95*z(-1) + e;
      q = 0.5*q(-1) + u;
    end;
    initval; K = {k * units!r}; C = {c!r}; z = 0; q = 0; end;
    shocks; var e; stderr 0.01; var u; stderr 0.002; end;
    """


@pytest.mark.parametrize("units", [1e-6, 1e6])
def test_every_third_order_tensor_of_the_growth_model_rescales(units):
    """All decision-rule tensors of a model with real roots convert with the units."""
    base = load_mod(_growth(1.0)).solve(order=3)
    other = load_mod(_growth(units)).solve(order=3)
    assert other.state_names == base.state_names
    states = np.array([units if s == "K" else 1.0 for s in base.state_names])
    rows = np.array([units if v == "K" else 1.0 for v in base.variable_names])[:, None]
    shocks = np.ones(base.n_shocks)

    def kron(*factors):
        out = np.ones(1)
        for factor in factors:
            out = np.kron(out, factor)
        return out

    modes = {
        "ghxx": kron(states, states),
        "ghxu": kron(states, shocks),
        "ghuu": kron(shocks, shocks),
        "ghxxx": kron(states, states, states),
        "ghxxu": kron(states, states, shocks),
        "ghxuu": kron(states, shocks, shocks),
        "ghuuu": kron(shocks, shocks, shocks),
        "ghxss": states,
        "ghuss": shocks,
        "ghs2": np.ones(1),
    }
    for name, factor in modes.items():
        want = np.asarray(getattr(base, name)).reshape(len(rows), -1)
        got = np.asarray(getattr(other, name)).reshape(len(rows), -1) * factor / rows
        # The first-order rule of the rescaled model carries a relative error near 1e-7.
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * np.abs(want).max(), err_msg=name)


@pytest.mark.parametrize("units", [1e3, 1e5, 1e6])
def test_sylvester_blocks_match_a_dense_solve_in_balanced_units(units):
    """Schur recursion against the Kronecker system solved in well-scaled units."""
    rng = np.random.default_rng(3)
    n, n_x = 3, 2
    a_hat = 1.5 * np.eye(n) + 0.2 * rng.standard_normal((n, n))
    a_plus = 0.3 * rng.standard_normal((n, n))
    d = np.array([units, 1.0])
    col = np.array([units, 1.0, 1.0])                  # units of the unknowns
    for order, solve in (
        (1, solve_order1_sylvester),
        (2, solve_generalized_sylvester_schur),
        (3, solve_order3_sylvester_schur),
    ):
        k = rng.standard_normal((n, n_x**order))
        power, modes = np.eye(1), np.ones(1)
        for _ in range(order):
            power, modes = np.kron(power, A), np.kron(modes, d)
        system = np.kron(np.eye(n_x**order), a_hat) + np.kron(power.T, a_plus)
        want = np.linalg.solve(system, -k.ravel(order="F")).reshape((n, -1), order="F")

        scaled = (a_hat / col, a_plus / col, A * d[:, None] / d, k / modes)
        got = solve(*scaled) / col[:, None] * modes
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)
        dense = solve_dense_sylvester_fallback(*scaled, order=order) / col[:, None] * modes
        np.testing.assert_allclose(dense, want, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("size", [1e-14, 1e-6, 1.0, 1e8])
def test_inconsistent_singular_system_is_refused_at_every_magnitude(size):
    """0 * x = 1.5 * size has no solution, however small the units of the right-hand side."""
    a_hat = np.array([[1.0, 0.0], [0.0, 0.0]])
    a_plus = np.zeros((2, 2))
    h_x = np.array([[0.5]])
    for solve in (solve_order1_sylvester, solve_generalized_sylvester_schur, solve_order3_sylvester_schur):
        with pytest.raises(np.linalg.LinAlgError, match="inconsistent"):
            solve(a_hat, a_plus, h_x, size * np.array([[-2.0], [1.5]]))
        consistent = solve(a_hat, a_plus, h_x, size * np.array([[-2.0], [0.0]]))
        np.testing.assert_allclose(consistent, size * np.array([[2.0], [0.0]]), rtol=1e-14)


@pytest.mark.parametrize("units", [1.0, 1e4, 1e6])
def test_residual_diagnostic_detects_a_wrong_rule_in_any_units(units):
    """Zeroing one curvature coefficient leaves the same relative residual in every unit."""
    sol = load_mod(_oscillator(units)).solve(order=2)
    assert diagnose_perturbation(sol).sylvester_residuals["ghxx"] < 1e-13
    row = list(sol.variable_names).index("p")
    wrong = sol.ghxx.copy()
    wrong[row, 3] = 0.0                                # p's own curvature in the rate r
    object.__setattr__(sol, "ghxx", wrong)
    report = diagnose_perturbation(sol)
    assert report.sylvester_residuals["ghxx"] > 1e-2
    assert any("ghxx exceeds" in text for text in report.warnings)


def _cubic(units: float) -> str:
    """``y = k^2 + k^3`` with ``k`` the sum of two AR(1) processes and ``K = units * k``.

    The third-order solution of a static cubic is exact, so the pruned moments of ``y`` are
    Gaussian moments of ``k``.
    """
    return f"""
    var K z y;
    varexo e u;
    parameters S; S = {units!r};
    model;
      K/S = 0.9*K(-1)/S + z + e;
      z = 0.5*z(-1) + u;
      y = (K/S)^2 + (K/S)^3;
    end;
    initval; K = 0; z = 0; y = 0; end;
    shocks; var e; stderr 0.1; var u; stderr 0.05; end;
    """


@pytest.mark.parametrize("units", [1e-6, 1e-3, 1.0, 1e3, 1e4, 1e6])
def test_exact_pruned_moments_do_not_depend_on_units(units):
    """Order 2 and order 3 against Isserlis' theorem, with the state in any units.

    For a zero-mean Gaussian process with autocovariances g_h: cov(k_t^2, k_{t-h}^2) = 2 g_h^2
    and cov(k_t^3, k_{t-h}^3) = 9 g_0^2 g_h + 6 g_h^3; the cross terms are odd moments.
    """
    gamma = np.zeros(3)                                # brute-force MA representation of k
    psi_e, psi_u, z = 1.0, 1.0, 1.0
    history = []
    for _ in range(600):
        history.append((0.1 * psi_e, 0.05 * psi_u))
        z *= 0.5
        psi_e, psi_u = 0.9 * psi_e, 0.9 * psi_u + z
    psi = np.array(history)
    for h in range(3):
        gamma[h] = np.sum(psi[h:] * psi[: len(psi) - h])
    g0 = gamma[0]
    square = 2.0 * gamma**2
    cube = 9.0 * g0**2 * gamma + 6.0 * gamma**3

    model = load_mod(_cubic(units))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # SciPy's ill-conditioning warning included
        third = model.solve(order=3).theoretical_moments(lags=2)
        second = model.solve(order=2).theoretical_moments(lags=2, pruning=True)
    for table, want in ((second, square), (third, square + cube)):
        assert table.moments.loc["y", "Mean"] == pytest.approx(g0, rel=1e-9)
        assert table.moments.loc["y", "Variance"] == pytest.approx(want[0], rel=1e-9)
        np.testing.assert_allclose(table.autocorr.loc["y"], want[1:] / want[0], rtol=1e-9)
        assert table.moments.loc["K", "Std.Dev."] == pytest.approx(units * np.sqrt(g0), rel=1e-9)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("units", [1e3, 1e4, 1e5, 1e6])
def test_growth_model_moments_do_not_depend_on_the_units_of_capital(order, units):
    kwargs = {"pruning": True} if order == 2 else {}
    base = load_mod(_growth(1.0)).solve(order=order).theoretical_moments(**kwargs)
    other = load_mod(_growth(units)).solve(order=order).theoretical_moments(**kwargs)
    scale = pd.Series({v: units if v == "K" else 1.0 for v in base.moments.index})
    for column in ("Std.Dev.", "Mean"):
        np.testing.assert_allclose(
            other.moments[column] / scale, base.moments[column], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(other.autocorr, base.autocorr, rtol=1e-6)
    np.testing.assert_allclose(other.fevd, base.fevd, atol=1e-4)


def test_first_order_moments_of_a_larger_system_do_not_depend_on_units():
    """Sixteen states whose units span twelve orders of magnitude, against a truncated sum."""
    block = np.array([[0.97, 0.08, 0.05, 0.0], [0.0, 0.95, 0.1, 0.0],
                      [0.0, 0.0, 0.6, 0.3], [0.0, 0.0, -0.3, 0.6]])
    impact = np.array([[0.01, 0.0], [0.007, 0.002], [0.0, 0.01], [0.0, 0.003]])
    want, power = np.zeros((4, 4)), np.eye(4)
    for _ in range(2000):                              # 0.97^4000 is below rounding error
        want += power @ impact @ impact.T @ power.T
        power = power @ block
    units = np.ones(16)
    units[[0, 15]] = 1e6, 1e-6
    g = np.kron(np.eye(4), block) * units[:, None] / units
    n = np.vstack([impact] * 4) * units[:, None]
    sigma_x, gamma_0, _ = first_order_moments(g, n, np.eye(16), np.zeros((16, 2)), np.eye(2), 1)
    for got in (sigma_x, gamma_0):
        np.testing.assert_allclose(got / np.outer(units, units), np.tile(want, (4, 4)), rtol=1e-9)
    shares = conditional_fevd(
        g, n, np.eye(16), np.zeros((16, 2)), np.ones(2), [None],
        [f"x{i}" for i in range(16)], ["e", "u"],
    ).to_numpy()
    first = np.zeros(4)
    power = np.eye(4)
    for _ in range(2000):
        first += (power @ impact[:, 0]) ** 2
        power = power @ block
    np.testing.assert_allclose(shares[:, 0], np.tile(first / np.diag(want), 4), rtol=1e-9)


def _copy_in_other_units(units: float, order: int):
    """``K = units k`` with k an AR(1), and two constants that are differences of equal terms."""
    text = f"""
        var k K twin gap share; varexo e;
        model;
          k = 0.9*k(-1) + e;
          K = {units!r}*k;
          twin = {units!r}*(0.9*k(-1) + e);
          gap = K(-1) - twin(-1);
          share = exp(k)/(2*exp(k));
        end;
        initval; k = 0; K = 0; twin = 0; gap = 0; share = 0.5; end;
        shocks; var e; stderr 0.01; end;
    """
    return load_mod(text).solve(order=order)


@pytest.mark.parametrize("units", [1e-9, 1e-6, 1.0, 1e6])
@pytest.mark.parametrize("order, kwargs", [(1, {}), (2, {}), (2, {"pruning": True}), (3, {})])
def test_autocorrelations_do_not_depend_on_units(units, order, kwargs):
    """An AR(1) has autocorrelations 0.9 and 0.81 in any units, and a constant has none.

    ``gap`` and ``share`` are constant. What is computed for them is rounding noise, whatever
    its absolute size, and has no correlation to report.
    """
    res = _copy_in_other_units(units, order).theoretical_moments(lags=2, **kwargs)
    np.testing.assert_allclose(res.autocorr.loc["K"], [0.9, 0.81], rtol=1e-9)
    assert res.correlation.loc["K", "k"] == pytest.approx(1.0, rel=1e-9)
    assert res.autocorr_matrices[0].loc["K", "k"] == pytest.approx(0.9, rel=1e-9)
    assert res.autocorr.loc[["gap", "share"]].isna().all(axis=None)
    assert res.correlation.loc[["gap", "share"], ["k", "K", "twin"]].isna().all(axis=None)


def test_autocorrelations_of_a_model_in_its_own_timing_do_not_depend_on_units():
    """The same for ``build()``, where the states of the period are predetermined."""
    model = build(
        lambda xp, x, e, p: [xp.k - 0.9 * x.k - e.eps, x.y - 1e-6 * x.k, x.d - (1e6 * x.y - x.k)],
        variables=["k", "y", "d"], states=["k"], shocks=["eps"],
        steady_state={"k": 0.0, "y": 0.0, "d": 0.0},
    )
    res = model.theoretical_moments(sigma=0.01, lags=2)
    np.testing.assert_allclose(res.autocorr.loc["y"], [0.9, 0.81], rtol=1e-9)
    assert res.correlation.loc["y", "k"] == pytest.approx(1.0, rel=1e-9)
    assert res.autocorr.loc["d"].isna().all()


def test_filtered_autocorrelations_do_not_depend_on_units():
    small, unit = (_copy_in_other_units(units, 1).theoretical_moments(lags=1, hp_filter=1600.0)
                   for units in (1e-6, 1.0))
    # Filtering is linear, so K has the autocorrelation of k in any units.
    assert small.autocorr.loc["K", "Lag 1"] == pytest.approx(unit.autocorr.loc["k", "Lag 1"], rel=1e-9)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("units", [1e-3, 1.0, 1e4])
def test_autocorrelations_of_a_model_written_as_a_function(order, units):
    """Numerical second and third derivatives do not turn a variable into a constant.

    A large variable with a zero steady state is the worst case for their fixed steps.
    ``share`` is constant although its computed curvature is not exactly zero.
    """
    model = build_dynare(
        lambda lead, curr, lag, e, p: [
            curr.k - 0.9 * lag.k - e.e, curr.K - units * curr.k,
            curr.share - np.exp(curr.k) / (2 * np.exp(curr.k)),
        ],
        variables=["k", "K", "share"], shocks=["e"], shock_cov=np.array([[1e-4]]),
        steady_state={"k": 0.0, "K": 0.0, "share": 0.5},
    )
    kwargs = {"pruning": True} if order == 2 else {}
    res = model.solve(order=order).theoretical_moments(lags=2, **kwargs)
    np.testing.assert_allclose(res.autocorr.loc["K"], [0.9, 0.81], rtol=1e-6)
    assert res.autocorr.loc["share"].isna().all()
