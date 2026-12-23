"""Moments of models in which a lagged variable has no dynamics of its own.

The lag of white noise, or of a constant, enters other equations, while its own row of the
solved transition is zero and the rest of its column holds only the rounding error of the
solver, about 1e-18. Those entries say nothing about the units of the variable.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge._moments import (
    _long_run, _state_covariance, filtered_variance_contributions, spectral_moments,
)
from puremacro.dsge._sylvester import _balance_transition

pytestmark = pytest.mark.filterwarnings("ignore:forecast-error variance is zero")

LAGGED_NOISE = """
var u h k y; varexo e a;
model(linear);
  u = e;
  h = 0.4*k(-1);
  k = 0.7*k(-1) + a;
  y = -0.2*u(-1) - 0.8*h(-1) + 0.3*k(-1);
end;
shocks; var e; stderr 1; var a; stderr 1; end;
"""
# y = -0.2 e(-1) + 0.3 k(-1) - 0.32 k(-2), with Var(k) = 1/0.51 and cov(k, k(-j)) = 0.7^j Var(k).
VAR_K = 1.0 / 0.51


def _cov_y(lag: int) -> float:
    def k(j: int) -> float:
        return VAR_K * 0.7 ** abs(j)

    from_a = (0.3**2 + 0.32**2) * k(lag) - 0.3 * 0.32 * (k(lag + 1) + k(lag - 1))
    return from_a + (0.04 if lag == 0 else 0.0)


VAR = np.array([1.0, 0.16 * VAR_K, VAR_K, _cov_y(0)])


@pytest.mark.parametrize("order", [1, 2, 3])
def test_moments_with_a_white_noise_lag(order):
    result = load_mod(LAGGED_NOISE).stoch_simul(order=order, pruning=True, irf=2).theoretical_moments
    np.testing.assert_allclose(result.moments["Variance"], VAR, rtol=1e-10)
    np.testing.assert_allclose(
        result.autocorr.loc["y"], [_cov_y(j) / VAR[3] for j in range(1, 6)], atol=1e-10)
    share = 100 * 0.04 / VAR[3]                                  # 26.02
    np.testing.assert_allclose(result.fevd.loc[("y", "Infinity")], [share, 100 - share], atol=1e-8)
    # The error of a 4-period forecast of y sums the first three responses to each shock.
    from_a = 0.3**2 + (0.3 * 0.7 - 0.32) ** 2 * (1 + 0.7**2)
    np.testing.assert_allclose(
        result.fevd.loc[("y", 4)], [4 / (0.04 + from_a), 100 * from_a / (0.04 + from_a)], atol=1e-8)


def _spectrum_of_y(omega: np.ndarray) -> np.ndarray:
    """Spectral density of y by shock, times 2 pi."""
    z = np.exp(-1j * omega)
    return np.array([np.full(omega.shape, 0.04), np.abs((0.3 * z - 0.32 * z**2) / (1 - 0.7 * z)) ** 2])


def _integral(values: np.ndarray, omega: np.ndarray) -> np.ndarray:
    return np.sum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(omega), axis=-1) / np.pi


def test_filtered_moments_with_a_white_noise_lag():
    model = load_mod(LAGGED_NOISE)
    omega = np.linspace(0.0, np.pi, 400_001)
    gain = 4 * 1600 * (1 - np.cos(omega)) ** 2
    exact = _integral((gain / (1 + gain)) ** 2 * _spectrum_of_y(omega), omega)
    filtered = model.theoretical_moments(hp_filter=1600)
    assert filtered.moments.loc["y", "Variance"] == pytest.approx(exact.sum(), rel=1e-8)   # 0.1493
    np.testing.assert_allclose(
        filtered.fevd.loc[("y", "Infinity")], 100 * exact / exact.sum(), atol=1e-6)


def test_moments_with_the_lag_of_a_constant():
    model = load_mod("""
        var c a y z; varexo e;
        model(linear);
          c = 0;
          a = 0.3*a(-1) - 0.2*z(-1) + e;
          y = 0.2*c(-1) + 0.9*a(-1);
          z = 0;
        end;
        shocks; var e; stderr 1; end;
    """)
    exact = [0.0, 1 / 0.91, 0.81 / 0.91, 0.0]
    for order in (1, 2, 3):
        result = model.stoch_simul(order=order, pruning=True, irf=0).theoretical_moments
        np.testing.assert_allclose(result.moments["Variance"], exact, rtol=1e-10, atol=1e-25)
        np.testing.assert_allclose(result.autocorr.loc["y"], 0.3 ** np.arange(1, 6), atol=1e-10)


@pytest.mark.parametrize("order", [2, 3])
def test_pruned_moments_with_a_white_noise_lag(order):
    s2 = 0.01
    solution = load_mod("""
        var v0 v1 v2 p; varexo e0 e1;
        model;
          v0 = e0;
          v1 = e0 + 0.2*v1(-1)*v0(-1);
          v2 = -0.4*v0(-1) + 0.9*v2(-1) + e0 + e1;
          p = 0.5*p(+1) + v2 + 0.5*v2^2;
        end;
        steady_state_model; v0=0; v1=0; v2=0; p=0; end;
        shocks; var e0; stderr 0.1; var e1; stderr 0.1; end;
    """, order=order)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moments = solution.theoretical_moments(**({"pruning": True} if order == 2 else {})).moments
    # v2 has impact 1, response 0.9 - 0.4 = 0.5 to e0 after one period, then decay at 0.9.
    var_v2 = s2 * (1 + 0.5**2 / 0.19) + s2 / 0.19
    # E_t v2(+j) = 0.9^(j-1) m with m = 0.9 v2 - 0.4 v0, so in z = (v2, v0)
    #   p = (v2 - 0.2 v0) / 0.55 + 0.5 (v2^2 + 0.5 m^2 / (1 - 0.5 * 0.81)) + constant.
    cov = np.array([[var_v2, s2], [s2, s2]])
    linear, m = np.array([1.0, -0.2]) / 0.55, np.array([0.9, -0.4])
    quadratic = 0.5 * (np.diag([1.0, 0.0]) + 0.5 / 0.595 * np.outer(m, m))
    var_p = linear @ cov @ linear + 2 * np.trace(quadratic @ cov @ quadratic @ cov)
    assert moments.loc["v2", "Variance"] == pytest.approx(var_v2, rel=1e-10)      # 0.0757895
    assert moments.loc["p", "Variance"] == pytest.approx(var_p, rel=1e-10)
    # The product v1(-1) v0(-1) enters v1 with variance 0.04 (E[(v1 v0)^2] - s2^2).
    assert moments.loc["v1", "Variance"] == pytest.approx(s2 + 0.04 * 2 * s2**2, rel=1e-3)


def test_a_state_that_moves_only_at_second_order():
    # To first order v4 is constant and v1, v2 and v3 do not depend on it. Its rounding error
    # must not serve as its unit.
    s2 = 0.01
    solution = load_mod("""
        var v0 v1 v2 v3 v4 p; varexo e0 e1;
        model;
          v0 = e0;
          v1 = 0.1*v3(-1) + 0.4*v1(-1)*v3(-1);
          v2 = -0.3*v2(-1) + e1 + 0.5*v1(-1)*v3(-1);
          v3 = -0.4*v0(-1) - 0.1*v4(-1) + e0 + e1 - 0.4*v0(-1)*v1(-1);
          v4 = 0.8*v4(-1) + 0.5*v0(-1)*v3(-1);
          p = -0.6*p(+1) + v2 + 0.5*v2^2;
        end;
        steady_state_model; v0=0; v1=0; v2=0; v3=0; v4=0; p=0; end;
        shocks; var e0; stderr 0.1; var e1; stderr 0.1; end;
    """, order=3)
    moments = solution.theoretical_moments().moments
    assert moments.loc["v4", "Mean"] == pytest.approx(0.5 * s2 / 0.2)              # cov(v0, v3) = s2
    assert moments.loc["v3", "Mean"] == pytest.approx(-0.1 * 0.5 * s2 / 0.2)
    # Var(v0 v3) = Var(v0) Var(v3) + cov^2, and the products are uncorrelated over time. Terms of
    # higher order add 0.03%.
    assert moments.loc["v4", "Variance"] == pytest.approx(0.25 * 3.16 * s2**2 / 0.36, rel=1e-3)
    for part in solution.ergodic_mean().values():
        np.testing.assert_allclose(moments.loc[part.index, "Mean"], part, atol=1e-15)


# ---------------------------------------------------------------------------
# The routines behind the moments
# ---------------------------------------------------------------------------

NOISY = np.array([[0.0, 0.0, 0.0], [-1.5e-18, 0.0, 0.4], [-2.2e-18, 0.0, 0.7]])


def test_rounding_error_does_not_set_the_unit_of_a_state():
    d = _balance_transition(NOISY)
    assert 0.1 <= d.min() and d.max() <= 10.0


def test_entries_in_large_units_do_not_hide_the_others():
    # The third state is measured in units of 1e-12 and nothing depends on its lag.
    h = np.array([[0.0, 0.0, 0.0], [1e-3, 0.9, 0.0], [0.0, 0.4e12, 0.0]])
    d = _balance_transition(h)
    balanced = np.abs(h * d / d[:, None])
    assert balanced.max() < 10.0
    np.testing.assert_allclose(balanced[1, 0], 1.0, atol=0.5)


IMPACT = np.diag([1.0, 0.0, 1.0])


@pytest.mark.parametrize("units", [np.ones(3), np.array([6e17, 0.5, 1.0]), np.array([1.0, 1e-12, 1e10])])
def test_the_covariance_equation_is_solved_in_every_unit(units):
    x = _state_covariance(NOISY * units[:, None] / units, IMPACT * units[:, None], np.eye(3))
    exact = np.array([[1.0, 0.0, 0.0], [0.0, 0.16 * VAR_K, 0.28 * VAR_K], [0.0, 0.28 * VAR_K, VAR_K]])
    np.testing.assert_allclose(x / units[:, None] / units, exact, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("size", [1.0, 10.0, 100.0, 1000.0, 1e5])
def test_two_proportional_states_have_the_variance_of_the_ar_1_they_follow(size):
    # b = 70 k and k = -size b(-1) + (70 size + 0.25) k(-1) + e, so k = 0.25 k(-1) + e.
    # Dynare 7.2 gives 1.06666668 at size 100. A linear solve gave 0.984 there, and a
    # negative variance at 1000.
    k = np.array([-size, 70.0 * size + 0.25])
    x = _state_covariance(np.array([70.0 * k, k]), np.array([[70.0], [1.0]]), np.eye(1))
    np.testing.assert_allclose(x * 15.0 / 16.0, [[4900.0, 70.0], [70.0, 1.0]], rtol=1e-11)


def test_the_moments_of_proportional_states_are_those_of_the_model():
    moments = load_mod("""
        var b k; varexo e; model(linear);
        k = -100*b(-1) + 7000.25*k(-1) + e;
        b = 70*k;
        end; shocks; var e; stderr 1; end;
    """).theoretical_moments().moments
    np.testing.assert_allclose(moments.loc[["b", "k"], "Variance"], [4900 * 16 / 15, 16 / 15], rtol=1e-11)


@pytest.mark.parametrize("n", [3, 14])
def test_covariances_in_mixed_units(n):
    # Persistent states driven by one shock, in units from 1e-12 to 1e12.
    rng = np.random.default_rng(3)
    a = np.triu(rng.normal(size=(n, n)), 1) * 0.3 + np.diag(rng.uniform(-0.9, 0.95, n))
    b = rng.normal(size=(n, 1))
    exact = np.zeros((n, n))
    term = b @ b.T
    for _ in range(2000):
        exact, term = exact + term, a @ term @ a.T
    units = 10.0 ** rng.uniform(-12, 12, n)
    x = _state_covariance(a * units[:, None] / units, b * units[:, None], np.eye(1))
    np.testing.assert_allclose(x / units[:, None] / units, exact, rtol=1e-9)


def test_a_state_whose_terms_cancel_is_constant():
    # x3 = x1(-1) - x2(-1) with x1 = x2 = e: its variance is rounding error, not a failure.
    a = np.array([[0.7, 0.0, 0.0], [0.0, 0.7, 0.0], [0.3, -0.3, 0.0]])
    b = np.array([[0.1, 0.2], [0.1, 0.2], [0.1, -0.1]])
    x = _state_covariance(a, b, np.array([[1.0, 1.0], [1.0, 1.0]]))
    np.testing.assert_allclose(x[:2, :2], 0.09 / 0.51, rtol=1e-12)
    np.testing.assert_allclose(x[2], 0.0, atol=1e-16)


@pytest.mark.parametrize("root", [1.0, 1.0 + 1e-6, 2.0])
def test_a_state_that_does_not_settle_has_no_covariance(root):
    with pytest.raises(np.linalg.LinAlgError, match="no accurate solution"):
        _state_covariance(np.array([[0.5, 0.0], [0.3, root]]), np.eye(2), np.eye(2))


def test_a_covariance_that_does_not_solve_the_equation_is_refused(monkeypatch):
    qr = np.linalg.qr
    monkeypatch.setattr(np.linalg, "qr", lambda x, mode: 1.5 * qr(x, mode=mode))
    with pytest.raises(np.linalg.LinAlgError, match="no accurate solution"):
        _state_covariance(NOISY, IMPACT, np.eye(3))


def test_a_nonfinite_model_has_no_covariance():
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            _state_covariance(np.eye(2) / 2, np.array([[1.0], [bad]]), np.eye(1))
        with pytest.raises(ValueError):
            _long_run(np.eye(2) / 2, np.array([1.0, bad]))


def test_the_spectrum_does_not_depend_on_a_noisy_column():
    n, m_x = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), np.array([[-0.2, -0.8, 0.3]])
    clean = np.where(np.abs(NOISY) < 1e-10, 0.0, NOISY)
    args = n, m_x, np.zeros((1, 2)), np.eye(2)
    wanted = filtered_variance_contributions(clean, *args, filter_type="hp")
    np.testing.assert_allclose(
        filtered_variance_contributions(NOISY, *args, filter_type="hp"), wanted, rtol=1e-12)
    gamma = [spectral_moments(g, *args, filter_type="hp")[1] for g in (clean, NOISY)]
    np.testing.assert_allclose(gamma[1], gamma[0], rtol=1e-12)
