from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro import dp
from puremacro.vfi.discretize import farmer_toda, rouwenhorst, tauchen


def _moments(grid, P):
    """Stationary standard deviation and first autocorrelation, by repeated squaring of P."""
    limit = np.linalg.matrix_power(P, 2**20)
    pi = limit[0] / limit[0].sum()
    dev = grid - pi @ grid
    var = pi @ dev**2
    return np.sqrt(var), (pi * dev) @ P @ dev / var


def test_tauchen_shapes_and_rows_sum_to_one():
    grid, P = tauchen(n=7, rho=0.9, sigma=0.1)
    assert grid.shape == (7,)
    assert P.shape == (7, 7)
    np.testing.assert_allclose(P.sum(axis=1), np.ones(7), atol=1e-12)


def test_tauchen_grid_symmetric_and_monotone():
    grid, _ = tauchen(n=5, rho=0.0, sigma=1.0)
    np.testing.assert_allclose(grid, -grid[::-1], atol=1e-12)
    assert np.all(np.diff(grid) > 0)


def test_tauchen_iid_rows_identical():
    # rho=0 => next state independent of current => all rows equal
    _, P = tauchen(n=6, rho=0.0, sigma=0.5)
    for i in range(1, 6):
        np.testing.assert_allclose(P[i], P[0], atol=1e-12)


def test_tauchen_recovers_persistence():
    grid, P = tauchen(n=21, rho=0.8, sigma=0.2, m=3.0)
    w, V = np.linalg.eig(P.T)
    pi = np.real(V[:, np.argmin(np.abs(w - 1.0))])
    pi = pi / pi.sum()
    mean = pi @ grid
    var = pi @ (grid - mean) ** 2
    Ezz = float(sum(pi[i] * P[i, j] * grid[i] * grid[j]
                    for i in range(21) for j in range(21)))
    rho_hat = (Ezz - mean ** 2) / var
    assert abs(rho_hat - 0.8) < 0.05


def test_rouwenhorst_rows_sum_to_one():
    grid, P = rouwenhorst(5, 0.95, 0.1)
    assert grid.shape == (5,) and P.shape == (5, 5)
    np.testing.assert_allclose(P.sum(axis=1), np.ones(5), atol=1e-12)


def test_rouwenhorst_byte_identical_to_companion_copy():
    # Guards against the duplicated implementation drifting.
    from puremacro.models.nested_dmp.kernels import rouwenhorst as rh_nested

    g1, P1 = rouwenhorst(7, 0.9, 0.15)
    g2, P2 = rh_nested(7, 0.9, 0.15)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_array_equal(P1, P2)


@pytest.mark.parametrize("n,rho", [(5, 0.9), (7, 0.9), (11, 0.9), (5, 0.95), (7, 0.98), (15, 0.98), (3, 0.5)])
def test_coarse_tauchen_chain_warns_with_its_implied_moments(n, rho):
    with pytest.warns(UserWarning, match="rouwenhorst") as caught:
        grid, P = tauchen(n, rho, 0.2)
    sd, persistence = _moments(grid, P)
    target = 0.2 / np.sqrt(1 - rho**2)
    assert abs(sd / target - 1) > 0.05 or abs(persistence - rho) > 0.1 * (1 - rho)
    text = str(caught[0].message)
    assert f"persistence {persistence:.4f}" in text
    assert f"{100 * (sd / target - 1):.0f}% too high" in text
    assert caught[0].filename == __file__


@pytest.mark.parametrize("n,rho", [(15, 0.9), (31, 0.98), (9, 0.5), (7, 0.0), (21, -0.8)])
def test_adequate_tauchen_chain_is_silent(n, rho):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid, P = tauchen(n, rho, 0.2)
    sd, persistence = _moments(grid, P)
    np.testing.assert_allclose(sd, 0.2 / np.sqrt(1 - rho**2), rtol=0.05)
    np.testing.assert_allclose(persistence, rho, atol=0.1 * (1 - abs(rho)))


def test_tauchen_chain_that_never_moves_warns():
    # At rho = 0.9999 and n = 3 the probability of leaving a state rounds to zero.
    with pytest.warns(UserWarning, match="does not reproduce the AR"):
        tauchen(3, 0.9999, 0.01)


@pytest.mark.parametrize("n", [2, 3, 5, 9])
@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.9, 0.99])
def test_rouwenhorst_matches_both_moments_exactly(n, rho):
    # Kopecky and Suen (2010, RED 13, Proposition 1): variance and first
    # autocorrelation are exact for any number of states.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid, P = rouwenhorst(n, rho, 0.2)
    sd, persistence = _moments(grid, P)
    np.testing.assert_allclose([sd, persistence], [0.2 / np.sqrt(1 - rho**2), rho], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("rho,sigma,what", [
    (1.0, 0.1, "rho"), (1.2, 0.1, "rho"), (-1.0, 0.1, "rho"), (np.nan, 0.1, "rho"),
    (0.9, 0.0, "sigma"), (0.9, -0.1, "sigma"), (0.9, np.nan, "sigma"), (0.9, np.inf, "sigma"),
])
def test_invalid_processes_are_rejected_by_every_method(rho, sigma, what):
    from puremacro.models.nested_dmp.kernels import rouwenhorst as companion_copy

    for method in (rouwenhorst, companion_copy, tauchen, farmer_toda):
        with pytest.raises(ValueError, match=what):
            method(5, rho, sigma)


def _saver(process):
    m = dp.Model("saver")
    m.parameters(beta=0.96, gamma=2.0, r=0.02)
    m.exogenous("z", process)
    m.state("a", 40 * np.linspace(0, 1, 150) ** 2)
    m.local("c = (1 + r)*a + exp(z) - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    return m


def test_model_reports_the_shock_and_not_the_budget():
    with pytest.raises(ValueError, match="rho"):
        _saver(dp.AR1(1.0, 0.1, 5, method="rouwenhorst")).solve("egm")


def test_default_process_warns_and_the_recommended_one_recovers_mean_assets():
    # Mean assets with the declared AR(1): a 41-state Rouwenhorst chain.
    fine = _saver(dp.AR1(0.9, 0.2, 41, method="rouwenhorst")).solve("egm").mean("a")
    with pytest.warns(UserWarning, match="Rouwenhorst"):
        default = _saver(dp.AR1(0.9, 0.2, 5)).solve("egm").mean("a")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        five = _saver(dp.AR1(0.9, 0.2, 5, method="rouwenhorst")).solve("egm").mean("a")
    assert default / fine > 1.5
    np.testing.assert_allclose(five, fine, rtol=0.03)
