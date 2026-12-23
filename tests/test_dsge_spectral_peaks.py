"""Filtered theoretical moments when the spectrum has a narrow peak.

A transition root ``r exp(i theta)`` near the unit circle gives the spectrum a peak of
width about ``1 - r`` at the frequency ``theta``. A single quadrature rule over the whole
band steps over such a peak and understates the filtered variance.

Three oracles that never evaluate the package's integral are used: the two-sided HP
filter applied in the time domain, and closed-form integrals of first-order spectra.
"""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge._moments import first_order_moments, spectral_moments
from test_hp_spectral_gain import _hp_cycle_weights

ONE = np.ones((1, 1))


def _ar2(modulus: float, period: float) -> tuple[float, float]:
    """Coefficients of an AR(2) whose roots are ``modulus * exp(+/- 2 pi i / period)``."""
    return 2.0 * modulus * np.cos(2.0 * np.pi / period), -(modulus**2)


def _ar2_autocovariance(modulus: float, period: float, horizon: int) -> np.ndarray:
    """gamma(0..horizon) with unit innovations: Yule-Walker start, then the AR recursion."""
    p1, p2 = _ar2(modulus, period)
    gamma = np.empty(horizon + 1)
    # Hamilton (1994), Time Series Analysis, eq. (3.4.30).
    gamma[0] = (1.0 - p2) / ((1.0 + p2) * ((1.0 - p2) ** 2 - p1**2))
    gamma[1] = p1 * gamma[0] / (1.0 - p2)
    for k in range(2, horizon + 1):
        gamma[k] = p1 * gamma[k - 1] + p2 * gamma[k - 2]
    return gamma


def _filtered(weights: np.ndarray, gamma: np.ndarray, lag: int) -> float:
    """sum_ij c_i c_j gamma(i - j + lag)."""
    n = len(weights)
    kernel = np.convolve(weights, weights[::-1])
    return float(np.dot(kernel, gamma[np.abs(np.arange(-(n - 1), n) + lag)]))


@pytest.mark.parametrize("modulus, period", [(0.98, 20), (0.99, 20), (0.995, 20), (0.998, 20), (0.995, 12)])
def test_hp_filtered_cycle_matches_the_time_domain_filter(modulus, period):
    lam = 1600.0
    weights = _hp_cycle_weights(lam, 2001)            # the filter dies out within 200 periods
    gamma = _ar2_autocovariance(modulus, period, 2002)
    p1, p2 = _ar2(modulus, period)
    companion = np.array([[p1, p2], [1.0, 0.0]])
    impact = np.array([[1.0], [0.0]])
    _, g0, lags = spectral_moments(companion, impact, companion, impact, ONE, lags=2,
                                   filter_type="hp", hp_lambda=lam)
    assert g0[0, 0] == pytest.approx(_filtered(weights, gamma, 0), rel=1e-9)
    assert lags[0][0, 0] == pytest.approx(_filtered(weights, gamma, 1), rel=1e-9)
    assert lags[1][0, 0] == pytest.approx(_filtered(weights, gamma, 2), rel=1e-9)


def test_filtered_moments_of_a_persistent_cycle_through_the_public_api():
    modulus, period = 0.995, 20
    p1, p2 = _ar2(modulus, period)
    model = load_mod(f"""
        var y ylag;
        varexo e;
        model(linear);
          y = {p1!r}*y(-1) + {p2!r}*ylag(-1) + e;
          ylag = y(-1);
        end;
        shocks; var e; stderr 1; end;
    """)
    want = _filtered(_hp_cycle_weights(1600.0, 2001), _ar2_autocovariance(modulus, period, 2000), 0)
    table = model.theoretical_moments(hp_filter=1600.0, fevd_horizons=(1,)).moments
    assert table.loc["y", "Variance"] == pytest.approx(want, rel=1e-9)
    assert table.loc["y", "Variance"] > 455.0          # a single 128-node rule gives 275


def _band_primitive(rho: float, omega: float) -> float:
    """Integral of (1 - rho^2) / (2 |1 - rho exp(-iw)|^2) from 0 to omega (tangent half-angle)."""
    return float(np.arctan2((1.0 + rho) * np.sin(omega / 2), (1.0 - rho) * np.cos(omega / 2)))


@pytest.mark.parametrize("periods", [(2, np.inf), (32, np.inf), (6, 32), (2, 6)])
@pytest.mark.parametrize("rho", [0.99999, -0.99999])
def test_bandpass_of_a_very_persistent_ar1_matches_the_closed_form(periods, rho):
    low, high = periods
    a, b = 2 * np.pi / high, 2 * np.pi / low
    want = 2 * (_band_primitive(rho, b) - _band_primitive(rho, a)) / (np.pi * (1 - rho**2))
    var_x, var_y, lags = spectral_moments(rho * ONE, ONE, rho * ONE, ONE, ONE, lags=1, bandpass=periods)
    assert var_x[0, 0] == pytest.approx(want, rel=1e-9)
    assert var_y[0, 0] == pytest.approx(want, rel=1e-9)
    # 2 rho cos(w) = 1 + rho^2 - |1 - rho exp(-iw)|^2, integrated over the band.
    lag1 = ((1 + rho**2) * want - (b - a) / np.pi) / (2 * rho)
    assert lags[0][0, 0] == pytest.approx(lag1, rel=1e-9)


@pytest.mark.parametrize("n_quad", [8, 32, 128, 512])
def test_result_does_not_depend_on_the_number_of_nodes(n_quad):
    """An isotropic rotation has two AR(1) spectra shifted by +/- theta."""
    rho, theta = 0.9999, 0.71
    turn = rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    _, g0, _ = spectral_moments(turn, np.eye(2), turn, np.eye(2), np.eye(2), lags=0,
                                bandpass=(6, 32), n_quad=n_quad)
    a, b = np.pi / 16, np.pi / 3
    want = sum(_band_primitive(rho, b + s) - _band_primitive(rho, a + s) for s in (theta, -theta))
    want /= np.pi * (1 - rho**2)
    np.testing.assert_allclose(np.diag(g0), want, rtol=1e-9)


def test_unfiltered_moments_come_from_the_lyapunov_equation():
    """Without a filter there is nothing to integrate: gamma(k) is the Yule-Walker solution."""
    p1, p2 = _ar2(0.998, 20)
    companion, impact = np.array([[p1, p2], [1.0, 0.0]]), np.array([[1.0], [0.0]])
    want = _ar2_autocovariance(0.998, 20, 3)
    _, g0, lags = spectral_moments(companion, impact, companion, impact, ONE, lags=3)
    np.testing.assert_allclose([g0[0, 0], *(g[0, 0] for g in lags)], want, rtol=1e-10)
    _, h0, _ = first_order_moments(companion, impact, companion, impact, ONE, 3)
    np.testing.assert_array_equal(g0, h0)


@pytest.mark.parametrize("order", [1, 2])
def test_hp_filter_of_integrated_variables(order):
    """HP(1600) of an I(1) and an I(2) variable: the filter weights absorb the unit roots.

    The two-sided filter contains (1 - L)^2 (1 - L^{-1})^2, so its weights sum to zero and
    their cumulative sums are the moving-average weights of the filtered integrated series.
    """
    weights = _hp_cycle_weights(1600.0, 4001)
    for _ in range(order):
        weights = np.cumsum(weights)
    want = float(np.sum(weights**2))
    g = np.array([[1.0]]) if order == 1 else np.array([[1.0, 1.0], [0.0, 1.0]])
    n = np.array([[1.0]]) if order == 1 else np.array([[1.0], [1.0]])
    _, g0, _ = spectral_moments(g, n, g, n, ONE, lags=0, filter_type="hp", hp_lambda=1600.0)
    assert g0[0, 0] == pytest.approx(want, rel=1e-7)


def test_unit_root_outside_the_band_and_inside_it():
    """A random walk has squared gain 1 / (4 sin^2(w/2)): finite above a positive frequency."""
    longest = 1e6
    _, var, _ = spectral_moments(ONE, ONE, ONE, ONE, ONE, lags=0, bandpass=(2, longest))
    assert var[0, 0] == pytest.approx(1 / (2 * np.pi * np.tan(np.pi / longest)), rel=1e-9)
    with pytest.raises(ValueError, match="unit root at a frequency that the filter lets through"):
        spectral_moments(ONE, ONE, ONE, ONE, ONE, bandpass=(32, np.inf))
    # The HP filter removes the root at frequency zero but not one at frequency pi.
    with pytest.raises(ValueError, match="unit root at a frequency that the filter lets through"):
        spectral_moments(-ONE, ONE, -ONE, ONE, ONE, filter_type="hp")


@pytest.mark.parametrize("units", [1e-6, 1e6])
def test_filtered_moments_convert_with_the_units(units):
    g = np.array([[0.97, 0.05, 0.0], [0.0, 0.9, 0.2], [0.0, -0.2, 0.9]])
    n = np.array([[0.1, 0.0], [0.3, 0.1], [0.0, 1.0]])
    scale = np.array([units, 1.0, 1.0 / units])
    _, base, base_lags = spectral_moments(g, n, g, n, np.eye(2), lags=1, filter_type="hp")
    g_s, n_s = g * scale[:, None] / scale, n * scale[:, None]
    _, got, got_lags = spectral_moments(g_s, n_s, g_s, n_s, np.eye(2), lags=1, filter_type="hp")
    back = np.outer(scale, scale)
    np.testing.assert_allclose(got / back, base, rtol=1e-10)
    np.testing.assert_allclose(got_lags[0] / back, base_lags[0], rtol=1e-10)


@pytest.mark.parametrize("kwargs, match", [
    (dict(bandpass=(1.0, 2.0)), "high must exceed 2"),
    (dict(filter_type="hp", hp_lambda=np.inf), "positive and finite"),
    (dict(filter_type="butterworth"), "filter_type must be"),
    (dict(filter_type="hp", n_quad=0), "n_quad"),
])
def test_requests_without_an_answer_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        spectral_moments(0.5 * ONE, ONE, 0.5 * ONE, ONE, ONE, **kwargs)
