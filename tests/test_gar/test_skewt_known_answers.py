"""The skew-t against numerical integration, closed forms and exact quantiles."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, skewnorm
from scipy.stats import t as student_t

from puremacro.gar import SkewTFit, fit_skewt_to_quantiles, skewt_cdf, skewt_ppf

SHAPES = [(a, nu) for a in (-20.0, -3.0, 0.0, 1.0, 20.0) for nu in (2.5, 4.0, 10.0, 100.0)]


def _density(z, alpha, nu):
    """The density of Azzalini and Capitanio (2003), written independently."""
    return (2 * student_t.pdf(z, nu)
            * student_t.cdf(alpha * z * np.sqrt((nu + 1) / (nu + z * z)), nu + 1))


def _integral(fun, upper):
    cuts = [-np.inf] + [c for c in (-0.1, 0.0, 0.1) if c < upper] + [upper]
    return sum(quad(fun, a, b, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
               for a, b in zip(cuts, cuts[1:]))


@pytest.mark.parametrize("alpha,nu", SHAPES)
def test_cdf_matches_numerical_integration(alpha, nu):
    x = np.array([-9.0, -1.3, -0.04, 0.03, 0.8, 6.0])
    exact = [_integral(lambda z: _density(z, alpha, nu), v) for v in x]
    np.testing.assert_allclose(skewt_cdf(1.0 + 2.0 * x, 1.0, 2.0, alpha, nu), exact, atol=1e-10)


def test_cdf_has_the_skew_normal_and_the_t_as_limits():
    x = np.linspace(-3, 3, 7)
    np.testing.assert_allclose(skewt_cdf(x, 0, 1, 3.0, 1e7), skewnorm.cdf(x, 3.0), atol=1e-6)
    np.testing.assert_allclose(skewt_cdf(x, 0, 1, 0.0, 5.0), student_t.cdf(x, 5), atol=1e-12)


@pytest.mark.parametrize("alpha,nu", SHAPES)
def test_quantile_and_tail_means_match_numerical_integration(alpha, nu):
    fit = SkewTFit(1.0, 2.0, alpha, nu, {}, True)
    q = skewt_ppf(0.05, 0.0, 1.0, alpha, nu)
    assert _integral(lambda z: _density(z, alpha, nu), q) == pytest.approx(0.05, abs=1e-10)
    tail = _integral(lambda z: z * _density(z, alpha, nu), q) / 0.05
    assert fit.expected_shortfall(0.05) == pytest.approx(1.0 + 2.0 * tail, abs=1e-7)
    # The upper tail of alpha is the mirror image of the lower tail of -alpha.
    mirror = SkewTFit(0.0, 1.0, -alpha, nu, {}, True)
    longrise = SkewTFit(0.0, 1.0, alpha, nu, {}, True).expected_longrise(0.05)
    assert longrise == pytest.approx(-mirror.expected_shortfall(0.05), abs=1e-9)


@pytest.mark.parametrize("unit", [1.0, 0.01])
@pytest.mark.parametrize("shape", [(-3.0, 3.0), (-0.9, 4.0), (0.0, 8.0), (1.5, 20.0), (8.0, 5.0)])
def test_fit_recovers_the_density_behind_exact_quantiles(shape, unit):
    alpha, nu = shape
    taus = (0.05, 0.25, 0.75, 0.95)
    q = {tau: unit * (2.0 + 3.0 * skewt_ppf(tau, 0.0, 1.0, alpha, nu)) for tau in taus}
    fit = fit_skewt_to_quantiles(q)
    assert fit.success
    for tau in (0.01, *taus, 0.99):
        exact = unit * (2.0 + 3.0 * skewt_ppf(tau, 0.0, 1.0, alpha, nu))
        assert fit.ppf(tau) == pytest.approx(exact, abs=1e-4 * unit)


def test_fit_reaches_the_minimum_that_a_long_simplex_search_finds():
    """Nelder-Mead stopped at 200 iterations and returned alpha = -0.03 for these quantiles."""
    target = {0.05: -4.0, 0.25: 0.5, 0.5: 2.4, 0.75: 3.9, 0.95: 6.5}
    fit = fit_skewt_to_quantiles(target)
    loss = sum((fit.ppf(tau) - q) ** 2 for tau, q in target.items())
    long_search = SkewTFit(3.8073904, 2.5281335, -0.9066331, 2.9612470, {}, True)
    assert fit.success
    assert loss <= sum((long_search.ppf(tau) - q) ** 2 for tau, q in target.items()) + 1e-6
    assert fit.alpha < -0.5


def test_relative_entropy_has_the_gaussian_closed_form():
    """Adrian, Boyarchenko and Giannone (2019), appendix example with normal densities."""
    m, s, m0, s0 = 0.7, 1.3, 2.0, 2.2
    f, g = (SkewTFit(a, b, 0.0, 1e7, {}, True) for a, b in ((m, s), (m0, s0)))

    def half(sign):
        spread = s ** 2 + (m - m0) ** 2 + sign * 2 * (m - m0) * s * np.sqrt(2 / np.pi)
        return 0.5 * np.log(s0 / s) - 0.25 + spread / (4 * s0 ** 2)

    down, up = f.relative_entropy(g)
    assert down == pytest.approx(half(-1), abs=1e-6)
    assert up == pytest.approx(half(+1), abs=1e-6)


def test_relative_entropy_matches_numerical_integration():
    f = SkewTFit(1.0, 2.0, -3.0, 3.0, {}, True)
    g = SkewTFit(3.0, 2.5, -0.5, 6.0, {}, True)

    def log_ratio(y):
        zf, zg = (y - 1.0) / 2.0, (y - 3.0) / 2.5
        fy = _density(zf, -3.0, 3.0) / 2.0
        return fy * np.log(fy / (_density(zg, -0.5, 6.0) / 2.5)) if fy > 0 else 0.0

    median = f.ppf(0.5)
    exact_down = quad(log_ratio, -400, median, limit=500, points=[-20, 0])[0]
    exact_up = quad(log_ratio, median, 40, limit=500)[0]
    down, up = f.relative_entropy(g)
    assert down == pytest.approx(exact_down, abs=1e-4)
    assert up == pytest.approx(exact_up, abs=1e-4)
    assert down + up > 0
    assert f.relative_entropy(f) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_fit_rejects_quantiles_that_are_not_numbers():
    with pytest.raises(ValueError, match="finite"):
        fit_skewt_to_quantiles({0.05: np.nan, 0.5: 0.0, 0.95: 1.0})


def test_normal_quantiles_are_matched_closely():
    fit = fit_skewt_to_quantiles({tau: float(norm.ppf(tau)) for tau in (0.05, 0.25, 0.75, 0.95)})
    assert max(abs(fit.ppf(t) - norm.ppf(t)) for t in (0.05, 0.25, 0.5, 0.75, 0.95)) < 2e-3


def test_fit_says_when_it_stops_at_a_limit():
    """Quantiles of a t with 2 degrees of freedom: the search stops at 2.5, and the expected
    shortfall it implies is too mild. That of a t with nu degrees of freedom is
    ``-pdf(q) (nu + q**2) / ((nu - 1) tau)``."""
    taus = (0.05, 0.25, 0.75, 0.95)
    heavy = fit_skewt_to_quantiles({tau: float(student_t.ppf(tau, 2)) for tau in taus})
    q = student_t.ppf(0.05, 2)
    exact = -student_t.pdf(q, 2) * (2 + q ** 2) / 0.05
    assert heavy.success and heavy.at_bound and heavy.nu == pytest.approx(2.5)
    assert heavy.expected_shortfall() > exact + 0.3
    # A lower tail shorter than that of |Z|, the limit when alpha is infinite.
    abrupt = fit_skewt_to_quantiles({0.05: 0.30, 0.25: 0.35, 0.75: 1.15, 0.95: 1.96})
    assert abrupt.at_bound and abrupt.alpha == pytest.approx(50)
    for nu in (4.0, 1e6):  # inside the limits, and thin tails, where the ceiling does not matter
        inside = fit_skewt_to_quantiles({tau: float(student_t.ppf(tau, nu)) for tau in taus})
        assert not inside.at_bound
        q = student_t.ppf(0.05, nu)
        exact = -student_t.pdf(q, nu) * (nu + q ** 2) / ((nu - 1) * 0.05)
        assert inside.expected_shortfall() == pytest.approx(exact, abs=5e-3)
