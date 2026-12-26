"""Independent spectral integrals, derivative bounds and threshold crossings."""
from math import cos, pi

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2

from tools.reference_validation import frequency_identification as example


def oracle(rho):
    """Integrate the raw spectrum, including its derivative before rescaling."""
    def supply(w):
        return .25 / (pi * (1 + rho**2 - 2*rho*cos(w)))

    def derivative(w):
        return 8*pi * (cos(w)-rho) * supply(w)**2

    a, b = pi/16, pi/3
    s = quad(supply, a, b, epsabs=1e-13, epsrel=1e-13)[0]
    ds = quad(derivative, a, b, epsabs=1e-13, epsrel=1e-13)[0]
    d = (b-a)/pi
    v = .25 / (1-rho**2)
    dv = .5 * rho / (1-rho**2)**2
    y = np.array([1., (s+d)/(1+v), rho*v/(1+v)])
    dy = np.array([0., (ds - y[1]*dv)/(1+v), (v + (rho - y[2])*dv)/(1+v)])
    return y, dy, s/(s+d)


def test_two_solved_models_agree_on_target_and_reverse_shock_ordering():
    left, right = example.roots()
    np.testing.assert_allclose([left, right], [.2983865680096, .8616282482861], atol=1e-12, rtol=0)
    low, high = example.solved(left), example.solved(right)
    for row in (low, high):
        np.testing.assert_allclose([row["total"], row["business"]], [1, .3], atol=1e-11, rtol=0)
    assert low["supply_share"] < .30 < .54 < high["supply_share"]
    assert low["lag_one"] < .07 < .42 < high["lag_one"]
    assert low["long"] < .08 < .32 < high["long"]


@pytest.mark.parametrize("lag", [None, .1])
def test_whitened_derivative_and_supply_bounds_against_frequency_integrals(lag):
    target = example.targets(lag)
    bound = example.lipschitz(target)
    n = len(target.values)
    # Span both phase-derivative regimes and the maximum of the mass.
    for a, b in [(0., .97), (.12, .21), (.49, .51), (.55, .72), (.86, .87), (.95, .97)]:
        lo, hi = example.share_enclosure(a, b)
        for r in np.linspace(a, b, 13):
            y, dy, share = oracle(r)
            np.testing.assert_allclose(example.moments(r), y, rtol=1e-12, atol=1e-13)
            norm = np.sqrt(dy[:n] @ np.linalg.solve(target.covariance, dy[:n]))
            assert norm <= bound(a, b) * (1 + 1e-12)
            assert lo - 1e-13 <= share <= hi + 1e-13


@pytest.mark.parametrize("index", [None, 0, 1])
def test_disconnected_pair_and_each_lag_augmentation(index):
    roots = example.roots()
    lag = None if index is None else example.solved(roots[index])["lag_one"]
    target = example.targets(lag)
    result = example.invert(target)
    assert not result.budget_exhausted
    anchors = roots if index is None else (roots[index],)
    assert len(result.inner) == len(result.outer) == len(anchors)

    # Independent threshold crossings from quadrature and the covariance
    # quadratic form. An exact boundary must be between inner and outer.
    n = len(target.values)
    cutoff = chi2.isf(.05, n)

    def gap(rho):
        error = oracle(rho)[0][:n] - target.values
        return error @ np.linalg.solve(target.covariance, error) - cutoff

    for root, inner, outer in zip(anchors, result.inner, result.outer):
        assert result.contains(root) is True
        a, b = (0., .6) if root < .6 else (.8, .97)
        left, right = brentq(gap, a, root), brentq(gap, root, b)
        assert outer[0] <= left <= inner[0] < root < inner[1] <= right <= outer[1]
        assert max(inner[0] - outer[0], outer[1] - inner[1]) < 1e-5
        lo, hi = example.share_enclosure(*outer)
        assert (hi < .5 if root < .6 else lo > .5)
        for x in np.linspace(left, right, 11):
            assert lo <= oracle(x)[2] <= hi
        for edge in (left, right):
            assert result.contains(edge) is None

    if index is not None:
        assert gap(roots[1-index]) > 0
        assert result.contains(roots[1-index]) is False


def test_gaussian_experiment_reuses_draws_and_checks_both_roots():
    from tools.reference_validation.validate_bounded_inversion import experiment, summarize

    frame = experiment(3)
    assert len(frame) == 12
    pair, augmented = (frame[frame.n_moments == k] for k in (2, 3))
    np.testing.assert_array_equal(pair[["total", "business"]], augmented[["total", "business"]])
    np.testing.assert_array_equal(pair.true_point, pair.rival_point)
    assert not augmented.rival_outer.any()
    assert frame.true_outer.ge(frame.true_point).all()
    assert frame.true_inner.le(frame.true_point).all()
    summary = summarize(frame)
    assert len(summary) == 4 and summary.replications.eq(3).all()
    assert summary.budget_failures.eq(0).all()
