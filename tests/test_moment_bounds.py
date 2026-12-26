"""Sharp moment-error balls, conservative decisions and numerical failure paths."""
from dataclasses import replace
from decimal import Decimal, localcontext
import math

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_discrete_lyapunov

from puremacro.structural import (
    MomentTargets, SimulationPlan, moment_restriction_test,
    simulate_moments, simulated_moment_test,
)
from puremacro.structural.bounds import (
    BoundedMomentTestResult, _statistic_bounds, bound_moment_test,
)


def _point(x):
    return moment_restriction_test(MomentTargets([x], [[1.]], ("x",)), [0.])


@pytest.mark.parametrize("radius", [.2, 1., 5.])
def test_correlated_ball_extrema_attained_in_original_units(radius):
    covariance = np.array([[.25, .12], [.12, .36]])
    target = MomentTargets([1., -.5], covariance, ("x", "y"))
    model = np.array([.1, .3])
    test = moment_restriction_test(target, model, calibration="gaussian_known")
    result = bound_moment_test(test, radius, source="model tolerance", kind="bound")
    assert isinstance(result, BoundedMomentTestResult)
    assert result.test is test and result.kind == "bound"
    assert result.source == "model tolerance" and result.radius == radius
    # Move the model along the residual vector until reaching the target
    # or touching the ellipsoid. Use linear solves in original units.
    error = target.values - model
    norm = np.sqrt(error @ np.linalg.solve(covariance, error))
    extrema = []
    for step in (min(radius, norm), -radius):
        shifted = model + step * error / norm
        residual = target.values - shifted
        extrema.append(residual @ np.linalg.solve(covariance, residual))
    np.testing.assert_allclose([result.statistic_lower, result.statistic_upper], extrema,
                               rtol=1e-13, atol=1e-26)
    # Survival for chi-square with 2 degrees of freedom has a closed form.
    np.testing.assert_allclose([result.pvalue_lower, result.pvalue_upper],
                               np.exp(-np.array(extrema[::-1]) / 2), rtol=1e-13)
    assert result.pvalue_lower <= test.pvalue <= result.pvalue_upper


@pytest.mark.parametrize("distance,terms,raw,decision", [
    (2., 64, False, None), (2., 160, True, True),
    (-3., 64, True, None), (-3., 160, False, False),
])
def test_ar1_truncation_can_flip_decision_either_way(distance, terms, raw, decision):
    rho = .98
    cov = np.array([[.25, .12], [.12, .36]])
    direction = np.array([1., rho])
    exact = solve_discrete_lyapunov([[rho]], [[1.]]).item() * direction
    norm = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(cov), direction))
    target = MomentTargets(exact + direction * distance / norm, cov, ("variance", "lag1"))
    impulse = rho**np.arange(terms + 1)
    model = [impulse[:-1] @ impulse[:-1], impulse[:-1] @ impulse[1:]]
    test = moment_restriction_test(target, model)
    radius = norm * rho**(2 * terms) / (1 - rho**2)
    bounded = bound_moment_test(test, radius, source="AR(1) geometric remainder", kind="bound")
    reference = moment_restriction_test(target, exact)
    assert bounded.statistic_lower - 1e-11 <= reference.statistic <= bounded.statistic_upper + 1e-11
    assert test.accepted is raw and bounded.accepted is decision
    assert bounded.valid == (decision is not None)
    if bounded.valid:
        assert bounded.accepted is reference.accepted


@pytest.mark.parametrize("value", [0., 1., 3., 1e-200])
def test_zero_radius_identity(value):
    test = _point(value)
    result = bound_moment_test(test, 0., source="identity")
    assert result.test is test and result.kind == "sensitivity"
    assert result.statistic_lower == result.statistic_upper == test.statistic
    assert result.pvalue_lower == result.pvalue_upper == test.pvalue
    assert result.accepted is test.accepted and result.status == test.status


def test_ulp_cutoff_and_reports():
    test = _point(math.sqrt(_point(0.).critical_value))
    bounded = bound_moment_test(test, math.ulp(0.), source="roundoff")
    assert bounded.statistic_lower < test.critical_value < bounded.statistic_upper
    assert not bounded.valid and bounded.accepted is None
    assert bounded.status == "unresolved_decision"
    frame = bounded.to_frame()
    pd.testing.assert_frame_equal(frame, bounded.to_dataframe())
    assert pd.isna(frame.at[0, "accepted"]) and frame.at[0, "point_accepted"] == test.accepted
    assert {"source", "kind", "radius", "statistic_lower", "statistic_upper", "valid",
            "pvalue_lower", "pvalue_upper", "critical_value", "calibration"} <= set(frame)
    for text in (bounded.to_markdown(), bounded.to_latex(), bounded.to_typst()):
        assert "roundoff" in text and "sensitivity" in text


@pytest.mark.parametrize("s,r", [
    (0., 1e-300), (math.ulp(0.), 1e-162), (1e-290, 1e-145), (2., math.sqrt(2.)),
    (.7, 1e-32), (1e297, 1e145), (1e308, 1e154),
])
def test_outward_rounding_against_high_precision(s, r):
    lo, hi = _statistic_bounds(s, r)
    with localcontext() as ctx:
        ctx.prec = 130
        length = Decimal.from_float(s).sqrt()
        radius = Decimal.from_float(r)
        assert 0 <= Decimal.from_float(lo) <= max(Decimal(0), length - radius)**2
        assert Decimal.from_float(hi) >= (length + radius)**2
    assert _statistic_bounds(s, 0.) == (s, s)


@pytest.mark.parametrize("radius", [0., .5])
def test_invalid_point_stays_unresolved(radius):
    singular = moment_restriction_test(MomentTargets([0.], [[0.]], ("x",)), [0.])
    nonfinite = moment_restriction_test(MomentTargets([0.], [[1.]], ("x",)), [np.nan])
    for test in (singular, nonfinite):
        result = bound_moment_test(test, radius, source="invalid")
        assert result.status == test.status and not result.valid and result.accepted is None
    for bad in (replace(_point(1.), statistic=np.nan), replace(_point(1.), pvalue=np.inf),
                replace(_point(1.), critical_value=np.inf), replace(_point(1.), accepted=None)):
        result = bound_moment_test(bad, radius, source="invalid")
        assert not result.valid and result.accepted is None and np.isnan(result.pvalue_upper)


def test_nonzero_radius_numeric_range_failure():
    for test, radius in [(_point(1e-200), .1), (_point(1e-156), .1), (_point(0.), 1e200)]:
        result = bound_moment_test(test, radius, source="stress")
        assert result.status == "unresolved_numeric_range"
        assert result.accepted is None and not result.valid and np.isnan(result.statistic_upper)


def test_chi_square_tail_underflow_does_not_imply_zero_probability():
    point = moment_restriction_test(MomentTargets([12., 36.], np.eye(2), ("x", "y")), [0., 0.])
    bounded = bound_moment_test(point, .001, source="tail test")
    # The exact q=2 probability for S=1440 is positive and subnormal.
    assert bounded.pvalue_lower <= math.exp(-720.) <= bounded.pvalue_upper
    assert bounded.accepted is False


def test_invalid_declarations():
    for radius in (-1., np.nan, np.inf, True, [.5], 1j):
        with pytest.raises(ValueError, match="radius"):
            bound_moment_test(_point(0.), radius, source="stress")
    for source, kind in (("  ", "bound"), (1, "bound"), ("stress", "estimated")):
        with pytest.raises(ValueError):
            bound_moment_test(_point(0.), .1, source=source, kind=kind)
    with pytest.raises(ValueError, match="MomentTestResult"):
        bound_moment_test(None, .1, source="stress")


def test_simulation_uncertainty_retained_once():
    target = MomentTargets([.4], [[.01]], ("m",))
    plan = SimulationPlan(seed=4, replications=32, periods=10)
    batch = simulate_moments(lambda theta, rng, budget: [rng.normal(size=budget.periods).mean()],
                             [0.], plan, labels=target.labels, definition_id="test")
    test = simulated_moment_test(target, batch, assume_independent=True)
    bounded = bound_moment_test(test, .2, source="solver sensitivity")
    norm = abs(.4 - batch.mean[0]) / math.sqrt(.01 + batch.covariance[0, 0])
    assert bounded.statistic_upper == pytest.approx((norm + .2)**2)
    assert bounded.test.simulation is batch and bounded.test.calibration == "asymptotic"
