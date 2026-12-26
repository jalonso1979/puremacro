"""Independent oracles for the continuous, finite-domain moment search."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from puremacro.structural import (
    MomentTargets, QuadraticMomentCurve, evaluate_moment_grid,
    invert_bounded_moments, invert_quadratic_moments, moment_restriction_test,
)

TARGET = MomentTargets([1.], [[.01]], ("square",))
CURVE = QuadraticMomentCurve([0.], [1.], TARGET.labels, "square", linear=0., quadratic=1.)


def search(**kwargs):
    settings = dict(lipschitz=lambda a, b: 20 * max(abs(a), abs(b)),
                    source="max |2 theta| / .1", kind="bound", xtol=1e-7)
    return invert_bounded_moments(TARGET, CURVE, (-2., 2.), **(settings | kwargs))


def test_two_components_between_rejected_nodes():
    grid = evaluate_moment_grid(lambda t: moment_restriction_test(TARGET, CURVE(t)), [-2., 0., 2.])
    assert not grid.accepted.any()
    r = search()
    ref = invert_quadratic_moments(CURVE, TARGET).intervals
    assert len(r.inner) == len(r.outer) == 2
    for (a, b), (i, j), (x, y) in zip(r.outer, r.inner, ref):
        assert a <= x <= i < j <= y <= b
        assert max(i-a, b-j) <= 2e-7
        assert r.contains(x) is None and r.contains(y) is None
    assert r.contains(0.) is False and r.contains(-1.) is True
    assert not r.budget_exhausted and 5 < r.n_evaluations < 1000
    assert r.status == "partial" and len(r.unresolved) == 4
    assert r.to_frame().equals(r.to_dataframe())
    for text in (r.to_latex(), r.to_typst(), r.to_markdown()):
        assert "square" in text or "theta" in text
    with pytest.raises(ValueError, match="domain"):
        r.contains(3.)


def test_error_radius_encloses_both_shifted_curves_and_preserves_ambiguity():
    # All deterministic perturbations of the normalized residual up to .5.
    r = search(radius=.5, xtol=.0005)
    c = math.sqrt(chi2.isf(.05, 1))
    for theta in np.linspace(-2., 2., 601):
        residual = abs(1. - theta**2) / .1
        expected = True if residual + .5 <= c else False if residual - .5 > c else None
        decision = r.contains(theta)
        if decision is not None:
            assert decision == expected
    assert r.contains(np.sqrt(1. + .1*c)) is None
    assert r.contains(1.) is True and r.contains(0.) is False
    assert r.inner == search(radius=lambda t: .5, xtol=.0005).inner


def test_work_limit_keeps_every_unfinished_interval():
    for budget in (1, 2, 3, 8, 31):
        calls = []
        r = invert_bounded_moments(TARGET, lambda x: calls.append(x) or CURVE(x), (-2., 2.),
                                   lipschitz=40, source="uniform", max_evaluations=budget)
        assert r.n_evaluations == len(calls) <= budget
        assert r.budget_exhausted
        assert all(r.contains(x) is not False for x in (-1., 1.))
        table = r.to_frame()
        np.testing.assert_array_equal(table.lower.to_numpy()[1:], table.upper.to_numpy()[:-1])
        assert table.lower.iloc[0] == -2. and table.upper.iloc[-1] == 2.
        assert "budget" in table.reason.tolist()


@pytest.mark.parametrize("value, decision", [(1., True), (3., False)])
def test_constant_curve(value, decision):
    r = invert_bounded_moments(TARGET, lambda t: [value], (0., 1.), lipschitz=0, source="constant")
    assert r.status == "resolved" and r.n_evaluations == 1
    assert r.inner == r.outer == (((0., 1.),) if decision else ())
    assert r.unresolved == () and r.contains(0.) is decision and r.contains(1.) is decision


def test_singular_or_missing_never_excludes():
    singular = MomentTargets([1.], [[0.]], ("square",))
    for target, f in [(singular, CURVE), (TARGET, lambda x: [np.nan]), (TARGET, lambda x: [1e300])]:
        r = invert_bounded_moments(target, f, (0., 1.), lipschitz=5, source="test")
        assert r.status == "unresolved" and r.contains(.3) is None
        assert r.inner == () and r.outer == r.unresolved == ((0., 1.),)
        assert not r.budget_exhausted


def test_missing_or_mislabelled_models_fail_visibly():
    def failure(t):
        raise RuntimeError("solver failed")
    with pytest.raises(RuntimeError, match="solver failed"):
        invert_bounded_moments(TARGET, failure, (-1., 1.), lipschitz=0, source="test")
    for m in ([1., 2.], [1j], pd.Series([1.], index=["wrong"])):
        with pytest.raises(ValueError):
            invert_bounded_moments(TARGET, lambda t: m, (-1., 1.), lipschitz=0, source="test")


@pytest.mark.parametrize("settings", [
    dict(xtol=0.), dict(xtol=True), dict(source=" "), dict(kind="estimate"),
    dict(radius=-1), dict(radius=lambda x: np.nan), dict(lipschitz=np.inf),
    dict(lipschitz=lambda a, b: -1), dict(max_evaluations=3.1), dict(max_evaluations=False),
    dict(alpha=1.), dict(calibration="pseudo"), dict(parameter_name=" "),
])
def test_invalid_options(settings):
    with pytest.raises(ValueError):
        search(**settings)


@pytest.mark.parametrize("y, v, expected", [
    (7.745e-8, .090000000000001, True), (2.449e-7, .09000000000001, False),
])
def test_almost_redundant_moments_cannot_exclude_a_region_from_roundoff(y, v, expected):
    from fractions import Fraction

    # With exact arithmetic on the supplied floats the two decisions differ.
    # Unchecked double precision reverses BOTH decisions on the development host.
    exact = Fraction(y)**2 / (Fraction(v) - Fraction(.3)**2)
    assert bool(float(exact) <= chi2.isf(.05, 2)) is expected
    target = MomentTargets([0., y], [[1., .3], [.3, v]], ("x", "y"))
    result = invert_bounded_moments(target, lambda t: [0., 0.], (-1., 1.),
                                    lipschitz=0., radius=1e-10, source="constant")
    assert result.status == "unresolved" and result.outer == ((-1., 1.),)
    assert result.to_frame().reason.tolist() == ["unresolved_covariance"]
    assert moment_restriction_test(target, [0., 0.]).status == "unresolved_covariance"
    curve = QuadraticMomentCurve([0., 0.], [0., 1.], target.labels, "ill-conditioned")
    assert not invert_quadratic_moments(curve, target).resolved


def test_an_extreme_change_of_units_does_not_trigger_the_condition_guard():
    scales = np.array([1e80, 1e-80])
    cov = np.array([[2., .25], [.25, 1.]])
    targets = MomentTargets(scales, scales[:, None] * cov * scales[None, :], ("a", "b"))
    r = invert_bounded_moments(targets, lambda t: scales * t, (-3., 4.),
                               lipschitz=2., source="linear in scaled coordinates")
    assert r.contains(1.) is True and r.contains(-3.) is False


def test_explicit_curve_labels_and_units_must_agree():
    from dataclasses import replace
    for bad in (replace(CURVE, labels=("y",)), replace(CURVE, units="USD")):
        with pytest.raises(ValueError, match="labels and units"):
            invert_bounded_moments(TARGET, bad, (0., 2.), lipschitz=40., source="quadratic")


def test_neighboring_certainties_cannot_disagree_at_a_shared_endpoint():
    def discontinuity(x):
        return [1.96 if x == .5 else 1. if x < .5 else 3.]
    with pytest.raises(ValueError, match="inconsistent bounds"):
        invert_bounded_moments(MomentTargets([0.], [[1.]], ("y",)), discontinuity,
                               (0., 1.), lipschitz=.5, source="deliberately false")


def test_precision_limit_and_unresolved_constant_error_floor():
    a, b = 1., math.nextafter(1., math.inf)
    r = invert_bounded_moments(TARGET, lambda t: [1.], (a, b), lipschitz=1e18,
                               xtol=1e-25, source="precision test")
    assert r.outer == ((a, b),) and r.inner == ()
    assert r.to_frame().reason.tolist() == ["precision"]
    r = invert_bounded_moments(TARGET, lambda t: [1.], (-1., 1.), lipschitz=0.,
                               radius=3., source="constant error")
    assert not r.resolved and not r.budget_exhausted
    assert r.to_frame().reason.tolist() == ["error_floor"]


def test_tangent_and_boundary_are_never_discarded():
    # The extremum of theta**2 coincides with the critical radius in moment space.
    critical_radius = math.sqrt(chi2.isf(.05, 1))
    t = MomentTargets([-critical_radius], [[1.]], ("square",))
    for a, b in [(-1., 1.), (0., 1.), (-1., 0.)]:
        r = invert_bounded_moments(t, CURVE, (a, b), lipschitz=lambda x,y: 2*max(abs(x),abs(y)),
                                   source="derivative", xtol=1e-5)
        assert r.contains(0.) is None
        assert len(r.outer) == 1 and r.outer[0][1] - r.outer[0][0] <= 5e-5


@pytest.mark.parametrize("domain", [(0., 0.), (1., 0.), (-np.inf, 0.), (0., np.nan),
                                    (False, 1.), [0., 1., 2.], "ab", [0., 2j]])
def test_bad_domains(domain):
    with pytest.raises(ValueError, match="domain"):
        invert_bounded_moments(TARGET, CURVE, domain, lipschitz=40., source="test")
