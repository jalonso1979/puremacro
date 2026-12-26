"""Closed-form controls, exhaustive scalar recursion and cohort accounting."""
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from math import log
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import brentq

import puremacro as pm
from puremacro.dp import LifeCycleModel, LifeCycleSolution, ModelSpecError, load_lifecycle


SOURCE = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
TEXT = SOURCE.read_text(encoding="utf8")


@pytest.fixture(scope="module")
def baseline():
    spec = pm.load(SOURCE)
    assert spec.kind == "lifecycle" and isinstance(spec.spec, LifeCycleModel)
    assert spec.diagnose(strict=True).passed
    assert "62" in spec.spec.explain()
    return spec.solve()


def test_cohort_flows_and_reform(baseline):
    assert isinstance(baseline, LifeCycleSolution)
    report = baseline.validate(required=["hours", "mass", "claims", "budget", "bellman",
                                         "valuation", "welfare", "forward", "terminal"], strict=True)
    assert report.metadata["source_hashes"]["model"] == sha256(SOURCE.read_bytes()).hexdigest()
    json.dumps(report.to_dict(), allow_nan=False)
    reform = pm.load(SOURCE, params={"benefit": .34}).solve()
    assert reform.validate().metadata["overrides"] == {"benefit": .34}
    b, r = baseline.profile(), reform.profile()
    assert_allclose(b.retired, b.claim.cumsum(), atol=1e-13)
    assert_allclose(b.assets.iloc[1:], b.saving.iloc[:-1], atol=1e-13)
    assert_allclose(b.alive.iloc[1:]*b.assets.iloc[1:],
                    (b.alive*(b.saving-b.exit_assets)).iloc[:-1], atol=1e-13)
    assert_allclose(b.consumption+b.saving, 1.025*b.assets+b.earnings-b.tax+b.pension)
    assert_allclose(b.pension.loc[66:], .30*b.claim.loc[62:66].dot([1., 1.07, 1.14, 1.21, 1.28]))
    assert b.retired.loc[65] < r.retired.loc[65]
    assert b.alive@b.hours > r.alive@r.hours
    assert b.alive@b.balance > r.alive@r.balance
    assert_allclose(baseline.consumption_equivalent(reform), .03877841087036, atol=1e-10)
    assert baseline.consumption_equivalent(baseline) == 0


def small_model(**kw):
    values = dict(first_age=60, eligibility=61, mandatory=62,
                  productivity=(.65, 1.4), initial=(.3, .7), transition=((.8, .2), (.4, .6)),
                  survival=(.965, .86, .7, 0.), efficiency=(1., .9, 0., 0.),
                  assets=(0., .15, .4, .9, 1.5, 3.), initial_assets=.15,
                  beta=.94, gamma=1., chi=3., nu=1.7, gross_return=(1., 1.16, .92, 1.01),
                  wage=(1., 1.3, 1., 1.), pension=(0., .42, .45, .38),
                  tax=(.2, .22, 0., 0.), claim_factors=(1., 1.2))
    return LifeCycleModel(**{**values, **kw})


@pytest.mark.parametrize("gamma", [1., 1.6, .72])
def test_global_grid_choice_against_scalar_bellman(gamma):
    """Independent recursion over (age, assets, productivity, locked benefit)."""
    m = small_model(gamma=gamma)
    s = m.solve()

    @lru_cache(None)
    def optimize(t, a, z, claim):
        choices = []
        age = m.first_age+t
        if claim is None:
            regimes = ([None] if age < m.mandatory else []) + ([age] if age >= m.eligibility else [])
        else:
            regimes = [claim]
        for k in regimes:
            for i, saving in enumerate(m.assets):
                cash = m.gross_return[t]*a - saving
                if k is None:
                    wage = m.wage[t]*m.efficiency[t]*m.productivity[z]*(1-m.tax[t])
                    if cash+wage <= 0:
                        continue

                    def foc(h):
                        return m.chi*h**m.nu*max(cash+wage*h, 0.)**m.gamma - wage
                    n = 1. if foc(1) <= 0 else brentq(foc, 0., 1.)
                    c = cash+wage*n
                else:
                    n = 0.
                    c = cash + m.pension[t]*m.claim_factors[k-m.eligibility]
                    if c <= 0:
                        continue
                v = log(c) if gamma == 1 else (c**(1-gamma)-1)/(1-gamma)
                v -= m.chi*n**(1+m.nu)/(1+m.nu)
                if m.survival[t]:
                    if k is None:
                        ev = sum(p*optimize(t+1, saving, zp, None)[0]
                                 for zp, p in enumerate(m.transition[z]))
                    else:
                        ev = optimize(t+1, saving, None, k)[0]
                    v += m.beta*m.survival[t]*ev
                choices.append((v, i, n, c, k is not None))
        return max(choices, key=lambda opt: opt[0])

    for t, row in zip(*np.nonzero(s.valid_states)):
        z = row if row < 2 else None
        claim = None if row < 2 else m.eligibility+row-2
        for a, asset in enumerate(m.assets):
            observed = [x[t, row, a] for x in (s.value, s.policy_index, s.hours, s.consumption, s.retired)]
            assert_allclose(observed, optimize(t, asset, z, claim), rtol=0, atol=1e-11)


@pytest.mark.parametrize("gamma", [1., 2., 1.000000000001])
def test_all_retired_closed_form_and_consumption_equivalence(gamma):
    # Flat income, no interest and zero initial wealth imply zero saving at
    # every age. The pointwise utility adjustment must exactly equal 25%.
    m = small_model(gamma=gamma, eligibility=60, mandatory=60, initial_assets=0.,
                    pension=(1.,)*4, claim_factors=(1.,), gross_return=(1.,)*4)
    s = m.solve()
    assert_allclose(s.profile().consumption, 1.)
    assert_allclose(s.profile().hours, 0.)
    assert_allclose(s.profile().claim, [1., 0., 0., 0.])
    assert_allclose(s.expected_value, 0.)
    assert_allclose(s.consumption_equivalent(replace(m, pension=(1.25,)*4).solve()), .25)
    with pytest.raises(ValueError, match="incompatible"):
        s.consumption_equivalent(replace(m, beta=.95).solve())


@pytest.mark.parametrize("chi, hours", [(.5, 1.), (4., .5)])
def test_static_hours_and_time_constraint(chi, hours):
    # No wealth or feasible positive saving at entry. Under log utility and
    # quadratic hours cost, n = min(1, 1/sqrt(chi)).
    s = small_model(assets=(0., 10.), initial_assets=0., chi=chi, nu=1.).solve()
    assert_allclose(s.hours[0, :2, 0], hours)
    assert_allclose(s.distribution[1, :2, 0], [.3*.8+.7*.4, .3*.2+.7*.6])


@pytest.mark.parametrize("name, pos, number", [
    ("hours", (0, 0, 0), 0.),
    ("hours", (0, 0, 0), .01),
    ("distribution", (0, 0, 0), -.1),
    ("distribution", (1, 1, 0), .45),
    ("consumption", (2, 1, 0), .3),
    ("consumption", (0, 0, 0), np.nan),
    ("value", (0, 0, 0), 100.),
    ("value", (0, 2, 0), 1.),
    ("policy_index", (2, 0, 1), -1),
    ("policy_index", (13, 2, 0), 1),
    ("retired", (0, 0, 0), True),
    ("retired", (8, 1, 0), False),
])
def test_audit_rechecks_mutated_policies(baseline, name, pos, number):
    x = getattr(baseline, name).copy()
    x[pos] = number
    assert not replace(baseline, **{name: x}).validate().passed


def test_distribution_mutation_with_valid_total(baseline):
    d = baseline.distribution.copy()
    d[0, :2, 0] = [.7, .3]
    checks = {c.code: c.status for c in replace(baseline, distribution=d).validate().checks}
    assert checks["mass"] == "pass" and checks["forward"] == "fail"


def test_support_and_override_guards():
    spec = load_lifecycle(TEXT, params={"ceiling": .1, "nodes": 31})
    with pytest.raises(ValueError, match="upper_mass"):
        spec.solve()
    assert spec.solve(strict=False).profile().upper_mass.max() > .4
    with pytest.raises(ValueError, match="Boolean"):
        spec.solve(strict=1)
    for params in ({"nodes": True}, {"ceiling": "2"}, {"benefit": np.nan}, {"b": .3}):
        with pytest.raises(ModelSpecError):
            load_lifecycle(TEXT, params=params)
    changed = TEXT.replace("benefit = 0.30", "benefit = ceiling / 20")
    assert_allclose(load_lifecycle(changed, params={"ceiling": 4.}).pension, .2)


@pytest.mark.parametrize("before, after", [
    ("beta = 0.97", "beta = true"), ("nu = 2", "nu = -1"),
    ("benefit = 0.30", "benefit = 0"), ("chi = 4", "chi = 0"),
    ("1.21, 1.28", "1.21"), ("1.21, 1.28", "1.21, 0"),
    ("0.83, 0.17", "0.83, 0.170001"), ("0.22, 0.78", "-0.01, 1.01"),
    ("[0.55, 0.45]", "[false, true]"), ("[0.55, 0.45]", '["0.55", "0.45"]'),
    ("markov(", "jump("), ("0.7, 1.3", "0.7, 0.7"),
    ("initial_assets = 0", "initial_assets = 7"), ("0.45]", "0.46]"),
    ("0.80, 0]", "0.80, 0.1]"), ("0.995, 0.99", "0, 0.99"),
    ("mandatory = 66", "mandatory = 72"), ("first_age = 58", "first_age = 58.1"),
    ("eligibility = 62", "eligibility = 68"), ("0.88, 0.80", "0.88, 0"),
    ("tax = 0.12", "tax = 1"), ("tax = 0.12", "tax = [0.12, 0.15]"),
    ("tax = 0.12", "tax = .12; tax = 0"), ("solve;", "solve; solve;"),
    ("nodes = 121", "nodes = 10000"), ("end;", ""), ("tax = 0.12;", ""),
    ("solve;", "solve(method=vfi);"), ("nu = 2", "unexpected = 2"),
])
def test_bad_sources_rejected(before, after):
    assert before in TEXT
    with pytest.raises(ModelSpecError):
        load_lifecycle(TEXT.replace(before, after))


def smoothing(gamma, units):
    # Equal weights and gross returns. Strict concavity implies consuming
    # half the two-date endowment at both dates. The optimum is on the grid.
    return small_model(
        first_age=65, eligibility=65, mandatory=65, beta=1., gamma=gamma,
        survival=(1., 0.), productivity=(1.,), transition=((1.,),), initial=(1.,),
        assets=tuple(units*x for x in (0., 100., 200., 300., 400., 500., 1000.)),
        initial_assets=0., pension=(1000.*units, 200.*units), claim_factors=(1.,),
        wage=(1., 1.), gross_return=(1., 1.), tax=(0., 0.), efficiency=(0., 0.)
    )


@pytest.mark.parametrize("gamma, units", [
    (8., 1.), (8., .001), (6., 1.), (5., 1.), (1.000000000001, 1.), (.5, 1.e-45),
])
def test_saturation_cannot_erase_saving_or_welfare(gamma, units):
    s = smoothing(gamma, units).solve()
    assert_allclose(s.profile().saving/units, [400., 0.], atol=0)
    assert_allclose(s.profile().consumption/units, [600., 600.], atol=0)
    better = smoothing(gamma, 1.1*units).solve()
    assert_allclose(s.consumption_equivalent(better), .1, atol=1e-13)
    # Budget-balanced and probability-conserving suboptimal choice. Even
    # a loss below 1e-15 in normalized utility must not pass validation.
    j, c, d = (x.copy() for x in (s.policy_index, s.consumption, s.distribution))
    j[0, :, 0] = 0
    c[0, :, 0] = 1000.*units
    d[1] = 0.
    d[1, 1, 0] = 1.
    bad = replace(s, policy_index=j, consumption=c, distribution=d)
    status = {check.code: check.status for check in bad.validate().checks}
    assert status["budget"] == status["forward"] == "pass"
    assert status["policy"] == status["valuation"] == status["welfare"] == "fail"


def test_reject_underflow_and_mixed_boolean_override():
    with pytest.raises(ArithmeticError, match="CRRA"):
        smoothing(160., 1.).solve()
    with pytest.raises(ModelSpecError, match="numeric"):
        load_lifecycle(TEXT, params={"benefit": [.3]*13+[True]})
