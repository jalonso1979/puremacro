"""Economic identities for joint hours and saving. No sampling or simulated panel."""

from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

import puremacro as pm
from puremacro import dp
from puremacro.dp._labor import _allocation, labor_errors

SOURCE = Path(str(files("puremacro.dp").joinpath("_examples/labor_supply.mod")))
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def labor():
    model = pm.load(SOURCE)
    return model, model.solve()


def test_market_clearing_and_complementarity(labor):
    model, result = labor
    spec = model.spec
    assert model.diagnose(strict=True).passed
    assert "Endogenous hours" in spec.explain()
    assert spec.labor == (8., 1.)
    for solved in (result.initial, result.terminal, result):
        report = solved.validate(strict=True, required=["hours", "hours_foc", "budget"])
        assert "baseline hours" in report.metadata["welfare_convention"]
        assert solved.hours.shape == solved.savings.shape == solved.consumption.shape
    n = result.hours
    z = np.exp(spec.efficiency)
    x = result.path
    mu = result.distributions[:-1]
    np.testing.assert_allclose((n * mu).sum((1, 2)), x.H, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose((n * z * mu).sum((1, 2)), x.L, atol=1.e-8, rtol=0.)
    wag = x.w.to_numpy()[:, None, None] * z
    gross = 1 + x.r.to_numpy()[:, None, None]
    net = (1 - x.tau.to_numpy()[:, None, None]) * wag
    y = net * n + x.rebate.to_numpy()[:, None, None]
    np.testing.assert_allclose(
        gross * spec.assets[:, None] + y, result.savings + result.consumption, atol=1.e-12, rtol=0.
    )
    np.testing.assert_allclose(x.tau * x.L * x.w, x.rebate, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(x.Y + 0.92 * x.K, x.C + x.next_assets, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(x.disposable, x.L * x.w, atol=1.e-8, rtol=0.)
    wedge = net / result.consumption - 8 * n
    assert np.max(abs(wedge[n < 1])) < 1.e-10
    assert np.all(wedge[n == 1] >= -1.e-10)
    assert x.euler_max.max() < 1.e-4
    assert x.K.iloc[0] == pytest.approx(result.initial.levels.K, abs=1.e-9)
    assert x.H.iloc[0] < result.terminal.levels.H < result.initial.levels.H
    assert result.terminal_total_variation < 1.e-4


@pytest.mark.parametrize("gamma,nu", [(1., 1.), (2., 1.), (3., 2.), (0.7, 0.7)])
def test_intratemporal_solution_independent_root(gamma, nu):
    # Negative, zero and positive resources after saving include both
    # interior hours and hours constrained by the time budget.
    w, chi = 1.2, 4.
    b = np.array([-.99*w, -.2, 0., .4, 2.3])
    c, n = _allocation(b, w, gamma, chi, nu)
    np.testing.assert_allclose(c, b+w*n, rtol=0, atol=1.e-12)
    expected = []
    for budget in b:
        def residual(hours):
            return chi * hours**nu * max(0., budget + w*hours)**gamma - w

        expected.append(1. if residual(1.) <= 0 else brentq(residual, 0., 1.))
    np.testing.assert_allclose(n, expected, rtol=0, atol=1.e-11)
    assert n[0] == 1. and n[-1] < 1.


@pytest.mark.parametrize("gamma", [1., 2.])
def test_welfare_holds_baseline_labor_fixed(labor, gamma):
    if gamma == 1:
        model, result = labor
    else:
        model = pm.load(SOURCE, params={"gamma": 2, "nu": 2, "nodes": 160})
        result = model.solve()
    spec = model.spec
    beta = spec.beta
    chi, nu = spec.labor

    def utility(c):
        return np.log(c) if gamma == 1 else 1 - 1/c

    def cost(n):
        return chi * n**(1 + nu) / (1 + nu)

    start = result.initial
    base_c = np.sum(start.distribution * utility(start.consumption)) / (1 - beta)
    assert np.sum(start.distribution * start.consumption_value) == pytest.approx(base_c, abs=1.e-9)
    assert np.all(start.value < start.consumption_value)
    # Integrate expected utility forward and compare with backward
    # valuation. A consumption-only CEV denominator matters for gamma=2.
    flow = np.sum((utility(result.consumption) - cost(result.hours)) *
                  result.distributions[:-1], axis=(1, 2))
    value = beta**np.arange(len(flow)) @ flow + beta**len(flow)*np.sum(
        result.distributions[-1] * result.terminal.value
    )
    scale = 1 + result.welfare_percent / 100
    equivalent = np.sum(start.distribution * (utility(scale*start.consumption) - cost(start.hours)))
    assert equivalent == pytest.approx((1-beta)*value, abs=1.e-10)
    if gamma == 2:
        # The individual equivalence calculation must integrate to the
        # same value under the initial population distribution.
        multiplier = 1 + result.cev_percent/100
        utility_change = (1 - (1-beta)*start.consumption_value) * (1 - 1/multiplier)
        assert np.sum(start.distribution * ((1-beta)*start.value + utility_change)) == pytest.approx(
            (1-beta)*value, abs=1.e-10
        )


def test_named_types_and_hours(labor):
    typed = TEXT.replace("parameters beta gamma", "parameters gamma").replace("beta=.96; ", "")
    typed = typed.replace("inputs;", "types; one=[.4,.96]; two=[.6,.96]; end; inputs;")
    m = dp.load_economy(typed)
    stationary = m.steady_state()
    assert stationary.hours.shape == (2, 240, 3)
    assert stationary.validate(strict=True, required=["hours", "hours_foc", "budget"]).passed
    assert not replace(stationary, hours=stationary.hours[:, :, ::-1]).validate().passed
    for policy in stationary.hours:
        np.testing.assert_allclose(policy, labor[1].initial.hours, atol=1.e-8)
    np.testing.assert_allclose(stationary.type_levels.hours, stationary.levels.H, atol=1.e-10)


def test_no_tax_change_reproduces_equilibrium(labor):
    m = labor[0].spec
    solution = m.transition(periods=3, paths={})
    np.testing.assert_allclose(solution.hours[0], solution.initial.hours, atol=1.e-8)
    assert abs(solution.welfare_percent) < 1.e-6
    assert solution.unresolved_share == pytest.approx(1.)


def test_labor_validation_uses_current_policies(labor):
    required = ["hours", "hours_foc", "budget"]
    for solved in (labor[1].initial, labor[1]):
        # Halving the policy respects bounds and leaves the old report intact.
        altered = replace(solved, hours=solved.hours / 2)
        report = altered.validate()
        failed = {c.code: c.value for c in report.checks if c.status == "fail"}
        assert failed["hours_foc"] == pytest.approx(0.5)
        assert failed["budget"] > 0.1
        with pytest.raises(ValueError, match="hours_foc"):
            altered.validate(strict=True, required=required)

        for invalid in (None, solved.hours[..., :-1], solved.hours.ravel()):
            report = replace(solved, hours=invalid).validate()
            assert not report.passed
            assert set(required) <= {c.code for c in report.checks if c.status == "fail"}

        # A saving change violates the budget even with unchanged valid hours.
        changed = replace(solved, savings=solved.savings.copy())
        changed.savings.flat[-1] += 0.01
        report = changed.validate()
        assert {c.code for c in report.checks if c.status == "fail"} == {"budget"}
        assert solved.validate(strict=True, required=required).passed


def test_preflight_and_validation_catch_invalid_hours(labor):
    model, solution = labor
    broken = replace(solution, hours=np.zeros_like(solution.hours))
    assert not broken.validate().passed
    path = solution.path.copy()
    path.loc[0, "hours_error"] = 1.
    assert not replace(solution, path=path).validate().passed
    path.loc[0, "hours_error"] = 0.
    path.loc[0, "budget_error"] = 1.
    assert not replace(solution, path=path).validate().passed
    with pytest.raises(RuntimeError, match="unit time"):
        labor_errors(model.spec, None, None, np.array([1.1]), None, None, None)
    with pytest.raises(ValueError, match="positive net wage"):
        model.spec.steady_state(inputs={"tau": 1})
    with pytest.raises(RuntimeError, match="did not converge"):
        replace(model.spec, egm_max_iter=1).steady_state()


@pytest.mark.parametrize("old,new,match", [
    ("chi=8", "chi=0", "disutility"),
    ("nu=1", "nu=-1", "elasticity"),
    ("a(+1), hours", "a(+1)", "hours"),
    ("a(+1), hours", "hours", "hours"),
    ("net_wage*hours+transfer", "net_wage*hours^2+transfer", "inconsistent"),
    ("transfer=rebate;", "", "transfer"),
    ("transfer=rebate;", "transfer=rebate*hours;", "not available"),
    ("net_wage=(1-tau)*w", "net_wage=(1-tau)*w*hours", "not available"),
    ("hours^(1+nu)/(1+nu)", "hours^(1+nu)/(1+gamma)", "inconsistent"),
    ("H=hours", "hours=hours", "reserved"),
    ("H=hours", "hours_error=hours", "reserved"),
    ("L=labor;", "L=hours;", "not available"),
])
def test_malformed_endogenous_labor_is_rejected(old, new, match):
    assert old in TEXT
    with pytest.raises(dp.ModelSpecError, match=match):
        dp.load_economy(TEXT.replace(old, new))
