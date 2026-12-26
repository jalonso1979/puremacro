"""Independent pension accounting, policy jumps and bracket dependence."""
from dataclasses import replace
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from puremacro.dp import (
    LifeCycleModel, PensionBalance, balance_pension, load_lifecycle, pension_accounts,
)


def two_period(**changes):
    p = dict(first_age=62, eligibility=63, mandatory=63, productivity=(1.,),
             transition=((1.,),), initial=(1.,), survival=(.9, 0.), efficiency=(1., 0.),
             assets=(0., 4.), initial_assets=0., beta=1., gamma=1., chi=4., nu=1.,
             gross_return=1.2, wage=1., pension=.2, tax=.12, claim_factors=(1.2,))
    return LifeCycleModel(**{**p, **changes})


def example(**params):
    path = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
    return load_lifecycle(path, params=params)


def test_closed_form_hours_and_policy_instruments(tmp_path):
    # Log utility, saving prohibitively expensive. h = chi^(-1/(1+nu)).
    m = two_period()
    tax = balance_pension(m)
    assert isinstance(tax, PensionBalance)
    assert tax.model is m and m.tax == (.12, .12)
    assert tax.household.model.pension == m.pension
    assert_allclose(tax.value, .9*.2*1.2/.5, atol=1e-13, rtol=0)
    assert_allclose(tax.accounts[["earnings", "hours", "payroll", "estates", "balance"]],
                    [.5, .5, .216, 0, 0], atol=1e-13)
    benefit = balance_pension(m, instrument="pension")
    assert benefit.household.model.tax == m.tax
    assert_allclose(benefit.value, .5*.12/(.9*1.2), atol=1e-13, rtol=0)
    assert abs(benefit.residual) < 1e-13
    assert benefit.history.value.is_unique and benefit.value in benefit.history.value.values
    report = benefit.validate(required=["hours", "forward", "bellman", "instrument", "accounts",
                                        "estate_flow", "resources", "fiscal", "relative_fiscal"], strict=True)
    report.export(tmp_path / "fiscal.json")
    settings = json.loads((tmp_path / "fiscal.json").read_text())["metadata"]
    assert settings["instrument"] == "pension"
    assert settings["calibration"]["tax"] == [.12, .12]
    assert not replace(benefit, _trials=()).validate().passed
    assert settings["evaluations"] == len(benefit.history)
    assert_allclose(settings["accounts"]["payroll"], .06)


@pytest.mark.parametrize("b,tax", [(.12, .03), (.08, 0.)])
def test_gross_estates_enter_the_government_budget(b, tax):
    # Time cap, three feasible saving options at entry. Compute choices
    # and stationary receipts without the production profile aggregator.
    m = two_period(survival=(.75, 0.), pension=b, chi=.1, tax=tax,
                   assets=(0., .2, .8, 1.2), claim_factors=(1.,))
    a = np.array([0., .2, .8])
    score = np.log(1-tax-a) - .05 + .75*np.log(b + 1.2*a)
    assert a[score.argmax()] == .2
    s = balance_pension(m)
    assert_allclose(s.value, tax, atol=1e-13)
    expected = dict(earnings=1., payroll=tax, pension=.75*b, saving=.2,
                    assets=.15, exit_assets=.05, consumption=1-tax-.2+.75*(b+.24),
                    hours=1., estates=.06, balance=0.)
    assert set(expected) == set(s.accounts.index)
    for k, v in expected.items():
        assert_allclose(s.accounts[k], v, atol=1e-13)
    assert_allclose(balance_pension(m, instrument="pension", bracket=(.04, b)).value, b)
    if tax == 0:
        assert len(s.history) == 1


def test_switch_to_early_retirement_can_jump_across_zero():
    # Work until log(1-tau)-.05 drops below log(.2). No saving is possible.
    # Balance jumps from tau-.18 to -.38. No equilibrium at that switch.
    m = two_period(eligibility=62, chi=.1, claim_factors=(1., 1.))
    assert .7 < 1-.2*np.exp(.05) < .8
    assert_allclose(balance_pension(m, bracket=(0., .5)).value, .18)
    for x, expected in ((.7, .52), (.8, -.38)):
        assert_allclose(pension_accounts(replace(m, tax=x).solve()).balance, expected)
    with pytest.raises(ValueError, match="unbalanced candidate.*jump"):
        balance_pension(m, bracket=(.7, .8))
    with pytest.raises(ValueError, match="no endpoint sign change"):
        balance_pension(m, bracket=(0., .8))


def test_discrete_saving_and_claiming_allow_multiple_verified_tax_rates():
    m = example(benefit=.34)
    low = balance_pension(m, bracket=(.36, .38))
    high = balance_pension(m, bracket=(.44, .45))
    assert_allclose([low.value, high.value], [.368002994650226, .446187483371635], atol=1e-10, rtol=0)
    assert low.accounts.hours > high.accounts.hours
    for s in (low, high):
        p = s.household.profile()
        a = s.accounts
        assert_allclose(a.balance, 0, atol=1e-12)
        assert_allclose(a.payroll, a.earnings*s.value)
        assert_allclose(a.estates, 1.025*(a.saving-a.assets))
        assert_allclose(a.consumption, .025*a.saving+a.earnings)
        assert_allclose(a.balance, p.alive@p.balance+1.025*(p.alive@p.exit_assets), atol=1e-12)
        assert not np.isclose(a.balance, p.alive@p.balance)


def test_reject_spurious_pension_root_and_unverified_household():
    with pytest.raises(ValueError, match="unbalanced candidate"):
        balance_pension(example(), instrument="pension", bracket=(.12, .25))
    narrow = example(ceiling=.1, nodes=31).solve(strict=False)
    with pytest.raises(ValueError, match="upper_mass"):
        pension_accounts(narrow)
    assert np.isfinite(pension_accounts(narrow, strict=False)).all()


def test_audit_rebuilds_the_household_and_budget():
    s = balance_pension(two_period())
    assert not replace(s, value=.15).validate().passed
    assert not replace(s, model=two_period(wage=2.)).validate().passed
    assert not replace(s, bracket=(0., .2)).validate().passed
    # A household with valid policies and the declared instrument can still
    # violate the government budget.
    other = replace(s.model, tax=.15).solve()
    invalid = replace(s, value=.15, household=other)
    assert not invalid.validate().passed
    assert "fiscal" in {c.code for c in invalid.validate().checks if c.status == "fail"}
    s.household.hours[0, 0, 0] = .1
    assert not s.validate().passed
    with pytest.raises(ValueError):
        s.validate(strict=True)


def test_budget_accuracy_is_relative_to_spending_as_well_as_absolute():
    # These flows are below the default absolute tolerance. The zero tax
    # endpoint misses 100% of spending and must still be rejected.
    m = two_period(pension=1e-12)
    s = balance_pension(m)
    assert_allclose(s.value, 2.16e-12, rtol=1e-12, atol=0)
    assert abs(s.residual/s.accounts.pension) < 1e-12


@pytest.mark.parametrize("args", [
    dict(instrument="benefit"), dict(instrument=None), dict(bracket=(.7, .7)),
    dict(bracket=(.1, 1.)), dict(bracket=(True, .95)), dict(bracket=(-.1, .4)),
    dict(bracket=(.4,)), dict(bracket=(0., .4), instrument="pension"),
    dict(bracket=(.4, np.inf), instrument="pension"), dict(bracket=(0., "0.9")),
    dict(bracket=[]), dict(bracket=3.), dict(bracket=(.1, np.nan)),
    dict(tol=np.nan), dict(tol=0.), dict(tol=.1), dict(max_iter=1.1),
    dict(max_iter=False), dict(max_iter=-2),
])
def test_invalid_controls(args):
    with pytest.raises(ValueError):
        balance_pension(two_period(), **args)


def test_stationarity_and_bracket_requirements():
    with pytest.raises(ValueError, match="max_iter"):
        balance_pension(two_period(), max_iter=1)
    with pytest.raises(ValueError, match="sign change"):
        balance_pension(two_period(), bracket=(.01, .03))
    with pytest.raises(TypeError, match="LifeCycleModel"):
        balance_pension(two_period().solve())
    with pytest.raises(TypeError, match="LifeCycleSolution"):
        pension_accounts(two_period())
    with pytest.raises(ValueError, match="Boolean"):
        pension_accounts(two_period().solve(), strict=1)
    for m in (two_period(gross_return=(1., 1.1)), two_period(initial_assets=4.)):
        with pytest.raises(ValueError, match="stationary"):
            balance_pension(m)
        with pytest.raises(ValueError, match="stationary"):
            pension_accounts(m.solve(strict=False))


def test_unselected_age_schedules_survive_uniform_replacement():
    # Two working ages followed by two retired ages. Every worker supplies
    # half an hour and no one can afford the second asset node.
    m = two_period(eligibility=64, mandatory=64, survival=(.9, .8, .7, 0.),
                   efficiency=(.8, 1., 0., 0.), wage=(1., 1.5, 1.2, 1.),
                   pension=(0., 0., .22, .17), tax=(.10, .24, .03, .01))
    wages = .8*.5 + .9*1.5*.5
    bills = .9*.8*1.2*(.22+.7*.17)
    revenue = .8*.5*.1 + .9*1.5*.5*.24
    tax = balance_pension(m)
    pension = balance_pension(m, instrument="pension")
    assert_allclose(tax.value, bills/wages)
    assert_allclose(pension.value, revenue/(.9*.8*1.2*(1+.7)))
    assert tax.household.model.pension == m.pension
    assert pension.household.model.tax == m.tax
    assert tax.household.model.wage == pension.household.model.wage == m.wage
    assert len(set(tax.household.model.tax)) == len(set(pension.household.model.pension)) == 1


def test_history_includes_the_selected_instrument_and_monetary_flows():
    s = balance_pension(two_period())
    s.validate(required=["history", "selected_trial"], strict=True)
    # History is a detached table. A misleading edit of a copy must not
    # alter the immutable search record.
    history = s.history
    history.loc[:, "payroll"] = 0.
    assert s.history.loc[s.history.value == s.value, "payroll"].item() > 0
    # Doubling all four monetary amounts preserves both the selected rate
    # and the accounting identity. It changes the units of the reported flows.
    doubled = tuple((x, 2*p, 2*e, 2*b, 2*g) for x, p, e, b, g in s._trials)
    missing = tuple(row for row in s._trials if row[0] != s.value)
    for history in (doubled, missing, (), None, ((),), ((s.value,),)):
        broken = replace(s, _trials=history)
        report = broken.validate()
        assert {"selected_trial", "history"} <= {c.code for c in report.checks if c.status == "fail"}
        with pytest.raises(ValueError, match="history"):
            broken.validate(strict=True)


@pytest.mark.parametrize("column,value", [
    (0, -1.), (0, 1.), (0, np.nan), (1, np.inf), (2, -np.inf), (3, np.nan),
    (4, .123), (0, False), (1, "0"), (2, -.1), (3, 0.),
])
def test_history_validates_unselected_rows(column, value):
    s = balance_pension(two_period())
    first, *rest = s._trials
    assert first[0] != s.value
    row = list(first)
    row[column] = value
    bad = replace(s, _trials=(tuple(row), *rest))
    failed = {c.code for c in bad.validate().checks if c.status == "fail"}
    assert "history" in failed


def test_history_rejects_repetition_and_an_out_of_bounds_interior_trial():
    s = balance_pension(two_period())
    extra = (s.bracket[1] + .01, *s._trials[1][1:])
    for row in (s._trials[0], extra):
        bad = replace(s, _trials=(*s._trials, row))
        assert "history" in {c.code for c in bad.validate().checks if c.status == "fail"}
