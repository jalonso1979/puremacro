"""Dated pension equilibria on the example grid and malformed policy files."""
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dp import ModelSpecError, PensionTransition, load_pension_ge, pension_transition

SOURCE = Path(str(files("puremacro.dp").joinpath("_examples/pension_path.mod")))
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def result():
    return pm.load(SOURCE).solve()


def test_inherited_population_and_aggregate_checks(result):
    assert isinstance(result, PensionTransition)
    ss = result.initial
    audit = result.validate(strict=True, required=["capital", "ownership", "goods", "terminal",
                                                  "government", "distribution", "welfare"])
    assert audit.metadata["source_hashes"] == pm.load(SOURCE).source_hashes
    a = result.path
    assert a.capital.iloc[0] == ss.capital
    assert a.estates.iloc[0] != pytest.approx(ss.estates)
    np.testing.assert_allclose(a.capital.iloc[1:], a.saving.iloc[:-1])
    np.testing.assert_allclose(a.estates.iloc[1:], a.gross_return.to_numpy()[1:]*a.exit_assets.to_numpy()[:-1])
    np.testing.assert_allclose(a.owners+a.estate_principal, a.capital)
    np.testing.assert_allclose(result.distribution[0], ss.household.distribution)
    np.testing.assert_allclose(result.distribution.sum(axis=(2, 3)), 1.)
    np.testing.assert_allclose(a.payroll+a.estates, a.pensions, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(a.output+.92*a.capital-a.consumption, a.saving, atol=1e-9, rtol=0.)
    ages = result.by_age
    np.testing.assert_allclose(ages.inherited_claims+ages.claims, ages.retired)
    assert ages.loc[(0, 71), "inherited_claims"] == pytest.approx(1.)
    assert ages.loc[(0, 62), "inherited_claims"] == 0.
    assert result.tail_error < 1e-10
    assert result.residual_history[-1] < 1e-9


def test_remaining_life_and_terminal_continuation(result):
    cev = result.cohorts.cev_percent
    assert cev.loc[-13] == pytest.approx(6.460542, abs=1e-5)
    assert cev.loc[-4] > 0 > cev.loc[-3]
    assert cev.loc[0] == pytest.approx(-2.971793, abs=1e-5)
    h = result.initial.household
    assert cev.iloc[-1] == pytest.approx(100*h.consumption_equivalent(result.terminal.household), abs=1e-6)
    assert cev.loc[0] > cev.iloc[-1]


def test_declarative_no_change_and_steady_state():
    model = pm.load(SOURCE, params={"new_base": .30})
    base = model.steady_state()
    assert base.economy.transition_spec is None
    result = model.solve()
    assert len(result.residual_history) == 1
    np.testing.assert_allclose(result.cohorts.cev_percent, 0., atol=1e-10)
    np.testing.assert_allclose(result.path.tax, base.tax)
    np.testing.assert_allclose(result.path.capital, base.capital)


def test_mutation_detection(result):
    path = result.path.copy()
    path.loc[0, "estates"] = result.initial.estates
    assert not replace(result, path=path).validate().passed
    d = result.distribution.copy()
    d[0] = d[-1]
    assert not replace(result, distribution=d).validate().passed
    index = result.policy_index.copy()
    index[0, 0, 0, 0] += 1
    assert not replace(result, policy_index=index).validate().passed
    assert not replace(result, cohorts=pd.DataFrame()).validate().passed
    assert not replace(result, residual_history=(np.nan,)).validate().passed


def test_no_approximate_solution_on_exhaustion_or_different_policy(result):
    with pytest.raises(ValueError, match="no clearing transition"):
        pension_transition(result.initial, .34, periods=28, max_iter=1, terminal=result.terminal)
    with pytest.raises(ValueError, match="terminal must change"):
        result.initial.transition(.35, periods=28, terminal=result.terminal)


@pytest.mark.parametrize("change", ["protect = 0", "protect = True", "unknown = 1",
                                     "start = 1", "periods = 1", "max_iter = 0", "tol = .2",
                                     "damping = 0", "tail_tol = .1", "tail_tol = false"])
def test_invalid_reform(change):
    with pytest.raises(ModelSpecError):
        load_pension_ge(TEXT.replace("protect = false", change))


@pytest.mark.parametrize("field,replacement", [
    ("periods = 28;", ""), ("pension = new_base;", ""), ("periods = 28", "periods = 13"),
    ("periods = 28", "periods = 1e8"), ("start = 0", "start = -1"),
    ("start = 0", "start = 16"), ("start = 0", "start = 0.5"), ("solve;", ""),
])
def test_incomplete_transition(field, replacement):
    with pytest.raises(ModelSpecError):
        load_pension_ge(TEXT.replace(field, replacement))


def test_policy_can_be_derived_from_calibration():
    spec = load_pension_ge(TEXT
                           .replace("pension = new_base;", "pension = benefit + .04;")
                           .replace("protect = false", "protect = true"))
    assert spec.transition_spec.protect
    assert spec.transition_spec.pension == pytest.approx(.34)
