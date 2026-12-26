"""Numerical and file-interface checks for continuous saving."""
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

import puremacro as pm
from puremacro.dp import ModelSpecError, PensionRefinement, load_pension_ge

EXAMPLES = files("puremacro.dp").joinpath("_examples")
SOURCE = EXAMPLES.joinpath("pension_continuous.mod")
TEXT = SOURCE.read_text()


@pytest.fixture(scope="module")
def result():
    return pm.load(SOURCE).solve()


def test_declared_continuous_transition(result):
    s = result.initial
    assert s.household.model.saving == "continuous"
    assert result.validate(strict=True, required=["saving_weight", "terminal", "goods", "ownership"]).passed
    assert result.path.tax.iloc[0] == pytest.approx(.13042671661, abs=1e-8)
    assert result.cohorts.loc[0, "cev_percent"] == pytest.approx(-2.785479, abs=1e-5)
    assert result.tail_error < 1e-6
    assert (result.distribution[:-1]*result.policy_weight).sum() > 0
    np.testing.assert_allclose((result.saving*result.distribution[:-1]).sum(axis=(2, 3)).ravel(),
                               result.by_age.saving, atol=1e-12)
    np.testing.assert_allclose(result.path.owners+result.path.estate_principal, result.path.capital)
    np.testing.assert_allclose(result.path.saving.iloc[:-1], result.path.capital.iloc[1:])
    assert np.max(abs(result.path.balance)) < 1e-9


def test_audit_detects_modified_lottery(result):
    h = result.initial.household
    assert not replace(h, policy_weight=np.zeros_like(h.policy_weight)).validate().passed
    w = result.policy_weight.copy()
    w[0, 0, 0, 0] = np.nan
    assert not replace(result, policy_weight=w).validate().passed
    with pytest.raises(ValueError, match="saving"):
        result.initial.reform(.34, saving="discrete")


def test_unresolved_tail_stays_visible(tmp_path):
    f = tmp_path/"sweep.mod"
    f.write_text(TEXT.replace("periods = 84;", "periods = 14;"))
    m = pm.load(f)
    scan = m.robustness(nodes=[81], periods=[14, 84])
    assert isinstance(scan, PensionRefinement)
    assert scan.metadata["source_hashes"] == m.source_hashes
    assert not scan.complete
    assert "terminal" in scan.runs.error.iloc[0]
    assert scan.runs.cleared.tolist() == [False, True]
    assert scan.cohorts.iloc[:, 0].isna().all()
    assert scan.ranges().direction.eq("unresolved").all()
    with pytest.raises(ValueError, match="band"):
        scan.ranges(band=-.01)
    f.write_text(TEXT)
    with pytest.raises(ValueError, match="reload"):
        m.robustness()


def test_stationary_overrides_and_matched_grids():
    m = pm.load(SOURCE, params={"new_base": .30})
    study = m.robustness(nodes=[121, 81], saving=["discrete", "continuous"], periods=[14])
    assert study.complete and study.runs.shape[0] == 4
    np.testing.assert_allclose(study.cohorts, 0., atol=1e-9)
    assert study.ranges(band=.001).direction.eq("unresolved").all()
    discrete = pm.load(EXAMPLES.joinpath("pension_ge.mod"))
    assert discrete.spec.model.saving == "discrete"
    s = discrete.steady_state(saving="continuous")
    assert s.household.model.saving == "continuous"
    assert discrete.spec.model.saving == "discrete"
    assert s.capital == pytest.approx(m.steady_state().capital)
    with pytest.raises(ValueError, match="transition"):
        discrete.robustness()


@pytest.mark.parametrize("kw", [dict(nodes=[]), dict(nodes=[81, 81]), dict(nodes=[False]),
                                dict(nodes=[3.4]), dict(periods=[13]), dict(periods=84),
                                dict(saving=["bad"]), dict(saving=["continuous"]*2)])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        pm.load(SOURCE).robustness(**kw)


@pytest.mark.parametrize("expr", ["false", "0", "'continuous'", "linear", "continuous; saving = discrete"])
def test_bad_declarations(expr):
    with pytest.raises(ModelSpecError):
        load_pension_ge(TEXT.replace("saving = continuous", "saving = "+expr))
