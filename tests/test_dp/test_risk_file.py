"""Declarative risk economy with observed targets and separate held-out tests."""
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dp import ModelSpecError, RiskEconomy, RiskEquilibrium, ha_moments, load_ha, load_risk_ha
from puremacro.models.business_targets import business_targets
from puremacro.models.wealth_targets import wealth_targets

SOURCE = files("puremacro.dp").joinpath("_examples/business_risk.mod")
TEXT = SOURCE.read_text()


def test_risk_block_dispatch(tmp_path):
    file = tmp_path/"business.mod"
    file.write_text(TEXT)
    m = pm.load(file, params={"risk": .04})
    assert m.kind == "risk_ha"
    assert m.diagnose(strict=True).metadata["calibration"]["return_sd"] == .04
    assert isinstance(m.spec, RiskEconomy)
    assert m.spec.betas == (.85, .91)
    assert m.spec.weights == (.8, .2)
    assert m.spec._shares == pytest.approx([business_targets().owner_share]*2)
    state = m.steady_state()
    assert isinstance(state, RiskEquilibrium)
    assert state.validate(strict=True).metadata["source_hashes"] == m.source_hashes
    pd.testing.assert_series_equal(state.moments, ha_moments(m.spec))
    file.write_text(TEXT+"\n")
    with pytest.raises(ValueError, match="reload"):
        m.solve()


def test_fit_estimates_patient_share_and_audits_holdouts():
    targets = pd.concat([wealth_targets(), business_targets()[["owner_wealth_share", "owner_gini"]]])
    fit = pm.load(SOURCE, params={"risk": .04}).estimate(
        targets=targets, bounds={"weight": (.15, .5)}, moments=("capital_output",))
    assert fit.validate(strict=True).passed and fit.rank == 1
    assert fit.params.weight == pytest.approx(.268639, abs=1e-5)
    assert fit.moments.targeted.sum() == 1
    assert fit.moments.at["capital_output", "fitted"] == pytest.approx(targets.capital_output, abs=1e-7)
    assert fit.moments.at["owner_wealth_share", "residual"] < -.3
    bad = fit.moments.copy()
    bad.at["owner_wealth_share", "residual"] = 0.
    assert not replace(fit, moments=bad).validate().passed
    assert not replace(fit, model=replace(fit.model, return_sd=.02)).validate().passed


def test_only_supported_moments_enter_estimation():
    m = pm.load(SOURCE)
    with pytest.raises(ValueError, match="drawn from"):
        m.estimate(targets=business_targets(), bounds={"risk": (.01, .03)}, moments=("business_to_wealth",))
    with pytest.raises(ValueError, match="probability"):
        m.estimate(targets={"owner_share": 1.2}, bounds={"risk": (.01, .03)}, moments=("owner_share",))
    with pytest.raises(ValueError):
        m.estimate(data=wealth_targets(), bounds={"risk": (.01, .03)})


@pytest.mark.parametrize("a,b", [
    ("risk_types;", ""), ("weights = [1-weight, weight];", ""),
    ("[beta, patient]", "[true, patient]"), ("[beta, patient]", "[beta]"),
    ("[1-weight, weight]", "[1, 1]"), ("owner_share = fraction", "owner_share = [1, 0, 0]"),
    ("risk_types;", "risk_types; bogus = 0;"), ("owner_share = fraction", "owner_share = true"),
    ("return_sd = risk", "return_sd = -1"), ("high_prob = probability", "high_prob = 1"),
    ("risk_types;", "solve(method=egm); risk_types;"),
    ("solve(method=egm, tol=1e-7);", "transition; periods=10; end;"),
])
def test_reject_invalid_risk_syntax(a, b):
    with pytest.raises(ModelSpecError):
        load_risk_ha(TEXT.replace(a, b))


def test_risk_cannot_be_silently_ignored():
    with pytest.raises(ModelSpecError, match="risk_types"):
        load_ha(TEXT)
    with pytest.raises(ModelSpecError):
        load_risk_ha(TEXT, params={"patient": np.nan})
    with pytest.raises(ModelSpecError):
        load_risk_ha(TEXT, params={"patient": True})
