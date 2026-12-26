"""Deterministic equilibrium identities and independently re-cleared derivatives."""

import hashlib
from importlib.resources import files
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from puremacro.dp.economy import load_economy
from puremacro.dp.economy_jacobian import EconomyJacobian, _linear_solve, economy_jacobian

EXAMPLES = Path(str(files("puremacro.dp").joinpath("_examples")))
SOURCE = EXAMPLES / "redistribution.mod"
TEXT = SOURCE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def stationary():
    return economy_jacobian(SOURCE, verify=True)


def test_equilibrium_partials_and_total_derivatives(stationary):
    j = stationary
    assert isinstance(j, EconomyJacobian)
    assert j.require() is j and j.passed
    assert j.source_sha256 == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert list(j.jacobian.columns) == ["tau", "A"]
    assert j.intervention_levels.to_dict() == {"tau": .05, "A": 1.}
    assert j.condition_number < 20 and j.residual < 1e-10
    assert j.verified_error is not None and j.verified_error < 1e-5
    assert_allclose(j.market_jacobian @ j.unknown_jacobian, -j.market_forcing, atol=1e-10)
    assert_allclose(j.jacobian, j.direct + j.feedback, atol=1e-13)
    assert_allclose(j.jacobian.loc[["K", "rebate"]], j.unknown_jacobian, atol=1e-8)
    assert_allclose(j.direct.loc[["K", "rebate"]], 0)
    assert_allclose(j.check_jacobian, 0, atol=2e-7)
    assert_allclose(j.jacobian, j.verification, rtol=1e-6, atol=1e-6)
    assert "PASS" in j.summary()


def test_firm_budget_and_revenue_derivatives(stationary):
    j = stationary
    v, dy = j.levels, j.jacobian
    assert_allclose(dy.loc["assets"], dy.loc["K"], atol=1e-8)
    assert_allclose(dy.loc["next_assets"], dy.loc["K"], atol=1e-8)
    assert_allclose(dy.loc["Y"], .36 * v.Y / v.K * dy.loc["K"] + [0, v.Y], atol=1e-8)
    assert_allclose(dy.loc["C"], dy.loc["Y"] - .08 * dy.loc["K"], atol=1e-7)
    assert_allclose(dy.loc["rebate"], v.L * (.05 * dy.loc["w"] + [v.w, 0]), atol=1e-8)
    # Holding prices fixed would reverse the consumption response of this group.
    assert j.direct.loc["low_consumption", "tau"] < 0 < dy.loc["low_consumption", "tau"]


def test_recompiles_parameter_dependencies_and_keeps_overrides():
    j = economy_jacobian(
        SOURCE, inputs=["tau"], parameters=["initial_tax", "beta", "sigma"],
        outputs=["C", "K", "L"], params={"initial_tax": .06}, verify=True,
    )
    assert list(j.jacobian.columns) == ["tau", "initial_tax", "beta", "sigma"]
    assert list(j.levels.index) == ["C", "K", "L"]
    assert j.intervention_levels["tau"] == .06
    assert_allclose(j.jacobian["tau"], j.jacobian["initial_tax"], atol=1e-8)
    assert j.jacobian.loc["K", "beta"] > 0
    assert j.jacobian.loc["L", "sigma"] > 0
    assert j.verified_error < 1e-5


def test_types_derivative_conserves_total_holdings():
    j = economy_jacobian(
        EXAMPLES / "redistribution_types.mod", inputs=["tau"], parameters=["share"],
        outputs=["impatient_assets", "patient_assets", "K"], verify=True,
    )
    assert_allclose(
        j.jacobian.loc["impatient_assets"] + j.jacobian.loc["patient_assets"],
        j.jacobian.loc["K"], atol=2e-7,
    )
    assert j.jacobian.loc["patient_assets", "tau"] > 0
    assert j.jacobian.loc["impatient_assets", "tau"] < 0


def test_endogenous_labor_jacobian():
    j = economy_jacobian(
        EXAMPLES / "labor_supply.mod", inputs=["tau"], outputs=["K", "L", "labor", "H", "C", "Y"],
        verify=True,
    )
    tau = j.jacobian.tau
    assert tau.H < 0 and tau.K < 0 and tau.L < 0
    assert_allclose(tau.L, tau.labor, atol=1e-8)
    assert_allclose(tau.C, tau.Y - .08 * tau.K, atol=2e-7)
    assert j.verified_error < 1e-5


def test_anticipated_inputs_date_labels_and_predetermined_capital():
    # Start at the stationary policy. The Jacobian varies one announced date at
    # a time, with no sampled histories or innovations.
    m = load_economy(SOURCE, params={"T": 10, "reform_tax": .05})
    j = economy_jacobian(
        m, dates=[4, 0], inputs=["tau", "A"], outputs=["K", "C", "next_assets", "Y"], verify=True,
    )
    assert j.source_sha256 is None
    assert j.jacobian.shape == (40, 4)
    assert list(j.jacobian.columns) == [(4, "tau"), (4, "A"), (0, "tau"), (0, "A")]
    assert list(j.jacobian.index[:2]) == [(0, "K"), (0, "C")]
    assert_allclose(j.jacobian.loc[(0,"K")], 0, atol=1e-9)
    k = j.jacobian.xs("K", level="output")
    savings = j.jacobian.xs("next_assets", level="output")
    assert_allclose(k.iloc[1:], savings.iloc[:-1], atol=1e-7)
    assert j.jacobian.loc[(0, "C"), (4, "tau")] > 0
    assert j.jacobian.loc[(0, "Y"), (4, "A")] == pytest.approx(0, abs=1e-10)
    assert j.jacobian.loc[(0, "Y"), (0, "A")] == pytest.approx(j.levels[0, "Y"])
    assert j.verified_error < 5e-5
    assert_allclose(j.market_jacobian @ j.unknown_jacobian, -j.market_forcing, atol=1e-10)
    assert_allclose(j.check_jacobian, 0, atol=1e-7)
    assert m.inputs["A"] == 1 and m.inputs["tau"] == .05


def test_no_silent_pass_for_a_kink_or_broken_accounting():
    kink = TEXT.replace("L=mean", "piece=max(tau-0.05,0);\n    L=mean")
    j = economy_jacobian(kink, inputs="tau", outputs=["piece"], strict=False)
    assert not j.passed and "UNRESOLVED" in j.summary()
    assert j.diagnostics.loc["tau", "slope_gap"] > .9
    assert j.verified_error is None
    with pytest.raises(RuntimeError, match="unresolved"):
        j.require()
    bad = TEXT.replace("checks;", "checks;\n    accidental=tau-.05;")
    with pytest.raises(RuntimeError, match="unresolved"):
        economy_jacobian(bad, inputs=["tau"])


def test_linear_solver_fails_closed_when_equations_are_redundant():
    with pytest.raises(RuntimeError, match="ill-conditioned"):
        _linear_solve(np.diag([1., 1e-14]), np.eye(2))


def test_discrete_parameter_perturbation_fails_with_name():
    with pytest.raises(ValueError, match="nodes"):
        economy_jacobian(SOURCE, parameters=["nodes"])


@pytest.mark.parametrize("options", [
    {"inputs": []}, {"inputs": ["tau", "tau"]}, {"inputs": ["beta"]},
    {"parameters": ["tau"]}, {"outputs": ["market_residual"]}, {"outputs": []},
    {"step": 0.}, {"step": np.nan}, {"step": 1e-30}, {"diagnostic_tol": -1},
    {"dates": []}, {"dates": [1, 1]}, {"dates": [-1]}, {"dates": [160]},
    {"dates": [True]}, {"dates": [1.5]}, {"dates": [1], "parameters": ["beta"]},
    {"verify": "yes"}, {"strict": 0},
])
def test_invalid_request(options):
    with pytest.raises(ValueError):
        economy_jacobian(SOURCE, **options)


def test_calibration_derivatives_need_source_and_dated_responses_need_path():
    m = load_economy(TEXT.split("transition;")[0])
    with pytest.raises(ValueError, match="source"):
        economy_jacobian(m, parameters=["beta"])
    with pytest.raises(ValueError, match="source"):
        economy_jacobian(m, params={})
    with pytest.raises(ValueError, match="declared transition"):
        economy_jacobian(m, dates=[0])


def test_jacobian_frontends_respect_overrides_and_frozen_source(tmp_path):
    import puremacro as pm

    path = tmp_path / SOURCE.name
    path.write_text(TEXT, encoding="utf-8")
    params = {"initial_tax": .07, "nodes": 100}
    model = pm.load(path, params=params)
    kw = dict(inputs=["tau"], outputs=["K", "C"])
    by_file = model.jacobian(**kw)
    compiled = load_economy(path, params=params).jacobian(**kw)
    assert by_file.intervention_levels["tau"] == .07
    assert_allclose(by_file.jacobian, compiled.jacobian)
    path.write_text(TEXT + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reload"):
        model.jacobian(**kw)
    with pytest.raises(ValueError, match="coupled economy"):
        pm.load(EXAMPLES / "growth.mod").jacobian(**kw)


@pytest.mark.parametrize("dated", [False, True])
def test_joint_policy_kink_survives_central_verification(dated):
    # The tax deviation and its market counterpart move together. Moving
    # either alone leaves the minimum at zero. Along equilibrium it is |dtau|.
    text = (
        TEXT.replace("unknowns;", "unknowns; tax_gap=0;")
        .replace("equilibrium;", "equilibrium; tax_gap=tau-.05;")
        .replace("model;", "model; joint=min(abs(tau-.05),abs(tax_gap));")
    )
    j = economy_jacobian(
        text, inputs=["tau"], outputs=["joint"], dates=[0] if dated else None,
        params={"reform_tax": .05, "T": 3, "nodes": 80}, verify=dated, strict=False,
    )
    assert not j.passed
    assert_allclose(j.jacobian, 0., atol=1e-9)
    row = j.diagnostics.iloc[-1]
    assert row.partial_gap < 1e-3
    assert row.joint_gap > 1.9
    if dated:
        assert j.verified_error < 1e-7
        assert row.solve_gap > 1.9
    with pytest.raises(RuntimeError, match="unresolved"):
        j.require()


@pytest.mark.parametrize("dated", [False, True])
def test_euler_limit_applies_to_perturbed_households(dated):
    from dataclasses import replace

    text = (EXAMPLES / "labor_supply.mod").read_text().replace("tau=.10;", "tau=.05;")
    model = load_economy(text, params={"nodes": 80, "T": 3})
    # The 80-node Euler error is 0.00024275995 at the baseline and rises
    # above 0.00024276 for the negative tax perturbation at fixed prices.
    model = replace(model, euler_tol=.00024276)
    assert model.steady_state().levels.euler_max < model.euler_tol
    with pytest.raises(ValueError, match="Euler violation"):
        model.jacobian(inputs=["tau"], outputs=["H"], dates=[0] if dated else None,
                       strict=False)
