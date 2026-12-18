"""Pre-solve checks use the file's timing, preferences and action set."""

from importlib.resources import files
from pathlib import Path

import pytest

import puremacro as pm
from puremacro import dp

ROOT = Path(str(files("puremacro.dp"))) / "_examples"


def _check(report, code):
    return next(c for c in report.checks if c.code == "dp." + code)


def _model(tmp_path, text):
    path = tmp_path / "check.mod"
    path.write_text(text, encoding="utf-8")
    return pm.load(path)


def test_method_override_detects_nonlinear_growth_without_solving(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preflight must not solve the model")

    monkeypatch.setattr(dp.Model, "solve", forbidden)
    growth = pm.load(ROOT / "growth.mod")
    bad = growth.diagnose(method="egm")
    assert not bad.passed and _check(bad, "method").status == "fail"
    assert "affine" in str(bad) and "vfi" in str(bad)
    assert growth.diagnose().passed
    assert growth.diagnose(method="policy_iteration").passed
    assert not growth.diagnose(method="hjb").passed
    assert not growth.diagnose(method="unavailable").passed


def test_discrete_no_action_reports_actual_state_and_shock(tmp_path):
    source = (ROOT / "stochastic_growth.mod").read_text()
    result = _model(tmp_path, source.replace("c>0;", "c>0; z>1;")).diagnose()
    assert not result.passed and _check(result, "method").status == "pass"
    detail = _check(result, "feasibility").detail
    assert "no feasible action" in detail and "k=0.01" in detail and "z=0.88" in detail
    assert "322 states" in _check(result, "grid").detail


def test_finite_dates_and_exact_transition_are_respected(tmp_path):
    source = (ROOT / "retirement.mod").read_text()
    model = _model(tmp_path, source.replace("c > 0;", "c > 0; age != 3;"))
    result = model.diagnose()
    assert "age=3" in _check(result, "feasibility").detail
    assert "retired(+1)" in _check(result, "timing").detail
    assert not result.passed
    assert not model.diagnose(method="policy_iteration").passed
    replacement = (ROOT / "replacement.mod").read_text()
    off_grid = replacement.replace("min(wear+1, 4)", "min(wear+1, 4)+.1")
    assert not _model(tmp_path, off_grid).diagnose().passed


def test_diagnostic_scan_skips_large_grids_before_dense_allocation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("do not build this dense tensor")

    monkeypatch.setattr("puremacro.vfi.returnfn.build_return_tensor", forbidden)
    result = pm.load(ROOT / "growth.mod", params={"nodes": 20_000}).diagnose()
    assert _check(result, "feasibility").status == "warning"
    assert "400000000 entries" in _check(result, "grid").detail


def test_continuous_time_preflight(tmp_path):
    text = """parameters rho; rho=.05;
    state a=linspace(0,5,20); control c; drift a=1+.02*a-c; discount_rate rho;
    model; reward=log(c); end; solve(method=hjb);"""
    model = _model(tmp_path, text)
    assert model.diagnose().passed
    assert not model.diagnose(method="vfi").passed
    result = _model(tmp_path, text.replace("1+.02", "-1+.02")).diagnose()
    assert not result.passed
    assert "borrowing limit" in _check(result, "feasibility").detail


def test_egm_budget_and_asset_limit():
    result = pm.load(ROOT / "household.mod", params={"w": -1}).diagnose()
    assert not result.passed
    assert "borrowing limit" in _check(result, "feasibility").detail


@pytest.mark.parametrize("name, value", [("beta", 1.01), ("gamma", -1)])
def test_egm_requires_discounting_and_concavity(name, value):
    result = pm.load(ROOT / "household.mod", params={name: value}).diagnose()
    assert not result.passed


def test_price_endpoints_and_control_samples():
    priced = pm.load(ROOT / "job_flows.mod").diagnose()
    assert "two price endpoints" in _check(priced, "feasibility").detail
    assert "Draw status(+1) after choosing" in _check(priced, "timing").detail
    invalid = pm.load(ROOT / "training_insurance.mod", params={"effect": 1}).diagnose()
    assert not invalid.passed
    assert "probabilities" in _check(invalid, "feasibility").detail
    assert "tax=" in _check(invalid, "feasibility").detail
    control = pm.load(ROOT / "training.mod").diagnose()
    assert "sampled" in _check(control, "feasibility").detail


@pytest.mark.parametrize(
    "name",
    [
        "growth",
        "stochastic_growth",
        "household",
        "lifecycle",
        "retirement",
        "replacement",
        "portfolio",
        "search",
        "job_flows",
        "job_savings",
        "training",
        "training_insurance",
    ],
)
def test_shipped_bellman_files_pass_preflight(name):
    result = pm.load(ROOT / f"{name}.mod").diagnose()
    assert result.passed, str(result)
    assert _check(result, "method").status == "pass"
    status = "info" if name == "portfolio" else "pass"
    assert _check(result, "feasibility").status == status
