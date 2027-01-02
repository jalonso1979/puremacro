"""Initial moment targets, joint market clearing, identification and fixed-policy reuse."""
from importlib.resources import files
from pathlib import Path
import re

import numpy as np
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro import dp
from puremacro.dp.cli import main

ROOT = Path(str(files("puremacro.dp"))) / "_examples"
MODEL = ROOT / "calibration_targets.mod"
TEXT = MODEL.read_text()
BLOCK = TEXT[TEXT.index("targets;"):TEXT.index("inputs;")]


def _with_target(row):
    return TEXT.replace(BLOCK, "targets;\n" + row + "\nend;\n")


@pytest.fixture(scope="module")
def fitted():
    return pm.load(MODEL, params={"nodes": 80})


def test_two_identifying_equations_and_fixed_terminal_preferences(fitted):
    m = fitted.spec
    fit = m.calibration
    assert isinstance(fit, dp.EconomyCalibration)
    assert fit.fitted and fit.rank == 2 and np.isfinite(fit.condition)
    assert fit.market_residual < m.tol and fit.iterations > 0
    assert fit.targets.expression.tolist() == ["H", "K/Y"]
    assert fit.targets.index.tolist() == list(fit.parameters) == ["chi", "beta"]
    assert_allclose(fit.targets.initial, [7, .955])
    assert_allclose(fit.targets.value, [m.parameters["chi"], m.beta])
    assert_allclose(fit.targets.residual, 0., atol=1e-8)
    assert "rank 2/2" in m.explain()
    assert "calibration" in {c.code for c in fitted.diagnose(strict=True).checks}
    with pytest.raises(TypeError):
        fit.parameters["chi"] = 1.
    x = fitted.solve()
    assert x.validate(strict=True).passed
    assert_allclose(x.initial.levels.H, .4, atol=1e-8)
    assert_allclose(x.initial.levels.K/x.initial.levels.Y, 3., atol=1e-8)
    assert_allclose(x.initial.levels.r, .36/3 - .08, atol=1e-9)
    assert x.terminal.levels.H < .395
    # Solve the two endpoints without the calibration block, using only
    # the recovered preferences. No second fit to terminal hours.
    ordinary = dp.load_economy(TEXT.replace(BLOCK, ""), params={"nodes":80, **fit.parameters})
    assert ordinary.calibration is None
    for endpoint, tau in [(x.initial, .05), (x.terminal, .10)]:
        check = ordinary.steady_state(inputs={"tau": tau})
        assert_allclose(endpoint.levels, check.levels, atol=2e-8)


def test_local_slopes_reclear_prices_and_derivative_of_target(fitted):
    fit = fitted.spec.calibration
    raw = TEXT.replace(BLOCK, "")
    for parameter in fit.parameters:
        def re_solve(delta):
            theta = dict(fit.parameters)
            theta[parameter] += delta
            x = dp.load_economy(raw, params={"nodes":80, **theta}).steady_state().levels
            return np.array([x.H, x.K/x.Y])
        step = 2e-6
        column = (re_solve(step)-re_solve(-step))/(2*step)
        assert_allclose(fit.jacobian[parameter], column, rtol=1e-4, atol=3e-6)
    with pytest.raises(ValueError, match="fitted parameters"):
        fitted.jacobian(parameters=["chi"])


def test_fixed_overrides_report_missed_targets(fitted):
    fit = fitted.spec.calibration
    other = pm.load(MODEL, params={**fit.parameters, "nodes":80, "Hbar":.43})
    f = other.spec.calibration
    assert not f.fitted and f.rank is None and f.condition is None and f.jacobian.empty
    assert f.parameters == fit.parameters
    assert_allclose(f.targets.residual, [-.03, 0.], atol=1e-8)
    assert "Fixed" in f.summary()
    with pytest.raises(ValueError, match="fix all"):
        pm.load(MODEL, params={"chi":8.})


@pytest.mark.pyodide_smoke
def test_expression_target_and_recalculated_assignments():
    # A constant effective productivity scales wages, but is also visible in
    # the macro block. The initial assignment is intentionally off target.
    raw = (ROOT/"redistribution.mod").read_text()
    text = raw.replace("parameters beta", "parameters theta derived beta").replace(
        "beta=.94;", "theta=.9; derived=2*theta; beta=.94;").replace(
        "    A=1;", "    A=derived/2;").replace(
        "    L=mean", "    measure=derived+A; L=mean").replace(
        "inputs;", "targets; [solve_for='theta'] measure/3=1; end; inputs;")
    m = dp.load_economy(text, params={"nodes":70})
    assert_allclose([m.parameters["theta"], m.parameters["derived"], m.inputs["A"]],
                    [1, 2, 1], atol=1e-10)
    assert_allclose(m.calibration.jacobian, [[1.]], atol=1e-8)


def test_calibration_input_retargets_while_policy_input_is_fixed(tmp_path):
    raw = (ROOT/"redistribution.mod").read_text()
    text = raw.replace("inputs;", "targets; [solve_for='beta'] K/Y=3; end; inputs;")
    text = text.replace("=3; end; inputs;", "=ratio; end; inputs;").replace(
        "parameters beta", "parameters ratio beta").replace("beta=.94;", "ratio=3; beta=.94;")
    # At 3, r=.04. The original fixed starting capital can be infeasible
    # for the fitted beta. Use a feasible price guess at the calibrated root.
    text = text.replace("K=4.9;", "K=6.0;")
    path = tmp_path / "ratio.mod"
    path.write_text(text)
    m = pm.load(path, params={"nodes":80})
    j = m.jacobian(parameters=["ratio"], outputs=["r"], step=1e-5)
    assert_allclose(j.jacobian, [[-.36/9]], atol=2e-6)


@pytest.mark.parametrize("row,error", [
    ("", "at least one"),
    ("H=.4;", "expected"),
    ("[solve_for='x'] H=.4;", "unknown solve_for"),
    ("[solve_for='chi'] H=.4; [solve_for='chi'] K=3;", "duplicate solve_for"),
    ("[solve_for='chi', lower=10] H=.4;", "within bounds"),
    ("[solve_for='chi', lower=7, upper=7] H=.4;", "lower < upper"),
    ("[solve_for='chi', upper=Hbar] H=.4;", "unknown calibration"),
    ("[solve_for='chi', foo=4] H=.4;", "optional numeric"),
    ("[solve_for='chi'] H=chi;", "independent"),
    ("[solve_for='chi'] H=hours;", "unknown calibration"),
    ("[solve_for='chi'] K(-1)/Y=3;", "unsupported timing"),
    ("[solve_for='chi'] c=1;", "not available"),
    ("[solve_for='chi'] H>0=1;", "expected"),
    ("[solve_for='chi'] H=__import__('os');", "unsupported calibration"),
])
def test_bad_targets_are_diagnosed_at_source(row, error):
    src = _with_target(row)
    number = src[:src.index("targets;")].count("\n") + (2 if row else 1)
    with pytest.raises(ValueError, match=rf":{number}: .*{re.escape(error)}"):
        dp.load_economy(src)


def test_duplicate_moments_and_unreachable_target_fail_closed():
    with pytest.raises(ValueError, match="unidentified|rank-deficient"):
        dp.load_economy(TEXT.replace("K/Y=3", "2*H=2*Hbar"), params={"nodes":70})
    with pytest.raises(ValueError, match="calibration.*chi.*(stalled|converge)"):
        dp.load_economy(_with_target("[solve_for='chi',lower=6.9,upper=7.1] H=.8;"),
                        params={"nodes":70})


def test_cli_check_and_explain_do_not_solve(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("a validation request must not execute household solves")
    monkeypatch.setattr(dp.Economy, "_stationary_trial", fail)
    assert main([str(MODEL), "--check"]) == 0
    assert main([str(MODEL), "--explain"]) == 0
    assert "starting values" in capsys.readouterr().out


def test_indirect_target_dependency_and_identification_at_exact_match():
    src = TEXT.replace("Hbar=.4", "Hbar=chi/20")
    with pytest.raises(ValueError, match="independent"):
        dp.load_economy(src)
    # Start at cleared prices, so even a zero initial residual must
    # pass the rank check on the total derivative of the moments.
    ordinary = dp.load_economy(TEXT.replace(BLOCK, ""), params={"nodes":70})
    levels = ordinary.steady_state().levels
    flat = _with_target("[solve_for='chi'] H-H=0;")
    for key, guess in (("K", "2.4"), ("L", ".40"), ("rebate", ".025")):
        flat = flat.replace(f"{key}={guess}", f"{key}={levels[key]:.17g}")
    with pytest.raises(ValueError, match="numerical rank 0/1"):
        dp.load_economy(flat.replace("tol=1e-8", "tol=1e-6"), params={"nodes":70})


def test_feasible_difference_near_bound_when_long_side_is_infeasible():
    from puremacro.dp._economy_calibration import _slopes

    def evaluate(x):
        if x[0] < 1:
            raise ValueError("outside model domain")
        return (2*x,)

    for central in (False, True):
        slope = _slopes(evaluate, np.array([1.]), np.array([2.]), [0.], [1.+1e-8],
                        central=central)
        assert_allclose(slope, [[2.]])
