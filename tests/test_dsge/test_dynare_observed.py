"""Validate theory and calibrated likelihoods with analytical cases and recorded data."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.datasets import load_macro_quarterly
from puremacro.dsge.cli import run_cli

LINEAR = """
var y p;
varexo e;
model(linear);
  y = .5*y(-1)+e;
  p = p(-1)+y;
end;
shocks;
  var e; stderr .01;
end;
stoch_simul(periods=500, drop=50, irf=0) y;
datatomfile('sample',{'y'});
"""
QUADRATIC = """
var x y;
varexo e;
model;
  x = 0.5*x(-1)+e;
  y = x^2;
end;
shocks;
  var e; stderr 0.1;
end;
stoch_simul(order=2,periods=500,irf=1) y;
"""


def _panel():
    series = np.log(load_macro_quarterly().real_gdp.loc["1985Q1":"2019Q4"])
    trend = np.arange(len(series))
    return (series - np.polyval(np.polyfit(trend, series, 1), trend)).to_frame("y")


def _check_score(study, series, impact):
    errors = series.copy()
    errors.iloc[1:] -= .5 * series.to_numpy()[:-1]
    variances = np.full(len(series), impact**2)
    variances[0] /= 1-.5**2
    expected = -.5*(np.log(2*np.pi*variances)+errors**2/variances)
    np.testing.assert_allclose(study.contributions, expected, atol=1e-10)
    np.testing.assert_allclose(study.innovations.iloc[:, 0], errors, atol=1e-12)
    np.testing.assert_allclose(study.model_covariance, variances[0])
    assert study.innovations.index.equals(series.index)
    assert study.excluded_states == 1
    assert study.theory.moments is None
    assert study.loglik == pytest.approx(expected.sum())


def test_stationary_measurement_in_nonstationary_model(tmp_path):
    p = tmp_path / "prices.mod"
    p.write_text(LINEAR)
    data = _panel()
    study = pm.dynare.observed(p, data=data)
    _check_score(study, data.y, .01)
    assert study.theory.requested_periods == 500
    assert len(study.contributions) == 140
    with pytest.raises(ValueError, match="Nonstationary"):
        pm.dynare.observed(p, data=data.rename(columns={"y": "p"}))
    with pytest.raises(ValueError, match="increasing"):
        pm.dynare.observed(p, data=data.iloc[::-1])
    with pytest.raises(ValueError, match="finite"):
        pm.dynare.observed(p, data=data.shift())
    with pytest.raises(ValueError, match="consecutive"):
        pm.dynare.observed(p, data=data.drop(data.index[6]))
    assert list(tmp_path.iterdir()) == [p]
    data.to_csv(tmp_path / "obs.csv")
    out = tmp_path / "results"
    args = ["execute", str(p), "--observed", "--quiet", "--outdir", str(out)]
    assert run_cli(args) == 2
    assert run_cli(args + ["--data", str(tmp_path/"obs.csv")]) == 0
    info = json.loads((out/"command_summary.json").read_text())
    assert info["status"] == "observed" and info["observations"] == len(data)
    assert info["loglik"] == pytest.approx(study.loglik)
    assert (out/"innovations.csv").exists()


def test_redundant_series_never_score_with_added_noise(tmp_path):
    p = tmp_path / "duplicate.mod"
    p.write_text(LINEAR.replace("p(-1)+y", "y"))
    data = _panel()
    with pytest.raises(ValueError, match="Singular"):
        pm.dynare.observed(p, data=data.assign(p=data.y))


def test_declared_order_and_analytical_mean(tmp_path):
    p = tmp_path / "square.mod"
    p.write_text(QUADRATIC)
    study = pm.dynare.theoretical(p)
    assert study.requested_order == study.order == 2
    assert set(study.irfs) == {"y_e"}
    np.testing.assert_allclose(study.irfs["y_e"], [.01], atol=1e-12)
    assert study.moments.moments.loc["y", "Mean"] == pytest.approx(.01/.75)
    linear = pm.dynare.theoretical(p, order=1)
    assert linear.requested_order == 2 and linear.order == 1
    out = tmp_path / "response"
    args = ["execute", str(p), "--outdir", str(out), "--order", "1", "--quiet"]
    assert run_cli(args) == 2
    assert run_cli(args + ["--theoretical"]) == 0
    info = json.loads((out / "command_summary.json").read_text())
    assert info["order"] == 1 and info["requested_order"] == 2
    np.testing.assert_allclose(linear.irfs["y_e"], 0, atol=1e-12)
    for bad in (True, 0, 4):
        with pytest.raises(ValueError, match="order"):
            pm.dynare.theoretical(p, order=bad)
    with pytest.raises(ValueError, match="heterogeneous"):
        pm.dynare.theoretical(p, refine_steady_state=True)


@pytest.mark.reference
def test_original_gali_analytical_score():
    folder = os.environ.get("DYNARE_72_EXAMPLES")
    if not folder:
        pytest.skip("Requires the original Dynare 7.2 examples")
    data = _panel().rename(columns={"y": "yhat"})
    study = pm.dynare.observed(Path(folder)/"estimation/gali_2015.mod", data=data)
    _check_score(study, data.yhat, study.theory.irfs["yhat_eps_nu"].iloc[0])
