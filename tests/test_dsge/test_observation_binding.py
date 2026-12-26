"""Observed-data workflow with real US inflation and the declared quarterly dates."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import puremacro as pm
from puremacro.dsge import load_sw07_data
from puremacro.dsge.cli import run_cli

UNITS = {"infl": "100 times quarterly log price change"}
FIXED = (Path(__file__).parents[1] / "fixtures/dynare_inflation_ml/inflation.mod").read_text().replace(
    "mode_compute=8", "mode_compute=0,datafile='historical'"
)
STUDY = """var infl; varexo e;
parameters rho average; rho=.55; average=.7;
model(linear);
#persistence=rho^2;
infl=(1-rho)*average+rho*infl(-1)+e;
end;
shocks; var e; stderr .4; end;
stoch_simul(order=1,periods=100,irf=0);
datatomfile('historical',{'infl'});
varobs infl;
hh=figure('Name','US inflation');
estimation(datafile='historical', nobs=1, mode_compute=0);
estimation(datafile='historical',first_obs=41,nobs=100,presample=2,mode_compute=0);
"""


@pytest.fixture
def panel():
    y = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")[["infl"]].copy()
    y.index = pd.PeriodIndex(y.index, freq="Q")
    return y


def bound(panel):
    return pm.dynare.bind("historical", panel, units=UNITS)


def test_input_binding_enters_fingerprint_and_keeps_snapshot(tmp_path, panel):
    path = tmp_path / "ordered.mod"
    path.write_text(FIXED)
    binding = bound(panel)
    plain = pm.dynare(path, data=panel)
    inspected = pm.dynare.inspect(path, data=binding)
    assert inspected.exit_code == 0
    assert inspected.source_hashes["observations:historical"] == binding.sha256
    other = pm.dynare.bind("historical", panel, units={"infl": "quarterly log percentage"})
    assert other.sha256 != binding.sha256
    panel.iloc[41, 0] += 1.
    fit = pm.dynare(path, data=binding)
    assert fit.estimation.metadata["binding"] == binding.metadata
    assert binding.sha256 in fit.estimation.metadata["source_hashes"].values()
    pd.testing.assert_series_equal(fit.estimation.log_scores, plain.estimation.log_scores)
    assert fit.invocations[0].input_fingerprint != plain.invocations[0].input_fingerprint
    assert binding.metadata["first"] == "1966Q1" and binding.metadata["last"] == "2004Q4"
    assert not (tmp_path / "historical.mat").exists()


def test_name_mismatch_cannot_fall_back_to_disk(tmp_path, panel):
    path = tmp_path / "ordered.mod"
    path.write_text(FIXED)
    panel.to_csv(tmp_path / "historical.csv")
    b = pm.dynare.bind("another", panel, units=UNITS)
    assert pm.dynare.inspect(path, data=b).exit_code != 0
    with pytest.raises(ValueError, match="datafile"):
        pm.dynare(path, data=b)
    with pytest.raises(ValueError, match="varobs"):
        pm.dynare(path, data=pm.dynare.bind("historical", panel.rename(columns={"infl":"x"}),
                                           units={"x": "percent"}))


def test_bound_inputs_require_dates_units_and_finite_observations(panel):
    for data in (panel.reset_index(drop=True), panel.drop(panel.index[1]), panel.iloc[::-1],
                 panel * np.nan, pd.concat([panel, panel], axis=1)):
        with pytest.raises(ValueError):
            bound(data)
    for units in ({}, {"infl": ""}, {"infl": None}, {**UNITS, "x":"more"}):
        with pytest.raises(ValueError, match="units"):
            pm.dynare.bind("historical", panel, units=units)


def test_separate_stationary_windows_and_prior(tmp_path, panel):
    p = tmp_path / "long.mod"
    p.write_text(STUDY)
    report = pm.dynare.inspect(p)
    assert report.exit_code != 0
    with pytest.raises(ValueError):
        pm.dynare(p, data=bound(panel))
    scores = pm.dynare.observed_windows(p, data=bound(panel), system_priors={"persistence": (.3,.2)})
    assert list(scores.windows.nobs) == [1, 100]
    assert list(scores.windows.scored) == [1, 98]
    assert scores.contributions[1].index.equals(panel.index[42:140])
    assert scores.contributions[0].iloc[0] == pytest.approx(
        norm.logpdf(panel.infl.iloc[0], .7, .4/np.sqrt(1-.55**2)))
    expected = norm.logpdf(panel.infl.iloc[42:140], .45*.7 + .55*panel.infl.iloc[41:139], .4)
    np.testing.assert_allclose(scores.contributions[1], expected, atol=1e-12, rtol=0)
    assert scores.restrictions.loc["persistence","log_density"] == pytest.approx(
        norm.logpdf(.55**2,.3,.2))
    assert any("datatomfile" in line for line in scores.omissions)
    assert not (tmp_path / "historical.mat").exists()
    assert all(np.isclose(score.sum(), ll) for score, ll in zip(scores.contributions, scores.windows.loglik))
    override = pm.dynare.observed_windows(p, data=bound(panel), params={"rho": .4},
                                         system_priors={"persistence":(.3,.2)})
    assert override.restrictions.loc["persistence","value"] == pytest.approx(.16)
    assert override.calibration["rho"] == .4
    assert override.windows.loglik.iloc[1] != scores.windows.loglik.iloc[1]


@pytest.mark.parametrize("before,after", [
    ("nobs=100", "nobs=200"), ("first_obs=41", "first_obs=0"), ("presample=2", "presample=100"),
    ("nobs=1,", "nobs=1.5,"), ("nobs=1,", "loglinear,nobs=1,"),
    ("varobs infl;", "varobs infl; rho=.02;"), ("historical", "unknown"),
    ("nobs=1,", "nobs=2a,"), ("first_obs=41", "first_obs=2000Q1"),
    ("nobs=1,", "nobs=1,last_obs=0,"),
    ("hh=figure", "plot(infl), options_.first_obs=4; hh=figure"),
    ("hh=figure", "plot(infl), set_param_value('rho',.8); hh=figure"),
    ("hh=figure", "plot(set_param_value('rho',.8)); hh=figure"),
    ("hh=figure", "options_.first_obs=3; hh=figure"),
    ("hh=figure", "M_.params(1)=.8; hh=figure"),
    ("hh=figure", "set_param_value('rho',.8); hh=figure"),
    ("hh=figure", "observation_trends; infl(.1); end; hh=figure"),
    ("varobs infl;", ""), ("varobs infl;", "varobs infl; varobs infl;"),
])
def test_window_must_be_unambiguous(tmp_path, panel, before, after):
    p = tmp_path / "study.mod"
    p.write_text(STUDY.replace(before, after))
    with pytest.raises(ValueError):
        pm.dynare.observed_windows(p, data=bound(panel))


@pytest.mark.parametrize("prior", [{"infl": (.1,.5)}, {"persistence": (.1,0)},
                                    {"persistence": (np.inf,.1)}, {"persistence": (.1,)}])
def test_prior_rejects_variables_and_invalid_scales(tmp_path, panel, prior):
    p = tmp_path / "study.mod"
    p.write_text(STUDY)
    with pytest.raises(ValueError):
        pm.dynare.observed_windows(p, data=bound(panel), system_priors=prior)


def test_command_line_window_provenance(tmp_path, panel):
    p = tmp_path / "study.mod"
    p.write_text(STUDY)
    panel.to_csv(tmp_path / "data.csv")
    out = tmp_path / "out"
    args = ["execute", str(p), "--data", str(tmp_path/"data.csv"), "--outdir", str(out),
            "--units", "infl=percent", "--system-prior", "persistence=.3,.2", "--quiet"]
    assert run_cli(args) == 2
    assert run_cli(args + ["--observed-windows", "historical"]) == 0
    summary = json.loads((out / "command_summary.json").read_text())
    assert summary["status"] == "calibration" and len(summary["binding"]["sha256"]) == 64
    assert len(pd.read_csv(out / "loglik.csv")) == 99
    assert pd.read_csv(out / "system_priors.csv").local.iloc[0] == "persistence"
    assert pd.read_csv(out / "windows.csv").nobs.tolist() == [1,100]
    assert run_cli(args + ["--observed-windows", "historical", "--units", "infl=other"]) != 0


def test_windows_retain_sample_positions_but_restart_filters(tmp_path, panel):
    p = tmp_path / "windows.mod"
    p.write_text(STUDY.replace("nobs=1,", "first_obs=3,nobs=5,presample=1,")
                 .replace("first_obs=41,nobs=100,presample=2", "nobs=4"))
    result = pm.dynare.observed_windows(p, data=bound(panel))
    assert result.contributions[0].index.equals(panel.index[3:7])
    pd.testing.assert_series_equal(result.contributions[1], result.contributions[0].iloc[:3])
