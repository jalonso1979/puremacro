"""Log-linear inference on Smets–Wouters historical observations."""
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data
from puremacro.dsge.cli import run_cli


SOURCE = """
var gross;
varexo innovation;
parameters rho mu;
rho=.6;
mu=1.01;
model;
    gross = mu^(1-rho)*gross(-1)^rho*exp(innovation);
end;
steady_state_model;
    gross = mu;
end;
shocks;
    var innovation; stderr .004;
end;
varobs gross;
estimated_params;
    rho,.5,-.95,.95;
    mu,1.006,1.002,1.015;
    stderr innovation,.003,.0001,.01;
end;
estimation(order=1,loglinear,mode_compute=0,first_obs=41,nobs=100,presample=2,
           filtered_vars,smoother,forecast=3,nograph);
"""


def panel():
    observed = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    return (observed[["infl"]] / 100).rename(columns={"infl": "gross"})


def estimate(text, data):
    loaded = load_mod(text, command_mode="ordered")
    return loaded.execute_mod_commands(ordered=True, data=data).estimation


def test_nonlinear_logged_estimation_and_holdout_agree_with_ar1():
    logs = panel()
    levels = np.exp(logs)
    logged = SOURCE.replace("loglinear", "loglinear,logdata")
    fit = estimate(SOURCE, levels)
    already = estimate(logged, logs)
    y = logs.gross.iloc[40:140].to_numpy()
    expected = np.log(1.006) * .5 + .5*y
    np.testing.assert_allclose(fit.observations.gross, y, atol=1e-15)
    np.testing.assert_allclose(fit.smoothed_variables.gross, y, atol=1e-13)
    np.testing.assert_allclose(fit.forecasts.gross[1:], expected[:-1], atol=1e-13)
    np.testing.assert_allclose(fit.filtered_variables.gross, expected, atol=1e-13)
    np.testing.assert_allclose(fit.smoothed_shocks.innovation[1:], y[1:]-expected[:-1], atol=1e-13)
    np.testing.assert_allclose(fit.forecast_mean.gross,
                               np.log(1.006)+.5**np.arange(1, 4)*(y[-1]-np.log(1.006)))
    np.testing.assert_allclose(fit.forecast_std.gross, .003*np.sqrt([1., 1.25, 1.3125]))
    errors = (y[2:] - expected[1:-1])/.003
    manual = -.5*(np.log(2*np.pi*.003**2) + errors**2)
    np.testing.assert_allclose(fit.log_scores, manual, atol=1e-10)
    np.testing.assert_allclose(already.log_scores, manual, atol=1e-10)
    h1 = fit.score_holdout(levels.iloc[140:])
    h2 = already.score_holdout(logs.iloc[140:])
    np.testing.assert_allclose(h1.log_scores, h2.log_scores, atol=1e-10)
    assert h1.forecasts.gross.iloc[0] == pytest.approx(expected[-1])
    bad = levels.iloc[140:].copy()
    bad.iloc[0, 0] = 0
    with pytest.raises(ValueError, match="positive observations"):
        fit.score_holdout(bad)


def test_nonlinear_logdata_observed_us_growth_accepts_negative_logs():
    growth = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    growth = (growth[["gdp_growth"]] / 100).rename(columns={"gdp_growth": "gross"})
    assert growth.gross.iloc[40:140].min() < 0
    assert inspect_mod(SOURCE, ordered=True, data=growth).exit_code
    logged = SOURCE.replace("loglinear", "loglinear,logdata")
    assert inspect_mod(logged, ordered=True, data=growth).exit_code == 0
    np.testing.assert_allclose(estimate(logged, growth).log_scores,
                               estimate(SOURCE, np.exp(growth)).log_scores, atol=1e-10)


@pytest.mark.parametrize("option", ["logdata", "loglinear=1", "loglinear,logdata=1",
                                    "loglinear,mode_check", "loglinear,mode_check=1"])
def test_ambiguous_flags_fail_inspection(option):
    text = SOURCE.replace("loglinear", option)
    assert inspect_mod(text, ordered=True, data=np.exp(panel())).exit_code


def test_invalid_unobserved_loglinear_steady_state():
    text = SOURCE.replace("var gross;", "var gross net;").replace(
        "    gross = mu^", "    net = gross-2; gross = mu^").replace(
        "gross = mu;", "gross = mu; net = gross-2;")
    with pytest.raises((ValueError, RuntimeError), match="positive finite steady states"):
        estimate(text, np.exp(panel()))


def test_mode_check_sections_match_recomputed_likelihood(tmp_path):
    path = tmp_path/"growth.mod"
    path.write_text(SOURCE.replace("mode_compute=0", "mode_compute=8,mode_check"))
    observations = np.exp(panel())
    fit = pm.dynare(path, data=observations).estimation
    curves = fit.mode_check
    assert set(curves.index.get_level_values(0)) == set(fit.estimates.index)
    means = curves.loc[curves.at_estimate]
    np.testing.assert_allclose(means.log_likelihood, fit.log_likelihood)
    assert len(means) == 3
    nearby = curves.loc["rho"].iloc[8]
    verified = SOURCE.replace("rho,.5,", f"rho,{nearby.name},").replace(
        "mu,1.006,", f"mu,{fit.estimates.mu},").replace(
        "innovation,.003,", f"innovation,{fit.estimates.SE_innovation},")
    assert nearby.log_likelihood == pytest.approx(estimate(verified, observations).log_likelihood)
    observations.to_csv(tmp_path/"levels.csv", index_label="date")
    path.write_text(path.read_text().replace("estimation(", "estimation(datafile=levels,"))
    assert run_cli(["execute", str(path), "--data-root", str(tmp_path),
                    "--outdir", str(tmp_path/"fit"), "--quiet"]) == 0
    assert (tmp_path/"fit"/"invocation_0_mode_check.csv").is_file()


def test_infinite_variance_prior_finite_density():
    from puremacro.dsge._estimated_params import parse_estimated_params

    declaration = "estimated_params; stderr x, inv_gamma_pdf, .03, Inf; end;"
    spec = next(iter(parse_estimated_params(declaration, shocks=["x"], params=[])))
    with pytest.raises(ValueError, match="explicit Inf"):
        parse_estimated_params(declaration.replace("Inf", "1e999"), shocks=["x"])
    assert np.isinf(spec.prior.std)
    assert spec.prior.nu == 2
    s = 2*.03**2/np.pi
    assert spec.prior.s == pytest.approx(s)
    x = .02
    assert spec.prior.logpdf(x) == pytest.approx(np.log(s) - 3*np.log(x) - s/(2*x*x))


def test_observed_posterior_beta_boundary_and_infinite_prior_scale():
    data = panel().rename(columns={"gross": "infl"}) * 100.
    source = (Path(__file__).parents[1] / "fixtures/dynare_inflation_posterior/inflation.mod").read_text()
    source = source.replace("beta_pdf,.60,.15", "beta_pdf,.129,.223").replace(
        "inv_gamma_pdf,.30,.15", "inv_gamma_pdf,.30,Inf").replace(
        "mode_compute=8,mh_replic=0", "mode_compute=4,mh_replic=12,mode_check")
    with pytest.warns(UserWarning, match="boundary pole"):
        fit = estimate(source, data)
    assert fit.summary().startswith("Local posterior mode")
    assert fit.posterior_draws.shape == (12, 3)
    assert fit.metadata["curvature_step_scale"] == "pilot local sd"
    assert fit.metadata["curvature_relative_change"] < .001
    assert np.isinf(fit.parameters.loc["SE_e", "prior_sd"])
    assert np.isfinite(fit.parameters.loc["SE_e", "local_sd"])
    assert fit.laplace_log_marginal_likelihood is None
    assert fit.metadata["boundary_poles"] == {"rho": [0]}
    assert fit.convergence["status"] == "withheld"
    assert any("Unbounded beta prior for rho" in reason for reason in fit.convergence["reasons"])
    sections = fit.mode_check
    np.testing.assert_allclose(sections.log_joint[sections.at_estimate], fit.log_joint)
    assert "support boundary" in set(sections.status)
    assert sections.log_joint[sections.status != "ok"].isna().all()
