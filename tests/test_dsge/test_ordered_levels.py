"""Level linearization and score-slice checks on the authors' actual US data."""
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import ModCompatibilityError, ModExecutionError, inspect_mod, load_mod, load_sw07_data


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
SOURCE = FIXTURES / "dynare_inflation_levels/gross.mod"
TEXT = SOURCE.read_text()
AFFINE = (FIXTURES / "dynare_inflation_ml/inflation.mod").read_text()
POSTERIOR = (FIXTURES / "dynare_inflation_posterior/inflation.mod").read_text()
FIXED = TEXT.replace("mode_compute=5", "mode_compute=0")


@pytest.fixture(scope="module")
def data():
    observed = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    return observed.assign(gross=np.exp(observed.infl / 100))


def run(source, frame):
    model = load_mod(source, command_mode="ordered")
    return model.execute_mod_commands(ordered=True, data=frame).estimation


@pytest.fixture(scope="module")
def fit(data):
    assert pm.dynare.inspect(SOURCE, data=data).exit_code == 0
    return pm.dynare(SOURCE, data=data).estimation


def test_unchanged_nonlinear_file_matches_independent_dynare_fit(fit):
    ref = json.loads(SOURCE.with_name("reference.json").read_text())
    for field, path in (
        ("model", SOURCE),
        ("exporter", ROOT / "tools/reference_validation/export_dynare_levels.py"),
        ("data", ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"),
    ):
        assert ref[field + "_sha256"] == sha256(path.read_bytes()).hexdigest()
    info = fit.metadata
    assert ref["model_sha256"] in info["source_hashes"].values()
    assert info["first_observation"] == ref["sample_first"]
    assert info["first_scored"] == ref["score_first"]
    assert info["last_observation"] == ref["last"]
    assert info["linearization"] == "first-order levels"
    assert info["observation_units"] == "model units"
    assert info["options"]["silent_optimizer"] is True
    assert info["optimizer_sweeps"] > 0 and info["projected_gradient"] < 1e-5
    assert info["linearization_point"]["gross"] == pytest.approx(fit.estimates.mu, abs=1e-12)
    assert info["steady_state_residual"] < 1e-12
    assert abs(fit.log_likelihood - ref["log_likelihood"]) < 1.1e-6
    expected = ref["estimates"]
    np.testing.assert_allclose(
        fit.estimates, [expected["rho"], expected["mu"], expected["stderr innovation"]],
        rtol=0, atol=1e-5,
    )


def test_conditional_mle_and_each_forecast_in_levels(fit, data):
    # At first order G_t - mu = rho * (G_{t-1} - mu) + mu * innovation_t.
    # Conditioning on the presample gives an independent OLS benchmark.
    gross = data.gross.iloc[40:140].to_numpy()
    design = np.column_stack((np.ones(98), gross[1:-1]))
    intercept, rho = np.linalg.lstsq(design, gross[2:], rcond=None)[0]
    mu = intercept / (1 - rho)
    error = gross[2:] - design @ [intercept, rho]
    sd = np.sqrt(np.mean(error**2))
    scores = -.5 * (np.log(2 * np.pi * sd**2) + (error / sd)**2)
    np.testing.assert_allclose(fit.observations.gross, gross, rtol=0, atol=0)
    np.testing.assert_allclose(fit.estimates, [rho, mu, sd/mu], rtol=0, atol=4e-7)
    assert abs(fit.log_likelihood - scores.sum()) < 1e-9
    np.testing.assert_allclose(fit.log_scores, scores, rtol=0, atol=8e-6)
    np.testing.assert_allclose(fit.forecasts.gross[2:], design @ [intercept, rho], rtol=0, atol=1e-8)
    future = fit.score_holdout(data.iloc[140:])
    np.testing.assert_allclose(
        future.forecasts.gross, intercept + rho * data.gross.iloc[139:-1], rtol=0, atol=1e-8,
    )
    assert fit.metadata["score_rank"] == 3


@pytest.mark.parametrize("steady", ["steady_state_model;\n    gross=mu;", "initval;\n    gross=1.01;"])
def test_state_and_loading_follow_the_candidate_with_and_without_analytical_steady_state(steady, data):
    source = FIXED.replace("steady_state_model;\n    gross=mu;", steady).replace(
        "silent_optimizer", "smoother,filtered_vars,forecast=3")
    model = load_mod(source, command_mode="ordered")
    assert model.steady_state.gross == pytest.approx(1.01)
    fit = model.execute_mod_commands(data=data, ordered=True).estimation
    mu, rho, sd = 1.006, .5, .003
    y = data.gross.iloc[40:140].to_numpy()
    assert fit.forecasts.gross.iloc[0] == pytest.approx(mu, abs=1e-12)
    np.testing.assert_allclose(fit.filtered_variables.gross, mu + rho * (y - mu), atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        fit.forecast_std.gross, mu * sd * np.sqrt([1., 1.25, 1.3125]), atol=1e-12, rtol=0,
    )
    np.testing.assert_allclose(
        fit.smoothed_shocks.innovation.iloc[1:],
        (y[1:] - mu - rho * (y[:-1] - mu)) / mu, atol=1e-12, rtol=0,
    )
    assert model.steady_state.gross == pytest.approx(1.01)
    assert model._params["rho"] == .6


def test_mode_selection_is_visible_in_effective_options(fit, data):
    text = TEXT.replace("mode_compute=5,", "")
    report = inspect_mod(text, ordered=True, data=data)
    assert report.exit_code == 0
    assert "mode_compute" not in report.statements[-1].options
    assert report.statements[-1].effective_options["mode_compute"] == 5
    result = run(text, data)
    np.testing.assert_allclose(result.estimates, fit.estimates, atol=1e-12, rtol=0)
    for replacement in ("", "mh_replic=20,"):
        assert inspect_mod(text.replace("mh_replic=0,", replacement), ordered=True, data=data).exit_code


def test_no_implicit_log_or_positivity_constraint_on_levels(data):
    # Structural growth in percentage units includes genuinely negative observations.
    source = AFFINE.replace("model(linear)", "model").replace("infl", "gdp_growth")
    source = source.replace("mode_compute=8", "mode_compute=0")
    fit = run(source, data)
    y = data.gdp_growth.iloc[40:].to_numpy()
    assert np.min(y) < 0
    np.testing.assert_allclose(fit.observations.gdp_growth, y)
    np.testing.assert_allclose(fit.forecasts.gdp_growth[1:], .7 + .55*(y[:-1]-.7))


def test_silent_optimizer_controls_only_progress(data, caplog):
    logger = "puremacro.dsge._ordered_estimation"
    src = AFFINE.replace("rho,.55,-.96,.96;", "").replace("mu,.7,-1,3;", "")
    with caplog.at_level(logging.INFO, logger=logger):
        trace = run(src, data)
        assert any("mode_compute=8" in r.message for r in caplog.records)
        caplog.clear()
        silent = run(src.replace("estimation(", "estimation(silent_optimizer,"), data)
        assert not [r for r in caplog.records if r.name == logger]
    assert trace.log_likelihood == silent.log_likelihood
    assert trace.evaluations == silent.evaluations


def test_csminwel_slices_respect_bounds(data):
    src = AFFINE.replace("rho,.55,-.96,.96;", "").replace("mu,.7,-1,3;", "")
    src = src.replace("stderr e,.4,.05,2;", "stderr e,.6,.5,2;")
    fit = run(src.replace("mode_compute=8", "mode_compute=5,mode_check"), data)
    assert fit.estimates.SE_e == pytest.approx(.5, abs=1e-12)
    assert fit.parameters.at["SE_e", "at_bound"]
    assert fit.mode_check.at_estimate.sum() == 1


def test_posterior_mode_has_separate_curvature(data):
    src = POSTERIOR.replace("mode_compute=8", "mode_compute=5,silent_optimizer")
    fit = run(src.replace("cova_compute=1,", ""), data)
    ref = json.loads((FIXTURES / "dynare_inflation_posterior/reference.json").read_text())
    assert fit.metadata["options"]["cova_compute"] == 1
    assert fit.metadata["optimizer_sweeps"] > 0
    assert abs(fit.log_joint - ref["log_joint"]) < 1e-6
    assert abs(fit.laplace_log_marginal_likelihood - ref["laplace_log_marginal_likelihood"]) < .0001
    names = ["SE_e" if key == "stderr e" else key for key in ref["curvature_order"]]
    np.testing.assert_allclose(fit.curvature.loc[names, names], ref["curvature"], rtol=.001)


@pytest.mark.parametrize("flag", ["silent_optimizer=1", "silent_optimizer=0", "silent_optimizer=true",
                                  "silent_optimizer,silent_optimizer", "silent_optimiser"])
def test_only_declared_optimizer_flags_are_accepted(flag):
    with pytest.raises(ModCompatibilityError):
        load_mod(TEXT.replace("silent_optimizer", flag), command_mode="ordered")


def test_recover_from_an_infeasible_trial_but_keep_a_verified_mode(fit, data):
    # A trial beyond the unit circle must not be scored using a stale rule.
    source = TEXT.replace("rho,.5,-.95,.95;", "rho,.5,-1.2,1.2;")
    wider = run(source, data)
    assert wider.metadata["optimizer_rejections"] > 0
    assert abs(wider.log_likelihood - fit.log_likelihood) < 1e-9
    np.testing.assert_allclose(wider.estimates, fit.estimates, rtol=0, atol=4e-7)


def test_unresolvable_direction_cannot_masquerade_as_convergence(data):
    source = TEXT.replace("rho,.5,-.95,.95;", "rho,.5,.5,.5000000001;")
    with pytest.raises(ModExecutionError, match="below numerical resolution"):
        run(source, data)


def test_invalid_initial_candidate_remains_a_hard_error(data):
    bad = FIXED.replace("rho,.5,-.95,.95;", "rho,1.01,.8,1.2;")
    with pytest.raises(ModExecutionError):
        run(bad, data)
