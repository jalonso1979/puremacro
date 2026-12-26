"""Ordered likelihood checks using only the authors' observed U.S. series."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scipy.stats import multivariate_normal

from puremacro.dsge import ModCompatibilityError, ModExecutionError, inspect_mod, load_mod
from puremacro.dsge._ordered_estimation import OrderedLikelihoodResult, sw07_likelihood_program
from puremacro.dsge.sw07_data import load_sw07_data

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/dynare_inflation_ml"
SOURCE = FIXTURE / "inflation.mod"
TEXT = SOURCE.read_text()
FIXED = TEXT.replace("mode_compute=8", "mode_compute=0")


@pytest.fixture(scope="module")
def data():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")


def run(text, data):
    return load_mod(text, command_mode="ordered").execute_mod_commands(ordered=True, data=data)


def test_fit_agrees_with_exact_conditional_ml_and_dynare(data):
    before = data.copy()
    assert inspect_mod(SOURCE, ordered=True, data=data).exit_code == 0
    model = load_mod(SOURCE, command_mode="ordered")
    assert model.mod_commands[-1]["command"] == "estimation"
    out = model.execute_mod_commands(ordered=True, data=data)
    fit = out.estimation
    assert isinstance(fit, OrderedLikelihoodResult)
    assert out["estimation"] is out.invocations[-1].result
    assert fit.optimized and fit.log_likelihood > fit.initial_log_likelihood
    assert not fit.parameters.at_bound.any()
    assert fit.metadata["input_fingerprint"] == out.invocations[-1].input_fingerprint
    assert fit.metadata["options"]["presample"] == 4
    assert fit.metadata["options"]["nobs"] == 116
    assert fit.metadata["first_observation"] == "1976Q1"
    assert fit.metadata["first_scored"] == "1977Q1"
    assert fit.log_scores.index.equals(data.index[44:])
    assert fit.observations.index.equals(data.index[40:])
    assert model._params["mu"] == .7 and model._params["rho"] == .55
    pd.testing.assert_frame_equal(before, data)
    assert "112 scored" in fit.summary() and "estimation" in out.summary()

    # Four conditioning quarters make the Gaussian AR(1) MLE ordinary least
    # squares with intercept. The variance divisor is the number of scored rows.
    y = data.infl.to_numpy()[40:]
    x = np.column_stack((np.ones(len(y) - 4), y[3:-1]))
    beta = np.linalg.lstsq(x, y[4:], rcond=None)[0]
    residual = y[4:] - x @ beta
    se = np.sqrt(np.mean(residual ** 2))
    np.testing.assert_allclose(
        fit.estimates, [beta[1], beta[0] / (1 - beta[1]), se], atol=5e-7, rtol=0,
    )
    scores = -.5 * (np.log(2 * np.pi * se**2) + (residual / se)**2)
    np.testing.assert_allclose(fit.log_scores, scores, atol=2e-6, rtol=0)
    assert fit.log_likelihood == pytest.approx(scores.sum(), abs=1e-9)

    ref = json.loads((FIXTURE / "reference.json").read_text())
    assert ref["model_sha256"] == sha256(SOURCE.read_bytes()).hexdigest()
    assert ref["model_sha256"] in fit.metadata["source_hashes"].values()
    for field, path in [
        ("data_sha256", "puremacro/dsge/_sw07_usmodel_data.csv"),
        ("exporter_sha256", "tools/reference_validation/export_dynare_inflation.py"),
    ]:
        assert ref[field] == sha256((ROOT / path).read_bytes()).hexdigest()
    assert fit.log_likelihood == pytest.approx(ref["log_likelihood"], abs=1e-6)
    for key, value in ref["estimates"].items():
        assert fit.estimates["SE_e" if key == "stderr e" else key] == pytest.approx(
            value, abs=3e-5
        )


def test_stationary_prior_and_measurement_variance(data):
    # Direct joint Gaussian density with an independent measurement error.
    text = FIXED.replace("presample=4", "presample=0").replace(
        "stderr e,.4,.05,2;", "stderr e,.4,.05,2; stderr infl,.2;"
    )
    x = data.copy()
    x.index = pd.PeriodIndex(x.index, freq="Q")
    result = run(text, x).estimation
    y = x.infl.to_numpy()[40:]
    cov = toeplitz(.4**2 / (1 - .55**2) * .55**np.arange(len(y))) + .2**2 * np.eye(len(y))
    assert result.log_likelihood == pytest.approx(
        multivariate_normal.logpdf(y, mean=np.full(len(y), .7), cov=cov), abs=1e-8
    )
    assert result.forecasts.infl.iloc[0] == pytest.approx(.7)
    assert result.estimates["ME_infl"] == .2
    assert not result.optimized and result.log_likelihood == result.initial_log_likelihood
    assert result.forecasts.index.equals(x.index[40:])


def test_single_scale_fit_at_binding_bound(data):
    text = TEXT.replace("rho,.55,-.96,.96;", "").replace("mu,.7,-1,3;", "")
    text = text.replace("stderr e,.4,.05,2;", "stderr e,.6,.5,2;")
    result = run(text, data).estimation
    assert result.estimates["SE_e"] == pytest.approx(.5, abs=1e-12)
    assert result.parameters.at["SE_e", "at_bound"]


def test_smoothing_then_likelihood_preserves_order_and_inherits_window(data):
    source = FIXED.replace("first_obs=41,nobs=116,", "").replace(
        "estimation(", "calib_smoother(first_obs=41,nobs=116); estimation("
    )
    out = run(source, data)
    assert out.commands_executed == ("calib_smoother", "estimation")
    assert out.invocations[-1].effective_options["first_obs"] == 41
    assert "first_obs" not in out.invocations[-1].explicit_options
    assert out.estimation.log_likelihood == pytest.approx(-40.684191340668676, abs=1e-8)
    assert out.estimation.log_scores.index[0] == "1977Q1"


def test_sw07_ordered_scores_against_original_dynare_benchmark(data):
    program = sw07_likelihood_program().replace(
        "estimation(", "estimation(smoother,filtered_vars,forecast=12,"
    )
    renamed = data.copy()
    renamed.columns = "dy dc dinve dw labobs pinfobs robs".split()
    fit = run(program, renamed).estimation
    frozen = json.loads(
        (ROOT / "puremacro/dsge/_references/sw07_observed.json").read_text()
    )
    reference = frozen["cases"]["authors"]
    assert len(fit.estimates) == 36 and not fit.optimized
    np.testing.assert_allclose(fit.log_scores, reference["log_score"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.forecasts, reference["predicted"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        fit.filtered_variables[renamed.columns].iloc[:-1], reference["predicted"][1:],
        atol=1e-8, rtol=0,
    )
    np.testing.assert_allclose(
        fit.smoothed_shocks[frozen["shocks"]], reference["disturbances"], atol=1e-8, rtol=0,
    )
    np.testing.assert_allclose(fit.smoothed_variables[renamed.columns], renamed, atol=1e-8, rtol=0)


@pytest.mark.parametrize("old,new", [
    ("rho,.55,-.96,.96;", "rho,.55,-.96,.96,beta_pdf,.5,.2;"),
    ("rho,.55,-.96,.96;", "rho,.55;"),
    ("rho,.55,-.96,.96;", "rho,.55,-.96,.96; rho,.4,-.8,.8;"),
    ("rho,.55,-.96,.96;", "rho,.99,-.96,.96;"),
    ("stderr e,.4,.05,2;", "stderr e,.4,0,2;"),
    ("varobs infl;", ""),
    ("varobs infl;", "varobs infl; varobs infl;"),
    ("varobs infl;", "shocks; var e; stderr .3; end; varobs infl;"),
    ("order=1", "order=2"), ("mode_compute=8,mh_replic=0,", ""), ("mode_compute=8", "mode_compute=6"),
    ("mh_replic=0", "mh_replic=500"),
    ("presample=4", "presample=116"), ("presample=4", "presample=.5"),
    ("presample=4", "smoother=0"),
    ("presample=4", "var_list=infl"),
    ("presample=4", "datafile='external.xls'"), ("nograph);", "nograph) infl;"),
    ("estimation(", "estimated_params_init; rho,.2; end; estimation("),
    ("stderr .4;", "stderr rho;"),
])
def test_unsupported_program_fails_before_solving(data, old, new):
    assert old in TEXT
    source = TEXT.replace(old, new)
    assert inspect_mod(source, ordered=True, data=data).exit_code
    with pytest.raises(ModCompatibilityError):
        load_mod(source, command_mode="ordered")


def test_sample_preflight_and_ordered_route(data):
    src = FIXED.replace("estimation(", "calib_smoother; estimation(")
    model = load_mod(src, command_mode="ordered")
    with pytest.raises(ValueError, match="ordered=True"):
        model.execute_mod_commands(data=data)
    with pytest.raises(ModCompatibilityError):
        model.execute_mod_commands(ordered=True)
    with pytest.raises(ValueError, match="sigma"):
        model.execute_mod_commands(ordered=True, data=data, sigma=.4)
    for panel in (
        data.drop(columns="infl"), data.iloc[::-1], data.iloc[:-1],
        data.drop(index="1981Q2"), pd.concat([data, data.iloc[-1:]]),
        data.assign(infl=data.infl.mask(data.index == "1977Q1")),
    ):
        with pytest.raises(ValueError):
            model.execute_mod_commands(ordered=True, data=panel)
    gap = data.drop(index="1981Q2")
    missing_date = FIXED.replace("nobs=116,", "")
    assert any("missing period" in i.reason for i in inspect_mod(
        missing_date, ordered=True, data=gap,
    ).issues)


def test_stationarity_failure_retains_prior_results(data):
    src = FIXED.replace("rho,.55,-.96,.96;", "rho,1.001;").replace(
        "estimation(", "calib_smoother; estimation("
    )
    with pytest.raises(ModExecutionError) as exc:
        run(src, data)
    out = exc.value.results
    assert out.commands_executed == ("calib_smoother",)
    assert out.estimation is None
    assert out.invocations[-1].status == "failed"
    assert out.invocations[-1].command == "estimation"


def test_provenance_covers_selected_dates_and_values(data):
    model = load_mod(FIXED, command_mode="ordered")
    authors = model.execute_mod_commands(ordered=True, data=data).estimation
    fred = model.execute_mod_commands(ordered=True, data=load_sw07_data("fred")).estimation
    just_infl = model.execute_mod_commands(ordered=True, data=data[["infl"]]).estimation
    assert authors.metadata["input_fingerprint"] != fred.metadata["input_fingerprint"]
    assert authors.metadata["input_fingerprint"] == just_infl.metadata["input_fingerprint"]
    assert authors.log_likelihood != fred.log_likelihood
    dated = data[["infl"]].copy()
    dated.index = pd.PeriodIndex(data.index, freq="Q")
    quarterly = model.execute_mod_commands(ordered=True, data=dated).estimation
    assert authors.metadata["input_fingerprint"] != quarterly.metadata["input_fingerprint"]
    assert authors.log_likelihood == quarterly.log_likelihood


@pytest.mark.parametrize("index", ["lower", "upper", "dash", "start", "end", "period", "int"])
def test_calendar_prefix_and_sample_gaps(data, index):
    frame = data[["infl"]].copy()
    dates = pd.PeriodIndex(frame.index, freq="Q")
    frame.index = {
        "lower": data.index.str.lower(), "upper": data.index,
        "dash": data.index.str.replace("Q", "-Q", regex=False),
        "start": dates.to_timestamp(), "end": dates.to_timestamp(how="end").normalize(),
        "period": dates, "int": pd.RangeIndex(len(frame)),
    }[index]
    src = FIXED.replace("nobs=116,", "")
    assert inspect_mod(src, ordered=True, data=frame).exit_code == 0
    for pos in (9, 40, 63):
        gap = frame.drop(frame.index[pos])
        issues = inspect_mod(src, ordered=True, data=gap).issues
        assert any("missing period" in issue.reason for issue in issues)


def test_dates_after_the_requested_window_are_not_used(data):
    src = FIXED.replace("nobs=116", "nobs=60")
    unchanged = run(src, data).estimation
    later_gap = run(src, data.drop(index="2001Q1")).estimation
    assert unchanged.metadata["input_fingerprint"] == later_gap.metadata["input_fingerprint"]
    assert unchanged.log_likelihood == later_gap.log_likelihood


@pytest.mark.parametrize("scale", ["0", "-.4", "unavailable_scale", "infl", "missing + 1"])
def test_reject_invalid_fixed_standard_deviation_before_squaring(data, scale):
    source = FIXED.replace("stderr e,.4,.05,2;", "").replace("stderr .4;", f"stderr {scale};")
    report = inspect_mod(source, ordered=True, data=data)
    assert any(issue.code == "ESTIMATION_UNSUPPORTED" for issue in report.issues)
    with pytest.raises(ModCompatibilityError):
        load_mod(source, command_mode="ordered")


def test_computed_negative_scale_cannot_be_hidden_by_squaring(data):
    source = FIXED.replace("stderr e,.4,.05,2;", "").replace("stderr .4;", "stderr .1-.5;")
    with pytest.raises(ModExecutionError, match="strictly positive"):
        run(source, data)


@pytest.mark.parametrize("change", [
    "#rho=.1;", "#mu=.3;", "#e=.2;", "#k=.5; #k=.6;",
])
def test_no_model_local_shadows(data, change):
    text = FIXED.replace("model(linear);", f"model(linear); {change}")
    with pytest.raises(ModCompatibilityError):
        run(text, data)


@pytest.mark.parametrize("block", ["initval", "steady_state_model"])
def test_initial_and_steady_state_blocks_cannot_override_parameters(data, block):
    text = FIXED.replace("shocks;", f"{block}; rho=.1; infl=mu; end; shocks;")
    with pytest.raises(ModCompatibilityError, match="cannot assign parameters"):
        run(text, data)


@pytest.mark.parametrize("term", [
    "infl(-1)^2", "infl(-1)*infl", "infl(-1)*e", "1/infl(-1)", "exp(infl(-1))",
    "lagged*lagged", "exp(lagged)", "e^2",
])
def test_linear_declaration_requires_affine_equations(data, term):
    text = FIXED.replace("rho*infl(-1)", f"rho*({term})")
    text = text.replace("model(linear);", "model(linear); #prior=infl(-1); #lagged=prior;")
    with pytest.raises(ModCompatibilityError, match="affine"):
        run(text, data)


@pytest.mark.parametrize("equation", ["infl", "infl(-1)"])
def test_unregularized_covariance_is_required_on_every_date(data, equation):
    # Two genuine series and two independent shocks. The second shock loads
    # only on an unobserved variable. The second observable is redundant
    # immediately, or becomes redundant after one exact observation.
    source = (
        FIXED.replace("var infl;", "var infl ffr latent;")
        .replace("varexo e;", "varexo e innovation;")
        .replace("model(linear);", f"model(linear); latent=innovation; ffr={equation};")
        .replace("var e; stderr .4;", "var e; stderr .4; var innovation; stderr .1;")
        .replace("varobs infl;", "varobs infl ffr;")
    )
    with pytest.raises(ModExecutionError, match="forecast covariance") as failed:
        run(source, data)
    assert failed.value.results.estimation is None


def test_estimated_parameter_aliases_are_flagged(data):
    text = (
        TEXT.replace("parameters rho mu;", "parameters rho mu delta; delta=.1;")
        .replace("infl=(1-rho)*mu + rho*infl(-1)", "#s=rho+delta; infl=(1-s)*mu+s*infl(-1)")
        .replace("rho,.55,-.96,.96;", "rho,.55,.4,.65; delta,.1,.01,.3;")
        .replace("mu,.7,-1,3;", "").replace("stderr e,.4,.05,2;", "")
    )
    with pytest.warns(UserWarning, match="parameter aliases"):
        result = run(text, data).estimation
    assert result.optimized and result.metadata["score_rank"] == 1
    assert result.metadata["identification"] == "untested"
    assert "Identification untested" in result.summary()


def test_stage2_lik_init2_and_prefilter1_supported(data):
    diffuse_src = FIXED.replace("lik_init=1", "lik_init=2")
    assert inspect_mod(diffuse_src, ordered=True, data=data).exit_code == 0
    diffuse_fit = run(diffuse_src, data).estimation
    assert np.isfinite(diffuse_fit.log_likelihood)
    assert diffuse_fit.metadata["options"]["lik_init"] == 2

    prefilter_src = FIXED.replace("presample=4", "presample=4,prefilter=1")
    assert inspect_mod(prefilter_src, ordered=True, data=data).exit_code == 0
    prefilter_fit = run(prefilter_src, data).estimation
    assert np.isfinite(prefilter_fit.log_likelihood)
    assert prefilter_fit.metadata["options"]["prefilter"] == 1

    post_smoother_src = FIXED.replace("nograph);", "nograph); calib_smoother;")
    assert inspect_mod(post_smoother_src, ordered=True, data=data).exit_code == 0
    post_smoother_out = run(post_smoother_src, data)
    assert post_smoother_out.commands_executed == ("estimation", "calib_smoother")

    seq_est_src = FIXED.replace("nograph);", "nograph); estimation(mode_compute=0,mh_replic=0,cova_compute=0,first_obs=41,nobs=116,presample=4,lik_init=1,nograph);")
    assert inspect_mod(seq_est_src, ordered=True, data=data).exit_code == 0
    seq_est_out = run(seq_est_src, data)
    assert seq_est_out.commands_executed == ("estimation", "estimation")
    assert len(seq_est_out.estimation.step_results) == 2
