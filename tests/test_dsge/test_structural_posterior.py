"""Ordered structural posterior, observed forecast diagnostics and continuity checks."""

from dataclasses import replace
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_triangular
from scipy.stats import norm

from puremacro.dsge import OrderedForecastResult, inspect_mod, load_mod, load_sw07_data


ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/dynare_structural_posterior"
MODEL = FIX / "policy.mod"
COLUMNS = ["gdp_growth", "infl", "ffr"]


@pytest.fixture(scope="module")
def panel():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")


@pytest.fixture(scope="module")
def fitted(panel):
    training = panel.iloc[:116].copy()
    assert inspect_mod(MODEL, ordered=True, data=training).exit_code == 0
    model = load_mod(MODEL, command_mode="ordered")
    fit = model.execute_mod_commands(ordered=True, data=training).estimation
    return fit, fit.score_holdout(panel.iloc[116:])


def test_reference_matches_native_posterior_and_checked_inputs(fitted):
    fit, hold = fitted
    ref = json.loads((FIX / "reference.json").read_text())
    for key, file in [
        ("model", MODEL),
        ("data", ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"),
        ("exporter", ROOT / "tools/reference_validation/export_dynare_structural.py"),
    ]:
        assert sha256(file.read_bytes()).hexdigest() == ref[key + "_sha256"]
    assert sha256(MODEL.read_bytes().replace(
        b"estimation(", b"estimation(datafile=historical,"
    )).hexdigest() == ref["program_sha256"]
    assert ref["model_sha256"] in fit.metadata["source_hashes"].values()
    assert ref["sample_first"] == fit.observations.index[0] == "1966Q1"
    assert ref["score_first"] == fit.log_scores.index[0] == "1967Q1"
    assert ref["last"] == fit.log_scores.index[-1] == "1994Q4"
    assert len(fit.log_scores) == 112 and fit.metadata["score_rank"] == 4
    assert fit.metadata["support_distance_sd"] > 3
    assert fit.log_joint == pytest.approx(ref["log_joint"], abs=1e-6)
    assert fit.laplace_log_marginal_likelihood == pytest.approx(
        ref["laplace_log_marginal_likelihood"], abs=2e-4
    )
    native = ref["curvature_order"]
    names = [k.replace("stderr ", "SE_") for k in native]
    np.testing.assert_allclose(
        fit.estimates[names], [ref["estimates"][k] for k in native], atol=5e-5, rtol=0.,
    )
    np.testing.assert_allclose(fit.curvature.loc[names, names], ref["curvature"], rtol=.002)
    assert isinstance(hold, OrderedForecastResult)
    assert hold.metadata["fit_fingerprint"] == fit.metadata["input_fingerprint"]
    assert hold.metadata["last_training_observation"] == "1994Q4"
    assert hold.metadata["first_scored"] == "1995Q1"
    assert hold.metadata["last_scored"] == "2004Q4"
    assert not hold.metadata["refitted"] and not hold.metadata["parameter_uncertainty"]
    assert hold.log_scores.idxmin() == "2000Q2"
    assert hold.log_scores.sum() == pytest.approx(-57.711143, abs=1e-4)


def dense_solution(panel, params):
    # Independent equilibrium, with x_t = (gap, inflation deviation, rate).
    # M x_t = G x_{t-1} + F E_t x_{t+1} + u_t. Iterate from a zero
    # continuation, then solve the unconditional covariance in vector form.
    rho, demand, supply, policy = params
    m = np.array([[1., 0., .1], [-.05, 1., 0.], [-.2*(1-rho), -1.5*(1-rho), 1.]])
    g = np.diag([.6, .7, rho])
    f = np.array([[.25, .1, 0.], [0., .27, 0.], [0., 0., 0.]])
    a = np.zeros((3, 3))
    for _ in range(1000):
        nxt = np.linalg.solve(m - f @ a, g)
        if np.max(abs(nxt - a)) < 1e-14:
            break
        a = nxt
    np.testing.assert_allclose(m @ a, g + f @ a @ a, rtol=0., atol=1e-13)
    assert np.max(abs(np.linalg.eigvals(a))) < 1
    b = np.linalg.solve(m - f @ a, np.diag([demand, supply, policy]))
    p = np.linalg.solve(np.eye(9) - np.kron(a, a), (b @ b.T).ravel()).reshape(3, 3)
    # Build the covariance of the stacked historical vector in date order.
    # Differencing the gap gives observed GDP growth net of its trend.
    n = len(panel)
    lag_cov = [p]
    for _ in range(n):
        lag_cov.append(a @ lag_cov[-1])
    i, j = np.indices((n+1, n+1))
    v = np.stack(lag_cov)[abs(i-j)]
    v = np.where((i < j)[:, :, None, None], v.swapaxes(2, 3), v)
    v = v.transpose(0, 2, 1, 3).reshape(3*n + 3, 3*n + 3)
    difference = np.eye(3*n + 3)[3:]
    difference[np.arange(0, 3*n, 3), np.arange(0, 3*n, 3)] = -1.
    chol = np.linalg.cholesky(difference @ v @ difference.T)
    y = panel[COLUMNS].to_numpy() - [.45, .8, 1.5]
    z = solve_triangular(chol, y.ravel(), lower=True).reshape(n, 3)
    blocks = chol.reshape(n, 3, n, 3)[np.arange(n), :, np.arange(n), :]
    terms = norm.logpdf(z) - np.log(blocks.diagonal(axis1=1, axis2=2))
    return (blocks @ z[..., None])[..., 0], blocks @ blocks.swapaxes(1, 2), terms


def test_log_likelihood_at_identical_native_parameters(panel):
    # Dynare and PureMacro stop at slightly different modes. Evaluate
    # conditional likelihoods at the same vector to remove that discrepancy.
    ref = json.loads((FIX / "reference.json").read_text())
    assert ref["observables"] == COLUMNS
    mode = ref["estimates"]
    params = [mode["persistence"], mode["stderr demand"], mode["stderr supply"], mode["stderr policy"]]
    _, _, parts = dense_solution(panel.iloc[:116], params)
    assert parts[4:].sum() == pytest.approx(ref["log_likelihood"], abs=1e-8)
    declaration = "".join(f"{name},{value:.17g};\n" for name, value in mode.items())
    source = (MODEL.read_text().split("estimated_params;")[0] + "estimated_params;\n"
              + declaration + "end;\n"
              + "estimation(order=1,mode_compute=0,mh_replic=0,cova_compute=0,"
                "first_obs=1,nobs=116,presample=4,lik_init=1,nograph);")
    model = load_mod(source, command_mode="ordered")
    actual = model.execute_mod_commands(ordered=True, data=panel.iloc[:116]).estimation
    assert actual.log_likelihood == pytest.approx(ref["log_likelihood"], abs=1e-8)
    assert ref["log_likelihood"] + ref["log_prior"] == pytest.approx(ref["log_joint"], abs=1e-12)


def test_joint_and_conditional_scores_against_dense_gaussian(panel, fitted):
    fit, hold = fitted
    errors, covariance, parts = dense_solution(panel, fit.estimates)
    for result, dates, scored in [(fit, slice(0, 116), slice(4, 116)),
                                  (hold, slice(116, None), slice(116, None))]:
        pd.testing.assert_frame_equal(result.observations, panel[COLUMNS].iloc[dates])
        np.testing.assert_allclose(result.forecast_errors, errors[dates], atol=1e-9)
        np.testing.assert_allclose(
            result.forecast_covariance, covariance[dates].reshape(-1, 3), atol=1e-9
        )
        expected = errors[dates] / np.sqrt(covariance[dates].diagonal(axis1=1, axis2=2))
        np.testing.assert_allclose(result.standardized_errors, expected, atol=1e-9)
        np.testing.assert_allclose(result.conditional_log_scores(), parts[scored], atol=1e-9)
        np.testing.assert_allclose(result.log_scores, parts[scored].sum(axis=1), atol=1e-9)
        for order in permutations(COLUMNS):
            ranked = result.conditional_log_scores(order)
            assert list(ranked) == list(order)
            first = order[0]
            j = COLUMNS.index(first)
            marginal = norm.logpdf(errors[scored, j], scale=np.sqrt(covariance[scored, j, j]))
            np.testing.assert_allclose(ranked[first], marginal, atol=1e-9)
            np.testing.assert_allclose(ranked.sum(axis=1), result.log_scores, atol=1e-9)


def test_holdout_no_future_leakage_or_mutation(panel, fitted):
    fit, full = fitted
    before = fit.parameters.copy()
    first = fit.score_holdout(panel.iloc[116:117, ::-1])
    part = fit.score_holdout(panel.iloc[116:134, ::-1])
    pd.testing.assert_frame_equal(first.forecasts, full.forecasts.iloc[:1])
    pd.testing.assert_frame_equal(part.forecasts, full.forecasts.iloc[:18])
    pd.testing.assert_series_equal(part.log_scores, full.log_scores.iloc[:18])
    pd.testing.assert_frame_equal(fit.parameters, before)
    assert full.metadata["input_fingerprint"] != part.metadata["input_fingerprint"]


@pytest.mark.parametrize("order", [
    ["infl", "gdp_growth"], ["infl", "infl", "ffr"], ["infl", "ffr", "no_such_series"],
    "ffr", {"gdp_growth", "ffr", "infl"}, ["ffr", ["infl"], "gdp_growth"],
])
def test_chain_rule_rejects_ambiguous_orders(fitted, order):
    with pytest.raises(ValueError, match="order"):
        fitted[1].conditional_log_scores(order)


@pytest.mark.parametrize("transform", [
    lambda p: p.iloc[115:], lambda p: p.iloc[117:], lambda p: p.iloc[:0],
    lambda p: p.iloc[116:].drop("1996Q1"), lambda p: p.iloc[116:].drop(columns="ffr"),
    lambda p: p.iloc[116:][["ffr", "ffr", "gdp_growth", "infl"]],
    lambda p: p.iloc[116:].assign(ffr=np.nan), lambda p: p.iloc[116:].assign(ffr=True),
    lambda p: p.iloc[116:].reset_index(), lambda p: p.iloc[116:].iloc[::-1],
])
def test_rejects_gaps_overlap_or_malformed_holdout(fitted, panel, transform):
    with pytest.raises(ValueError):
        fitted[0].score_holdout(transform(panel))


@pytest.mark.parametrize("date_type", ["quarter", "period", "datetime", "integer"])
def test_holdout_for_fixed_parameters_and_other_calendars(panel, date_type):
    # The single-observable benchmark has an exact AR(1) conditional mean.
    text = (ROOT / "tests/fixtures/dynare_inflation_posterior/inflation.mod").read_text()
    text = text.split("estimated_params;")[0] + """
estimated_params;
    rho,.55;
end;
estimation(order=1,mode_compute=0,cova_compute=0,mh_replic=0,first_obs=41,nobs=76,presample=4);
"""
    obs = panel.copy()
    if date_type == "period":
        obs.index = pd.PeriodIndex(obs.index, freq="Q")
    elif date_type == "datetime":
        obs.index = pd.PeriodIndex(obs.index, freq="Q").to_timestamp()
    elif date_type == "integer":
        obs.index = pd.RangeIndex(1, len(obs) + 1)
    model = load_mod(text, command_mode="ordered")
    fit = model.execute_mod_commands(ordered=True, data=obs.iloc[:116]).estimation
    assert not fit.optimized
    hold = fit.score_holdout(obs.iloc[116:])
    np.testing.assert_allclose(hold.forecasts.infl, .45*.7 + .55*obs.infl.iloc[115:-1])
    np.testing.assert_allclose(hold.forecast_covariance.infl, .16)
    np.testing.assert_allclose(hold.conditional_log_scores().infl, hold.log_scores)
    for invalid in (obs.iloc[115:], obs.iloc[117:], obs.iloc[116:].drop(obs.index[122])):
        with pytest.raises(ValueError):
            fit.score_holdout(invalid)


def test_seven_observable_continuation_matches_archived_dynare_filter(panel):
    # Cross-check calendar continuation at a fixed archived parameter vector.
    # That vector used all 156 quarters, so this is only a numerical check.
    from puremacro.dsge import sw07_likelihood_program

    ref = json.loads((ROOT / "puremacro/dsge/_references/sw07_observed.json").read_text())
    inputs = panel.copy()
    inputs.columns = "dy dc dinve dw labobs pinfobs robs".split()
    solved = load_mod(sw07_likelihood_program(), command_mode="ordered")
    fit = solved.execute_mod_commands(ordered=True, data=inputs.iloc[:116]).estimation
    hold = fit.score_holdout(inputs.iloc[116:])
    native = ref["cases"]["authors"]
    np.testing.assert_allclose(hold.log_scores, native["log_score"][116:], atol=1e-8, rtol=0)
    np.testing.assert_allclose(hold.forecasts, native["predicted"][116:], atol=1e-8, rtol=0)
    expected = np.array(ref["covariance"][116:]).reshape(-1, 7)
    np.testing.assert_allclose(hold.forecast_covariance, expected, atol=1e-8, rtol=0)
    reversed_order = hold.conditional_log_scores(order=inputs.columns[::-1])
    np.testing.assert_allclose(reversed_order.sum(axis=1), hold.log_scores, atol=1e-9)


def test_density_split_rejects_missing_and_reordered_scores(fitted):
    for result in fitted:
        for scores in (result.log_scores.iloc[1:], result.log_scores.iloc[::-1]):
            with pytest.raises(ValueError, match="every scored observation"):
                replace(result, log_scores=scores).conditional_log_scores()


def test_density_split_checks_both_covariance_triangles(fitted):
    for result in fitted:
        cov = result.forecast_covariance.copy()
        cov.iloc[0, 1] = cov.iloc[0, 0]
        with pytest.raises(ValueError, match="symmetric"):
            replace(result, forecast_covariance=cov).conditional_log_scores()
        cov.iloc[0, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            replace(result, forecast_covariance=cov).conditional_log_scores()


@pytest.mark.parametrize("length", [1, 2])
def test_short_training_retains_calendar_inferred_from_earlier_dates(panel, length):
    times = pd.PeriodIndex(panel.index, freq="Q").to_timestamp()
    observed = panel.set_axis(pd.DatetimeIndex(list(times)))
    assert observed.index.freq is None
    text = MODEL.read_text().split("estimated_params;")[0] + (
        "estimated_params; persistence,.8; end; "
        "estimation(order=1,mode_compute=0,cova_compute=0,mh_replic=0,"
        f"first_obs={117-length},nobs={length},presample=0);"
    )
    model = load_mod(text, command_mode="ordered")
    fit = model.execute_mod_commands(ordered=True, data=observed.iloc[:116]).estimation
    hold = fit.score_holdout(observed.iloc[116:])
    assert hold.log_scores.index.equals(times[116:])
    with pytest.raises(ValueError, match="continue the training index"):
        fit.score_holdout(observed.iloc[117:])
    assert observed.index.freq is None
