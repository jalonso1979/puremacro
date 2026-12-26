"""Historical observations only. Independent references come from Dynare."""
from hashlib import sha256
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import sw07_benchmark as sw
from puremacro.dsge.sw07_data import load_sw07_data


@pytest.fixture(scope="module", params=("authors", "fred"))
def result(request):
    return sw.benchmark_sw07(request.param)


def test_observed_history_matches_dynare(result):
    raw = load_sw07_data(result.dataset, first_obs="1966Q1", last_obs="2004Q4")
    pd.testing.assert_frame_equal(raw, result.observations)
    assert result.passed, result.summary()
    assert result.checks["count"].to_dict() == {
        "predicted": 1092, "log_score": 156, "disturbances": 1092,
        "contributions": 8736, "reconstruction": 1092, "covariance": 7644,
    }
    assert result.metadata["dynare"] == "7.2"
    assert result.metadata["measurement_variance"] == 0
    assert "PASS" in result.summary()
    expected = {"authors": -822.747809359907, "fred": -807.476645789417}
    assert result.log_likelihood == pytest.approx(expected[result.dataset], abs=1e-8)
    assert result.log_scores.idxmin() == "1980Q4"
    for series, frame in result.components.items():
        np.testing.assert_array_equal(frame["actual"], raw[series])
        total = frame[[*sw.SHOCK_NAMES, "steady_state", "initial_condition"]].sum(axis=1)
        np.testing.assert_allclose(total, raw[series], atol=1e-8, rtol=0)
        np.testing.assert_allclose(frame["steady_state"], result.forecasts[series].iloc[0],
                                   atol=1e-10, rtol=0)


def test_fixed_mode_forecasts_are_one_sided(result):
    # Keep the 1980Q4 target but remove all later observations.
    raw, _, mode, _, _ = sw._inputs(result.dataset)
    cutoff = "1980Q4"
    forecasts, scores, cov = sw._forecasts(raw.loc[:cutoff], mode)
    np.testing.assert_allclose(forecasts, result.forecasts.loc[:cutoff], atol=1e-10, rtol=0)
    np.testing.assert_allclose(scores, result.log_scores.loc[:cutoff], atol=1e-10, rtol=0)
    np.testing.assert_allclose(cov.reshape(-1, 7), result.forecast_covariance.loc[:cutoff],
                               atol=1e-10, rtol=0)
    expected = {"authors": 1.447165, "fred": 1.460198}
    assert result.forecast_errors.at[cutoff, "ffr"] == pytest.approx(
        expected[result.dataset], abs=1e-6,
    )


def test_archived_dynare_program_is_reproducible():
    path = Path(__file__).resolve().parents[1] / "tools/reference_validation/export_sw07_observed.py"
    script = run_path(str(path))
    raw, source, mode, _, meta = sw._inputs("authors")
    assert sha256(path.read_bytes()).hexdigest() == meta["exporter_sha256"]
    assert sha256(script["_program"](source, mode)).hexdigest() == meta["program_sha256"]
    assert tuple(script["OBS"].values()) == tuple(raw.columns)
    assert script["SHOCKS"] == sw.SHOCK_NAMES
    assert script["DATES"] == list(raw.index)


def test_incompatible_observed_panel_is_detected(result):
    other = "fred" if result.dataset == "authors" else "authors"
    _, _, _, case, _ = sw._inputs(other)
    cov = result.forecast_covariance.to_numpy().reshape(156, 7, 7)
    checks = sw._checks(
        case, result.forecasts.to_numpy(), result.log_scores.to_numpy(), cov,
        result.smoothed_shocks, result.components, 1e-8,
    )
    assert checks.index[checks["passed"]].tolist() == ["covariance", "reconstruction"]
    assert checks.at["predicted", "quarter"] in result.observations.index
    assert checks.at["predicted", "series"] in result.observations.columns
    # A missing post-sample adjustment would create a misaligned comparison.
    case["predicted"] = case["predicted"][1:]
    with pytest.raises(ValueError, match="predicted reference"):
        sw._checks(case, result.forecasts.to_numpy(), result.log_scores.to_numpy(), cov,
                   result.smoothed_shocks, result.components, 1e-8)


@pytest.mark.parametrize("atol", [False, np.bool_(True), "1", -1, np.nan, np.inf])
def test_bad_tolerance(atol):
    with pytest.raises(ValueError, match="atol"):
        sw.benchmark_sw07(atol=atol)


def test_unknown_panel():
    with pytest.raises(ValueError, match="authors"):
        sw.benchmark_sw07("unavailable")


def test_forecast_covariances_and_joint_density(result):
    cov = result.forecast_covariance
    assert cov.index.names == ["quarter", "observable"]
    assert cov.loc["1980Q4"].index.tolist() == result.observations.columns.tolist()
    matrices = cov.to_numpy().reshape(-1, 7, 7)
    np.testing.assert_allclose(matrices, matrices.transpose(0, 2, 1), atol=1e-12)
    assert np.linalg.eigvalsh(matrices).min() > 0
    assert np.sqrt(cov.loc["1966Q1"].at["ffr", "ffr"]) == pytest.approx(.6212913253)
    assert np.sqrt(cov.loc["1980Q4"].at["ffr", "ffr"]) == pytest.approx(.2365920908)
    if result.dataset == "authors":
        assert result.standardized_errors.at["1980Q4", "ffr"] == pytest.approx(6.11671, abs=1e-5)
    from scipy.stats import multivariate_normal

    log_scores = [multivariate_normal.logpdf(e, cov=f) for e, f in
                  zip(result.forecast_errors.to_numpy(), matrices)]
    np.testing.assert_allclose(log_scores, result.log_scores, atol=1e-9, rtol=0)
