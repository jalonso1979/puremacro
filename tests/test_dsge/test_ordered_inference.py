"""Inference on observed inflation, with an independent Dynare 7.2 export."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
from scipy.linalg import toeplitz
from scipy.special import ndtri

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data
from puremacro.dsge.cli import run_cli

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "puremacro/dsge/_references/price_signal.mod"
SOURCE = MODEL.read_text()
REFERENCE = ROOT / "tests/fixtures/dynare_price_signal.json"
POSTERIOR = (ROOT / "tests/fixtures/dynare_inflation_posterior/inflation.mod").read_text()
ML = (ROOT / "tests/fixtures/dynare_inflation_ml/inflation.mod").read_text()


@pytest.fixture(scope="module")
def data():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")


def fit(program, observed):
    model = load_mod(program, command_mode="ordered")
    return model.execute_mod_commands(ordered=True, data=observed).estimation


def test_every_dynare_period_and_forecast_band(tmp_path, data):
    ref = json.loads(REFERENCE.read_text())
    for key, path in (
        ("model", MODEL),
        ("data", ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"),
        ("exporter", ROOT / "tools/reference_validation/export_dynare_price_signal.py"),
    ):
        assert ref[key + "_sha256"] == sha256(path.read_bytes()).hexdigest()
    source = tmp_path / MODEL.name
    source.write_bytes(MODEL.read_bytes())
    path = tmp_path / "historical.mat"
    savemat(path, {"infl": data.infl.to_numpy()}, oned_as="column")
    report = inspect_mod(source, ordered=True, data=tmp_path)
    assert report.exit_code == 0
    assert report.source_hashes[str(path.resolve())] == sha256(path.read_bytes()).hexdigest()
    run = pm.load(source).run(data=tmp_path)
    full = run.estimation
    selected = run.invocations[-1].selected_result
    assert list(full.observations.index[[0, -1]]) == [41, 156]
    assert list(full.log_scores.index[[0, -1]]) == [45, 156]
    assert list(selected.forecast_mean.index) == list(range(1, 9))
    assert full.metadata["path_parameters"] == "initial values"
    assert full.metadata["source_hashes"] == report.source_hashes
    for name in ("filtered_variables", "updated_variables", "smoothed_variables",
                 "smoothed_shocks", "smoothed_measurement_errors"):
        result = getattr(full, name)
        assert set(result.columns) == set(ref[name])
        assert result.index.equals(full.observations.index)
        expected = pd.DataFrame(ref[name])[result.columns]
        np.testing.assert_allclose(result, expected, atol=2e-12, rtol=0)
    for table in (selected.filtered_variables, selected.smoothed_variables, selected.updated_variables,
                  selected.forecast_mean, selected.forecast_std):
        assert list(table.columns) == ["gap", "infl"]
    assert list(full.forecast_mean) == ["trend_infl", "infl", "gap"]
    assert list(selected.forecast_std_me) == ["infl"]
    z = ndtri(.5 + .5 * ref["probability"])
    mean = selected.forecast_mean
    np.testing.assert_allclose(mean, pd.DataFrame(ref["forecast"]["Mean"]), atol=2e-12, rtol=0)
    for suffix, std in (("", selected.forecast_std), ("_ME", selected.forecast_std_me)):
        for bound, sign in (("HPDinf", -1), ("HPDsup", 1)):
            expected = pd.DataFrame(ref["forecast"][bound + suffix])
            np.testing.assert_allclose(mean[std.columns] + sign * z * std, expected, atol=2e-12, rtol=0)


def test_conditioning_sets_and_historical_information(data):
    model = pm.load(MODEL)
    out = model.run(data=data).estimation
    window = data.infl.iloc[40:]
    # Independent batch Gaussian conditioning, without Kalman recursions.
    latent = .3**2 / (1 - .8**2) * toeplitz(.8 ** np.arange(len(window)))
    measured = latent + .2**2 * np.eye(len(window))
    weights = np.linalg.solve(measured, window - .7)
    np.testing.assert_allclose(out.smoothed_variables.infl, .7 + latent @ weights, atol=1e-12)
    np.testing.assert_allclose(out.smoothed_measurement_errors.infl, .2**2 * weights, atol=1e-12)
    shock_exposure = .3**2 * np.triu(toeplitz(.8 ** np.arange(len(window))))
    np.testing.assert_allclose(out.smoothed_shocks.e, shock_exposure @ weights, atol=1e-12)
    np.testing.assert_allclose(out.filtered_variables.infl.iloc[:-1], out.forecasts.infl.iloc[1:])
    assert out.forecast_mean.infl.iloc[0] == pytest.approx(out.filtered_variables.infl.iloc[-1])
    short = fit(SOURCE.replace("nobs=116", "nobs=100"), data)
    np.testing.assert_allclose(short.updated_variables, out.updated_variables.iloc[:100])
    np.testing.assert_allclose(short.filtered_variables, out.filtered_variables.iloc[:100])
    assert not np.allclose(short.smoothed_variables, out.smoothed_variables.iloc[:100])
    holdout = short.score_holdout(data.iloc[140:])
    assert holdout.forecasts.infl.iloc[0] == pytest.approx(short.forecast_mean.infl.iloc[0])
    # Dynare bands hold the terminal state fixed. Holdout scoring integrates its uncertainty.
    assert short.forecast_std.infl.iloc[0] == pytest.approx(.3)
    assert short.forecast_std_me.infl.iloc[0] == pytest.approx(np.hypot(.2, .3))
    assert holdout.forecast_covariance.iloc[0, 0] > short.forecast_std_me.infl.iloc[0]**2


@pytest.mark.parametrize(("source", "kind"), [(ML, "maximum likelihood"),
                                               (POSTERIOR, "posterior mode"),
                                               (POSTERIOR.replace("mh_replic=0", "mh_replic=18"),
                                                "retained draws")])
def test_fitted_paths_use_correct_parameters_and_mixture_variance(source, kind, data):
    program = source.replace("nograph);", "nograph,smoother,filtered_vars,forecast=5) infl;")
    out = fit(program, data)
    assert out.metadata["path_parameters"] == kind
    assert out.smoothed_measurement_errors.empty and out.forecast_std_me.empty
    draws = (out.posterior_draws if kind == "retained draws" else out.estimates.to_frame().T)
    assert out.metadata["path_draws"] == (18 if kind == "retained draws" else 0)
    rho = draws.rho.to_numpy()[:, None]
    mu = draws.mu.to_numpy()[:, None]
    sigma = draws.SE_e.to_numpy()[:, None]
    y = out.observations.infl.to_numpy()
    predicted = (1-rho)*mu + rho*y
    np.testing.assert_allclose(out.filtered_variables.infl, predicted.mean(axis=0))
    np.testing.assert_allclose(out.updated_variables.infl, y)
    np.testing.assert_allclose(out.smoothed_variables.infl, y)
    np.testing.assert_allclose(out.smoothed_shocks.e.iloc[1:], (y[1:] - predicted[:, :-1]).mean(axis=0))
    horizon = np.arange(1, 6)
    means = mu + (y[-1] - mu) * rho**horizon
    variances = sigma**2 * (1 - rho**(2*horizon)) / (1 - rho**2)
    np.testing.assert_allclose(out.forecast_mean.infl, means.mean(axis=0))
    np.testing.assert_allclose(out.forecast_std.infl**2, variances.mean(axis=0) + means.var(axis=0))


def test_csv_and_selected_cli_paths(tmp_path, data):
    source = tmp_path / MODEL.name
    source.write_bytes(MODEL.read_bytes())
    csv = tmp_path / "historical.csv"
    data[["infl"]].to_csv(csv, index_label="date")
    model = pm.load(source)
    out = model.run(data=tmp_path).estimation
    folder = tmp_path / "out"
    assert run_cli(["execute", str(source), "--data-root", str(tmp_path),
                    "--outdir", str(folder), "--quiet"]) == 0
    for key in ("updated_variables", "filtered_variables", "smoothed_variables",
                "smoothed_shocks", "smoothed_measurement_errors",
                "forecast_mean", "forecast_std", "forecast_std_me"):
        table = pd.read_csv(folder / f"invocation_0_{key}.csv", index_col=0)
        assert "trend_infl" not in table
        np.testing.assert_allclose(table, getattr(out, key)[table.columns], atol=1e-12)
    assert out.metadata["first_observation"] == "1976Q1"
    assert out.metadata["last_observation"] == "2004Q4"


def test_must_choose_datafile_explicitly_when_ambiguous(tmp_path, data):
    source = tmp_path / MODEL.name
    source.write_bytes(MODEL.read_bytes())
    csv = tmp_path / "historical.csv"
    mat = tmp_path / "historical.mat"
    data[["infl"]].to_csv(csv, index_label="date")
    savemat(mat, {"infl": data.infl.to_numpy()}, oned_as="row")
    assert inspect_mod(source, ordered=True, data=tmp_path).exit_code
    with pytest.raises(ValueError, match="one file"):
        pm.load(source).run(data=tmp_path)
    # A caller-supplied frame always takes precedence over relative files.
    direct = pm.load(source).run(data=data).estimation
    source.write_text(SOURCE.replace("datafile=historical", "datafile='historical.mat'"))
    loaded = load_mod(source, command_mode="ordered").execute_mod_commands(
        ordered=True, data=tmp_path
    ).estimation
    np.testing.assert_allclose(loaded.forecasts, direct.forecasts)
    assert str(mat.resolve()) in loaded.metadata["source_hashes"]
    assert str(csv.resolve()) not in loaded.metadata["source_hashes"]


@pytest.mark.parametrize("contents", ["wrong", "matrix", "cell", "complex", "symlink", "truncated"])
def test_reject_unsupported_mats_and_escaped_paths(tmp_path, data, contents):
    folder = tmp_path / "models"
    folder.mkdir()
    source = folder / MODEL.name
    source.write_bytes(MODEL.read_bytes())
    mat = folder / "historical.mat"
    if contents == "symlink":
        target = tmp_path / "observed.mat"
        savemat(target, {"infl": data.infl.to_numpy()})
        mat.symlink_to(target)
    elif contents == "truncated":
        mat.write_bytes(b"MAT")
    else:
        obs = data.infl.to_numpy()
        values = {"wrong": {"ffr": data.ffr.to_numpy()}, "matrix": {"infl": obs.reshape(2, -1)},
                  "cell": {"infl": obs.astype(object)}, "complex": {"infl": obs.astype(complex)}}
        savemat(mat, values[contents])
    report = inspect_mod(source, ordered=True, data=folder)
    assert report.exit_code and any(i.code == "DATA_SCHEMA" for i in report.issues)
    with pytest.raises(ValueError):
        pm.load(source).run(data=folder)


@pytest.mark.parametrize("replacement", [
    "forecast=-2", "forecast=2.5", "forecast", "forecast=100001", "forecast=H",
    "forecast=8,smoother=0", "forecast=8,filtered_vars=1", "forecast=8,var_list=gap",
])
def test_reject_ambiguous_or_unimplemented_requests(data, replacement):
    assert inspect_mod(SOURCE.replace("forecast=8", replacement), ordered=True, data=data).exit_code
