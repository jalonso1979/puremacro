"""Observed fiscal responses, source order, sidecars and posterior diagnostics."""
from __future__ import annotations

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import beta

import puremacro as pm
from puremacro.dsge.cli import run_cli


# Y and var_Y, first four quarters from Dynare 7.2's
# examples/estimation/rbc_irf_matching_data.csv. The model is a smaller
# teaching specification so its posterior can be checked independently.
OBS = """Y,var_Y
0.208070478344545,0.0027602236508546
0.166450236530301,0.00679133276154495
0.230433660500946,0.00952654639548326
0.215252336067127,0.0113464752654877
"""
SOURCE = """
var y;
varexo e;
parameters a;
a=.5;
model(linear); y=a*y(-1)+e; end;
shocks; var e; stderr 1; end;
steady;
varobs y;
estimated_params; a, .3, 0, 1; end;
yy=[.230433660500946,.215252336067127];
ww=[105,88];
matched_irfs;
var y; varexo e; periods 2 3:4; values .166450236530301, (yy); weights 147, (ww);
end;
method_of_moments(mom_method=irf_matching, mode_compute=5, additional_optimizer_steps=[4]);
estimated_params(overwrite); a, .6, 0, 1, beta_pdf, .5, .20; end;
obs=importdata('responses.csv');
yy=obs.data(2:4,1);
ww=1./obs.data(2:4,2);
matched_irfs(overwrite);
var y; varexo e; periods 2:4; values (yy); weights (ww);
end;
method_of_moments(mom_method=irf_matching, mh_replic=12, mh_nblocks=2,
                  posterior_sampling_method='slice', plot_priors=1);
target=@(col) 5.*(obs.data(2:4,col));
precision=@(col) 1./(obs.data(2:4,col));
matched_irfs(overwrite);
var y; varexo e; periods 2:4; values (target(1)); weights (precision(2));
end;
method_of_moments(mom_method=irf_matching, irf_matching_file=transform, mh_replic=0);
"""
HELPER = """function [modelIrf, error_indicator] = transform(modelIrf, M_, options_mom_, ys_)
error_indicator = 0;
out = find(ismember(M_.endo_names,'y'));
shock = find(ismember(M_.exo_names,'e'));
modelIrf(:,out,shock) = 5.*modelIrf(:,out,shock);
end
"""


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "studies.mod"
    path.write_text(SOURCE)
    (tmp_path / "responses.csv").write_text(OBS)
    (tmp_path / "transform.m").write_text(HELPER)
    return path


def test_ordered_matching_from_observed_file(model, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected host process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert pm.dynare.inspect(model).compatibility()["status"] == "input required"
    report = pm.dynare.inspect(model, data=model.parent)
    assert report.exit_code == 0
    for path in model.parent.iterdir():
        assert report.source_hashes[str(path.resolve())] == hashlib.sha256(path.read_bytes()).hexdigest()
    study = pm.dynare(model, data=model.parent)
    inv = [i for i in study.invocations if i.command == "method_of_moments"]
    assert len({i.input_fingerprint for i in inv}) == 3
    assert all(i.result.source_hashes == report.source_hashes for i in inv)
    assert inv[1].effective_options["mode_compute"] == 0
    first, second, third = [i.result for i in inv]
    assert first.estimate_type == "minimum distance"
    assert second.estimate_type == "posterior mean"
    assert third.estimate_type == "posterior mode"
    assert first.initial_parameters.a == .3
    assert second.initial_parameters.a == third.initial_parameters.a == .6
    assert len(first.optimizers) == 2 and len(third.optimizers) == 1
    assert first.log_prior is None and first.posterior_draws.empty
    assert third.posterior_draws.empty and third.prior_densities.empty
    assert study.method_of_moments.parameters.equals(third.parameters)
    np.testing.assert_array_equal(first.targets.weight, [147, 105, 88])
    raw = pd.read_csv(model.parent / "responses.csv").iloc[1:]
    np.testing.assert_allclose(first.targets.empirical, raw.Y)
    for fitted, factor in [(second, 1.), (third, 5.)]:
        np.testing.assert_allclose(fitted.targets.empirical, factor * raw.Y)
        np.testing.assert_allclose(fitted.targets.weight, 1 / raw.var_Y)
        np.testing.assert_allclose(fitted.targets.model,
                                   factor * fitted.parameters.a ** np.arange(1, 4))

    # Beta(.5, .20) in mean/sd form is Beta(2.625, 2.625).
    def joint(a):
        error = 5 * (a ** np.arange(1, 4) - raw.Y.to_numpy())
        return beta.logpdf(a, 2.625, 2.625) - .5 * np.sum(
            np.log(2 * np.pi * raw.var_Y) + error**2 / raw.var_Y)

    mode = minimize_scalar(lambda a: -joint(a), method="bounded", bounds=(0., 1.),
                           options={"xatol": 1e-11})
    assert third.parameters.a == pytest.approx(mode.x, abs=2e-6)
    assert third.log_posterior == pytest.approx(joint(third.parameters.a), abs=1e-8)
    assert second.posterior_draws.shape == (12, 1)
    assert second.posterior_draws.a.between(0., 1., inclusive="neither").all()
    assert second.parameters.a == pytest.approx(second.posterior_draws.a.mean())
    assert second.chain_diagnostics.retained.tolist() == [6, 6]
    assert second.posterior_summary.loc["a", "sd"] > 0.
    assert second.prior_densities.loc[.5, "a"] == pytest.approx(beta.pdf(.5, 2.625, 2.625))


def test_slice_seed_and_cli_exports(model, tmp_path):
    model.write_text("set_dynare_seed(123);\n" + SOURCE)
    fit = pm.dynare(model, data=tmp_path).invocations[2].result
    out = tmp_path / "out"
    assert run_cli(["execute", str(model), "--data-root", str(tmp_path),
                    "--outdir", str(out), "--quiet"]) == 0
    np.testing.assert_allclose(pd.read_csv(out / "invocation_2_posterior_draws.csv").a,
                               fit.posterior_draws.a)
    assert (out / "invocation_2_prior_densities.csv").exists()
    payload = json.loads((out / "command_summary.json").read_text())
    entry = next(row for row in payload["irf_matching"] if row["invocation"] == 2)
    assert entry["identification"] == fit.identification
    assert entry["convergence"]["status"] == "withheld"
    assert entry["convergence"] == fit.convergence
    assert (out / "invocation_3_targets.csv").exists()
    model.write_text("set_dynare_seed(124);\n" + SOURCE)
    assert not pm.dynare(model, data=tmp_path).invocations[2].result.posterior_draws.equals(
        fit.posterior_draws)


@pytest.mark.parametrize("change,replacement", [
    ("yy=[", "yy=system('unreviewed'); yy=["),
    ("'responses.csv'", "'../responses.csv'"),
    ("1./obs", "1/obs"),
    ("(yy); weights 147", "(log(-1)); weights 147"),
    ("(target(1))", "(target(1.5))"),
    ("(target(1))", "(target(0))"),
    ("2:4,1", "2:3,1"),
    ("(target(1))", "(target(3))"),
    ("5.*(obs.data(2:4,col))", "5.*(obs.data(3:5,col))"),
    ("mh_nblocks=2", "mh_nblocks=0"),
    ("'slice'", "'rwmh'"),
    ("beta_pdf", "gamma_pdf"),
    ("beta_pdf, .5, .20", "beta_pdf, .5, .40"),
    ("steps=[4]", "steps=[4+1]"),
    ("estimated_params(overwrite)", "estimated_params"),
    ("matched_irfs(overwrite)", "matched_irfs"),
    ("irf_matching_file=transform", "irf_matching_file='../transform'"),
    ("estimated_params(overwrite)", "a=.3; estimated_params(overwrite)"),
])
def test_unsupported_constructs_fail_before_first_solve(change, replacement, model, monkeypatch):
    from puremacro.dsge.model import NonlinearModel

    def forbidden(*args, **kwargs):
        pytest.fail("solved before validating all studies")
    monkeypatch.setattr(NonlinearModel, "solve", forbidden)
    monkeypatch.setattr(NonlinearModel, "steady", forbidden)
    assert change in SOURCE
    model.write_text(SOURCE.replace(change, replacement))
    assert pm.dynare.inspect(model, data=model.parent).exit_code
    with pytest.raises(ValueError):
        pm.dynare(model, data=model.parent)


@pytest.mark.parametrize("bad", [
    "error_indicator=1;", "system('ignored');", "modelIrf(:,out,shock)=5.*modelIrf(:,shock,out);",
    "out = find(ismember(M_.endo_names,'y'));",
])
def test_unrecognized_transform_body_is_never_ignored(model, bad):
    model.with_name("transform.m").write_text(HELPER.replace("\nend", "\n" + bad + "\nend"))
    assert "IRF_MATCHING_INPUT" in pm.dynare.inspect(model, data=model.parent).compatibility()["findings"]
    with pytest.raises(ValueError):
        pm.dynare(model, data=model.parent)


def test_data_root_csv_and_snapshot_checks(model, tmp_path):
    data = tmp_path / "responses.csv"
    root = tmp_path / "other"
    root.mkdir()
    with pytest.raises(ValueError, match="directory"):
        pm.dynare(model, data=root)
    with pytest.raises(ValueError, match="DATA_REQUIRED"):
        pm.dynare(model)
    snapshot = pm.load(model)
    data.write_text(OBS.replace("0.00679133276154495", "0"))
    with pytest.raises(ValueError, match="zero divisor"):
        snapshot.run(data=tmp_path)
    data.write_text(OBS.replace("0.00679133276154495", "NaN"))
    with pytest.raises(ValueError, match="finite numeric"):
        snapshot.run(data=tmp_path)
    data.write_text(OBS)
    model.with_name("transform.m").write_text(HELPER.replace("5.*", "3.*"))
    with pytest.raises(ValueError, match="changed"):
        snapshot.run(data=tmp_path)


def _two_roots(model, *, asymmetric=False, other_prior=".5"):
    """Use the same observed SVAR targets with an AR(2) test specification."""
    intro = SOURCE.split("estimated_params;")[0].replace("parameters a;", "parameters a b; b=.2;")
    equation = "(a+b)*y(-1)-a*b*y(-2)+e"
    if asymmetric:
        equation += "+.01*a*e"
    intro = intro.replace("a*y(-1)+e", equation)
    sample = "obs=importdata" + SOURCE.split("obs=importdata")[1].split("target=@")[0]
    model.write_text(intro + f"""
estimated_params;
    a, .65, 0, 1, beta_pdf, .5, .20;
    b, .15, 0, 1, beta_pdf, {other_prior}, .20;
end;
""" + sample.replace("matched_irfs(overwrite)", "matched_irfs"))
    return pm.dynare(model, data=model.parent).method_of_moments


def test_label_exchange_has_separate_invariant_diagnostics(model, monkeypatch):
    from puremacro.dsge import _irf_matching as matching

    fit = _two_roots(model)
    assert fit.jacobian_rank == 2
    assert fit.identification["global_identification"] == "label_ambiguity"
    pair, = fit.identification["exchangeable_pairs"]
    assert pair["parameters"] == ["a", "b"] and pair["same_prior"]
    assert pair["maximum_swap_error"] < 1e-12
    roots = fit.posterior_draws
    assert pair["symmetry_averaged_mean_per_label"] == pytest.approx(roots.to_numpy().mean())
    assert fit.invariant_draws.index.equals(roots.index)
    np.testing.assert_array_equal(fit.invariant_draws["sum"], roots.a + roots.b)
    np.testing.assert_array_equal(fit.invariant_draws["negative_product"], -roots.a * roots.b)
    assert fit.convergence["status"] == fit.invariant_convergence["status"] == "withheld"
    assert fit.invariant_convergence["retained"] == len(roots) == 12
    assert "Exchangeable" in fit.summary()
    assert "withheld" in fit.summary()
    assert all(0 <= s <= 1 for s in fit.chain_diagnostics.first_larger_share)
    assert all(0 <= m < 6 for m in fit.chain_diagnostics.label_changes)

    # Relabel one complete observed-data chain. Response predictions at
    # ordered means and all invariant diagnostics must stay the same.
    original = matching._slice_chains

    def switched(*args):
        result = original(*args)
        draws = result["posterior_draws"]
        draws.loc[1, :] = draws.loc[1, ["b", "a"]].to_numpy(copy=True)
        return result

    monkeypatch.setattr(matching, "_slice_chains", switched)
    other = _two_roots(model)
    pd.testing.assert_frame_equal(fit.invariant_draws, other.invariant_draws)
    pd.testing.assert_frame_equal(fit.invariant_summary, other.invariant_summary)
    assert fit.invariant_convergence == other.invariant_convergence
    assert not fit.posterior_draws.equals(other.posterior_draws)
    assert not np.isclose(fit.objective, other.objective)
    assert fit.identification["ordered_mean_sse"] == other.identification["ordered_mean_sse"]
    np.testing.assert_array_equal(fit.targets.model_at_ordered_means, other.targets.model_at_ordered_means)


def test_exchange_requires_symmetric_equations_and_same_prior_for_label_average(model):
    fit = _two_roots(model, asymmetric=True)
    assert not fit.identification["exchangeable_pairs"]
    assert fit.invariant_draws.empty
    assert "model_at_ordered_means" not in fit.targets
    fit = _two_roots(model, other_prior=".6")
    pair, = fit.identification["exchangeable_pairs"]
    assert not pair["same_prior"]
    assert "symmetry_averaged_mean_per_label" not in pair


def test_symmetric_input_screen_rejects_asymmetric_steady_state_and_unary_uses():
    from types import SimpleNamespace
    from puremacro.dsge._ast import Param
    from puremacro.dsge._irf_identification import _symmetric_pairs

    x, y = Param("left"), Param("right")
    dag = SimpleNamespace(equations=[x + y, (-x)*y], steady_state_model=None, initval=None)
    assert _symmetric_pairs(dag, ["left", "right"]) == [("left", "right")]
    dag.steady_state_model = {"z": x}
    assert not _symmetric_pairs(dag, ["left", "right"])
    dag.steady_state_model = {}
    dag.equations.append(x + (-y))
    assert not _symmetric_pairs(dag, ["left", "right"])
