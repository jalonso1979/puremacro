"""Observed US wealth moments and stationary equilibrium minimum distance."""
from dataclasses import replace
from importlib.resources import files
import json

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dp import HAEstimate, ModelSpecError, estimate_ha, ha_moments, load_ha
from puremacro.models.wealth_targets import wealth_targets

EXAMPLES = files("puremacro.dp").joinpath("_examples")
MODEL = EXAMPLES.joinpath("aiyagari.mod")
OBSERVED = wealth_targets()
FIXED = dict(alpha=OBSERVED.attrs["alpha"], delta=OBSERVED.attrs["delta"],
             rho=.95, nodes=240, amax=400)
BOUNDS = {"beta": (.84, .94), "sigma": (.12, .28)}
SCALES = OBSERVED.loc[["capital_output", "wealth_gini"]].to_dict()


@pytest.fixture(scope="module")
def fit():
    loaded = pm.load(MODEL, params=FIXED)
    return loaded.estimate(targets=OBSERVED, bounds=BOUNDS, scales=SCALES)


def test_invariant_population_moments(fit):
    model, ss = fit.model, fit.steady_state
    assert ss.residual < model.tol and ss.stationarity_error < 1.e-10
    assert ss.Y == pytest.approx(ss.C+model.delta*ss.K)
    assert ss.r == pytest.approx(model.alpha*ss.Y/ss.K-model.delta)
    assert ss.euler_max < .001
    a = model.assets
    mass = ss.distribution.sum(axis=1)
    wealth = a @ mass
    # Independent pairwise Gini and linear interpolation on the Lorenz curve.
    gini = mass @ np.abs(np.subtract.outer(a, a)) @ mass / (2*wealth)
    bottom, p90, p99 = np.interp([.5, .9, .99], np.r_[0., mass.cumsum()],
                                  np.r_[0., (a*mass).cumsum()/wealth])
    statistics = ha_moments(model)
    assert statistics.to_dict() == pytest.approx(dict(
        capital_output=wealth/ss.Y, wealth_gini=gini, top10_share=1-p90,
        top1_share=1-p99, bottom50_share=bottom, nonpositive_share=mass[0]))
    pd.testing.assert_series_equal(statistics, fit.moments.fitted)
    assert abs(statistics.nonpositive_share-ss.constrained_share) > 1.e-5


def test_observed_fit_is_bound_limited(fit):
    assert isinstance(fit, HAEstimate)
    assert fit.params.beta == pytest.approx(.88717, abs=1.e-5)
    assert fit.params.sigma == pytest.approx(.28, abs=1.e-7)
    assert fit.active_bounds == ("sigma",)
    assert fit.rank == 2 and 20 < fit.condition_number < 23
    assert fit.metadata["jacobian_relative_change"] < .001
    assert fit.metadata["target_name"] == OBSERVED.name
    assert fit.metadata["target_attrs"]["sources"] == OBSERVED.attrs["sources"]
    assert fit.metadata["search_evals"] < fit.n_evals == len(fit.history)
    assert set(fit.history.phase) == {"search", "derivative", "final"}
    assert fit.history.objective.iloc[0] > fit.objective
    assert fit.history.market_error.max() < fit.model.tol
    table = fit.moments
    np.testing.assert_allclose(table.target, OBSERVED)
    np.testing.assert_allclose(table.fitted-table.target, table.residual)
    assert list(table[table.targeted].index) == list(SCALES)
    assert table.loc[~table.targeted, "contribution"].isna().all()
    assert fit.objective == pytest.approx(sum((table.loc[k, "residual"]/u)**2
                                              for k, u in SCALES.items()))
    assert abs(table.residual.capital_output) < .01
    assert table.residual.wealth_gini < -.29
    assert table.residual.top1_share < -.30
    assert "At or near bounds" in fit.summary()


def test_economic_acceptance_is_separate_from_solver_accuracy(fit):
    report = fit.validate(required=["market", "identification", "stationarity"])
    assert report.passed
    assert report.metadata["operation"] == "estimate"
    assert report.metadata["family"] == "ha"
    assert any(x.status == "warning" and "sigma" in x.detail for x in report.checks)
    json.dumps(report.to_dict(), allow_nan=False)
    gap = fit.validate(tolerances={"scaled_residual": .05})
    assert not gap.passed
    failed, = [x for x in gap.checks if x.status == "fail"]
    assert failed.code == "scaled_residual" and failed.location == "wealth_gini"
    # A 36 percent tolerance admits both fitted gaps. The held-out top
    # share misses by much more but cannot affect this check or the loss.
    assert fit.validate(tolerances={"scaled_residual": .36}).passed


def test_sensitivity_resolves_the_declared_economy(fit):
    theta = fit.params.to_dict()

    def solve(**change):
        m = load_ha(MODEL, params={**FIXED, **theta, **change})
        return ha_moments(m).loc[list(SCALES)]

    h = 1.e-5
    beta = (solve(beta=theta["beta"]+h)-solve(beta=theta["beta"]-h))/(2*h)
    sigma = (solve()-solve(sigma=theta["sigma"]-h))/h
    np.testing.assert_allclose(fit.jacobian.beta, beta, rtol=1.e-4)
    np.testing.assert_allclose(fit.jacobian.sigma, sigma, rtol=1.e-4)
    matrix = fit.jacobian.to_numpy()*[.1, .16]/np.array(list(SCALES.values()))[:, None]
    np.testing.assert_allclose(fit.singular_values, np.linalg.svd(matrix, compute_uv=False))


def test_custom_moments_and_common_scale_do_not_depend_on_held_out_targets():
    data = wealth_targets(floor_negative=True)
    labels = ("top10_share", "capital_output")
    args = dict(bounds={"beta": (.84, .94)}, params=dict(FIXED, nodes=120, sigma=.25),
                moments=labels, start={"beta": .87})
    text = MODEL.read_text().split("transition;")[0]
    a = estimate_ha(text, data, **args)
    b = estimate_ha(text, {k: data[k] for k in reversed(labels)}, **args,
                    scales=dict.fromkeys(labels, 1000.))
    assert list(a.jacobian.index) == list(labels)
    assert a.params.beta == pytest.approx(b.params.beta, abs=1.e-7)
    assert a.objective == pytest.approx(b.objective*1.e6)
    assert b.moments.targeted.all() and a.rank == 1
    assert a.metadata["target_attrs"]["floor_negative"]


def test_post_announcement_shock_is_unidentified():
    # This parameter changes the announced path only.
    result = estimate_ha(MODEL, OBSERVED, bounds={"impact": (.91, .99)},
                         params=dict(FIXED, beta=.9, nodes=120))
    assert result.rank == 0 and np.isinf(result.condition_number)
    assert (result.jacobian.impact == 0).all()
    assert "Rank deficient" in result.summary()
    assert not result.validate().passed


@pytest.mark.parametrize(("change", "message"), [
    (dict(targets=pd.concat([OBSERVED, OBSERVED])), "distinct"),
    (dict(targets=OBSERVED.rename({"wealth_gini": "unknown"})), "drawn from"),
    (dict(targets={**OBSERVED, "wealth_gini": np.nan}), "finite real"),
    (dict(targets={**OBSERVED, "capital_output": False}), "finite real"),
    (dict(targets={**OBSERVED, "nonpositive_share": 1.}), "positive mean"),
    (dict(moments=["wealth_gini", "wealth_gini"]), "distinct"),
    (dict(moments="capital_output"), "sequence"),
    (dict(scales={"capital_output": 1.}), "cover exactly"),
    (dict(scales=dict(SCALES, wealth_gini=0)), "strictly positive"),
    (dict(bounds={}), "at least one"),
    (dict(bounds={"beta": (.95, .92)}), "positive widths"),
    (dict(bounds={"beta": (.8,)}), "pairs"),
    (dict(bounds=dict(BOUNDS, gamma=(1., 3.))), "no more than"),
    (dict(bounds={"betaa": (.9, .94)}), "unknown override"),
    (dict(params={"sigma": .15}), "fix other"),
    (dict(start={"beta": .98}), "inside bounds"),
    (dict(start={"rho": .8}), "estimated inputs"),
    (dict(max_evals=True), "positive integer"),
    (dict(step=0.), "step"),
])
def test_bad_designs_are_rejected_before_search(change, message):
    kwargs = dict(targets=OBSERVED, bounds=BOUNDS, params=FIXED)
    with pytest.raises(ModelSpecError, match=message):
        estimate_ha(MODEL, **{**kwargs, **change})


def test_unusable_equilibria_never_receive_artificial_losses():
    exchange = EXAMPLES.joinpath("huggett.mod")
    with pytest.raises(ModelSpecError, match="Aiyagari"):
        ha_moments(load_ha(exchange))
    with pytest.raises(ModelSpecError, match="Aiyagari"):
        estimate_ha(exchange, OBSERVED, bounds=BOUNDS)
    with pytest.raises(ModelSpecError, match="hold asset grid"):
        estimate_ha(MODEL, OBSERVED, bounds={"amax": (200., 600.)},
                    params=dict(beta=.89, nodes=120))
    with pytest.raises(RuntimeError, match="equilibrium failed at"):
        estimate_ha(MODEL, OBSERVED, bounds=BOUNDS, params=dict(FIXED, amax=4))
    with pytest.raises(RuntimeError, match="did not converge"):
        estimate_ha(MODEL, OBSERVED, bounds=BOUNDS, params=dict(FIXED, nodes=120), max_evals=1)


def test_loaded_ha_requires_exact_moments_and_fresh_source(tmp_path):
    path = tmp_path / "aiyagari.mod"
    path.write_text(MODEL.read_text())
    model = pm.load(path, params=FIXED)
    with pytest.raises(ValueError, match="explicit targets"):
        model.estimate(bounds=BOUNDS, data=OBSERVED.to_frame().T)
    with pytest.raises(ValueError, match="exact stationary"):
        model.estimate(bounds=BOUNDS, targets=OBSERVED, method="smm")
    with pytest.raises(ValueError, match="names and order"):
        model.estimate(bounds=BOUNDS, targets=OBSERVED, parameters=("sigma", "beta"))
    with pytest.raises(ValueError, match="fixed parameters"):
        model.estimate(bounds={"alpha": (.3, .5)}, targets=OBSERVED)
    path.write_text(MODEL.read_text().replace("rho,sigma,3", "rho,sigma,5"))
    with pytest.raises(ValueError, match="reload"):
        model.estimate(bounds=BOUNDS, targets=OBSERVED)


@pytest.mark.parametrize(("name", "column"), [
    ("top1_share", "fitted"), ("bottom50_share", "target"),
    ("capital_output", "scale"), ("wealth_gini", "contribution"),
    ("wealth_gini", "residual"), ("wealth_gini", "targeted"),
])
def test_validation_reconstructs_targeted_and_held_out_rows(fit, name, column):
    table = fit.moments.copy()
    table.loc[name, column] = False if column == "targeted" else 0.
    report = replace(fit, moments=table).validate(tolerances={"scaled_residual": .05})
    failures = {check.code: check for check in report.checks if check.status == "fail"}
    assert "moments" in failures and failures["scaled_residual"].location == "wealth_gini"


def test_validation_checks_an_independent_copy_of_design_and_estimates(fit):
    changed = fit.params.copy()
    changed.beta -= .01
    other = load_ha(MODEL, params={**FIXED, **fit.params.to_dict(), "sigma": .26})
    history = fit.history.copy()
    history.loc[history.phase == "final", "param.beta"] = changed.beta
    for damaged, code in [
        (replace(fit, params=changed, history=history), "parameters"),
        (replace(fit, model=other), "parameters"),
        (replace(fit, history=history), "trace"),
        (replace(fit, history=fit.history.drop(columns="phase")), "trace"),
        (replace(fit, objective=0.), "loss"),
        (replace(fit, jacobian=fit.jacobian.rename(index={"wealth_gini": "top1_share"})), "jacobian"),
        (replace(fit, jacobian=fit.jacobian*2), "jacobian"),
        (replace(fit, singular_values=np.zeros(2)), "jacobian"),
        (replace(fit, active_bounds=()), "parameters"),
    ]:
        report = damaged.validate()
        assert not report.passed and any(c.code == code and c.status == "fail" for c in report.checks)
    assert fit.validate().passed


def test_validation_reads_current_joint_distribution(fit):
    state = fit.steady_state
    wrong = np.roll(state.distribution, 1, axis=0)
    report = replace(fit, steady_state=replace(state, distribution=wrong)).validate()
    failed = {c.code for c in report.checks if c.status == "fail"}
    assert {"moments", "trace", "capital"} <= failed
    empty = replace(state, distribution=np.zeros_like(wrong))
    assert not replace(fit, steady_state=empty).validate().passed
    for field, value, code in [
        ("distribution", np.roll(state.distribution, 1, axis=1), "flow"),
        ("consumption", state.consumption+.1, "budget"),
    ]:
        result = replace(fit, steady_state=replace(state, **{field: value}))
        assert any(x.code == code and x.status == "fail" for x in result.validate().checks)
