"""Structural DP minimum-distance and simulation checks with independent benchmarks."""
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from puremacro import dp

EXAMPLES = files("puremacro.dp").joinpath("_examples")
FLOWS = EXAMPLES.joinpath("job_flows.mod").read_text()
SEARCH = EXAMPLES.joinpath("search.mod").read_text()
BOUNDS = {"find": (.35, .7), "sep": (.07, .17)}
TRUE = {"find": .59, "sep": .105}


def _population(find, sep):
    # Relative to new hires, tenured staff have inflow .25 and exit .5 sep.
    # Total separations are sep+.25 times the mass in new jobs.
    ratios = np.array([(sep+.25)/find, 1., .5/sep])
    u, new, senior = ratios / ratios.sum()
    return np.array([u, senior, u*find])


TARGETS = dict(zip(("U", "Senior", "Hires"), _population(**TRUE)))
COV = np.array([[3., -1., .5], [-1., 5., -.3], [.5, -.3, 2.]])*1.e-6


def test_population_recovery_derivatives_and_efficient_inference(tmp_path):
    source = tmp_path / "jobs.mod"
    source.write_text(FLOWS)
    data = pd.Series(TARGETS)
    cov = pd.DataFrame(COV, index=data.index, columns=data.index)
    fit = dp.estimate_mod(source, bounds=BOUNDS, targets=data, covariance=cov.iloc[::-1, [1, 2, 0]])
    assert isinstance(fit, dp.DPEstimate) and fit.method == "exact"
    np.testing.assert_allclose(fit.params, list(TRUE.values()), atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(fit.moments.fitted, data, atol=1.e-12)
    # Complex-step the independent closed-form moment map, not the DP code.
    G = np.column_stack([_population(**{**TRUE, k: v+1.e-20j}).imag/1.e-20 for k, v in TRUE.items()])
    np.testing.assert_allclose(fit.jacobian, G, atol=1.e-12)
    expected = np.linalg.inv(G.T @ np.linalg.solve(COV, G))
    np.testing.assert_allclose(fit.covariance, expected, atol=1.e-15)
    np.testing.assert_allclose(fit.stderr, np.sqrt(np.diag(expected)))
    assert fit.rank == 2 and fit.j_stat < 1.e-20 and fit.j_pvalue > .999
    assert "Moment rank 2/2" in fit.summary()
    # Changing a file after estimation cannot silently change the fitted model.
    source.write_text("unrelated file")
    cf = fit.counterfactual({"b": .5})
    # Payroll per newly hired worker is 1+1.3*.5/sep in units of new jobs.
    def tax_change(find, sep):
        return .05*(sep+.25)/find/(1.+1.3*.5/sep)
    slope = np.array([tax_change(**{**TRUE, k: v+1.e-20j}).imag/1.e-20 for k, v in TRUE.items()])
    assert cf.loc["tax", "change"] == pytest.approx(tax_change(**TRUE))
    assert cf.loc["tax", "std_error"] == pytest.approx(np.sqrt(slope @ expected @ slope))
    assert cf.loc["U", "std_error"] == pytest.approx(0., abs=1.e-14)


def test_overidentifying_restriction_and_custom_sandwich():
    target = {**TARGETS, "Hires": TARGETS["Hires"]+.001}
    fit = dp.estimate_mod(FLOWS, targets=target, bounds=BOUNDS, covariance=COV)
    residual = fit.moments.residual.to_numpy()
    assert fit.j_stat == fit.objective == pytest.approx(residual @ np.linalg.solve(COV, residual))
    assert 0 < fit.j_stat < 1.
    assert fit.j_pvalue == pytest.approx(chi2.sf(fit.objective, 1))
    W = np.array([[1., .3, .4], [.3, 3., .1], [.4, .1, 2.]])
    fit = dp.estimate_mod(FLOWS, targets=target, bounds=BOUNDS, covariance=COV, weight=W)
    G = fit.jacobian.to_numpy()
    B = np.linalg.solve(G.T @ W @ G, G.T @ W)
    np.testing.assert_allclose(fit.covariance, B @ COV @ B.T, atol=1.e-14)
    r = fit.moments.residual.to_numpy()
    assert fit.objective == pytest.approx(r @ W @ r)
    np.testing.assert_allclose(G.T @ W @ r, 0., atol=1.e-9)
    assert fit.j_stat is fit.j_pvalue is None


def test_fit_mixed_equilibrium_with_fixed_calibration():
    kw = dict(targets={"mu[0]": .24, "pi[0,1]": .25},
              bounds={"cost": (.27, .33), "sep": (.09, .11)})
    with pytest.raises(dp.ModelSpecError, match="equilibrium"):
        dp.estimate_mod(SEARCH, **kw)
    fit = dp.estimate_mod(SEARCH, equilibrium=1, params={"b": .602}, **kw)
    assert fit.stderr is fit.covariance is None
    assert fit.params["sep"] == pytest.approx(.24*(.2+.5*.25)/.76)
    assert fit.counterfactual({"b": .61}).loc["tax", "change"] == pytest.approx(-.008)
    with pytest.raises(dp.ModelSpecError, match="estimated inputs"):
        fit.counterfactual({"cost": .3})


def test_detect_rank_failure_and_parameter_bounds():
    weak = dp.estimate_mod(FLOWS, targets={"U": .11}, bounds={"cost": (.05, .2)}, covariance=[[1.e-5]])
    assert weak.rank == 0 and np.isinf(weak.condition_number)
    assert weak.stderr is weak.covariance is None and "rank deficient" in weak.summary()
    bound = dp.estimate_mod(FLOWS, targets={"U": .02}, bounds={"find": (.35, .70)}, covariance=[[1.e-5]])
    assert bound.active_bounds == ("find",) and bound.stderr is None
    assert bound.params["find"] == pytest.approx(.70, abs=1.e-7)


def test_support_switch_in_counterfactual_and_optimization():
    # With no endogenous price there is a valid low-search solution at high cost.
    fixed = _fixed_flow()
    result = dp.estimate_mod(fixed, bounds=BOUNDS, targets=TARGETS)
    with pytest.raises(dp.ModelSpecError, match="support"):
        result.counterfactual({"cost": 3.})
    with pytest.raises(dp.ModelSpecError, match="support"):
        dp.estimate_mod(fixed, bounds={"cost": (.05, 5.)}, targets={"E[V]": -100.})


def _fixed_flow():
    return (FLOWS.replace("price tax=[0,.25];", "parameters tax; tax=.05;")
            .split("clear =")[0] + "solve(method=policy_iteration);")


@pytest.mark.parametrize("kwargs,reason", [
    ({"targets": {"U": .1}}, "as many targets"),
    ({"targets": {"U": np.nan, "Senior": .9}}, "finite"),
    ({"targets": {"U": .1, "bad": .9}}, "unknown moment"),
    ({"bounds": {"unknown": (.1, .2)}}, "unknown estimated"),
    ({"bounds": {"find": (.7, .7)}}, "widths"),
    ({"start": {"find": .1}}, "inside"),
    ({"params": {"find": .5}}, "fix other"),
    ({"weight": np.ones((3, 3))}, "positive definite"),
    ({"covariance": pd.DataFrame(COV)}, "labels"),
    ({"covariance": np.ones((3, 2))}, "symmetric"),
    ({"weight": np.tril(COV)}, "symmetric"),
    ({"max_evals": True}, "integer"),
])
def test_invalid_estimation_inputs(kwargs, reason):
    with pytest.raises(dp.ModelSpecError, match=reason):
        dp.estimate_mod(FLOWS, **{"bounds": BOUNDS, "targets": TARGETS, **kwargs})


def test_no_silent_budget_failure():
    with pytest.raises(RuntimeError, match="failed"):
        dp.estimate_mod(FLOWS, bounds=BOUNDS, targets=TARGETS, max_evals=1)
    with pytest.raises(RuntimeError, match="max_evals"):
        dp.estimate_mod(_fixed_flow(), bounds={"find": BOUNDS["find"]},
                        targets={"status": 1.}, max_evals=1,
                        simulation=dp.DPSimulation(["status"], 200, 3))


def test_smm_replay_and_paired_counterfactual():
    sim = dp.DPSimulation(["status==0"], 900, 7, replications=3, seed=2026)
    truth = dp.solve_mod(_fixed_flow(), params={"find": .60})
    target = sim.sample(truth).mean().to_dict()
    fit = dp.estimate_mod(_fixed_flow(), bounds={"find": (.35, .75)}, targets=target,
                          simulation=sim, covariance=[[1.e-5]])
    assert fit.method == "smm" and fit.rank == 1
    assert fit.params["find"] == pytest.approx(.6, abs=.005)
    assert fit.stderr is None and fit.j_stat is None
    baseline = sim.sample(dp.solve_mod(_fixed_flow(), params=fit.params.to_dict()))
    np.testing.assert_array_equal(baseline.mean(), fit.moments.fitted)
    np.testing.assert_allclose(baseline.sem(), fit.moments.mc_se)
    # A change in sep affects both the distribution and histories. Paired
    # standard errors use the same random stream for each before/after panel.
    changed = sim.sample(dp.solve_mod(_fixed_flow(), params={**fit.params.to_dict(), "sep": .14}))
    cf = fit.counterfactual({"sep": .14})
    np.testing.assert_allclose(cf.change, (changed-baseline).mean())
    np.testing.assert_allclose(cf.mc_se, (changed-baseline).sem())
    assert cf.change.iloc[0] > 0.


def test_indirect_inference_fits_each_panel_before_averaging():
    def auxiliary(panel):
        x = (panel["status"] == 0).ravel()
        y = (panel["status(+1)"] == 0).ravel()
        X = np.column_stack([np.ones(len(x)), x])
        intercept, slope = np.linalg.lstsq(X, y, rcond=None)[0]
        return {"persistence": slope, "exit": intercept}
    sim = dp.DPSimulation(["status", "status(+1)"], 600, 6, statistics=auxiliary, replications=2, seed=21)
    sol = dp.solve_mod(_fixed_flow(), params={"find": .65})
    samples = sim.sample(sol)
    # Independent reconstruction by the difference in conditional means.
    for i, seed in enumerate(np.random.SeedSequence(21).spawn(2)):
        panel = sol.simulate(600, 6, record=sim.record, seed=int(seed.generate_state(1, dtype=np.uint64)[0]))
        current = panel["status"] == 0
        outcome = panel["status(+1)"] == 0
        assert samples.persistence[i] == pytest.approx(outcome[current].mean()-outcome[~current].mean())
    fit = dp.estimate_mod(_fixed_flow(), bounds={"find": (.35, .75)}, targets=samples.mean().to_dict(),
                          simulation=sim)
    assert fit.method == "indirect" and fit.objective < 1.e-20
    assert fit.params["find"] == pytest.approx(.65, abs=.002)


@pytest.mark.parametrize("kw", [{"periods": 0}, {"seed": False}, {"record": []}, {"step": 0.},
                                 {"replications": 0}, {"statistics": "mean"}])
def test_invalid_simulation_design(kw):
    with pytest.raises(dp.ModelSpecError):
        dp.DPSimulation(**{"record": ["status"], "periods": 1, "n_agents": 40, **kw})


def test_bad_statistics_and_unsupported_simulation():
    sim = dp.DPSimulation(["status"], 30, 4)
    with pytest.raises(dp.ModelSpecError, match="enumeration"):
        dp.estimate_mod(SEARCH, bounds={"sep": (.07, .13)}, targets={"status": 1.}, simulation=sim)
    with pytest.raises(dp.ModelSpecError, match="statistic names"):
        dp.estimate_mod(FLOWS, bounds=BOUNDS, targets=TARGETS, simulation=sim)
    bad = dp.DPSimulation(["status"], 30, 4, statistics=lambda p: {"x": np.nan})
    with pytest.raises(dp.ModelSpecError, match="nonfinite"):
        bad.sample(dp.solve_mod(FLOWS))
