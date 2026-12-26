"""Compare policies and recompute errors independently on shared model coordinates."""
from importlib.resources import files
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

import puremacro as pm


DP = Path(str(files("puremacro.dp"))) / "_examples"
DSGE = Path(str(files("puremacro.dsge"))) / "_references"
GRID = ("vfi", "policy_iteration")
LOCAL = ("perturbation1", "perturbation2")


def test_full_dp_grid_and_bellman_recomputation(tmp_path):
    model = pm.load(DP / "stochastic_growth.mod", params={"nodes": 41})
    result = model.compare_methods(methods=GRID, audit_tol=1e-8, strict=True)
    assert result.passed and result.require() is result
    summary = result.to_frame()
    assert list(summary.index) == list(GRID)
    assert (summary.solve_seconds >= 0).all() and (summary.iterations > 0).all()
    assert result.differences.variable.tolist() == ["k(+1)"]
    assert result.differences.max_abs.item() == 0
    assert result.metadata["source_hashes"] == model.source_hashes
    assert result.metadata["calibration"]["nodes"] == 41
    assert result.points.shape == (82, 2)
    s = result.solutions["vfi"]
    k = s.grids["k"]
    np.testing.assert_allclose(result.points.k, k.repeat(2))
    np.testing.assert_allclose(result.points.z, np.tile(s.grids["z"], len(k)))
    for row, (capital, z) in enumerate(result.points.to_numpy()):
        consumption = z * capital ** .36 - k
        feasible = consumption > 0
        objective = (np.log(consumption[feasible])
                     + .95 * (s.V[feasible] @ s.P[row % 2]))
        best = np.argmax(objective)
        assert result.policies["vfi"].iloc[row, 0] == k[feasible][best]
        gap = objective[best] - s.V.ravel()[row]
        assert result.residuals["vfi"].bellman[row] == pytest.approx(gap, abs=1e-13)

    path = result.export(tmp_path / "results.json")
    evidence = json.loads(path.read_text())
    assert evidence["passed"] and evidence["metadata"]["methods"] == list(GRID)
    assert evidence["policies"]["vfi"]["columns"] == ["k(+1)"]
    assert len(evidence["residuals"]["vfi"]["data"]) == 82
    with pytest.raises(FileExistsError):
        result.export(path)


def test_exact_grid_transition_records_discrete_action_and_state():
    result = pm.load(DP / "replacement.mod").compare_methods(methods=GRID, strict=True)
    assert result.differences.variable.tolist() == ["wear(+1)", "replace"]
    policy = result.policies["vfi"]
    np.testing.assert_allclose(policy["wear(+1)"], (1-policy["replace"])*np.minimum(result.points.wear+1, 4))


def test_continuous_euler_audit_separates_convergence_from_grid_error(tmp_path):
    # A user's choice of consumption name must survive all three methods.
    src = (DP / "bellman_saving.mod").read_text()
    path = tmp_path / "saving.mod"
    path.write_text(re.sub(r"\bc\b", "spend", src))
    model = pm.load(path, params={"nodes": 61})
    assert model.compare_methods(methods=GRID).differences.variable.tolist() == ["a(+1)", "spend"]
    result = model.compare_methods(methods=(*GRID, "egm"), audit_tol=.001)
    summary = result.to_frame()
    assert summary.converged.all() and not result.passed
    assert summary.passed.tolist() == [False, False, True]
    assert summary.loc["egm", "max_residual"] < .001 < summary.loc["vfi", "max_residual"]
    for m in result.solutions:
        s = result.policies[m]
        np.testing.assert_allclose(s.spend + s["a(+1)"], 1.02 * result.points.a + result.points.z)
        expected = result.solutions[m].euler_residuals().ravel()
        np.testing.assert_allclose(expected, result.residuals[m].euler_kkt)
    assert len(result.differences) == 6
    for left, right, variable, maximum, row in result.differences.itertuples(index=False):
        delta = (result.policies[left][variable] - result.policies[right][variable]).abs()
        assert maximum == delta.max() == delta[row]
    with pytest.raises(RuntimeError, match="comparison failed") as err:
        result.require()
    assert err.value.report is result


def test_partial_failure_preserves_other_results_and_excludes_gaps(tmp_path):
    model = pm.load(DP / "growth.mod")
    with pytest.raises(RuntimeError) as caught:
        model.compare_methods(methods=GRID, options={"vfi": {"max_iter": 1}}, strict=True)
    report = caught.value.report
    summary = report.to_frame()
    assert not summary.at["vfi", "converged"]
    assert "solve failed" in summary.at["vfi", "detail"]
    assert "policy_iteration" in report.solutions and summary.loc["policy_iteration", "passed"]
    assert report.differences.empty and "vfi" not in report.policies
    exported = json.loads(report.export(tmp_path / "fail.json").read_text())
    assert exported["summary"][0]["max_residual"] is None


def test_direct_dynare_program_uses_calibrated_equations_at_requested_points():
    model = pm.load(DSGE / "nk_policy.mod")
    points = pd.DataFrame({"demand(-1)": [0., .02], "eps": [.01, -.005]})
    result = model.compare_methods(methods=LOCAL, points=points, strict=True)
    np.testing.assert_allclose(result.policies["perturbation1"].demand, [.01, .011])
    assert result.differences.max_abs.max() < 1e-12
    assert result.metadata["calibration"]["beta"] == pytest.approx(1/1.01)
    assert result.to_frame().max_residual.max() < 1e-12
    with pytest.raises(ValueError, match="columns"):
        model.compare_methods(methods=LOCAL, points=points.iloc[:, ::-1])
    points.iloc[0, 0] = 9.
    assert result.points.iloc[0, 0] == 0.


def test_nonlinear_expectation_is_inside_quadrature_and_uses_declared_variance(tmp_path):
    path = tmp_path / "risk.mod"
    path.write_text("""
        var x y; varexo e;
        model;
           [name='state'] x=.5*x(-1)+e;
           [name='risk'] y=x(+1)^2;
        end;
        initval; x=0; y=0; end;
        shocks; var e; stderr .1; end;
        stoch_simul(order=1,irf=8,nograph);
    """)
    result = pm.load(path).compare_methods(methods=LOCAL, points=[[.1, .02], [0., .01]])
    expected = .25 * np.array([.07, .01]) ** 2 + .01
    np.testing.assert_allclose(result.policies["perturbation2"].y, expected, atol=1e-12)
    np.testing.assert_allclose(result.residuals["perturbation1"].risk.abs(), expected)
    assert result.to_frame().passed.tolist() == [False, True]


def test_forward_only_mod_retains_first_order_when_second_order_is_unavailable(tmp_path):
    path = tmp_path / "price.mod"
    path.write_text("""
        var y; varexo e;
        model; y=.5*y(+1)+2*e; end;
        steady; check;
        shocks; var e; stderr .3; end;
        stoch_simul(order=1, irf=3, nograph);
    """)
    report = pm.load(path).compare_methods(methods=LOCAL, points=[[.3], [-.3]])
    np.testing.assert_allclose(report.policies["perturbation1"].y, [.6, -.6])
    assert report.to_frame().passed.tolist() == [True, False]
    assert "order=1" in report.to_frame().loc["perturbation2", "detail"]
    assert report.differences.empty


def test_tagged_growth_tests_dynamic_rows_and_keeps_portable_mod():
    model = pm.load(DSGE / "tagged_growth.mod")
    assert model.companion is None
    points = pd.DataFrame([[.13, .01, .02], [.20, .02, -.03]], columns=["k(-1)", "a(-1)", "e"])
    result = model.compare_methods(methods=(*LOCAL, "perturbation3"), points=points, audit_tol=.001)
    assert "Euler" in result.residuals["perturbation2"]
    assert "steady saving" not in result.residuals["perturbation2"]
    assert result.to_frame().passed.tolist() == [False, True, True]
    np.testing.assert_allclose(result.to_frame().max_residual, [.006415, .000943, .000166], atol=1e-6)


def test_global_methods_share_observed_coordinates_and_against_exact_saving():
    source = DSGE / "tagged_growth.mod"
    direct = pm.load(source).compare_methods(methods=LOCAL, points=[[.13, .01, .02], [.20, .02, -.03]])
    model = pm.load(source, companion=DSGE / "projection_growth.pm")
    points = pd.DataFrame({"k(-1)": [.13, .2], "a": [.025, -.02]})
    global_methods = ["time_iteration", "projection"]
    report = model.compare_methods(methods=[*LOCAL, *global_methods], points=points)
    assert report.metadata["source_hashes"]["model"] == direct.metadata["source_hashes"]["model"]
    assert report.metadata["initial_policy"] == "clipped perturbation2"
    for m in LOCAL:
        np.testing.assert_allclose(report.policies[m].k, direct.policies[m].k, rtol=0, atol=1e-10)
    assert report.to_frame().converged.all()
    assert report.to_frame().passed.tolist() == [False, False, True, True]
    exact = .33 * .95 * np.exp(points.a) * points["k(-1)"] ** .33
    for m in global_methods:
        assert report.metadata["options"][m]["orders"] == [8, 4]
        assert report.metadata["options"][m]["tol"] == 1e-9
        np.testing.assert_allclose(report.policies[m].k, exact, atol=1e-6, rtol=0)
    assert report.differences.iloc[-1].max_abs < 1e-7
    assert set(report.differences.variable) == {"k"}
    with pytest.raises(ValueError, match="inside"):
        model.compare_methods(methods=global_methods, points=[[.02, .01]])
    with pytest.raises(ValueError, match="recursive comparisons"):
        model.compare_methods(methods=["projection", "perturbation3"], points=points)


def test_explicit_options_override_companion_settings():
    model = pm.load(DSGE / "projection_growth.pm")
    report = model.compare_methods(methods=["perturbation1", "projection"], points=[[.13, .02]],
                                   options={"projection": {"orders": (8, 3), "tol": 1e-8}})
    assert report.metadata["options"]["projection"]["orders"] == [8, 3]
    assert report.metadata["initial_policy"] == "clipped perturbation2"
    assert report.to_frame().loc["projection", "passed"]


def test_bounded_model_marks_infeasible_local_policy_and_unfinished_global():
    model = pm.load(DSGE / "recursive_capacity.pm")
    with pytest.warns(RuntimeWarning, match="converged=False"):
        result = model.compare_methods(methods=["perturbation1", "time_iteration"],
                                       points=[[0., -.14]], options={"time_iteration": {"max_iter": 1}})
    table = result.to_frame()
    assert table.loc["perturbation1", "converged"]
    assert "infeasible" in table.loc["perturbation1", "detail"]
    assert not table.loc["time_iteration", "converged"]
    assert not table.passed.any() and result.differences.empty


@pytest.mark.parametrize("kwargs, message", [
    ({"methods": "vfi"}, "distinct"),
    ({"methods": ["vfi", "vfi"]}, "distinct"),
    ({"methods": LOCAL}, "methods for dp"),
    ({"points": [[.1]]}, "declared grid"),
    ({"options": {"egm": {}}}, "requested method"),
    ({"options": {"vfi": {"params": {"beta": .9}}}}, "allowed options"),
    ({"options": {"vfi": {"max_iter": True}}}, "positive integer"),
    ({"strict": 1}, "boolean"),
    ({"audit_tol": np.nan}, "finite"),
])
def test_shared_experiment_guards(kwargs, message):
    with pytest.raises(ValueError, match=message):
        pm.load(DP / "growth.mod").compare_methods(**{"methods": GRID, **kwargs})


def test_reject_unsupported_coordinates_sources_and_families(tmp_path):
    model = pm.load(DSGE / "nk_policy.mod")
    with pytest.raises(ValueError, match="companion"):
        model.compare_methods(methods=["perturbation1", "projection"])
    with pytest.raises(ValueError, match="finite numeric"):
        model.compare_methods(methods=LOCAL, points=[[np.nan, .1]])
    with pytest.raises(ValueError, match="quadrature_order"):
        model.compare_methods(methods=LOCAL, points=[[.1, .1]], quadrature_order=1)
    with pytest.raises(ValueError, match="stationary"):
        pm.load(DP / "retirement.mod").compare_methods(methods=GRID)
    with pytest.raises(ValueError, match="supports Dynare"):
        pm.load(DP / "huggett.mod").compare_methods(methods=GRID)
    path = tmp_path / "new.mod"
    path.write_text((DP / "growth.mod").read_text())
    model = pm.load(path)
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="changed since load"):
        model.compare_methods(methods=GRID)
