"""A small iteration error, a correct policy and identification are separate claims."""

import json
from importlib.resources import files

import numpy as np
import pytest

import puremacro as pm

dp = files("puremacro.dp").joinpath("_examples")
dsge = files("puremacro.dsge").joinpath("_references")


def growth(n=101, beta=0.95):
    return pm.load(dp.joinpath("growth.mod"), params={"nodes": n, "beta": beta}).solve()


def checks(report):
    return {c.code: c for c in report.checks}


def test_exports_are_reproducible_and_retain_failures(tmp_path):
    s, fine = growth(), growth(201)
    assert s.validate(strict=True).passed
    q = s.validate(refined=fine, policy="k(+1)", tolerances={"refinement": 0.005})
    assert not q.passed
    row = checks(q)["refinement"]
    assert row.location.startswith("k=") and row.value > row.limit
    with pytest.raises(ValueError, match="refinement"):
        q.require()
    out = q.export(tmp_path / "failed.json")
    with pytest.raises(FileExistsError):
        s.export(out)
    data = json.loads(out.read_text())
    assert data == q.to_dict()
    assert not data["passed"]
    meta = data["metadata"]
    assert meta["calibration"]["beta"] == 0.95
    assert meta["settings"]["method"] == "vfi"
    assert meta["comparison"]["nodes"] == 201
    assert meta["versions"]["puremacro"] == pm.__version__
    assert len(meta["source_hashes"]["model"]) == 64
    assert str(dp) not in out.read_text()
    assert (
        s.export(tmp_path / "other").read_bytes()
        == s.export(tmp_path / "again").read_bytes()
    )


def test_recompute_the_objective_even_if_the_solver_converged():
    s = growth()
    s.raw.policy_aprime[0, 0] = -1  # last node consumes more than available output
    report = s.validate()
    assert not report.passed
    assert checks(report)["bellman"].status == "pass"
    assert checks(report)["optimality"].status == "fail"
    json.dumps(report.to_dict(), allow_nan=False)


def test_check_coverage_and_refinement_restrictions():
    s = growth()
    assert "unavailable" in s.report()
    with pytest.raises(ValueError, match="No passing check for mass"):
        s.validate(required=["mass"], strict=True)
    for limits in ({"typo": 0.1}, {"bellman": -1}, {"bellman": np.nan}, {"mass": True}):
        with pytest.raises(ValueError):
            s.validate(tolerances=limits)
    with pytest.raises(ValueError, match="more nodes"):
        s.validate(refined=s, policy="k(+1)")
    with pytest.raises(ValueError, match="calibration"):
        s.validate(refined=growth(201, 0.9), policy="k(+1)")


def test_egm_audit_uses_actual_distribution_and_euler_tolerance():
    s = pm.load(dp.joinpath("household.mod")).solve()
    q = s.validate(required=["euler", "stationarity", "budget"], strict=True)
    assert checks(q)["euler"].location is not None
    assert not s.validate(tolerances={"euler": 1e-13}).passed
    s.distribution[:] = 0
    assert checks(s.validate())["mass"].status == "fail"


def test_portfolio_midpoint_failure_despite_convergence():
    s = pm.load(dp.joinpath("portfolio.mod")).solve()
    assert s.raw.converged
    report = s.validate()
    assert not report.passed and checks(report)["euler"].value > 0.05


@pytest.mark.parametrize("file", ["huggett", "pension_olg", "redistribution"])
def test_market_reports(file):
    model = pm.load(dp.joinpath(file + ".mod"))
    assert model.diagnose(strict=True).passed
    assert model.steady_state().validate(strict=True).passed
    result = model.solve()
    q = result.validate(required=["market"], strict=True)
    if file == "redistribution":
        assert q.metadata["welfare_shares"] == result.welfare_shares()
        result.checks.loc[3, "treasury"] = np.nan
        bad = result.validate()
        assert (
            not bad.passed and "date 3, treasury" in checks(bad)["accounting"].location
        )


def test_moment_count_and_local_rank():
    m = pm.load(dp.joinpath("job_flows.mod"))
    assert not m.diagnose(parameters=["beta", "find"], moments=["U"]).passed
    assert m.diagnose(parameters=["beta"], moments=["U"]).passed
    q = m.estimate(bounds={"beta": (0.90, 0.98)}, targets={"U": 0.17}).validate()
    assert not q.passed and checks(q)["identification"].status == "fail"
    json.dumps(q.to_dict(), allow_nan=False)


def test_paired_experiment_records_exact_inputs():
    m = pm.load(dsge.joinpath("recursive_growth.mod"))
    q = m.solve().validate(required=["steady_state", "determinacy"], strict=True)
    assert checks(q)["off_grid"].status == "unavailable"
    s = m.compare(shocks={"e": 0.02}, periods=3, orders=(8, 4), strict=True)
    report = s.validate(strict=True)
    assert report.metadata["innovations"]["data"] == [[0.02], [0.0], [0.0]]
    assert report.metadata["source_hashes"] == m.source_hashes
    assert checks(report)["kkt"].location is not None
    assert not s.validate(tolerances={"kkt": 0}).passed


def test_local_and_global_results_have_separate_scope():
    m = pm.load(dsge.joinpath("planner_floor.pm"))
    result = m.compare(audit_tol=0.002, strict=True)
    q = result.validate(strict=True)
    assert checks(q)["local_1"].status == "warning"
    assert not result.validate(required=["local_1"]).passed
    assert checks(q)["kkt"].value <= 0.002


def test_direct_model_has_no_file_and_bad_policy_indices_are_detected():
    from puremacro import dp

    s = (
        dp.Model()
        .parameters(beta=0.94)
        .state("a", [1.0, 2.0])
        .reward("log(a)")
        .solve(distribution=False)
    )
    assert s.validate().passed
    assert "source_hashes" not in s.validate().metadata
    for invalid in (-1, 2):
        s.raw.policy_aprime[0, 0] = invalid
        assert not s.validate().passed


def test_nonfinite_transition_components_fail():
    from dataclasses import replace

    s = pm.load(dp.joinpath("redistribution.mod")).transition(periods=2, paths={})
    for field in ("terminal_asset_gap", "cev_percent", "welfare_percent", "savings"):
        bad = replace(s, **{field: np.full_like(getattr(s, field), np.nan)})
        assert not bad.validate().passed


def test_inconsistent_pruning_and_nonfinite_levels_fail():
    m = pm.load(dsge.joinpath("recursive_growth.mod"))
    s = m.solve(order=2)
    assert s.validate().passed
    s.G[0, 0] = 99.0
    assert not s.validate().passed
    paths = m.compare(shocks={"e": 0.01}, periods=2, orders=(8, 4))
    paths.levels.loc[("global", 0), "a"] = np.nan
    assert not paths.validate().passed


def test_solver_options_and_mutation_provenance():
    from puremacro import dp as engine

    s = engine.solve_mod(
        dp.joinpath("growth.mod"), params={"nodes": 11}, tol=1e-5, howard=0
    )
    assert checks(s.validate(strict=True))["bellman"].limit == 1e-5
    m = pm.load(dp.joinpath("growth.mod"))
    m.spec.parameters(beta=0.2)
    with pytest.raises(ValueError, match="calibration"):
        m.solve()
    jobs = pm.load(dp.joinpath("job_flows.mod")).solve()
    jobs.raw.policy_d[:] = 1000
    assert not jobs.validate().passed
    life = pm.load(dp.joinpath("lifecycle.mod")).solve()
    life.raw.c[:] = 0.0
    assert not life.validate().passed


def test_single_point_local_pass_can_be_required():
    import pandas as pd

    m = pm.load(dsge.joinpath("recursive_growth.mod"))
    points = pd.DataFrame([[m.spec.steady_state["k"], 0.0]], columns=["k(-1)", "a"])
    result = m.compare(points=points, orders=(8, 4), audit_tol=0.01)
    q = result.validate(required=["local_1"], strict=True)
    assert q.metadata["settings"]["points"] == points.to_numpy().tolist()
