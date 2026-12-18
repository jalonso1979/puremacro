"""End-to-end routing, invalid combinations and linked model files."""

from importlib.resources import files
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import pytest
import puremacro as pm
from puremacro import dp, dsge
from puremacro.dp.cli import main
from puremacro.dsge.cli import run_cli

examples = Path(str(files("puremacro.dp"))) / "_examples"
refs = Path(str(files("puremacro.dsge"))) / "_references"


@pytest.mark.parametrize(
    "name,kind,result",
    [
        ("aiyagari", "ha", dp.HATransition),
        ("huggett", "ha", dp.HASteadyState),
        ("pension_olg", "olg", dp.OLGTransition),
        ("training", "dp", dp.DPSolution),
        ("search", "dp", dp.EquilibriumSet),
    ],
)
def test_model_file_routing(name, kind, result):
    m = pm.load(examples / f"{name}.mod")
    assert m.kind == kind and isinstance(m.solve(), result)


def test_same_source_matching_required_and_mutations_detected(tmp_path):
    for f in ("recursive_growth.mod", "recursive_growth.pm", "recursive_capacity.mod"):
        shutil.copy(refs / f, tmp_path / f)
    source = tmp_path / "recursive_growth.mod"
    with pytest.raises(ValueError, match="another"):
        pm.load(tmp_path / "recursive_capacity.mod", companion=source.with_suffix(".pm"))
    m = pm.load(source)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        m.solve()
    other = pm.load(examples / "household.mod")
    with pytest.raises(ValueError, match="companion"):
        other.compare()


def test_shock_and_price_baseline():
    m = pm.load(refs / "recursive_growth.mod")
    assert m.kind == "dynare"
    s = m.compare(
        shocks={"e": 0.02},
        periods=12,
        methods=["perturbation1", "perturbation2", "global"],
        orders=(8, 4),
        audit_quadrature_order=5,
        strict=True,
    )
    assert s.passed and s.pruned_irf is not None and len(s.linear_irf) == 12
    np.testing.assert_allclose(s.responses.loc["global", "a"], 0.02 * 0.5 ** np.arange(12))
    assert len(s.accuracy_report()) == 6
    assert m.solve(order=1) is not None


def test_matching_baseline_dates():
    m = pm.load(refs / "recursive_growth.mod")
    idx = pd.date_range("2025-01-01", periods=4)
    r = m.compare(
        shocks=pd.DataFrame({"e": [0.02, 0.01, 0.0, 0.0]}, index=idx),
        baseline={"e": 0.01},
        orders=(8, 4),
    )
    assert r.baseline_innovations.index.equals(idx)
    np.testing.assert_allclose(r.baseline_innovations["e"], [0.01, 0, 0, 0])
    np.testing.assert_allclose(r.responses.loc["global", "a"], [0.01, 0.015, 0.0075, 0.00375])
    with pytest.raises(ValueError):
        m.compare(shocks={"e": 0.02}, periods=2, baseline={"e": [0.01, 0.01, 0.01]})


def test_auto_solve_selects_adaptive_complementarity():
    m = pm.load(refs / "recursive_capacity.pm")
    r = m.compare(audit_tol=0.003, audit_quadrature_order=5)
    assert r.refinement is not None and r.refinement.method == "simplicial"
    assert r.passed
    p = dsge.simulate_local_global(r, [-0.14, 0, 0])
    assert p.levels.loc[("local_1", 0), "k"] < 0
    assert p.levels.loc[("global", 0), "k"] == pytest.approx(0, abs=1e-7)
    assert p.levels.loc[("global", 1), "k"] > 0


@pytest.mark.parametrize(
    "options",
    [
        {"methods": ["global"]},
        {"shocks": {"oops": 0.1}},
        {"shocks": {"e": [0.1, 0.1]}, "periods": 1},
        {"shocks": {"e": float("inf")}},
        {"periods": 10},
        {"shocks": np.zeros((8, 1)), "periods": 8},
        {"shocks": {"e": True}},
        {"shocks": {}},
        {"adaptive": 1},
    ],
)
def test_no_silently_dropped_options(options):
    with pytest.raises(ValueError):
        pm.load(refs / "recursive_growth.mod").compare(**options)


def test_direct_estimation_from_data_and_json_fit(tmp_path, capsys):
    source = examples / "job_flows.mod"
    m = pm.load(source)
    target = m.solve().aggregates
    bounds = {"find": (0.35, 0.7), "sep": (0.07, 0.17)}
    targets = {i: target[i] for i in ["U", "Senior", "Hires"]}
    df = pd.DataFrame([targets, targets])
    fit = m.estimate(
        data=df, bounds=bounds, parameters=["find", "sep"], start={"find": 0.45, "sep": 0.10}
    )
    np.testing.assert_allclose(fit.params, [0.55, 0.12], atol=1e-7)
    assert fit.stderr is None
    with pytest.raises(ValueError, match="DPSimulation"):
        m.estimate(data=df, bounds=bounds, simulation={})
    with pytest.raises(ValueError, match="load"):
        m.estimate(data=df, bounds=bounds, params={})
    with pytest.raises(ValueError, match="smm|exact"):
        m.estimate(method="smm", data=df, bounds=bounds)
    with pytest.raises(ValueError, match="numeric"):
        m.estimate(data=df.assign(U=np.inf), bounds=bounds)
    with pytest.raises(ValueError, match="one of"):
        m.estimate(data=df, targets=targets, bounds=bounds)
    with pytest.raises(ValueError, match="order"):
        m.estimate(data=df, parameters=["sep", "find"], bounds=bounds)
    spec = tmp_path / "fit.json"
    spec.write_text(json.dumps(dict(targets=targets, bounds=bounds)))
    assert main([str(source), "--fit", str(spec)]) == 0
    assert "Moment rank 2/2" in capsys.readouterr().out
    spec.write_text('{"surprise": 0.1}')
    assert main([str(source), "--fit", str(spec)]) == 1


def test_cli_ha_and_paths(tmp_path, capsys):
    m = str(examples / "huggett.mod")
    for options in (["--check"], ["--explain"], []):
        assert main([m] + options) == 0
    assert main([m, "--method", "egm"]) == 1
    capsys.readouterr()
    points = tmp_path / "states.csv"
    points.write_text("k(-1),a\n.03,.08\n.15,0\n")
    innovations = tmp_path / "shocks.csv"
    innovations.write_text("e\n-.14\n0\n0\n")
    cmd = [
        "local-global",
        str(refs / "recursive_capacity.pm"),
        "--points",
        str(points),
        "--adaptive",
        "auto",
        "--project-bounds",
        "--audit-tol",
        ".003",
        "--format",
        "json",
    ]
    assert run_cli(cmd + ["--innovations", str(innovations)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["refinement"][-1]["nodes"] > 17
    assert payload["binding"] and payload["responses"]
    assert run_cli(cmd + ["--baseline", str(innovations)]) == 2
