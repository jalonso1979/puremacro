"""Preflight regressions for declarative model snapshots and batch fitting."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dp.cli import main


REF = files("puremacro.dsge").joinpath("_references")
JOBS = files("puremacro.dp").joinpath("_examples", "job_flows.mod")


def _growth(tmp_path):
    model = tmp_path / "recursive_growth.mod"
    companion = model.with_suffix(".pm")
    include = tmp_path / "config" / "calibration.inc"
    include.parent.mkdir()
    leaf = include.with_name("rho.inc")
    leaf.write_bytes(b"rho=.5;\r\n")
    include.write_bytes(b'@#include "rho.inc"\r\n')
    model.write_text(REF.joinpath(model.name).read_text().replace(
        "rho=.5;", '\n@#include "config/calibration.inc"\n'
    ))
    companion.write_bytes(REF.joinpath(companion.name).read_bytes())
    return model, companion, include, leaf


def test_nested_includes_and_reload(tmp_path):
    model, companion, include, leaf = _growth(tmp_path)
    loaded = pm.load(companion)
    assert loaded.source_hashes == {
        label: sha256(p.read_bytes()).hexdigest()
        for label, p in zip(("model", "companion", "include_1", "include_2"),
                            (model, companion, include, leaf))
    }
    assert pm.load(model).source_hashes == loaded.source_hashes
    loaded.source_hashes.clear()
    assert len(json.loads(json.dumps(loaded.source_hashes))) == 4
    assert loaded.solve().decision_rules().ghx.loc["a", "a"] == pytest.approx(.5)
    leaf.write_text("rho=.6;")
    for operation in (loaded.solve, loaded.compare, loaded.diagnose):
        with pytest.raises(ValueError, match=r"rho.inc changed.*reload"):
            operation()
    new = pm.load(model)
    assert new.source_hashes["include_2"] != loaded.source_hashes["include_2"]
    assert new.solve().decision_rules().ghx.loc["a", "a"] == pytest.approx(.6)
    path = new.compare(shocks={"e": .02}, periods=3, orders=(8, 4), strict=True)
    np.testing.assert_allclose(path.levels.loc["global", "a"], [.02, .012, .0072])
    leaf.unlink()
    with pytest.raises(ValueError, match="unavailable.*reload"):
        new.compare()


def test_changed_companion_and_overrides(tmp_path):
    source, companion, _, _ = _growth(tmp_path)
    overrides = {"rho": .4}
    loaded = pm.load(source, params=overrides)
    overrides["rho"] = .2
    assert loaded.params["rho"] == loaded.spec.parameter_values["rho"] == .4
    with pytest.raises(TypeError):
        loaded.params["rho"] = .3
    for kwargs in ({"base_dir": tmp_path}, {"params": {"rho": .3}}):
        with pytest.raises(ValueError, match="calling load"):
            loaded.compare(**kwargs)
    loaded.spec.parameter_values["rho"] = .3
    with pytest.raises(ValueError, match="calibration"):
        loaded.solve()
    loaded = pm.load(source)
    companion.write_text(companion.read_text() + "\n")
    with pytest.raises(ValueError, match=r".pm changed"):
        loaded.compare()


def test_comparison_cannot_rebind_a_shadowed_include(tmp_path, monkeypatch):
    source, _, _, leaf = _growth(tmp_path)
    monkeypatch.chdir(tmp_path)
    # Initially resolve the nested include via the working-directory fallback.
    leaf.rename(tmp_path / leaf.name)
    loaded = pm.load(source)
    leaf.write_text("rho=.6;")
    result = loaded.compare(points=[[.2, 0]], orders=(8, 4), strict=True)
    assert result.problem.metadata["parameters"]["rho"] == .5
    assert pm.load(source).spec.parameter_values["rho"] == .6


def test_fit_rank_gate_and_json(tmp_path, capsys):
    design = tmp_path / "fit.json"
    design.write_text('{"targets":{"U":0.17},"bounds":{"beta":[0.90,0.98]}}')
    args = [str(JOBS), "--fit", str(design)]
    assert main(args) == 0
    assert "rank deficient" in capsys.readouterr().out
    gated = args + ["--require-identified", "--format", "json"]
    assert main(gated) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["rank"] == 0 and report["n_parameters"] == 1
    assert not report["full_rank"] and report["condition_number"] is None
    assert report["stderr"] is None and report["diagnostics"]
    assert report["moments"]["U"]["residual"] == pytest.approx(-.054795, abs=1e-6)
    targets = pm.load(Path(str(JOBS))).solve().aggregates
    design.write_text(json.dumps({"targets": {"U": targets["U"]}, "bounds": {"find": [.35, .7]}}))
    assert main(gated) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["full_rank"] and report["rank"] == 1
    assert report["params"]["find"] == pytest.approx(.55)
    assert report["stderr"] is None  # no covariance supplied
    for extra in (["--require-identified"], ["--format", "json"]):
        assert main([str(JOBS), *extra]) == 1
        assert "only to --fit" in capsys.readouterr().err


def _checks(source):
    model = pm.load(source)
    report = model.diagnose()
    assert report.metadata["source_hashes"] == model.source_hashes
    assert str(source.parent) not in json.dumps(report.to_dict(), allow_nan=False)
    checks = {c.code: (c.status, c.detail) for c in report.checks}
    assert len(checks) == len(report.checks)
    return checks


def test_static_and_recursive_diagnostics_without_policy_solve(tmp_path, monkeypatch):
    from puremacro.dsge.model import NonlinearModel

    monkeypatch.setattr(NonlinearModel, "solve", lambda *a, **kw: pytest.fail("dynamic solve"))
    source, companion, _, _ = _growth(tmp_path)
    checks = _checks(source)
    assert checks["steady_state"][0] == checks["static_rank"][0] == "pass"
    assert "4/4" in checks["static_rank"][1]
    assert "k(-1)" in checks["timing"][1] and "c(+1)" in checks["timing"][1]
    assert checks["recursive_companion"][0] == checks["recursive_domain"][0] == "pass"
    original = companion.read_text()
    companion.write_text(original.replace("[-.15,.15]", "[-.01,.01]"))
    status, detail = _checks(source)["recursive_domain"]
    assert status == "warning" and "quadrature" in detail
    companion.write_text(original.replace("[-.15,.15]", "[.01,.15]"))
    status, detail = _checks(source)["recursive_domain"]
    assert status == "warning" and "a=0" in detail
    companion.write_text(original.replace("observe k(-1), a", "observe a").replace("domain k(-1)=[.08,.35];", ""))
    assert _checks(source)["recursive_companion"][0] == "fail"


def test_singular_model_names_equations_and_weak_direction(tmp_path):
    source = tmp_path / "bad.mod"
    source.write_text("""var x y;
    model;
      [name='resource'] x+y=2;
      [name='duplicate'] 2*x+2*y=4;
    end;
    steady_state_model; x=1; y=1; end;
    """)
    status, detail = _checks(source)["static_rank"]
    assert status == "fail" and "1/2" in detail and "resource" in detail and "duplicate" in detail
    source.write_text(source.read_text().replace("x=1;", "x=2;"))
    checks = _checks(source)
    assert checks["steady_state"][0] == "fail" and "duplicate" in checks["steady_state"][1]
    assert checks["static_rank"][0] == "info"
    source.write_text("var x; model; x=.5*x(-1)+1; end; initval; x=1; end;")
    checks = _checks(source)
    assert checks["steady_state"][0] == "pass" and "Computed" in checks["steady_state"][1]
