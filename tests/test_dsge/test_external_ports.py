"""Pure Python helper compilation and explicitly trusted host execution."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import DynareRun, inspect_mod, load_mod, run_dynare
from puremacro.dsge.cli import run_cli

SOURCE = """var y k z;
varexo e;
parameters alpha beta rho;
alpha = 0.33;
beta = 0.95;
rho = 0.8;
external_function(name=net_output, nargs=3);
model;
    y = net_output(k(-1),z,alpha);
    k = beta*alpha*y;
    z = rho*z(-1)+e;
end;
steady_state_model;
    z = 0;
    k = (alpha*beta)^(1/(1-alpha));
    y = net_output(k,z,alpha);
end;
shocks; var e; stderr 0.01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
HELPER = """function y = net_output(k, z, alpha)
    productive = k.^alpha;
    y = exp(z).*productive;
end
"""
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def growth(tmp_path):
    project = tmp_path / "trusted folder"
    project.mkdir()
    (project / "net_output.m").write_bytes(HELPER.replace("\n", "\r\n").encode())
    model = project / "port_growth.mod"
    model.write_text(SOURCE)
    return model


def test_scalar_algebra_preserves_timing_derivatives_and_bytes(growth, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected host call"))
    report = inspect_mod(growth, ordered=True)
    assert report.exit_code == 0 and len(report.source_hashes) == 2
    helper = growth.with_name("net_output.m")
    assert report.source_hashes[str(helper)] == sha256(helper.read_bytes()).hexdigest()
    model = pm.load(growth)
    result = model.run()
    assert result.check.is_determinate
    kbar = (.33*.95)**(1/(1-.33))
    assert result.steady["k"] == pytest.approx(kbar)
    np.testing.assert_allclose(result.stoch_simul.irfs["y_e"].iloc[:2],
                               .01*kbar**.33*np.array([1, .33+.8]), atol=1e-13, rtol=0)
    direct = load_mod(growth)
    np.testing.assert_allclose(direct.irf("e", size=.01, horizon=8).k,
                               result.stoch_simul.irfs["k_e"], atol=1e-13)
    solution = pm.load(growth, params={"alpha": .25}).solve(order=2)
    assert solution.first_order.steady_state.k == pytest.approx((.25*.95)**(1/(1-.25)))
    helper.write_text(HELPER.replace(".*", "*"))
    with pytest.raises(ValueError, match="changed"):
        model.run()


def test_base_ten_helper_compilation(growth):
    helper = growth.with_name("net_output.m")
    helper.write_text(HELPER.replace("exp(z)", "exp(log10(exp(z))*log(10))"))
    result = pm.load(growth).run()
    np.testing.assert_allclose(result.stoch_simul.irfs["y_e"].iloc[0],
                               .01 * (.33*.95)**(.33/(1-.33)), atol=1e-13, rtol=0)


def test_nested_scalar_helper_and_integer_argument(growth):
    growth.with_name("scale.m").write_text("function v=scale(x)\nv=2*x;\nend\n")
    growth.write_text("external_function(name=scale);\n" + SOURCE.replace(
        "rho = 0.8;", "rho = scale(scale(1))/5;"))
    assert pm.load(growth).spec.parameter_values["rho"] == pytest.approx(.8)


@pytest.mark.parametrize("body", [
    "%{\nout = x;\n%}", "var=x; VAR=z; out=VAR-var;",
    "out = diff(x);", "out = DIFF (x);", "out = 1" + "0"*500 + ";",
    "out = f(x);", "out = data(1);", "out = x + secret;", "out = x; save secrets;",
    "system('echo unsafe'); out=x;", "out = [x,x];", "out = 1; out = x;",
    "out = x^2^3;", "out = x; if x>0; out=x; end;", "out = exp(x, x);",
    "out = x; function g=second(x); g=x; end;", "out = x + NaN;", "out = x // 2;",
])
def test_general_code_never_silently_runs(growth, body):
    growth.with_name("net_output.m").write_text("function out=net_output(x,z,a)\n"+body+"\nend")
    report = inspect_mod(growth, ordered=True)
    assert report.exit_code and "external_function" in report.summary()
    with pytest.raises(ValueError, match="external_function"):
        pm.load(growth)
    with pytest.raises(ValueError, match="external_function"):
        load_mod(growth)


@pytest.mark.parametrize("substitution", [
    "name=net_output,nargs=2", "name=net_output,nargs=1.5", "name=net_output",
    "name=net_output,nargs=3,first_deriv_provided", "name=net_output,name=net_output",
])
def test_unsupported_external_declarations(growth, substitution):
    growth.write_text(SOURCE.replace("name=net_output, nargs=3", substitution))
    assert inspect_mod(growth, ordered=True).exit_code > 0


def test_missing_linked_and_modified_helpers(growth, tmp_path):
    helper = growth.with_name("net_output.m")
    moved = helper.rename(tmp_path / "net_output.m")
    assert inspect_mod(growth, ordered=True).exit_code > 0
    helper.symlink_to(moved)
    assert inspect_mod(growth, ordered=True).exit_code > 0


def test_missing_trust_is_a_no_write_operation(growth, tmp_path):
    output = tmp_path / "host"
    for unsafe in (False, 1, "yes"):
        with pytest.raises(ValueError, match="trusted"):
            run_dynare(growth, trusted=unsafe, outdir=output)
    assert run_cli(["external", str(growth), "--outdir", str(output)]) == 2
    assert not output.exists()


@pytest.mark.parametrize("options", [
    dict(engine="python"), dict(defines={"A":"x;"}), dict(defines={"a()":3}),
    dict(defines={"A":float("inf")}), dict(timeout=0), dict(timeout=float("nan")),
])
def test_validate_before_staging(growth, tmp_path, options):
    with pytest.raises(ValueError):
        run_dynare(growth, trusted=True, outdir=tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()


def test_inspection_and_occbin_exports(tmp_path, capsys):
    course = ROOT / "curso"
    estimation = str(course / "modelos/a4_estimacion_tecnologias.mod")
    args = ["inspect", estimation, "--ordered", "--format", "json"]
    assert run_cli(args) == 1
    assert "DATA_REQUIRED" in capsys.readouterr().out
    assert run_cli(args + ["--data-root", str(course)]) == 0
    report = json.loads(capsys.readouterr().out)
    csv = course / "notebooks/data_curso/a4_tecnologias_obs.csv"
    assert report["source_hashes"][str(csv)] == sha256(csv.read_bytes()).hexdigest()
    model = str(ROOT / "puremacro/dsge/_references/two_floors.mod")
    args = ["inspect", model, "--ordered", "-DDATED=1", "--format", "json"]
    assert run_cli(args) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["constraints"] == ["RATE", "INV"]
    assert checked["horizon"] == 40
    assert run_cli(args + ["--data-root", str(course)]) == 2
    assert run_cli(["execute", model, "-DDATED=1", "--outdir", str(tmp_path), "--quiet"]) == 0
    summary = json.loads((tmp_path/"command_summary.json").read_text())
    assert checked["surprises"] == summary["surprises"]
    assert summary["regimes"]["3"] == ["RATE", "INV"]
    assert len(summary["surprises"]) == 6 and "shock_period" not in summary
    assert "bind_RATE,bind_INV" in (tmp_path/"occbin_regimes.csv").read_text()
    assert (tmp_path/"occbin_expected_next.csv").exists()


def with_inactive_shock(source):
    return (source.replace("varexo e;", "varexo e dormant;")
            .replace("z(-1)+e;", "z(-1)+e+dormant;")
            .replace("stderr 0.01;", "stderr 0.01; var dormant = 0;"))


@pytest.mark.parametrize("inactive", [False, True])
def test_comparison_uses_every_selected_date_including_the_last(growth, inactive):
    # The technology response is known analytically, even without Octave.
    source = with_inactive_shock(SOURCE) if inactive else SOURCE
    growth.write_text(source.replace("irf=8,nograph);", "irf=8,nograph) z;"))
    model = pm.load(growth)
    k = (.33*.95)**(1/(1-.33))
    theory = DynareRun(
        engine="analytical", version="", dynare_version="", project_root=growth.parent,
        model=growth.name, defines={}, log="", outdir=None,
        source_hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in growth.parent.iterdir()},
        steady=pd.Series({"k": k, "y": k**.33, "z": 0.}),
        irfs=pd.DataFrame({"z_e": .01 * .8**np.arange(8)}),
    )
    errors = theory.compare(model)
    assert errors["count"].to_list() == [3, 8]
    assert errors.max_abs_error.max() < 1e-12
    with pytest.raises(ValueError, match="labels"):
        replace(theory, irfs=theory.irfs.rename(columns={"z_e": "z_dormant"})).compare(model)
    changed = theory.irfs.copy()
    changed.loc[7, "z_e"] += .001
    discrepancy = replace(theory, irfs=changed).compare(model).loc["irfs"]
    assert discrepancy.horizon == 7
    assert discrepancy.max_abs_error == pytest.approx(.001)
    for wrong in (theory.irfs.iloc[:-1], theory.irfs.set_axis(range(1, 9))):
        with pytest.raises(ValueError, match="horizon"):
            replace(theory, irfs=wrong).compare(model)


native = pytest.mark.skipif(not os.environ.get("DYNARE_MATLAB") or not shutil.which("octave-cli"),
                            reason="Optional live comparison needs installed Dynare and Octave")


@native
def test_native_comparison_excludes_only_inactive_shocks(growth):
    growth.write_text(with_inactive_shock(SOURCE))
    result = run_dynare(growth, project_root=growth.parent, trusted=True)
    assert set(result.irfs) == {"k_e", "y_e", "z_e"}
    errors = result.compare(pm.load(growth))
    assert errors["count"].to_list() == [3, 24]
    assert errors.max_abs_error.max() < 1.e-10


@native
def test_unchanged_file_runs_in_both_engines(growth, tmp_path):
    output = tmp_path / "saved"
    result = run_dynare(growth, project_root=growth.parent, outdir=output, trusted=True)
    errors = result.compare(pm.load(growth))
    assert errors["count"].to_list() == [3, 24]
    assert errors.max_abs_error.max() < 1.e-10
    assert len(list(growth.parent.iterdir())) == 2
    assert (output / "workspace.json").exists()
    with pytest.raises(FileExistsError):
        run_dynare(growth, outdir=output, trusted=True)
    with pytest.raises(ValueError, match="overrides"):
        result.compare(pm.load(growth, params={"beta": .96}))
    growth.write_text(SOURCE + "\n")
    with pytest.raises(ValueError, match="differs"):
        result.compare(pm.load(growth))


@native
def test_host_only_statements_run_in_copy(growth, tmp_path):
    out = tmp_path/"run"
    growth.write_text(SOURCE + """
verbatim;
oo_.irfs.y_e(8) = 1e-19;
fid=fopen('own.txt','w');
fprintf(fid,'%.9f',sum(oo_.irfs.y_e));
fclose(fid);
end;
""")
    assert inspect_mod(growth, ordered=True).exit_code
    assert run_cli(["external", str(growth), "--project-root", str(growth.parent), "--trusted",
                    "--outdir", str(out)]) == 0
    assert not (growth.parent/"own.txt").exists()
    assert float((out/"project/own.txt").read_text()) > 0
    assert json.loads((out/"run.json").read_text())["status"] == "completed"
    assert (out/"irfs.csv").exists()
    summary = json.loads((out/"workspace.json").read_text())
    assert float(summary["irfs"]["y_e"][-1]) == 1.e-19


@native
def test_host_failure_retains_log(growth, tmp_path):
    growth.write_text("var y; model; y=missing_symbol; end;")
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="exited"):
        run_dynare(growth, trusted=True, outdir=out)
    assert json.loads((out/"run.json").read_text())["status"] == "failed"
    assert "missing_symbol" in (out/"engine.log").read_text()
