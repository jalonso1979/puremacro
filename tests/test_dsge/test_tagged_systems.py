"""Separate steady-state and dynamic equations with native Dynare checks."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod, read_mod
from puremacro.dsge.build import SteadyStateError
from puremacro.dsge.cli import run_cli
from puremacro.dsge.dynare import parse_mod

ROOT = Path(__file__).resolve().parents[2]
GROWTH = ROOT / "puremacro/dsge/_references/tagged_growth.mod"
FIXTURES = ROOT / "tests/fixtures/dynare_irf"
ANCHOR = """var x; varexo e; parameters target; target=0;
model;
  [dynamic,name='law'] x=.5*x(-1)+.5*x(-1)^2+e;
  [static,name='anchor'] x=target;
end;
initval; x=0; end;
"""


@pytest.mark.parametrize("entry", ["file", "spec", "ordered"])
def test_growth_native_static_and_dynamic(entry):
    ref = json.loads((FIXTURES / "tagged_growth.json").read_text())
    control = json.loads((FIXTURES / "tagged_growth_check.json").read_text())
    before = sha256(GROWTH.read_bytes()).hexdigest()
    assert ref["source_sha256"] == control["source_sha256"] == before
    assert ref["dynare_version"] == control["dynare_version"] == "7.2"
    assert inspect_mod(GROWTH, ordered=True).declarations["equations"] == 4
    if entry == "ordered":
        r = load_mod(GROWTH, command_mode="ordered").execute_mod_commands(ordered=True)
    elif entry == "file":
        model = pm.load(GROWTH)
        r = model.run()
        assert model.structure(static=True) == r.invocations[0].result
        assert model.structure(all_dates=True) == r.invocations[1].result
        assert model.source_hashes == {"model": before}
        assert model.solve(method="perturbation").steady_state.to_dict() == pytest.approx(
            ref["steady_state"], abs=1e-12)
        with pytest.raises(ValueError, match="companion"):
            model.solve(method="projection")
    else:
        r = read_mod(GROWTH).execute_mod_commands()
    assert sha256(GROWTH.read_bytes()).hexdigest() == before
    static, dynamic = (inv.result for inv in r.invocations[:2])
    assert static.system == "static" and dynamic.system == "dynamic"
    assert static.equations[1].name == "steady saving" and static.equations[1].line == 13
    assert dynamic.equations[1].name == "Euler" and dynamic.equations[1].line == 11
    assert Path(dynamic.equations[1].source) == GROWTH
    assert static.blocks == (("a",), ("y", "k"), ("c",))
    assert dynamic.blocks == (("a",), ("y", "c", "k"))
    assert dynamic.incidence(1).loc["Euler"].tolist() == [True, True, False, False]
    assert dynamic.incidence(-1).loc["technology", "k"]
    assert static.incidence().loc["steady saving"].tolist() == [True, False, True, False]
    initial = r.invocations[2].result
    assert initial.index.tolist() == ["goods market", "Euler", "technology", "productivity"]
    np.testing.assert_allclose(initial, control["initial_residuals"], atol=1e-14, rtol=0)
    assert r.steady.to_dict() == pytest.approx(ref["steady_state"], abs=1e-12)
    assert r.resid.abs().max() < 1e-12
    assert r.model_diagnostics.static_rank == 4 and r.check.is_determinate
    assert r.stoch_simul.simulated_moments is None
    for name, expected in ref["irfs"].items():
        np.testing.assert_allclose(r.stoch_simul.irfs[name+"_e"].loc[0:7], expected, atol=1e-12, rtol=0)


def test_signed_residuals_and_unit_root_normalization():
    s = read_mod("""var x; varexo e; model(linear, block);
        [static] x=3;
        [dynamic] x=x(-1)+e;
    end; initval; x=9; end; resid; steady; model_diagnostics;""")
    assert s.static_residuals([9]).item() == 6
    assert s.residuals([9], [9], [9], [0]).item() == 0
    out = s.execute_mod_commands()
    assert out.steady.x == 3 and out.resid.iloc[0] == 6
    assert out.model_diagnostics.static_rank == 1


def test_recalibration_does_not_reuse_another_root():
    model = read_mod(ANCHOR)
    assert model.solve().steady(params={"target": 1}).x == pytest.approx(1)
    assert model.recalibrate({"target": 1}).steady()["x"] == 1
    assert model.steady()["x"] == 0


def test_replacement_cannot_mask_a_false_expansion_point():
    model = read_mod(ANCHOR).recalibrate({"target": 2})
    assert model.steady() == {"x": 2}
    with pytest.raises(SteadyStateError, match="violates the dynamic"):
        model.solve()
    bad = ANCHOR.replace("x=target", "x=log(x-1)").replace("initval", "steady_state_model")
    with np.errstate(invalid="ignore"), pytest.raises(SteadyStateError):
        read_mod(bad).solve()


def test_impossible_terminal_condition_and_misleading_static_root():
    src = "var x; varexo e; model; [dynamic] x=.5*x(-1)+e; [static] x^2=-1; end; initval; x=0; end;"
    with pytest.raises(SteadyStateError, match="no verified equilibrium"):
        read_mod(src).solve_perfect_foresight(periods=4, y_init=[0], endval={"e": 1})
    bad = read_mod(src.replace("x^2=-1", "x=1") + "steady; model_diagnostics;")
    assert not bad.execute_mod_commands().model_diagnostics.passed


def test_two_pairs_with_mixed_order_local_and_lag_auxiliary(tmp_path):
    included = tmp_path / "equations.inc"
    included.write_text("""model;
    # scale = 2*alpha;
    [static, name='first anchor'] x=scale;
    [dynamic, name='x law'] x=x(-2)+e;
    y=2*x;
    [dynamic, name='z law'] z=z(-1);
    [static, name='second anchor'] z=7;
    end;""")
    path = tmp_path / "system.mod"
    path.write_text('var x y z; varexo e; parameters alpha; alpha=.5;\n@#include "equations.inc"\nsteady;')
    model = pm.load(path, params={"alpha": 2})
    assert len(model.spec.variables) == 4
    dynamic, static = model.structure(), model.structure(static=True)
    assert [r.line for r in dynamic.equations] == [4, 5, 6, None]
    assert [r.line for r in static.equations] == [3, 5, 7, None]
    assert static.equations[2].source == str(included)
    assert model.run().steady.tolist() == pytest.approx([4, 8, 7, 4])
    included.write_text("model; x=0; end;")
    with pytest.raises(ValueError, match="changed"):
        model.run()


@pytest.mark.parametrize("rows", [
    "[static] x=1;", "[dynamic] x=x(-1);", "[static,dynamic] x=1;",
    "[static] x=x(-1); [dynamic] x=x(-1);",
    "# l=x(+1); [static] x=l; [dynamic] x=x(-1);",
    "[static=true] x=1; [dynamic] x=x(-1);",
    "[static] # l=1; x=l;", "# l=1; # l=2; x=l;",
])
def test_malformed_tags_and_locals_fail_at_source(rows):
    source = "var x;\nmodel;\n" + rows + "\nend;"
    report = inspect_mod(source, ordered=True)
    assert report.exit_code != 0
    assert report.issues[0].location.line == 3
    for reader in (read_mod, parse_mod):
        with pytest.raises(ValueError):
            reader(source)


def test_incidence_exports_and_invalid_options(tmp_path):
    assert run_cli(["execute", str(GROWTH), "--outdir", str(tmp_path)]) == 0
    assert (tmp_path / "invocation_0_model_info_incidence.csv").is_file()
    assert "Euler,True,True" in (tmp_path / "invocation_1_model_info_incidence_lead.csv").read_text()
    with pytest.raises(ValueError, match="date"):
        pm.load(GROWTH).structure().incidence(2)
    with pytest.raises(ValueError, match="mutually exclusive"):
        pm.load(GROWTH).structure(all_dates=True, static=True)


def test_block_macro_port_without_rewriting(tmp_path):
    path = tmp_path / "countries.mod"
    path.write_text("""@#define countries = ["H", "F"]
@#for co in countries
var y_@{co};
varexo e_@{co};
@#endfor
model(block);
@#for co in countries
y_@{co} = .5*y_@{co}(-4)+e_@{co};
@#endfor
end;
model_info;
model_info(incidence,block_dynamic);
model_info(incidence,block_static);
""")
    report = pm.load(path).run()
    assert report.commands_executed == ("model_info",)*3
    assert [i.result.system for i in report.invocations] == ["dynamic", "dynamic", "static"]
    assert all(i.result.structural_rank == 8 for i in report.invocations)
    assert sum(v.auxiliary for v in report.model_info.variables) == 6



def test_auto_selection_follows_active_include_and_preserves_contextual_names(tmp_path):
    root = tmp_path / "select.mod"
    included = tmp_path / "floor.inc"
    included.write_bytes((GROWTH.parent / "investment_floor.mod").read_bytes())
    root.write_text("""@#ifdef FLOOR
@#include "floor.inc"
@#else
var bellman;
model; bellman=1; end;
steady;
@#endif
""")
    base = pm.load(root)
    assert base.kind == "dynare" and base.run().steady.bellman == 1
    switched = pm.load(root, defines={"FLOOR": True, "CHOQUE_EQUIPO": 1})
    assert switched.kind == "occbin" and switched.run().binding_periods == 3
    included.write_text("end;")
    with pytest.raises(ValueError, match="changed"):
        switched.run()


def test_macro_options_are_inputs_and_leave_original_locations_intact(tmp_path):
    path = tmp_path / "study.mod"
    path.write_text("""var y;
model;
@#ifdef ALTERNATE
y = @{ALTERNATE}+.5*y(-1);
@#else
y = 1+.5*y(-1);
@#endif
end;
steady;
""")
    args = {"ALTERNATE": 3}
    default = pm.load(path)
    switched = pm.load(path, defines=args)
    args.clear()
    assert switched.defines == {"ALTERNATE": 3}
    assert default.source_hashes == switched.source_hashes
    assert default.structure().equations[0].line == 6
    assert switched.structure().equations[0].line == 4
    left, right = default.run(), switched.run()
    assert left.steady.y == 2 and right.steady.y == 6
    assert right.invocations[0].input_fingerprint != left.invocations[0].input_fingerprint
    assert pm.load(path, defines={"ALTERNATE": 0}).run().steady.y == 0
    for bad in [{"X": float("nan")}, {"X": "2; end;"}, {"bad name": 2}]:
        assert inspect_mod(path, defines=bad, ordered=True).exit_code != 0
        with pytest.raises(ValueError):
            pm.load(path, defines=bad)


@pytest.mark.parametrize("name,switch,binding", [("default", {}, 0), ("equipment", {"CHOQUE_EQUIPO": 1}, 3)])
def test_original_course_program_and_packaged_copy_are_identical(name, switch, binding):
    src = ROOT / "curso/modelos/a4_inversion_occbin.mod"
    assert src.read_bytes() == (GROWTH.parent / "investment_floor.mod").read_bytes()
    control = json.loads((FIXTURES / "occbin_investment.json").read_text())
    model = pm.load(src, defines=switch)
    assert model.source_hashes == {"model": control["source_sha256"]}
    assert model.kind == "occbin" and model.diagnose(strict=True).passed
    result = model.run()
    assert result.converged and result.binding_periods == binding
    assert result.max_residual < 1e-12
    assert list(result.path.columns) == control["variables"]
    np.testing.assert_allclose(result.path, control[name]["piecewise"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.linear_path, control[name]["linear"], atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="surprise"):
        model.run(sigma=1)
    with pytest.raises(ValueError, match="OccBin options"):
        model.solve(order=2)
