"""Replay the same unedited investment file and shocks as Dynare 7.2."""
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pytest

from puremacro.dsge import OccBinMod, OccBinModResult, read_occbin_mod
from puremacro.dsge.build import ModelError


ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "curso/modelos/a4_inversion_occbin.mod"
PACKAGED = files("puremacro.dsge").joinpath("_references/investment_floor.mod")
SOURCE = PACKAGED.read_text(encoding="utf-8")
ORACLE = json.loads((ROOT / "tests/fixtures/dynare_irf/occbin_investment.json").read_text())


@pytest.mark.parametrize(("case", "defines", "shock", "size", "count"), [
    ("default", None, "e_a", .90, 0),
    ("equipment", {"CHOQUE_EQUIPO": 1}, "e_q", .70, 3),
])
def test_occbin_path_matches_native_dynare_72(case, defines, shock, size, count):
    raw = COURSE.read_bytes()
    assert raw == PACKAGED.read_bytes() and sha256(raw).hexdigest() == ORACLE["source_sha256"]
    spec = read_occbin_mod(COURSE, defines=defines)
    assert isinstance(spec, OccBinMod)
    assert spec.source_hashes == {str(COURSE): ORACLE["source_sha256"]}
    assert spec.shocks == ("e_a", "e_q")
    assert spec.shock == shock and spec.shock_size == pytest.approx(np.log(size))
    assert spec.constraint_name == "INV" and list(spec.variables) == ORACLE["variables"]
    result = spec.run()
    assert isinstance(result, OccBinModResult)
    assert result.converged and result.binding_periods == count
    assert result.max_residual < 1e-12
    assert result.linear_path.index.equals(result.path.index)
    assert list(result.path.index) == list(range(1, 161))
    assert list(result.path.columns) == list(result.linear_path.columns) == ORACLE["variables"]
    data = ORACLE[case]
    np.testing.assert_allclose(result.path, data["piecewise"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.linear_path, data["linear"], rtol=0, atol=1e-12)
    starts = np.atleast_1d(data["regimes"]["regimestart"])
    states = np.atleast_1d(data["regimes"]["regime"])
    history = np.repeat(states, np.diff(np.r_[starts, 161]))
    np.testing.assert_array_equal(result.regimes, history)
    assert result.path.j.min() >= -.025 - 1e-12
    assert result.path.xi.min() >= -1e-12
    np.testing.assert_allclose((result.path.j + .025)*result.path.xi, 0., atol=1e-12)


def test_occbin_loading_never_solves_and_bound_tracks_calibration(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected solve")

    monkeypatch.setattr("puremacro.dsge.occbin_mod._declared_regime_solver", forbidden)
    monkeypatch.setattr("puremacro.dsge.model.NonlinearModel.solve", forbidden)
    spec = read_occbin_mod(SOURCE, params={"delta": .04})
    assert spec.parameter_values["delta"] == .04
    assert spec.constraint.threshold == pytest.approx(-.04-1.e-9)
    spec.constraint.threshold = 100.
    assert spec.constraint.threshold == pytest.approx(-.04-1.e-9)
    with pytest.raises(ModelError, match="Unknown parameters"):
        read_occbin_mod(SOURCE, params={"wrong": 1.})


def test_setting_macro_in_the_file_gives_the_same_regime():
    spec = read_occbin_mod("@#define CHOQUE_EQUIPO = 1\n" + SOURCE)
    result = spec.run()
    assert result.regimes[:5] == [1, 1, 1, 0, 0]
    np.testing.assert_allclose(result.path, ORACLE["equipment"]["piecewise"], rtol=0, atol=1e-12)


def test_explicit_source_selection_preserves_bytes_and_refuses_stale_includes(tmp_path):
    root = tmp_path / "investment.mod"
    sibling = tmp_path / "source.inc"
    root.write_bytes(b'@#include "source.inc"\r\n')
    sibling.write_bytes(SOURCE.replace("\n", "\r\n").encode())
    spec = read_occbin_mod(root)
    assert spec.source_hashes == {str(p.resolve()): sha256(p.read_bytes()).hexdigest()
                                  for p in (root, sibling)}
    sibling.write_text(SOURCE.replace(".025", ".03"))
    with pytest.raises(ModelError, match="changed"):
        spec.run()


def test_short_horizon_preserves_failure_when_terminal_constraint_binds():
    spec = read_occbin_mod(SOURCE.replace("160", "2"), defines={"CHOQUE_EQUIPO": 1})
    with pytest.warns(UserWarning, match="last simulated period"):
        result = spec.run()
    assert not result.converged
    assert len(result.path) == 2


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("model(linear)", "model(bogus_opt)", "Expected"),
    ("model(linear)", "initval; a=0; end; model(linear)", "Unsupported declaration"),
    ("rk=1/beta", "rk=a/beta", "linear OccBin"),
    ("k(-1)+j", "k(-25)+j", "timing"),
    ("k(-1)+j", "k(-1)*j", "linear OccBin"),
    ("rho*a(-1)", "exp(a(-1))", "linear OccBin"),
    ("a=rho", "a=1+rho", "zero steady state"),
    ("[name='piso',relax='INV']", "[name='piso',static='INV']", "tag"),
    ("bind='INV'", "bind='INV',bind='INV'", "duplicate"),
    ("bind='INV'", "bind='OTHER'", "adjacent"),
    ("bind='INV'", "relax='INV'", "one pair"),
    ("name 'INV';", "name 'OTH';", "does not match"),
    ("bind j", "bind j(+1)", "current variable"),
    ("bind j", "bind j+k", "current variable"),
    ("-delta-1e-9", "-k", "timing"),
    ("-delta-1e-9", "delta", "slack"),
    ("relax xi < -1e-9;", "relax xi(+1) < 0;", "current variable"),
    ("relax xi < -1e-9;", "relax xi < -1e-9; name 'OTHER';", "Expected"),
    ("shocks(surprise)", "shocks", "Expected"),
    ("var e_a;", "var eps;", "Unknown shock"),
    ("var e_a; periods 1", "var e_a; periods 0", "positive integer"),
    ("var e_a; periods 1", "var e_a; periods 2:1", "increasing"),
    ("(log(0.90));", "(log(0.90)); var e_a; periods 1; values (-.2);", "Duplicate surprise"),
    ("(log(0.90))", "a(-1)", "timing"),
    ("(log(0.90))", "calendar(1)", "timing"),
    ("(log(0.90))", "1/0", "OccBin"),
    ("occbin_setup;", "occbin_setup(foo);", "setup options"),
    ("simul_periods=160", "simul_periods=160,simul_bogus=10", "accepts only"),
    ("simul_periods=160", "simul_periods=0", "positive integer"),
    ("simul_periods=160", "simul_periods=3.5", "positive integer"),
    ("simul_periods=160", "simul_periods=10000000", "memory limit"),
    ("occbin_setup;", "stoch_simul;", "occbin_setup"),
    ("occbin_solver(simul_periods=160);", "occbin_solver(simul_periods=160); disp(x);", "trailing"),
])
def test_unsupported_features_stop_at_load(before, after, reason):
    with pytest.raises(ModelError, match=reason):
        read_occbin_mod(SOURCE.replace(before, after))


def test_stage2_lifted_occbin_features_succeed():
    assert read_occbin_mod(SOURCE.replace("model(linear)", "model(bytecode)")).run().converged
    assert read_occbin_mod(SOURCE.replace("model(linear)", "model(linear, block)")).run().converged
    recal = read_occbin_mod(SOURCE.replace("alpha=.33;", "alpha=.33; alpha=.34;"))
    assert recal.parameter_values["alpha"] == pytest.approx(0.34)
    lag2 = read_occbin_mod(SOURCE.replace("k(-1)+j", "k(-2)+j")).run()
    assert lag2.converged and list(lag2.path.columns) == ORACLE["variables"]
    maxit = read_occbin_mod(SOURCE.replace("simul_periods=160", "simul_periods=160,simul_maxit=15"))
    assert maxit.max_iter == 15 and maxit.run().converged
