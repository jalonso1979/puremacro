"""Explicit structural extraction, without any observation generation."""
from hashlib import sha256

import numpy as np
import pytest

import puremacro as pm

MODEL = """var y;
varexo e;
parameters rho;
rho = .8;
model(linear);
 y = rho*y(-1)+e;
end;
shocks;
 var e; stderr .01;
end;
stoch_simul(order=1, periods=500, irf=0) y;
"""


def test_theory_only_is_explicit_and_retains_source(tmp_path, monkeypatch):
    from puremacro.dsge.build import LinearModel

    def forbidden(*a, **kw):
        pytest.fail("Structural extraction must not invoke the simulation command")

    p = tmp_path/"theory.mod"
    p.write_text(MODEL+"datatomfile('sample',{'y'});\nfigure('Example');\n")
    assert pm.dynare.inspect(p).exit_code
    monkeypatch.setattr(LinearModel, "stoch_simul", forbidden)
    r = pm.dynare.theoretical(p, params={"rho": .9})
    assert r.requested_periods == 500 and r.route == "stoch_simul"
    assert r.source_hashes[str(p.resolve())] == sha256(p.read_bytes()).hexdigest()
    assert any("after stoch_simul" in x for x in r.omissions)
    np.testing.assert_allclose(r.irfs["y_e"], .01*.9**np.arange(40))
    assert list(tmp_path.iterdir()) == [p]


def test_structural_mode_keeps_macro_branch_and_horizon(tmp_path):
    p = tmp_path/"theory.mod"
    include = tmp_path/"active.inc"
    include.write_text(MODEL.replace("irf=0", "irf=7"))
    p.write_text('@#if active\n@#include "active.inc"\n@#else\nsystem("bad");\n@#endif\n')
    r = pm.dynare.theoretical(p, defines={"active": True})
    assert r.source_hashes[str(include.resolve())] == sha256(include.read_bytes()).hexdigest()
    np.testing.assert_allclose(r.irfs["y_e"], .01*.8**np.arange(7))
    with pytest.raises(ValueError):
        pm.dynare.theoretical(p, defines={"active": False})


@pytest.mark.parametrize("text", [
    MODEL.replace("rho =", "system('bad'); rho ="),
    MODEL.replace("stoch_simul", "steady;rho=.3;stoch_simul"),
    MODEL.replace("order=1", "order=42"), MODEL.split("stoch_simul")[0],
    MODEL.replace("order=1", "unsupported=1"),
])
def test_early_incompatibilities_remain_blocked(tmp_path, text):
    p = tmp_path/"theory.mod"
    p.write_text(text)
    with pytest.raises(ValueError):
        pm.dynare.theoretical(p)


def test_theoretical_cli(tmp_path):
    import json
    import pandas as pd
    from puremacro.dsge.cli import run_cli
    p = tmp_path / "program.mod"
    p.write_text(MODEL)
    folder = tmp_path / "out"
    assert run_cli(["execute", str(p), "--theoretical", "--outdir", str(folder), "--quiet"]) == 0
    info = json.loads((folder/"command_summary.json").read_text())
    assert info["status"] == "structural" and info["requested_periods"] == 500
    np.testing.assert_allclose(pd.read_csv(folder/"irfs.csv").y_e, .01*.8**np.arange(40))
