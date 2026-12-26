"""Dynare files as stored on disk, and the difference between horizons and counts."""
import hashlib

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import load_mod
from puremacro.dsge.cli import run_cli

MODEL = """var x; varexo u;
model(linear); x = .7*x(-1)+u; end;
shocks; var u; stderr .02; end;
"""


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "cp1252"])
def test_source_bytes_and_include_are_unchanged(tmp_path, codec):
    root, inc = tmp_path/"root.mod", tmp_path/"stock.inc"
    inc.write_bytes(("/* Galí – réplicas */\r\n"+MODEL.replace("\n","\r\n")).encode(codec))
    root.write_bytes(('% Año\r\n@#include "stock.inc"\r\nstoch_simul(order=1,irf=2) x;\r\n').encode(codec))
    report = pm.dynare.inspect(root)
    assert not report.exit_code, report.summary()
    assert report.source_hashes == {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root, inc)}
    model = pm.load(root)
    assert model.source_hashes["model"] == report.source_hashes[str(root.resolve())]
    out = model.run()
    assert len(out.stoch_simul.irfs["x_u"]) == 3
    np.testing.assert_allclose(out.invocations[0].selected_result.irfs["x_u"], [.02, .014])
    assert load_mod(root, command_mode="ordered").variables[0] == "x"
    assert load_mod(root).variables[0] == "x"
    inc.write_bytes(inc.read_bytes()+b"%changed")
    with pytest.raises(ValueError, match="changed"):
        model.run()


@pytest.mark.parametrize("bad", ["var producción;", "var x (long_name='índice');",
                                 "var x (long_name='Q% ó');", 'disp("// café");'])
def test_no_fallback_for_legacy_identifiers_labels_or_host_text(tmp_path, bad):
    root = tmp_path/"source.mod"
    root.write_bytes(("% año\n"+bad+"\n"+MODEL).encode("cp1252"))
    assert pm.dynare.inspect(root).coverage == "incomplete"
    with pytest.raises(ValueError):
        pm.dynare(root)


@pytest.mark.parametrize("prefix", ["steady; ", ""])
@pytest.mark.parametrize("selection", ["", " x"])
@pytest.mark.parametrize("count", [0, 1, 8])
def test_selected_result_uses_dynare_count(tmp_path, prefix, selection, count):
    path = tmp_path/"source.mod"
    path.write_text(MODEL+prefix+f"stoch_simul(order=1,irf={count}){selection};")
    run = pm.dynare(path)
    result = run.invocations[-1].selected_result
    if count:
        np.testing.assert_allclose(result.irfs["x_u"], .02*.7**np.arange(count))
        assert len(run.stoch_simul.irfs["x_u"]) == count+1
    else:
        assert not result.irfs


def test_selected_dates_and_stationary_moments_on_presolved_model():
    source = MODEL.replace("var x;", "var x price;").replace(
        "x = .7*x(-1)+u;", "x = .7*x(-1)+u; price=price(-1)+x;")
    with pytest.warns(RuntimeWarning, match="(?i)unit"):
        solved = load_mod(source+"stoch_simul(order=1,irf=2) x price;", command_mode="ordered")
        result = solved.execute_mod_commands(ordered=True).invocations[0].selected_result
    np.testing.assert_allclose(result.irfs["price_u"], [.02, .034])
    cov = result.theoretical_moments.covariance
    assert cov.loc["x", "x"] == pytest.approx(.02**2 / (1 - .7**2))
    assert cov["price"].isna().all()


def test_ordered_cli_exports_declared_dates(tmp_path):
    path = tmp_path/"source.mod"
    path.write_text(MODEL+"stoch_simul(order=1,irf=3) x;")
    out = tmp_path/"out"
    assert run_cli(["execute", str(path), "--outdir", str(out), "--quiet"]) == 0
    np.testing.assert_allclose(pd.read_csv(out/"irfs.csv")["x_u"], .02*.7**np.arange(3))
