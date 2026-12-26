"""An exact linear IRF with dated report output, with no sample generation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge.cli import run_cli

CORE = """
var x;
varexo u;
model(linear);
  x=0.8*x(-1)+u;
end;
shocks;
  var u; stderr 0.01;
end;
stoch_simul(order=1, irf=8);
"""
PROGRAM = CORE + r"""
send_irfs_to_workspace;
s=dseries();
s=[s dseries(x_u, 2018Q2, 'output')];
r=report();
@#for page in ["First","Second"]
 r=r.addPage('title',{'Response','@{page}'},'titleFormat',{'\Large\bfseries','\large\bfseries'});
 r=r.addSection('cols',2);
 r=r.addGraph('data',s.output,'title','Output', ...
              'yTickLabelPrecision',2,'showZeroLine',true,'zeroLineColor','red');
 r=r.addVspace('number',1);
 r=r.addSection('cols',1);
 r=r.addTable('range',2018Q3:2019Q2,'precision',5);
 r=r.addSeries('data',s.output);
@#endfor
r.write();
r.compile();
"""


def test_quarterly_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Path("study.mod")
    p.write_text(PROGRAM)
    report = pm.dynare.inspect(p)
    assert report.exit_code == 0, report.suggestions()
    assert report.compatibility()["commands"] == ["stoch_simul", "report"]
    assert report.statements[-1].location.line == 12
    result = pm.dynare(p)
    assert list(tmp_path.iterdir()) == [tmp_path / p]
    assert result.commands_executed == ("stoch_simul", "report")
    assert result.report.pages == len(result.report.tables) == 2
    assert result.report.pdf.startswith(b"%PDF-")
    assert result.report.pdf.count(b"/Type /Page ") == 2
    assert result.report.tables[0].index.equals(pd.period_range("2018Q3", "2019Q2", freq="Q"))
    expected = 0.01 * 0.8**np.arange(8)
    np.testing.assert_allclose(result.report.series["s.output"], expected)
    np.testing.assert_allclose(result.report.tables[0].output, expected[1:5])
    result.report.save("selected.pdf")
    assert Path("selected.pdf").read_bytes() == result.report.pdf
    assert run_cli(["execute", str(p), "--quiet", "--outdir", "out"]) == 0
    assert Path("out/report.pdf").read_bytes().startswith(b"%PDF-")
    np.testing.assert_allclose(pd.read_csv("out/report_table_1.csv").output, expected[1:5])


@pytest.mark.parametrize("before,after", [
    ("[s dseries", "[s\ndseries"), ("s=dseries();", "dseries=dseries();"),
    ("2018Q3", "2018Q1"), ("2019Q2", "2022Q4"), ("x_u", "x_v"),
    ("'data',s.output", "'data',s.other"), ("'precision',5", "'precision',-1"),
    ("r.compile();", "r.compile(); system('exit');"), ("r.write();", "r.write('auto.pdf');"),
    ("'title','Output'", "'title','A','title','B'"), ("r.addPage", "r.savePage"),
    ("stoch_simul(order=1, irf=8);", ""), ("'Output'", "rand()"),
    ("'cols',2", "'cols',0"), ("'showZeroLine',true", "'showZeroLine',1"),
    ("r=r.addSeries('data',s.output);", ""), ("irf=8", "irf=0"),
])
def test_reject_unsupported_report_before_execution(before, after, tmp_path):
    path = tmp_path / "study.mod"
    path.write_text(PROGRAM.replace(before, after))
    report = pm.dynare.inspect(path)
    assert report.exit_code
    assert any(i.code == "REPORT_FORMAT" for i in report.issues)
    with pytest.raises(ValueError):
        pm.dynare(path)


def test_comments_are_not_reports(tmp_path):
    path = tmp_path / "comment.mod"
    path.write_text("/*\nsend_irfs_to_workspace;\n*/\n"+CORE+"%send_irfs_to_workspace;")
    assert pm.dynare(path).report is None


def test_ambiguous_impulse_names_and_shadowing(tmp_path):
    path = tmp_path / "study.mod"
    source = """var x x_a; varexo a_b b;
    model(linear); x=.5*x(-1)+a_b; x_a=.3*x_a(-1)+b; end;
    shocks; var a_b=.04; var b=.01; end; stoch_simul(order=1,irf=8) x;
    """
    path.write_text(source)
    with pytest.raises(ValueError, match="Ambiguous IRF"):
        pm.dynare.theoretical(path)
    path.write_text(PROGRAM.replace(CORE, source).replace("x_u,", "x_a_b,"))
    assert pm.dynare.inspect(path).exit_code
    path.write_text(PROGRAM.replace("s=dseries();", "x_u=dseries(); s=dseries();"))
    assert pm.dynare.inspect(path).exit_code


def test_half_away_from_zero():
    from puremacro.dsge._reporting import _display
    assert _display(2.25, 1) == "2.3"
    assert _display(-2.25, 1) == "-2.3"
