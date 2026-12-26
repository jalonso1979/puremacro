"""Read-only recovery after host statements in otherwise ordinary .mod programs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import ModCompatibilityError, inspect_mod, load_mod, read_mod
from puremacro.dsge.cli import run_cli


BASE = """var x;
varexo e;
parameters rho;
rho=.5;
model(linear);
  [name='Output; dynamics'] x = rho *
      x(-1) + e;
end;
shocks; var e; stderr .01; end;
"""


def commands(report):
    return [s for s in report.statements if s.category == "command"]


def scripts(report):
    return [s for s in report.statements if s.category == "external/script statement"]


def test_host_assignment_records_source_and_later_diagnostics(tmp_path, monkeypatch, capsys):
    """A script cannot cause either replay route to enter the numerical parser."""
    import puremacro.dsge.dynare as dynare
    from puremacro.dsge._ast import Const

    def forbidden(*args, **kw):
        pytest.fail("Host-language recovery crossed the inspection boundary")

    path = tmp_path / "study.mod"
    assignment = "benchmark = load(['f' filesep 'results.mat'], 'oo_');"
    path.write_text(BASE + assignment + "\nassert(benchmark.oo_.y(end) > 0);\n"
                    "varobs x; estimation(datafile='gdp', not_an_option, nobs=4);\n")
    before = path.read_bytes()
    monkeypatch.setattr(dynare, "parse_mod", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Const, "eval", forbidden)
    report = pm.dynare.inspect(path)
    assert report.compatibility()["status"] == "blocked" and report.exit_code == 1
    assert report.declarations["equations"] == 1 and report.declarations["observables"] == 1
    assert {"HOST_SCRIPT", "UNSUPPORTED_STATEMENT", "UNSUPPORTED_OPTION"} <= {
        issue.code for issue in report.issues}
    statement, assertion = scripts(report)
    assert statement.excerpt == assignment and statement.status == "unsupported"
    assert assertion.location.line == 11
    issue = next(i for i in report.issues if i.code == "HOST_SCRIPT")
    assert issue.statement_index == statement.index and issue.location == statement.location
    assert (issue.location.line, issue.location.column) == (10, 1)
    estimation, = commands(report)
    assert estimation.location.line == 12 and estimation.options["nobs"] == 4
    assert estimation.option_status["not_an_option"] == "unsupported"
    assert run_cli(["inspect", str(path), "--ordered", "--format", "json"]) == 1
    assert json.loads(capsys.readouterr().out) == report.to_dict()
    for runner in (read_mod, pm.dynare, lambda p: load_mod(p, command_mode="ordered")):
        with pytest.raises(ModCompatibilityError, match="HOST_SCRIPT"):
            runner(path)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("host", [
    "column = oo_.endo_simul(1,1:end)';",
    "column = oo_.endo_simul(1,1:end).';",
    "table = [lhs, rhs;\n         rhs, lhs];",
    "values_ = [a; b]' * [a; b];",
    "table = x{1:end, {'a'; 'b'}};",
    "s = load(['left;err' filesep 'right'], 'oo_');",
    "s = struct('msg', 'it''s done; end;');",
    "s = dseries(NaN(4, 2), 2005Q1, {'a';'b'});",
    "s = 2005Q1:2019Q4;",
    "s = NaN(size(oo_.x));",
    "s = ... % comment with fake ; ] end\n  oo_.y;",
    "s = oo_.x ...\n  + oo_.y;",
    "s = f(/* comment with ; */ oo_.y, 'check;');",
    "assert(norm(oo_.x(1:end)') < .1);",
    "assert(isequal(B,[1;2]), 'expectation')",
    "assert(foo('a; stoch_simul;') == foo('a; stoch_simul;'));",
    "plot(oo_.y(:,end),'Color','b')",
    "dseries.test('steady;')",
    "clear table",
    "axis tight",
    "grid on",
    "print -depsc2 figure_one",
    r"title_string='path\\with\\escapes'",
    "title_string='economy with indivisible labor'",
    "tic",
    "[first, second] = host_call([a b; c d]);",
])
def test_balanced_delimiters_and_unambiguous_newlines(host):
    r = inspect_mod(BASE + host + "\ncheck;\n", ordered=True)
    assert r.exit_code == 1, r.summary()
    assert [s.name for s in commands(r)] == ["check"]
    script, = scripts(r)
    assert script.excerpt == host and script.status == "unsupported"
    assert {i.code for i in r.issues} <= {"UNSUPPORTED_STATEMENT", "HOST_SCRIPT"}
    assert "Output; dynamics" in next(s.excerpt for s in r.statements if s.category == "equation")


def test_inner_end_does_not_release_commands_from_a_conditional():
    block = """if any(oo_.x(1:end) < 0)
  for j = 1:size(X,1)
    trace = X(1:end,j);
    fprintf('end;')
  end
  estimation(nobs=20);
else
  stoch_simul(order=2);
end;"""
    r = inspect_mod(BASE + block + " steady;", ordered=True)
    assert r.exit_code == 1
    assert [s.excerpt for s in scripts(r)] == [block]
    assert [s.name for s in commands(r)] == ["steady"]


def test_verbatim_does_not_contribute_equations_or_commands():
    block = """verbatim;
    var = 1;
    if flag
        disp(oo_.y(1:end));
    end
    estimation(nobs=8);
end;"""
    r = inspect_mod(BASE + block + " steady;", ordered=True)
    assert r.exit_code == 1 and [i.code for i in r.issues] == ["HOST_SCRIPT"]
    assert [s.excerpt for s in scripts(r)] == [block]
    assert [s.name for s in commands(r)] == ["steady"]
    assert r.declarations["equations"] == r.declarations["variables"] == 1


def test_active_include_expansions_keep_locations_and_hashes(tmp_path):
    path = tmp_path / "root.mod"
    branch = tmp_path / "branch.inc"
    path.write_text(BASE + '@#if active\n@#include "branch.inc"\n@#endif\nsteady;')
    branch.write_bytes(b"@#for j in [1,2]\r\ncol@{j} = oo_.y(@{j},:)';\r\n@#endfor\r\ncheck;\r\n")
    inactive = pm.dynare.inspect(path, defines={"active": False})
    assert inactive.exit_code == 0
    assert list(inactive.source_hashes) == [str(path.resolve())]
    rep = pm.dynare.inspect(path, defines={"active": True})
    assert rep.exit_code == 1
    assert rep.source_hashes == {str(p.resolve()): sha256(p.read_bytes()).hexdigest()
                                 for p in (path, branch)}
    lhs, rhs = scripts(rep)
    for s in (lhs, rhs):
        assert s.location.include_chain == (str(path.resolve()), str(branch.resolve()))
        assert (s.location.source, s.location.line, s.location.column) == (str(branch.resolve()), 2, None)
    assert lhs.location.expansion_instance != rhs.location.expansion_instance
    assert [(s.name, s.location.line) for s in commands(rep)] == [("check", 4), ("steady", 13)]


@pytest.mark.parametrize("malformed", [
    "foo = [1; 2;",
    "foo = {a; b];",
    "foo = oo_.x(1,2;",
    "foo = 'unclosed;",
    "foo = 'label\ncheck;';",
    "foo = oo_.x /* unterminated",
    "foo = oo_.x",
    "foo = oo_.x steady;",
    "foo = oo_.x ... ;",
    "foo = 1 + ;",
    "foo = 1 Y;",
    "rho = oo_.x;",
    "rho = [1; 2];",
    "rho = 'caption'",
    "axis tight foo",
    "grid on +",
    "assert([1; 2]); if true\n x = y(end);",
    "if a\n if b\n disp('end');\n end;",
    "if x\n disp('done')\nend stoch_simul;",
    "if x; model; x=1; end; estimation; end;",
    "verbatim; x = f(1);",
    "verbatim; x = f(1); end",
    "function f(x)\n return;\nend;",
    "model; x = oo_.y; end;",
    "var y';",
    "initval; x = [1;2]; end;",
    "stoch_simul(order=foo.bar);",
])
def test_malformed_or_ambiguous_input_stays_incomplete(malformed):
    rep = inspect_mod(BASE + malformed + "\ncheck;", ordered=True)
    assert rep.exit_code == 2, rep.summary()
    assert "INSPECTION_INCOMPLETE" in {i.code for i in rep.issues}


def test_trailing_host_study_is_excluded_from_structure_but_still_blocks_execution(monkeypatch):
    import puremacro.dsge.dynare as dynare

    actual = dynare.parse_mod
    parsed = []

    def record(text, **kwargs):
        parsed.append(text)
        return actual(text, **kwargs)

    monkeypatch.setattr(dynare, "parse_mod", record)
    host = "while x > 0\n rho = .9;\nend\n"
    text = BASE.rstrip() + " " + host + "stoch_simul(order=1);"
    spec = read_mod(text)
    assert len(parsed) == 1 and parsed[0].strip() == BASE.strip()
    assert spec.parameter_values["rho"] == .5
    assert spec.source_hashes["<text>"] == sha256(text.encode()).hexdigest()
    with pytest.raises(ModCompatibilityError, match="HOST_SCRIPT"):
        spec.execute_mod_commands()
    with pytest.raises(ModCompatibilityError, match="HOST_SCRIPT"):
        read_mod(BASE + host + "rho = .8; stoch_simul(order=1);")
    assert len(parsed) == 1


def test_theoretical_study_only_permits_host_code_after_the_command(tmp_path):
    p = tmp_path / "model.mod"
    command = "stoch_simul(order=1, irf=4, periods=0) x;\n"
    host = "plotdata = oo_.irfs.x_e';\n"
    p.write_text(BASE + command + host)
    result = pm.dynare.theoretical(p)
    np.testing.assert_allclose(result.irfs["x_e"], .01 * .5**np.arange(4))
    assert any("after stoch_simul" in s for s in result.omissions)
    p.write_text(BASE + host + command)
    with pytest.raises(ModCompatibilityError, match="HOST_SCRIPT"):
        pm.dynare.theoretical(p)


@pytest.mark.reference
def test_unmodified_gali_reports_both_estimation_windows():
    directory = os.environ.get("DYNARE_72_EXAMPLES")
    if not directory:
        pytest.skip("Set DYNARE_72_EXAMPLES to the original Dynare examples directory")
    p = Path(directory).resolve() / "estimation" / "gali_2015.mod"
    assert sha256(p.read_bytes()).hexdigest() == "2ca3b3c80aa981608e4ee1161ce6c911948525fdcad1d78ca4042f4c9d17cde5"
    report = pm.dynare.inspect(p)
    assert report.exit_code == 1 and report.declarations["equations"] == 14
    assert [(s.location.line, s.name, s.options.get("nobs")) for s in commands(report)] == [
        (137, "stoch_simul", None), (163, "estimation", 1), (175, "estimation", 100)]
    assert any(i.code == "HOST_SCRIPT" and i.location.line == 150 for i in report.issues)
    with pytest.raises(ModCompatibilityError):
        pm.dynare(p)
