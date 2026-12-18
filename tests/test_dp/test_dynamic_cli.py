"""Exercise all four dynamic model routes through their installed CLI handlers."""

import json
from importlib.resources import files

from puremacro.dp.cli import main
from puremacro.dsge.cli import run_cli

DP = files("puremacro.dp").joinpath("_examples")
DSGE = files("puremacro.dsge").joinpath("_references")


def test_dp_entries(capsys):
    pension = str(DP.joinpath("pension_olg.mod"))
    assert main([pension, "--param", "protect_old=true", "--explain"]) == 0
    assert "Protect existing retirees: True" in capsys.readouterr().out
    assert main([pension, "--check"]) == 0
    assert main([pension]) == 0
    assert "Retirement age 3 -> 4" in capsys.readouterr().out
    assert main([str(DP.joinpath("training.mod"))]) == 0
    assert "mobility" in capsys.readouterr().out
    search = str(DP.joinpath("search.mod"))
    assert main([search, "--wrt", "b,sep", "--equilibrium", "1"]) == 0
    assert "mu[0]" in capsys.readouterr().out
    for args in ([search, "--wrt", "b"], [pension, "--method", "egm"], [search, "--equilibrium", "0"]):
        assert main(args) == 1


def test_named_policy_audit(tmp_path, capsys):
    csv = tmp_path / "points.csv"
    csv.write_text("k(-1),a\n.19,.02\n.27,-.05\n.32,.03\n")
    cli = [
        "local-global",
        str(DSGE.joinpath("recursive_growth.pm")),
        "--points",
        str(csv),
        "--orders",
        "8,4",
        "--order",
        "2",
        "--format",
        "json",
    ]
    assert run_cli(cli) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and report["converged"]
    assert set(report["comparison"]) == {"local_1", "local_2", "global"}
    assert run_cli(cli + ["--audit-tol", "1e-15"]) == 1
    assert not json.loads(capsys.readouterr().out)["passed"]
    csv.write_text("a,k(-1)\n.19,.02\n")
    assert run_cli(cli) == 2
    assert "observe order" in capsys.readouterr().err
