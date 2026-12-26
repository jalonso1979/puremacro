"""Direct Dynare ports via the ordered CLI, including numeric macro switches."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge.cli import run_cli


REFS = Path(str(files("puremacro.dsge"))) / "_references"
FLOOR = REFS / "investment_floor.mod"
ORACLE = json.loads((Path(__file__).resolve().parents[1] /
                     "fixtures/dynare_irf/occbin_investment.json").read_text())


def test_inspect_and_execute_use_same_numeric_definitions(tmp_path, capsys):
    path = tmp_path / "ordinary.mod"
    path.write_text("""
        var y; varexo e;
        parameters target;
        @#if CASE == 2
          target=@{LEVEL};
        @#else
          target=1;
        @#endif
        model; y=.5*y(-1)+.5*target+e; end;
        initval; y=0; end;
        steady;
        resid;
        check;
    """)
    args = [str(path), "-DCASE=2", "-D", "LEVEL=-2.5e-1", "--format", "json"]
    initial = set(tmp_path.iterdir())
    assert run_cli(["inspect", "--ordered", *args]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["defines"] == {"CASE": 2, "LEVEL": -.25}
    assert set(tmp_path.iterdir()) == initial
    assert run_cli(["inspect", "--ordered", *args[:-2]]) == 0
    assert '"CASE": 2' in capsys.readouterr().out
    out = tmp_path / "ordered"
    assert run_cli(["execute", *args, "--outdir", str(out), "--quiet"]) == 0
    summary = json.loads((out / "command_summary.json").read_text())
    assert summary["defines"] == inspection["defines"]
    assert summary["source_hashes"] == inspection["source_hashes"]
    assert summary["commands_executed"] == ["steady", "resid", "check"]
    steady = pd.read_csv(out / "steady_state.csv", index_col=0)
    assert steady.loc["y"].item() == pytest.approx(-.25)


@pytest.mark.parametrize("define", ["", "BAD", "1X=1", "X=1+2", "x=nan", "x=inf", "x=1e400", "x=1_000"])
def test_flag_rejects_expressions_or_invalid_names(tmp_path, capsys, define):
    path = str(REFS / "nk_policy.mod")
    assert run_cli(["inspect", path, "-D", define]) == 2
    assert "-D" in capsys.readouterr().err
    assert run_cli(["execute", path, "-D", define, "--outdir", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())


def test_duplicate_switch_rejected_before_writes(tmp_path, capsys):
    assert run_cli(["execute", str(FLOOR), "--outdir", str(tmp_path),
                    "-DCHOQUE_EQUIPO=0", "-D", "CHOQUE_EQUIPO=1"]) == 2
    assert "Duplicate" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case, flag, shock", [
    ("default", [], "e_a"),
    ("equipment", ["-DCHOQUE_EQUIPO=1"], "e_q"),
    ("equipment", ["-D", "CHOQUE_EQUIPO=0"], "e_q"),
])
def test_execute_occbin_port_matches_both_native_paths_and_dates(tmp_path, capsys, case, flag, shock):
    out = tmp_path / "case"
    assert run_cli(["execute", str(FLOOR), *flag, "--outdir", str(out), "--quiet"]) == 0
    assert not capsys.readouterr().out
    summary = json.loads((out / "command_summary.json").read_text())
    assert summary["status"] == "success" and summary["converged"]
    assert summary["source_hashes"] == {str(FLOOR): ORACLE["source_sha256"]}
    assert summary["defines"] == ({"CHOQUE_EQUIPO": int(flag[-1][-1])} if flag else {})
    assert summary["shock"] == shock and summary["shock_period"] == 1
    assert summary["max_residual"] < 1e-12 and summary["constraint"] == "INV"
    target = ORACLE[case]
    for name in ("piecewise", "linear", "regimes"):
        frame = pd.read_csv(out / f"occbin_{name}.csv", index_col="period")
        np.testing.assert_array_equal(frame.index, np.arange(1, 161))
        if name == "regimes":
            starts = np.atleast_1d(target["regimes"]["regimestart"])
            active = np.atleast_1d(target["regimes"]["regime"])
            np.testing.assert_array_equal(frame.regime, np.repeat(active, np.diff(np.r_[starts, 161])))
            assert frame.regime.sum() == summary["binding_periods"]
        else:
            assert list(frame.columns) == ORACLE["variables"]
            np.testing.assert_allclose(frame.to_numpy(), target[name], rtol=0., atol=1.e-12)
    for ext in ("md", "tex", "typ"):
        assert (out / f"occbin_piecewise.{ext}").stat().st_size


def test_occbin_include_tracks_selected_macro_branch_and_exact_bytes(tmp_path):
    include = tmp_path / "floor.inc"
    include.write_bytes(FLOOR.read_bytes().replace(b"\n", b"\r\n"))
    program = tmp_path / "switch.mod"
    program.write_text('@#ifdef FLOOR\n@#include "floor.inc"\n@#endif\n')
    out = tmp_path / "out"
    assert run_cli(["execute", str(program), "-DFLOOR=1", "--outdir", str(out), "--format", "json"]) == 0
    summary = json.loads((out / "command_summary.json").read_text())
    assert summary["source_hashes"] == {str(p.resolve()): sha256(p.read_bytes()).hexdigest()
                                        for p in (program, include)}
    assert not (out / "occbin_piecewise.md").exists()


def test_occbin_plot_from_ordered_alias_and_no_method_override(tmp_path, capsys):
    args = [str(FLOOR), "--ordered", "--outdir", str(tmp_path), "--quiet"]
    assert run_cli([*args, "--order", "2"]) == 2
    assert "OccBin" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    assert run_cli([*args, "--plot"]) == 0
    assert (tmp_path / "occbin_piecewise.png").read_bytes().startswith(b"\x89PNG")


def test_occbin_rejects_data_and_unsupported_options_and_honors_macro_limit(tmp_path, capsys):
    out = tmp_path / "rejected"
    assert run_cli(["execute", str(FLOOR), "--outdir", str(out), "--data", "not_used.csv"]) == 2
    assert "--data" in capsys.readouterr().err
    source = tmp_path / "study.mod"
    source.write_text(FLOOR.read_text().replace("160)", "160,foo=1)"))
    assert run_cli(["execute", str(source), "--outdir", str(out)]) == 2
    assert "occbin_solver" in capsys.readouterr().err
    assert run_cli(["execute", str(FLOOR), "--outdir", str(out), "--macro-limit", "1"]) == 2
    assert "limit" in capsys.readouterr().err
    assert not out.exists()


def test_occbin_unverified_path_retains_failure_and_diagnostic_csv(tmp_path, capsys):
    source = tmp_path / "short.mod"
    source.write_text(FLOOR.read_text().replace("160", "2"))
    out = tmp_path / "failed"
    with pytest.warns(UserWarning, match="last simulated period"):
        assert run_cli(["execute", str(source), "-DCHOQUE_EQUIPO=1", "--outdir", str(out), "--quiet"]) == 3
    assert "did not converge" in capsys.readouterr().err
    meta = json.loads((out / "command_summary.json").read_text())
    assert meta["status"] == "failed" and not meta["converged"]
    assert len(pd.read_csv(out / "occbin_piecewise.csv")) == 2
