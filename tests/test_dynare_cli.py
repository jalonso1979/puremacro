"""Tests for puremacro-dynare CLI runner."""
from __future__ import annotations

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from puremacro.dsge.cli import create_parser, run_cli


def test_cli_parser_creation():
    parser = create_parser()
    assert parser.prog == "puremacro-dynare"
    args = parser.parse_args(["mymodel.mod", "--order", "2", "--irf", "20", "--fevd", "--plot"])
    assert args.model == "mymodel.mod"
    assert args.order == 2
    assert args.irf == 20
    assert args.fevd is True
    assert args.plot is True


def test_cli_file_not_found():
    code = run_cli(["non_existent_model_12345.mod", "--quiet"])
    assert code == 1


def test_cli_steady_only():
    ref_mod = Path("puremacro/dsge/_references/sw07_pfeifer.mod")
    assert ref_mod.is_file()
    code = run_cli([str(ref_mod), "--steady-only", "--quiet"])
    assert code == 0


def test_cli_full_solve_and_export(tmp_path: Path):
    ref_mod = Path("puremacro/dsge/_references/sw07_pfeifer.mod")
    out_dir = tmp_path / "results"
    
    code = run_cli([
        str(ref_mod),
        "--order", "1",
        "--irf", "10",
        "--fevd",
        "--outdir", str(out_dir),
        "--format", "all",
        "--quiet",
    ])
    assert code == 0
    
    # Check exported artifacts
    assert (out_dir / "model_moments.md").is_file()
    assert (out_dir / "model_moments.tex").is_file()
    assert (out_dir / "model_moments.typ").is_file()
    assert (out_dir / "irfs.csv").is_file()
    assert (out_dir / "fevd.md").is_file()
    assert (out_dir / "fevd.tex").is_file()
    assert (out_dir / "fevd.typ").is_file()
    assert (out_dir / "fevd.csv").is_file()
    
    # Check irfs.csv content
    df_irfs = pd.read_csv(out_dir / "irfs.csv", index_col=0)
    assert df_irfs.shape[0] == 11  # horizon 0 to 10


def test_cli_with_plots(tmp_path: Path):
    ref_mod = Path("puremacro/dsge/_references/sw07_pfeifer.mod")
    out_dir = tmp_path / "plots_out"
    
    code = run_cli([
        str(ref_mod),
        "--order", "1",
        "--irf", "5",
        "--fevd",
        "--plot",
        "--outdir", str(out_dir),
        "--quiet",
    ])
    assert code == 0
    assert (out_dir / "irfs.png").is_file()
    assert (out_dir / "fevd.png").is_file()


def test_cli_with_shock_decomposition(tmp_path: Path):
    from puremacro.dsge import load_mod
    ref_mod = Path("puremacro/dsge/_references/sw07_pfeifer.mod")
    m = load_mod(ref_mod)
    
    # Generate a small sample dataset matching observables
    np.random.seed(42)
    T_sim = 15
    data_dict = {v: np.random.randn(T_sim) * 0.01 for v in m._varobs}
    data_df = pd.DataFrame(data_dict)
    csv_path = tmp_path / "data.csv"
    data_df.to_csv(csv_path)
    
    out_dir = tmp_path / "decomp_out"
    code = run_cli([
        str(ref_mod),
        "--shock-decomp", str(csv_path),
        "--outdir", str(out_dir),
        "--quiet",
    ])
    assert code == 0
    assert (out_dir / "shock_decomposition.md").is_file()
    assert (out_dir / "shock_decomposition.tex").is_file()
    assert (out_dir / "shock_decomposition.typ").is_file()


def test_cli_ordered_execute_finite_deterministic_without_stable_qz_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A finite deterministic .mod program with no stable local QZ solution executes via ordered CLI."""
    import json
    from puremacro.dsge import BlanchardKahnError, load_mod, read_mod
    import puremacro.dsge.klein as klein_mod

    # Purely forward model p_t = 2 * p_{t+1} + e_t: eigenvalue is 0.5 on forward jump
    # (or 2.0 backward), which violates Blanchard-Kahn if solved locally via load_mod
    # when declared predetermined, or has no stable local solution when 0 stable eigenvalues
    # match 1 predetermined state: x_t = 2.0 * x_{t-1} + e_t.
    mod_file = tmp_path / "explosive_deterministic.mod"
    mod_file.write_text(
        """
        var x;
        varexo e;
        parameters rho;
        rho = 2.0;
        model;
            x = rho * x(-1) + e;
        end;
        initval;
            x = 0;
            e = 0;
        end;
        shocks;
            var e; periods 1; values 1.0;
        end;
        simul(periods=4);
        rho = 1.5;
        simul(periods=4);
        """,
        encoding="utf-8",
    )

    # Confirm that load_mod fails with BlanchardKahnError (no stable local QZ solution)
    with pytest.raises(BlanchardKahnError):
        load_mod(mod_file)

    # Guard klein_solve to prove ordered CLI never runs QZ
    def forbid_qz(*args, **kwargs):
        raise AssertionError("klein_solve QZ must not be called for a deterministic ordered CLI run")

    monkeypatch.setattr(klein_mod, "klein_solve", forbid_qz)

    out_dir_sub = tmp_path / "ordered_sub"
    code_sub = run_cli(["execute", str(mod_file), "--outdir", str(out_dir_sub), "--quiet"])
    assert code_sub == 0

    out_dir_flag = tmp_path / "ordered_flag"
    code_flag = run_cli([str(mod_file), "--ordered", "--outdir", str(out_dir_flag), "--quiet"])
    assert code_flag == 0

    py_results = read_mod(mod_file).execute_mod_commands()
    for out_dir in (out_dir_sub, out_dir_flag):
        summary_json = json.loads((out_dir / "command_summary.json").read_text(encoding="utf-8"))
        assert summary_json["status"] == "success"
        assert summary_json["commands_executed"] == ["simul", "simul"]
        assert len(summary_json["invocations"]) == 2
        assert (out_dir / "command_summary.md").is_file()
        assert (out_dir / "command_summary.tex").is_file()
        assert (out_dir / "command_summary.typ").is_file()

        df_0 = pd.read_csv(out_dir / "invocation_0_simul.csv", index_col=0)
        df_1 = pd.read_csv(out_dir / "invocation_1_simul.csv", index_col=0)
        df_last = pd.read_csv(out_dir / "perfect_foresight_path.csv", index_col=0)

        np.testing.assert_allclose(df_0["x"], [1.0, 2.0, 4.0, 8.0], atol=1e-10)
        np.testing.assert_allclose(df_1["x"], [1.0, 1.5, 2.25, 3.375], atol=1e-10)
        pd.testing.assert_frame_equal(df_0, py_results.invocations[0].result.path, check_index_type=False)
        pd.testing.assert_frame_equal(df_1, py_results.invocations[1].result.path, check_index_type=False)
        pd.testing.assert_frame_equal(df_last, py_results.perfect_foresight.path, check_index_type=False)


def test_cli_ordered_execute_exit_codes(tmp_path: Path):
    """Ordered CLI returns meaningful exit codes for missing, incompatible, incomplete, and failed runs."""
    import json

    # 1. Missing file -> 1
    assert run_cli(["execute", str(tmp_path / "missing.mod"), "--quiet"]) == 1

    # 2. Incompatible program (perfect_foresight_solver without setup) -> 1
    incompat_mod = tmp_path / "incompat.mod"
    incompat_mod.write_text(
        "var x; varexo e; model; x = 0.5*x(-1) + e; end; initval; x=0; e=0; end; perfect_foresight_solver;",
        encoding="utf-8",
    )
    assert run_cli(["execute", str(incompat_mod), "--outdir", str(tmp_path / "out1"), "--quiet"]) == 1

    # 3. Incomplete/malformed syntax -> 2
    malformed_mod = tmp_path / "malformed.mod"
    malformed_mod.write_text(
        "var x; model; x = 0.5*x(-1); /* unclosed comment",
        encoding="utf-8",
    )
    assert run_cli(["execute", str(malformed_mod), "--outdir", str(tmp_path / "out2"), "--quiet"]) == 2

    # 4. Numerical failure (no real steady state) -> 3 and records failed status in command_summary.json
    fail_mod = tmp_path / "fail_steady.mod"
    fail_mod.write_text(
        "var x; model; x^2 + 1 = 0; end; initval; x=0; end; steady; simul(periods=3);",
        encoding="utf-8",
    )
    out_fail = tmp_path / "out3"
    assert run_cli(["execute", str(fail_mod), "--outdir", str(out_fail), "--quiet"]) == 3
    summary = json.loads((out_fail / "command_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["invocations"][0]["status"] == "failed"


def test_cli_smoother_exports_variables_at_their_own_dates(tmp_path: Path):
    """y is observed, so its smoothed value at t is the datum of t. The states
    file holds the state entering t, that is the datum of t - 1."""
    mod = tmp_path / "ar1.mod"
    mod.write_text("""
    var y; varexo e; parameters rho; rho = 0.8;
    model(linear); y = rho*y(-1) + e; end;
    steady_state_model; y = 0; end;
    shocks; var e; stderr 1; end;
    varobs y;
    calib_smoother;
    """)
    data = pd.DataFrame({"y": [0.3, -0.2, 0.9, 1.4, 0.1]})
    data.to_csv(tmp_path / "data.csv")
    out = tmp_path / "out"
    assert run_cli(["execute", str(mod), "--data", str(tmp_path / "data.csv"),
                    "--outdir", str(out), "--quiet"]) == 0
    dated = pd.read_csv(out / "smoothed_variables.csv", index_col=0)
    np.testing.assert_allclose(dated["y"], data["y"], atol=1e-12)
    entering = pd.read_csv(out / "smoothed_states.csv", index_col=0)
    np.testing.assert_allclose(entering["y"][1:], data["y"][:-1], atol=1e-12)


# -- the observations of --shock-decomp and --data -------------------------------

# y = a + b and z = b are observed, so the shocks can be read off the data: the
# contribution of ea to y is y - z and that of eb is z. The first observation is
# zero, which leaves nothing to the initial condition.
_TWO_SHOCKS = """
var x y z a b; varexo ea eb; parameters ra rb; ra = 0.8; rb = 0.5;
model(linear);
  a = ra*a(-1) + ea; b = rb*b(-1) + eb; y = a + b; z = b; x = 2*a;
end;
varobs y z;
shocks; var ea; stderr 1; var eb; stderr 0.5; end;
"""
_OBSERVED = pd.DataFrame({"y": [0.0, 0.745, 0.391, -1.2], "z": [0.0, 0.105, 0.414, 0.3]},
                         index=pd.Index(["2005Q1", "2005Q2", "2005Q3", "2005Q4"], name="date"))


def _decompose(tmp_path: Path, data: pd.DataFrame | str, *options: str, index: bool = True,
               text: str = _TWO_SHOCKS) -> int:
    ordered = "--data" in options
    (tmp_path / "two.mod").write_text(text + ("shock_decomposition y z;" if ordered else ""), encoding="utf-8")
    (tmp_path / "data.csv").write_text(data if isinstance(data, str) else data.to_csv(index=index), encoding="utf-8")
    route = [str(tmp_path / "two.mod"), *(options or ("--shock-decomp",)), str(tmp_path / "data.csv")]
    return run_cli([*(["execute"] if ordered else []), *route, "--outdir", str(tmp_path / "out"), "--quiet"])


def _table(tmp_path: Path) -> pd.DataFrame:
    """The Markdown table, one row for each variable and period."""
    lines = (tmp_path / "out" / "shock_decomposition.md").read_text(encoding="utf-8").splitlines()
    cells = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    return pd.DataFrame(cells[2:], columns=cells[0]).set_index("variable")


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
@pytest.mark.parametrize("ending", ["", ","])
@pytest.mark.parametrize("index", [True, False])
def test_cli_first_column_is_a_series_when_it_names_a_variable(tmp_path: Path, option: str, index: bool, ending: str,
                                                               capsys):
    """Without a date column the first series used to become the row labels.

    The same happened, with every name moved to the next series, when the
    lines end in a comma that the header does not have.
    """
    header, *lines = _OBSERVED.to_csv(index=index).splitlines()
    text = "\n".join([header, *(line + ending for line in lines)]) + "\n"
    assert _decompose(tmp_path, text, option) == 0
    assert not capsys.readouterr().err
    table = _table(tmp_path)
    y, z = _OBSERVED["y"].to_numpy(), _OBSERVED["z"].to_numpy()
    np.testing.assert_allclose(table.loc["y", "ea"].astype(float), y - z, atol=2e-6)
    np.testing.assert_allclose(table.loc["y", "eb"].astype(float), z, atol=2e-6)
    np.testing.assert_allclose(table.loc["y", "actual"].astype(float), y, atol=2e-6)
    np.testing.assert_allclose(table.loc["z", "actual"].astype(float), z, atol=2e-6)
    if index:
        assert list(table.loc["y", "date"]) == list(_OBSERVED.index)


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
def test_cli_decomposition_uses_the_series_in_varobs(tmp_path: Path, option: str):
    """A column for another variable of the model is not an observation, as in Dynare."""
    data = _OBSERVED.assign(a=[5.0, -3.0, 2.0, 1.0])
    assert _decompose(tmp_path, data, option) == 0
    np.testing.assert_allclose(_table(tmp_path).loc["y", "ea"].astype(float),
                               data["y"] - data["z"], atol=2e-6)


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
def test_cli_decomposition_stops_without_an_observed_series(tmp_path: Path, option: str, capsys):
    assert _decompose(tmp_path, _OBSERVED[["z"]], option) == 1
    assert "['y']" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
def test_cli_reads_the_row_names_that_have_no_header(tmp_path: Path, option: str, capsys):
    """A file written by write.table in R, or with the header of the dates missing."""
    lines = _OBSERVED.to_csv().splitlines()
    assert _decompose(tmp_path, "\n".join(["y,z", *lines[1:]]) + "\n", option) == 0
    assert "The first one is read as the name of the row" in capsys.readouterr().err
    table = _table(tmp_path)
    np.testing.assert_allclose(table.loc["y", "ea"].astype(float), _OBSERVED["y"] - _OBSERVED["z"], atol=2e-6)
    assert list(table.loc["y", "period"]) == list(_OBSERVED.index)


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
@pytest.mark.parametrize("text", ["date,y,z\n2005Q1,0.0,0.0,a note\n2005Q2,0.745,0.105\n",
                                  "y,z\n0,0,0,0\n0,745,0,105\n"])
def test_cli_stops_when_values_have_no_name(tmp_path: Path, option: str, text: str, capsys):
    """One line with a note, or decimal commas: no reading of the names is safe."""
    assert _decompose(tmp_path, text, option) == 2
    assert "Line 2 of 'data.csv' has 4 values" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
def test_cli_stops_when_an_observed_series_is_empty(tmp_path: Path, option: str, capsys):
    assert _decompose(tmp_path, _OBSERVED.assign(z=np.nan), option) == 1
    assert "has no number for z" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    # A few missing values are not a reason to stop, nor an empty column that varobs does not list.
    data = _OBSERVED.assign(z=[0.0, np.nan, 0.414, 0.3], x=np.nan)
    assert _decompose(tmp_path, data, option) == 0


@pytest.mark.parametrize("option", ["--shock-decomp", "--data"])
@pytest.mark.parametrize("header", ["variable", "ea", "actual"])
def test_cli_decomposition_table_with_a_label_that_is_already_a_column(tmp_path: Path, option: str, header: str):
    assert _decompose(tmp_path, _OBSERVED.rename_axis(header), option) == 0
    table = _table(tmp_path)
    assert list(table.loc["y", "period"]) == list(_OBSERVED.index)
    np.testing.assert_allclose(table.loc["y", "ea"].astype(float), _OBSERVED["y"] - _OBSERVED["z"], atol=2e-6)


def test_cli_decomposition_table_of_a_shock_called_variable(tmp_path: Path):
    text = re.sub(r"\beb\b", "period", re.sub(r"\bea\b", "variable", _TWO_SHOCKS))
    assert _decompose(tmp_path, _OBSERVED.rename_axis("variable"), "--shock-decomp", text=text) == 0
    lines = (tmp_path / "out" / "shock_decomposition.md").read_text(encoding="utf-8").splitlines()
    assert [name.strip() for name in lines[0].strip("|").split("|")][:4] == ["series", "date", "variable", "period"]


def test_cli_decomposition_of_a_second_order_run_is_the_linear_one(tmp_path: Path):
    assert _decompose(tmp_path, _OBSERVED, "--order", "2", "--shock-decomp") == 0
    np.testing.assert_allclose(_table(tmp_path).loc["y", "ea"].astype(float),
                               _OBSERVED["y"] - _OBSERVED["z"], atol=2e-6)


def test_cli_exit_codes_of_the_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """1 for a missing data file, 3 when a requested computation fails."""
    model = tmp_path / "two.mod"
    model.write_text(_TWO_SHOCKS, encoding="utf-8")
    out = tmp_path / "missing"
    assert run_cli([str(model), "--shock-decomp", str(tmp_path / "no.csv"), "--outdir", str(out), "--quiet"]) == 1
    assert "no.csv" in capsys.readouterr().err
    assert not out.exists()

    no_steady_state = tmp_path / "none.mod"
    no_steady_state.write_text("var y; varexo e; model; exp(y) = -1 + e; end; initval; y = 0; end;"
                               "shocks; var e; stderr 1; end;", encoding="utf-8")
    for options in (["--order", "1"], ["--order", "2"], ["--irf", "4"], ["--steady-only"]):
        assert run_cli([str(no_steady_state), *options, "--outdir", str(out), "--quiet"]) == 3
        assert "Error solving model: steady state did not converge" in capsys.readouterr().err

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    import puremacro.dsge.decomposition as decomposition
    for name, option, saved in (("compute_fevd", ["--fevd"], "shock_decomposition.md"),
                                ("compute_shock_decomposition", ["--fevd"], "fevd.csv")):
        with monkeypatch.context() as patch:
            patch.setattr(decomposition, name, fail)
            assert _decompose(tmp_path, _OBSERVED, *option, "--shock-decomp") == 3
        assert "singular" in capsys.readouterr().err
        assert (tmp_path / "out" / "irfs.csv").is_file()
        assert (tmp_path / "out" / saved).is_file()


@pytest.mark.parametrize("statement,said", [
    ("r = 0.5/(s - 1);", "r = 0.5/(s - 1); failed: float division by zero"),
    ("r = log(s - 2);", "r = log(s - 2); failed: "),
    ("initval; y = 1/(s - 1); end;", "initval failed: "),
])
def test_cli_failure_between_two_commands_names_the_line(tmp_path: Path, statement: str, said: str, capsys):
    """The commands before it are kept, and the code is that of a numerical failure."""
    import json

    from puremacro.dsge import ModExecutionError, read_mod

    path, out = tmp_path / "sweep.mod", tmp_path / "out"
    path.write_text("var y; varexo e; parameters r s; r = 0.9; s = 1;\nmodel; y = r*y(-1) + e; end;\n"
                    "steady; shocks; var e; periods 1; values 0.1; end;\nsimul(periods=3);\n"
                    f"{statement}\nsimul(periods=3);\n", encoding="utf-8")
    assert run_cli(["execute", str(path), "--outdir", str(out), "--quiet"]) == 3
    assert f"sweep.mod:5: {said}" in capsys.readouterr().err
    summary = json.loads((out / "command_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and summary["commands_executed"] == ["steady", "simul"]
    assert f"sweep.mod:5: {said}" in summary["error"]
    with pytest.raises(ModExecutionError, match="sweep.mod:5: ") as caught:
        read_mod(path).execute_mod_commands()
    path_of_y = caught.value.results.perfect_foresight.path["y"]
    np.testing.assert_allclose(path_of_y, 0.1 * 0.9 ** np.arange(3), atol=1e-12)


def test_shock_decomposition_command_uses_the_observables_of_the_smoother():
    """In one file calib_smoother and shock_decomposition see the same observations."""
    from puremacro.dsge import load_mod

    data = _OBSERVED.assign(a=[5.0, -3.0, 2.0, 1.0])
    model = load_mod(_TWO_SHOCKS + "calib_smoother; shock_decomposition;")
    for ordered in (False, True):
        results = model.execute_mod_commands(data=data, ordered=ordered)
        parts = results.shock_decomposition.to_frame("y")
        np.testing.assert_allclose(parts["ea"], data["y"] - data["z"], atol=1e-12)
        pd.testing.assert_frame_equal(parts, results.smoother.shock_decomposition().to_frame("y"))
