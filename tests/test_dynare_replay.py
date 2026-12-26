"""Use independent exports as controls, then perturb one assumption at a time."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files

import numpy as np
import pytest

from puremacro.dsge import DynareReplayResult, replay_dynare
from puremacro.dsge.cli import run_cli


@pytest.mark.parametrize("stem", [
    "nonlinear_state", "nonlinear_multishock", "correlated_cubic", "quadratic_feedback", "rbc",
])
@pytest.mark.parametrize("order", [2, 3])
def test_live_matlab_replays(stem, order):
    result = replay_dynare(f"{stem}_order{order}")
    assert isinstance(result, DynareReplayResult)
    assert result.passed, result.summary()
    assert len(result.checks) == (12 if order == 2 else 18)
    assert result.metadata["dynare_version"] == "7.0"
    assert result.metadata["periods"] == 2500
    assert result.metadata["burn"] == 500
    assert result.metadata["order"] == order
    assert result.to_frame().loc["simulation_path", "elements"] == 2500 * len(result.metadata["variables"])
    assert json.loads(result.to_json())["status"] == "PASS"


CASE = "nonlinear_multishock_order3"


@pytest.fixture
def bundle(tmp_path):
    base = files("puremacro.dsge").joinpath("_references").joinpath("dynare_live")
    for filename in ("manifest.json", CASE + ".npz", "nonlinear_multishock.mod",
                     "nonlinear_multishock_innovations.csv"):
        (tmp_path / filename).write_bytes(base.joinpath(filename).read_bytes())
    return tmp_path


def _arrays(bundle):
    with np.load(bundle / (CASE + ".npz"), allow_pickle=False) as data:
        return dict(data)


def _update(bundle, arrays):
    target = bundle / (CASE + ".npz")
    np.savez_compressed(target, **arrays)
    manifest = bundle / "manifest.json"
    data = json.loads(manifest.read_text())
    info = data["cases"][CASE]
    for key, path in (("reference", target), ("model", bundle / info["model"]),
                      ("innovations", bundle / "nonlinear_multishock_innovations.csv")):
        info[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))


def test_permute_rows_and_all_state_and_shock_axes(bundle):
    data = _arrays(bundle)
    rows = [2, 0, 1]
    for name in ("ys", "variable_names", "ghs2"):
        data[name] = data[name][rows]
    data["path"] = data["path"][:, rows]
    for name in ("state_names", "shock_names"):
        data[name] = data[name][::-1]
    data["shock_cov"] = data["shock_cov"][::-1, ::-1]
    data["innovations"] = data["innovations"][:, ::-1]
    np.savetxt(bundle / "nonlinear_multishock_innovations.csv", data["innovations"], delimiter=",")
    # Every axis here has length two, so reversing all axes reverses the
    # unfolded column vector. Swapping only the two outer axes would fail.
    for name in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghxxx", "ghxxu", "ghxuu",
                 "ghuuu", "ghxss", "ghuss"):
        data[name] = data[name][rows, ::-1]
    _update(bundle, data)
    result = replay_dynare(CASE, directory=bundle)
    assert result.passed, result.summary()
    assert result.metadata["shocks"] == ["v", "e"]


def test_reports_named_mixed_derivative_and_first_path_discrepancy(bundle, capsys):
    data = _arrays(bundle)
    data["ghxxu"][0, 3] += 0.05  # variable y, states z,x, shock v
    data["path"][0, 2] += 0.01
    data["path"][41, 1] += 0.2
    _update(bundle, data)
    assert run_cli(["replay", CASE, "--directory", str(bundle), "--format", "json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    checks = result["checks"]
    first = checks["ghxxu"]["first_difference"]
    assert (first["variable"], first["state_1"], first["state_2"], first["shock_3"]) == ("y", "z", "x", "v")
    assert first["dynare"] - first["puremacro"] == pytest.approx(.05)
    assert first["abs_error"] > first["allowed"]
    path = checks["simulation_path"]
    assert path["first_difference"]["period"] == 0
    assert path["first_difference"]["variable"] == "x"
    assert path["max_abs_error"] == pytest.approx(.2)
    # The altered periods were both in burn-in.
    assert all(checks[k]["status"] == "PASS" for k in checks if k.startswith("sample_"))


def test_moments_and_covariance_count_as_checks(bundle):
    data = _arrays(bundle)
    data["path"][-1, 0] += 2
    data["shock_cov"][0, 1] += .01
    data["shock_cov"][1, 0] += .01
    _update(bundle, data)
    result = replay_dynare(CASE, directory=bundle)
    assert result.status == "FAIL"
    checks = result.checks
    assert checks["sample_mean"]["first_difference"]["abs_error"] == pytest.approx(2 / 2000)
    lag = checks["sample_lag1_covariance"]["first_difference"]
    assert lag["variable"] == "y" and lag["lagged_variable"] in result.metadata["variables"]
    assert checks["sample_covariance"]["status"] == "FAIL"
    assert checks["shock_cov"]["first_difference"]["other_shock"] == "v"


@pytest.mark.parametrize("case", ["rbc_order1", "../rbc_order3", "missing_order3"])
def test_unsupported_or_missing_is_unavailable(case):
    result = replay_dynare(case)
    assert result.status == "UNAVAILABLE" and result.error and not result.passed
    assert result.to_frame().empty


@pytest.mark.parametrize("name", ["nonlinear_multishock.mod", "nonlinear_multishock_innovations.csv",
                                  CASE + ".npz"])
def test_detects_stale_inputs_before_solving(bundle, name):
    with (bundle / name).open("ab") as out:
        out.write(b" ")
    result = replay_dynare(CASE, directory=bundle)
    assert result.status == "UNAVAILABLE"
    assert "SHA-256 mismatch" in result.error and name in result.error


@pytest.mark.parametrize("kind", ["labels", "shock", "shape", "finite", "missing", "names", "command"])
def test_malformed_inputs_never_pass_even_with_updated_file_hashes(bundle, kind):
    data = _arrays(bundle)
    if kind == "labels":
        data["variable_names"][0] = data["variable_names"][1]
    elif kind == "shock":
        data["innovations"][0, 0] += 0.01
    elif kind == "shape":
        data["ghxuu"] = data["ghxuu"].T
    elif kind == "finite":
        data["path"][0, 0] = np.nan
    elif kind == "missing":
        del data["ghuss"]
    elif kind == "names":
        data["state_names"][0] = "q"
    elif kind == "command":
        with (bundle / "nonlinear_multishock.mod").open("a") as out:
            out.write("\nstoch_simul(order=1);\n")
    _update(bundle, data)
    result = replay_dynare(CASE, directory=bundle)
    assert result.status == "UNAVAILABLE", result.summary()
    assert result.error and not result.checks
    assert json.loads(result.to_json())["status"] == "UNAVAILABLE"


def test_cli_and_tolerances(capsys):
    assert run_cli(["replay", "rbc_order3"]) == 0
    assert "rbc_order3 PASS" in capsys.readouterr().out
    assert run_cli(["replay", "absent_order3", "--format", "json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "UNAVAILABLE"
    assert run_cli(["replay", "rbc_order2", "--rtol", "inf"]) == 2
    assert "finite" in capsys.readouterr().err
    for value in (True, -1, np.nan):
        with pytest.raises(ValueError, match="atol"):
            replay_dynare(CASE, atol=value)


def test_paired_moments_and_order_effect():
    # Dynare independent values provide a control for centralization, burn-in
    # and levels. The same finite sample is used under both approximations.
    low = replay_dynare("rbc_order2")
    high = replay_dynare("rbc_order3")
    assert low.metadata["innovations_sha256"] == high.metadata["innovations_sha256"]
    row = high.moment_frame().loc["y"]
    assert row.dynare_mean == pytest.approx(3.003436679168439)
    assert row.puremacro_mean == pytest.approx(row.dynare_mean)
    assert row.puremacro_sd == pytest.approx(0.083841429725916)
    assert row.dynare_lag1_cov == pytest.approx(0.006570735598844)
    assert row.puremacro_sd > low.moment_frame().loc["y", "puremacro_sd"]
