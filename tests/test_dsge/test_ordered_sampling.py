"""Ordered sampling with observed U.S. data and independent native posterior references."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import ModCompatibilityError, inspect_mod, load_mod
from puremacro.dsge.sw07_data import load_sw07_data

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "curso"
SOURCE = COURSE / "modelos/a4_estimacion_tecnologias.mod"
CSV = COURSE / "notebooks/data_curso/a4_tecnologias_obs.csv"
REFERENCE = ROOT / "tests/fixtures/dynare_technology_posterior.json"
INFLATION = (ROOT / "tests/fixtures/dynare_inflation_posterior/inflation.mod").read_text()
PROGRAM = INFLATION.replace(
    "estimation(", "set_dynare_seed(417);\nestimation("
).replace("mode_compute=8,mh_replic=0", "mode_compute=4,mh_replic=24,mh_drop=.25,mh_jscale=.85")


@pytest.fixture(scope="module")
def data():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")


def _run(program, data):
    return load_mod(program, command_mode="ordered").execute_mod_commands(
        ordered=True, data=data
    ).estimation


@pytest.mark.parametrize(("tag", "defines", "observables"), [
    ("default", {}, ["y", "q"]), ("tfp", {"PTF_OBSERVADA": 1}, ["a", "q"]),
])
def test_observed_technology_program_and_native_mode(tmp_path, tag, defines, observables):
    ref = json.loads(REFERENCE.read_text())[tag]
    assert ref["source_sha256"] == sha256(SOURCE.read_bytes()).hexdigest()
    assert ref["data_sha256"] == sha256(CSV.read_bytes()).hexdigest()
    report = inspect_mod(SOURCE, ordered=True, data=COURSE, defines=defines)
    assert report.exit_code == 0
    assert report.source_hashes[str(CSV)] == ref["data_sha256"]
    opts = next(s.effective_options for s in report.statements if s.name == "estimation")
    for option in ("mh_replic", "mh_nblocks", "mh_drop"):
        assert opts[option] == ref[option]
    assert opts["seed"] == 417 and opts["mh_jscale"] == .85
    # Short chains keep the mode regression fast. Never use them for inference.
    small = tmp_path / SOURCE.relative_to(COURSE)
    observed = tmp_path / CSV.relative_to(COURSE)
    small.parent.mkdir()
    small.write_text(SOURCE.read_text().replace("mh_replic=18000", "mh_replic=12"))
    observed.parent.mkdir(parents=True)
    observed.write_bytes(CSV.read_bytes())
    fit = pm.load(small, defines=defines).run(data=tmp_path).estimation
    assert list(fit.observations.columns) == observables
    assert len(fit.observations) == 288
    assert list(fit.observations.index[[0, -1]]) == ["1948Q1", "2019Q4"]
    assert fit.metadata["source_hashes"][str(observed.resolve())] == ref["data_sha256"]
    assert fit.log_joint == pytest.approx(ref["log_joint"], abs=3e-5)
    for key, value in ref["mode"]["parameters"].items():
        assert fit.estimates[key] == pytest.approx(value, abs=6e-5)
    for key, value in ref["mode"]["shocks_std"].items():
        assert fit.estimates["SE_" + key] == pytest.approx(value, abs=1e-6)
    assert (fit.laplace_log_marginal_likelihood is None) == (tag == "default")
    assert "acceptance_rate" not in fit.summary()  # nodiagnostic
    assert "Convergence claim withheld" in fit.summary()
    assert not fit.convergence["screen_passed"]
    assert fit.convergence["retained"] == len(fit.posterior_draws)
    assert fit.chain_diagnostics.retained.tolist() == [6, 6]
    assert fit.posterior_draws.shape == (12, 4)
    assert (fit.posterior_draws[["rho_a", "rho_q"]] < 1).all().all()
    assert (fit.posterior_draws > 0).all().all()
    assert fit.metadata["proposal_filter"] == "full"
    assert fit.metadata["outside_support"] >= 0

    # Compare the proposal likelihood to the complete filter on every date.
    from puremacro.dsge._ordered_sampling import _proposal_scores
    from puremacro.dsge.estimate import _stationary_init

    ssm = fit._filter_state.model
    scores = _proposal_scores(ssm, fit.observations.to_numpy(), *_stationary_init(ssm))
    np.testing.assert_allclose(scores, fit.log_scores, atol=1e-9, rtol=1e-9)


def test_seed_drop_and_independent_streams(data):
    a = _run(PROGRAM, data)
    b = _run(PROGRAM.replace("mh_drop=.25", "mh_drop=0,mh_nblocks=1"), data)
    c = _run(PROGRAM.replace("417", "418"), data)
    draws = a.posterior_draws
    assert draws.index.names == ["chain", "iteration"]
    assert a.chain_diagnostics.proposals.tolist() == [24, 24]
    assert a.chain_diagnostics.discarded.tolist() == [6, 6]
    assert a.chain_diagnostics.retained.tolist() == [18, 18]
    assert a.chain_diagnostics.acceptance_rate.between(0, 1).all()
    pd.testing.assert_frame_equal(draws.loc[1], b.posterior_draws.loc[1].iloc[6:])
    assert not draws.loc[1].equals(draws.loc[2])
    assert not draws.equals(c.posterior_draws)
    np.testing.assert_allclose(a.posterior_summary["mean"], draws.mean())
    np.testing.assert_allclose(a.posterior_summary["sd"], draws.std())
    assert b.posterior_summary.rhat.isna().all()
    assert b.convergence["max_rhat"] is None
    assert b.convergence["status"] == "withheld"
    assert "acceptance_rate" in a.summary()
    assert a.metadata["optimizer"].startswith("puremacro.csminwel")


def test_no_implicit_read_and_directory_scope(tmp_path, monkeypatch, data):
    file = tmp_path / "subdir" / "study.mod"
    file.parent.mkdir()
    file.write_text(PROGRAM.replace("estimation(", "estimation(datafile='prices.csv',"))
    monkeypatch.chdir(tmp_path)
    assert {i.code for i in inspect_mod(file, ordered=True).issues} == {"DATA_REQUIRED"}
    model = load_mod(Path("subdir/study.mod"), command_mode="ordered")
    with pytest.raises(ModCompatibilityError):
        model.execute_mod_commands(ordered=True)
    assert inspect_mod(file, ordered=True, data=data).exit_code == 0  # explicit override
    assert inspect_mod(file, ordered=True, data=tmp_path).exit_code != 0
    csv_path = file.with_name("prices.csv")
    csv_path.symlink_to(CSV)
    with pytest.raises(ValueError, match="within the supplied"):
        model.execute_mod_commands(ordered=True, data=tmp_path)
    csv_path.unlink()
    data[["infl"]].to_csv(csv_path, index=False)
    monkeypatch.chdir(ROOT)
    result = model.execute_mod_commands(ordered=True, data=tmp_path).estimation
    assert result.metadata["source_hashes"][str(csv_path.resolve())] == sha256(csv_path.read_bytes()).hexdigest()


@pytest.mark.parametrize("before,after", [
    ("417", "0.5"), ("417", str(2**32)), ("417", "'clock'"),
    ("417", "1);set_dynare_seed(2"), ("417", "-42"),
    ("mh_replic=24", "mh_replic=0"), ("mh_replic=24", "mh_replic=1000000000"),
    ("mh_replic=24", "mh_replic=24,mh_nblocks=1.2"),
    ("mh_replic=24", "mh_replic=24,mh_nblocks=0"),
    ("mh_drop=.25", "mh_drop=1"), ("mh_drop=.25", "mh_drop=-.1"),
    ("mh_jscale=.85", "mh_jscale=0"), ("mh_jscale=.85", "mh_jscale"),
    ("mh_jscale=.85", "mh_jscale=use_default"),
    ("nograph", "nodisplay=0"), ("nograph", "nodiagnostic=0"),
    ("nograph", "mh_init_scale=.7"), ("nograph", "datafile='/outside.csv'"),
    ("nograph", "datafile='https://example.com/file.csv'"),
    ("nograph", "datafile='sample_results.mat'"),
    ("inv_gamma_pdf,.30,.15", "inv_gamma_pdf,-.30,.15"),
    ("inv_gamma_pdf,.30,.15", "inv_gamma_pdf,.30,1e-99"),
    ("inv_gamma_pdf,.30,.15", "inv_gamma_pdf,.30,-Inf"),
    ("inv_gamma_pdf,.30,.15", "inv_gamma_pdf,.30,1e999"),
    ("inv_gamma_pdf,.30,.15", "normal_pdf,.30,.15"),
])
def test_reject_unimplemented_or_invalid_sampling(data, before, after):
    program = PROGRAM.replace(before, after)
    assert program != PROGRAM
    assert inspect_mod(program, ordered=True, data=data).exit_code != 0
    with pytest.raises(ModCompatibilityError):
        load_mod(program, command_mode="ordered")


def test_observation_file_requires_an_unanchored_windows_path(monkeypatch):
    from pathlib import PureWindowsPath
    from puremacro.dsge import _ordered_datafile

    monkeypatch.setattr(_ordered_datafile, "Path", PureWindowsPath)
    assert _ordered_datafile._datafile_name("data/sample.csv") == "data/sample.csv"
    for name in ("/outside.csv", "//server/share/sample.csv", "C:/outside.csv"):
        with pytest.raises(ValueError, match="relative observation filename"):
            _ordered_datafile._datafile_name(name)


def test_full_filter_remains_authoritative(monkeypatch, data):
    from puremacro.dsge import _ordered_sampling as sampling

    fit = _run(PROGRAM, data)
    scores = fit.log_scores.to_numpy()
    with monkeypatch.context() as context:
        context.setattr(sampling._backend, "backend_available", lambda _: False)
        assert not sampling._check_proposal_filter(100_000, scores, lambda: pytest.fail())
    errors = pytest.importorskip("numba.core.errors")

    def broken_compiler():
        raise errors.TypingError("incompatible compiler")

    with pytest.warns(RuntimeWarning, match="full proposal filter"):
        assert not sampling._check_proposal_filter(100_000, scores, broken_compiler)
    with pytest.raises(RuntimeError, match="disagree"):
        sampling._check_proposal_filter(100_000, scores, lambda: scores[::-1])
    assert sampling._check_proposal_filter(100_000, scores, lambda: scores.copy())


def test_refuse_corrupt_csv_and_missing_quarters(tmp_path):
    file = tmp_path / "model.mod"
    file.write_text(SOURCE.read_text().replace("../notebooks/data_curso/", ""))
    csv_path = tmp_path / CSV.name
    lines = CSV.read_text().splitlines(keepends=True)
    for contents in (
        lines[0].replace(",a", ",q") + "".join(lines[1:]),
        lines[0] + lines[1].split(",")[0] + "\n" + "".join(lines[2:]),
        "".join(lines[:2] + lines[3:]),
    ):
        csv_path.write_text(contents)
        report = inspect_mod(file, ordered=True, data=tmp_path)
        assert "DATA_SCHEMA" in {i.code for i in report.issues}


def test_mixing_screen_never_ignores_stuck_or_missing_values():
    from puremacro.dsge._ordered_sampling import _convergence

    # Threshold checks on diagnostic inputs only, no artificial observations.
    table = pd.DataFrame(dict(rhat=[1., 1.009], ess_bulk=[410, 400], ess_tail=[400, 440],
                              stuck_chains=[0, 0]), index=["a", "b"])
    chains = pd.DataFrame(dict(retained=[500, 500]))
    check = _convergence(table, chains)
    assert check["screen_passed"] and check["status"] == "passed"
    restricted = _convergence(table, chains, ["unbounded prior"])
    assert restricted["screen_passed"] and restricted["status"] == "withheld"
    assert _convergence(table, chains.iloc[:1])["status"] == "withheld"
    for key, value in (("rhat", 1.01), ("rhat", np.inf), ("ess_bulk", 399),
                       ("ess_tail", np.nan), ("stuck_chains", 1)):
        failed = table.copy()
        failed.loc["b", key] = value
        result = _convergence(failed, chains)
        assert result["status"] == "withheld" and result["failed_parameters"] == ["b"]
        assert not result["screen_passed"]
        json.dumps(result, allow_nan=False)


def test_angular_sensitivity_distinguishes_weak_and_rank_deficient():
    from puremacro.dsge._ordered_sampling import _sensitivity_screen

    for delta, status in [(0., "rank_deficient"), (1e-5, "weak"), (.3, "full_local_rank")]:
        # Changing units does not change the angle between the columns.
        jacobian = np.array([[1., 1.], [0., delta]])
        for factor in (1., 1e6):
            assert _sensitivity_screen(jacobian * [1., factor], 1e-6)["status"] == status


def test_stage2_mode_compute_6_supported(data):
    program = PROGRAM.replace("mode_compute=4", "mode_compute=6")
    assert inspect_mod(program, ordered=True, data=data).exit_code == 0
    fit = _run(program, data)
    assert fit.optimized and np.isfinite(fit.log_joint)
    assert fit.metadata["options"]["mode_compute"] == 6
