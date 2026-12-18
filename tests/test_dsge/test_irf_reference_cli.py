"""CLI comparisons with independent Dynare/Octave first-order stock references."""

import hashlib
import json
from pathlib import Path

import pytest

from puremacro.dsge.cli import run_cli


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "dynare_irf"
MODEL = FIXTURES / "stock_begin.mod"
REFERENCE = FIXTURES / "stock_begin.json"


def compare(source=MODEL, reference=REFERENCE, *flags):
    return run_cli(["parity", str(source), "--reference", str(reference), "--format", "json", *flags])


def write_reference(tmp_path, data):
    reference = tmp_path / "ref.json"
    reference.write_text(json.dumps(data), encoding="utf-8")
    return reference


@pytest.mark.parametrize("name", ["stock_begin", "stock_end"])
def test_external_stock_reference(name, capsys):
    assert compare(FIXTURES / f"{name}.mod", FIXTURES / f"{name}.json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PASS"
    assert report["first_difference"] is None
    assert report["max_abs_error"] < 1e-12
    assert report["impact"] == 0 and report["periods"] == 4
    assert report["shock"] == "e" and report["shock_size"] == 1
    assert report["dynare_version"] == "7.2"


def test_first_difference_in_date_order_and_label_alignment(tmp_path, capsys):
    data = json.loads(REFERENCE.read_text())
    data["irfs"] = {name: data["irfs"][name] for name in ("y", "k")}
    data["irfs"]["k"][2] += .5
    data["irfs"]["y"][1] += .25
    reference = write_reference(tmp_path, data)
    assert compare(MODEL, reference) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "FAIL"
    assert report["max_abs_error"] == pytest.approx(.5)
    diff = report["first_difference"]
    assert diff["quantity"] == "irf" and diff["variable"] == "y" and diff["horizon"] == 1
    assert diff["puremacro"] == pytest.approx(1)
    assert diff["dynare"] == 1.25
    assert compare(MODEL, reference, "--tol", ".51", "--quiet") == 0
    assert not capsys.readouterr().out
    data["steady_state"]["k"] = 2
    assert compare(MODEL, write_reference(tmp_path, data)) == 1
    diff = json.loads(capsys.readouterr().out)["first_difference"]
    assert diff["quantity"] == "steady_state" and diff["variable"] == "k"
    assert diff["horizon"] is None


def test_shock_size_is_a_level_innovation(tmp_path, capsys):
    model = tmp_path / "scaled.mod"
    model.write_text(MODEL.read_text().replace("stderr 1", "stderr .125"))
    data = json.loads(REFERENCE.read_text())
    data["source_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    data["shock_size"] = .125
    data["irfs"] = {k: [x / 8 for x in values] for k, values in data["irfs"].items()}
    assert compare(model, write_reference(tmp_path, data)) == 0
    assert json.loads(capsys.readouterr().out)["max_abs_error"] < 1e-12


@pytest.mark.parametrize("changes", [
    {"format": "other"}, {"order": True}, {"order": 2}, {"impact": 1}, {"periods": 3},
    {"shock": "wrong"}, {"shock_size": 0.9}, {"source_sha256": "wrong"},
    {"irfs": {"k": [1.] * 4}}, {"irfs": {"k": [1.] * 4, "y": [0.] * 3}},
    {"steady_state": {"k": 0., "y": False}}, {"steady_state": {"k": 0., "y": float("nan")}},
    {"irfs": {"k": [1.] * 4, "y": [0., 1., .9, None]}},
    {"irfs": {"k": [1.] * 4, "y": [0., 1., .9, float("inf")]}},
    {"extra": 42}, {"dynare_version": ""},
])
def test_invalid_inputs_never_pass_even_with_high_tolerance(tmp_path, capsys, changes):
    data = json.loads(REFERENCE.read_text())
    data.update(changes)
    assert compare(MODEL, write_reference(tmp_path, data), "--tol", "10") == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "UNAVAILABLE" and report["reason"]


def test_duplicate_keys_and_stale_reference(tmp_path, capsys):
    bad = tmp_path / "duplicate.json"
    bad.write_text(REFERENCE.read_text().replace('"k":0', '"k":3,"k":0'))
    assert compare(MODEL, bad) == 2
    assert "duplicate" in json.loads(capsys.readouterr().out)["reason"]
    assert compare(MODEL, FIXTURES / "stock_end.json") == 2
    assert "source_sha256" in json.loads(capsys.readouterr().out)["reason"]


def test_refuses_to_read_a_neighboring_reference_implicitly(capsys):
    assert run_cli(["parity", str(MODEL), "--format", "json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "UNAVAILABLE" and "--reference" in report["reason"]


@pytest.mark.parametrize("old, new", [
    ("order=1", "order=2"), ("irf=4", "irf=5"), ("nograph);", "nograph) y;"),
    ("nograph);", "nograph); stoch_simul(order=1,irf=4);"),
    ("var k", '@#include "missing.mod"\nvar k'),
    ("var k", "disp('unrecognized script'); var k"),
    ("varexo e;", "varexo e u;"),
])
def test_unsupported_models_fail_closed(tmp_path, capsys, monkeypatch, old, new):
    source = MODEL.read_text().replace(old, new)
    if old == "varexo e;":
        source = source.replace("stderr 1;", "stderr 1; var u; stderr 1; corr e,u=.5;")
    else:
        monkeypatch.setattr("puremacro.dsge._irf_reference.read_mod",
                            lambda text: pytest.fail("unexpected model compilation"))
    model = tmp_path / "unsupported.mod"
    model.write_text(source)
    data = json.loads(REFERENCE.read_text())
    data["source_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    assert compare(model, write_reference(tmp_path, data)) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "UNAVAILABLE"


@pytest.mark.parametrize("flags", [
    ("--order", "2"), ("--tol", "nan"), ("--tol", "-1"), ("--tol", "inf"),
    ("--format", "markdown"), ("--outdir", "ignored"),
])
def test_invalid_cli_requests_return_nonzero(flags):
    assert compare(MODEL, REFERENCE, *flags) == 2


def test_text_reports_impact_and_first_error(tmp_path, capsys):
    data = json.loads(REFERENCE.read_text())
    data["irfs"]["k"][0] = 0
    reference = write_reference(tmp_path, data)
    assert run_cli(["parity", str(MODEL), "--reference", str(reference)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "k" in out and "h=0" in out
