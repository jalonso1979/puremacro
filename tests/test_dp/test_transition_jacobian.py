"""Path-specific derivatives compared to serial perturbations and re-clearing."""
from dataclasses import replace
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro.dp import load_economy
from puremacro.dp._economy_trials import _interpolate


EXAMPLES = Path(str(files("puremacro.dp"))) / "_examples"
DEBT = EXAMPLES / "dynamic_debt.mod"


def compare(model, **opts):
    batch = model.transition_jacobian(**opts)
    serial = model.jacobian(**{"dates": range(model.spec.periods), **opts})
    assert batch.passed and serial.passed
    assert batch.source_sha256 == sha256(model.path.read_bytes()).hexdigest()
    for k in ("levels", "intervention_levels"):
        pd.testing.assert_series_equal(getattr(batch, k), getattr(serial, k))
    for k in ("market_jacobian", "market_forcing", "unknown_jacobian", "direct",
              "feedback", "jacobian", "check_jacobian", "diagnostics"):
        pd.testing.assert_frame_equal(
            getattr(batch, k), getattr(serial, k), atol=5e-8, rtol=5e-8)
    return batch


@pytest.mark.pyodide_smoke
def test_announced_debt_differs_from_stationary_baseline():
    model = pm.load(DEBT, params={"T": 6, "shock": .001, "nodes": 96})
    opts = dict(inputs=["stimulus"], outputs=["B", "K", "C", "opening"])
    j = compare(model, **opts)
    assert j.intervention_levels[1, "stimulus"] == pytest.approx(.001)
    assert j.levels[1, "B"] == pytest.approx(.201)
    stationary = model.sequence_jacobian(**opts)
    assert np.max(abs(j.jacobian.values-stationary.jacobian.values)) > 1e-6
    response = j.response(pd.DataFrame({"stimulus": [1.e-5]}, index=[3]))
    actual = model.transition(periods=6, paths={"stimulus": [0, .001, 0, 1.e-5]})
    assert_allclose(response, actual.path[opts["outputs"]] - model.solve().path[opts["outputs"]],
                    atol=1e-9)


def test_changing_terminal_policy_and_reversed_dates():
    model = pm.load(EXAMPLES / "redistribution_types.mod",
                    params={"T": 6, "nodes": 120, "reform_tax": .0501})
    opts = dict(inputs=["A", "tau"], dates=[5, 0])
    j = compare(model, **opts)
    assert list(j.jacobian.columns) == [(5, "A"), (5, "tau"), (0, "A"), (0, "tau")]
    assert j.intervention_levels[0, "tau"] != j.intervention_levels[5, "tau"]
    assert_allclose(j.jacobian.xs("impatient_assets", level=1)
                    + j.jacobian.xs("patient_assets", level=1),
                    j.jacobian.xs("assets", level=1), atol=1e-8)


def test_endogenous_labor_and_tight_euler_check(tmp_path):
    path = tmp_path / "labor.mod"
    text = (EXAMPLES / "labor_supply.mod").read_text()
    path.write_text(text.replace("tau=.10;", "tau=.050001;"))
    params = {"T": 3, "nodes": 80}
    compare(pm.load(path, params=params), inputs="tau", outputs=["L", "H", "C", "disposable"])
    model = replace(load_economy(text.replace("tau=.10;", "tau=.05;"), params=params),
                    euler_tol=.00024276)
    with pytest.raises(ValueError, match="Euler violation"):
        model.jacobian(inputs=["tau"], outputs=["H"], dates=[0], method="batched", strict=False)


def test_leads_lags_shock_means_and_verification(tmp_path):
    path = tmp_path / "anticipated.mod"
    path.write_text(DEBT.read_text().replace("model;", """model;
        before=mean(A(-1)*exp(z));
        after=mean(A(+1)*exp(z));
        both=after-before;""").replace("checks;", """checks;
        timing=both-L*(A(+1)-A(-1));"""))
    model = pm.load(path, params={"T": 4, "nodes": 100, "shock": .0002})
    j = model.transition_jacobian(inputs="A", outputs=["both", "C"], dates=[0, 3], verify=True)
    assert j.verified_error is not None and j.verified_error < 1e-4
    expected = np.array([[0, 0], [-1, 0], [0, 1], [0, 0]]) * model.solve().path.L.iloc[0]
    assert_allclose(j.jacobian.xs("both", level=1), expected, atol=1e-9)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="reload"):
        model.transition_jacobian(inputs="A")


def test_joint_only_kink_is_detected(tmp_path):
    path = tmp_path / "kink.mod"
    path.write_text(DEBT.read_text().replace(
        "model;", "model; kink=min(abs(stimulus),abs(B-initial_debt));"))
    model = pm.load(path, params={"T": 4, "nodes": 100, "shock": .0002})
    opts = dict(inputs=["stimulus"], dates=[0], outputs=["kink"])
    j = model.transition_jacobian(**opts, strict=False)
    row = j.diagnostics.iloc[-1]
    assert row.partial_gap < 1e-3 and row.joint_gap > 1.9
    with pytest.raises(RuntimeError, match="unresolved"):
        j.response(pd.DataFrame({"stimulus": [.02]}, index=[0]))
    with pytest.raises(RuntimeError, match="unresolved"):
        model.transition_jacobian(**opts)


def test_crossed_interpolation_cells_do_not_use_baseline_weights():
    a = np.linspace(0, 5, 9)
    grids = a[None, None, :, None] + np.array([.4, -2.5])[:, None, None, None]
    guesses = np.arange(len(a)-1, -1, -1).clip(max=len(a)-2)[None, :, None]
    left, w = _interpolate(a[:, None], grids, guesses)
    for i in range(2):
        values = np.tile(a**2, 2)
        lo = values[left[i, 0, :, 0]]
        hi = values[left[i, 0, :, 0] + 1]
        assert_allclose(lo + w[i, 0, :, 0]*(hi-lo), np.interp(a, grids[i, 0, :, 0], a**2))


@pytest.mark.parametrize("options", [
    {"dates": []}, {"dates": [1, 1]}, {"dates": [3]}, {"dates": [True]},
    {"inputs": []}, {"outputs": ["z"]}, {"verify": 1}, {"strict": 0},
    {"diagnostic_tol": np.nan}, {"step": 0.},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        pm.load(DEBT, params={"T": 3}).transition_jacobian(**options)


def test_requires_one_asset_transition(tmp_path):
    with pytest.raises(ValueError, match="one-asset"):
        pm.load(EXAMPLES / "growth.mod").transition_jacobian()
    source = tmp_path / "stationary.mod"
    source.write_text(DEBT.read_text().split("transition;")[0])
    with pytest.raises(ValueError, match="declared transition"):
        pm.load(source).transition_jacobian()
    for method in ("batched", "unknown"):
        with pytest.raises(ValueError, match="method|dates"):
            pm.load(DEBT).jacobian(method=method)
