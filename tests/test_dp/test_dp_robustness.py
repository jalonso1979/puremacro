"""Distinguish numerical stability from a narrow market residual."""

from dataclasses import replace
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro import dp
from puremacro.dp.robustness import _assess, _grid, _rankings

HERE = Path(str(files("puremacro.dp"))) / "_examples"
MODEL = HERE / "redistribution.mod"
PAR = {"reform_tax": 0.10}


@pytest.fixture(scope="module")
def experiment():
    model = pm.load(MODEL, params=PAR)
    return model, model.robustness(grids=[480, 240], horizons=[160, 220])


def test_fixed_reform_and_ambiguous_group(experiment):
    model, study = experiment
    assert isinstance(study, dp.RobustnessStudy)
    assert model.spec.assets.size == 240
    assert model.spec.periods == 160
    assert study.metadata["source_hashes"] == model.source_hashes
    assert len(study.runs) == 4 and study.runs.status.eq("ok").all()
    assert study.runs.market_error.max() < 1e-8
    assert study.runs.accounting_error.max() < 1e-8
    np.testing.assert_allclose(study.runs[["winners", "losers", "unresolved"]].sum(axis=1), 100)
    assert study.assessment.loc["welfare", "verdict"] == "stable"
    assert study.assessment.loc["group_2", "direction"] == "sign change"
    assert study.assessment.loc["group_2", "verdict"] == "sensitive"
    assert study.runs.welfare.min() == pytest.approx(0.35070139, abs=1e-6)
    assert study.runs.welfare.max() == pytest.approx(0.35186853, abs=1e-6)


def test_matched_differences_and_export(experiment, tmp_path):
    model, study = experiment
    diff = study.contrasts()
    assert len(diff) == 2 and diff.ok.all()
    assert (diff.group_2 < -0.001).all()
    assert study.contrasts("periods").group_2.abs().max() < 1e-7
    assert study.contrasts("tol").empty
    effects = study.sensitivity()
    assert effects.loc["nodes", "group_2"] == pytest.approx(diff.group_2.abs().max())
    assert effects.loc["periods", "valid_pairs"] == 2
    assert "tol" not in effects.index
    assert study.rankings.ranking.eq("left higher").all()
    with pytest.raises(ValueError):
        study.contrasts("shock")
    assert "4/4" in study.summary()
    parsed = json.loads(study.export(tmp_path/"study.json").read_text())
    assert parsed["metadata"]["params"] == PAR
    assert parsed["runs"][0]["group_2"] == study.runs.iloc[0].group_2
    assert "tabular" in study.export(tmp_path/"study.tex").read_text()
    assert len(pd.read_csv(study.export(tmp_path/"study.csv"))) == 4
    with pytest.raises(ValueError):
        study.export(tmp_path/"study.dat")
    plt = pytest.importorskip("matplotlib.pyplot")
    ax = study.plot("group_2")
    assert len(ax.get_legend().texts) == 2
    plt.close(ax.figure)


def test_grid_uses_declared_curvature_and_keeps_other_parameters():
    model = dp.load_economy(MODEL)
    fresh = dp.load_economy(MODEL, params={"nodes": 390})
    np.testing.assert_array_equal(_grid(model, 390), fresh.assets)
    assert model.parameters["nodes"] == 240
    with pytest.raises(ValueError, match="linspace"):
        _grid(replace(model, _asset_expression="[0,1,2]"), 3)
    with pytest.raises(ValueError, match="preserve"):
        _grid(replace(model, _asset_expression="linspace(0,1,nodes)"), 40)


def test_failed_rows_preserve_design_and_never_skip_a_failed_cell(tmp_path, monkeypatch):
    original = dp.Economy.solve

    def solve(self):
        if len(self.assets) == 250:
            raise RuntimeError("bad grid")
        return original(self)

    monkeypatch.setattr(dp.Economy, "solve", solve)
    study = dp.load_economy(MODEL).robustness(grids=[240, 250, 260], outcomes="welfare")
    assert study.assessment.loc["welfare", "verdict"] == "incomplete"
    assert "bad grid" in study.summary()
    assert study.sensitivity().loc["nodes", "valid_pairs"] == 0
    assert np.isnan(study.sensitivity().loc["nodes", "welfare"])
    assert list(study.contrasts().ok) == [False, False]
    assert study.contrasts().welfare.isna().all()
    assert json.loads(study.export(tmp_path/"failed.json").read_text())["runs"][1]["welfare"] is None
    failed = dp.load_economy(MODEL).robustness(grids=[250])
    assert failed.assessment.verdict.eq("incomplete").all()
    assert "0/1" in failed.summary()
    assert json.loads(failed.export(tmp_path/"all.json").read_text())["rankings"][0]["ranking"] == "incomplete"


def test_actual_terminal_failure_and_threshold():
    study = dp.load_economy(MODEL).robustness(horizons=[4, 160], threshold_percent=100.0)
    assert study.runs.iloc[0].status == "failed"
    assert "terminal" in study.runs.iloc[0].error
    assert study.runs.iloc[1].unresolved == pytest.approx(100)
    assert study.assessment.verdict.eq("incomplete").all()


def test_types_conditional_means_and_independent_reevaluation():
    model = dp.load_economy(HERE/"redistribution_types.mod")
    study = model.robustness(outcomes=["type_welfare", "group_welfare", "winners"])
    sol = model.solve()
    mu = sol.initial.distribution
    means = (mu * sol.cev_percent).sum(axis=(0, 1)) / mu.sum(axis=(0, 1))
    row = study.runs.iloc[0]
    assert row.type_patient == pytest.approx(sol.type_welfare.loc["patient", "welfare_percent"])
    assert row.group_0 == pytest.approx(means[0])
    assert row.winners == pytest.approx(100*sol.winner_share)
    assert study.assessment.verdict.eq("untested").all()
    assert len(study.rankings) == 4
    assert study.sensitivity().empty


def test_bounds_and_tolerances_are_separate_axes():
    m = dp.load_economy(MODEL)
    study = m.robustness(tolerances=[1e-10, 1e-8], upper_bounds=[180, 220])
    assert len(study.runs) == 4 and study.runs.status.eq("ok").all()
    assert study.contrasts("tol").after.eq(1e-10).all()
    assert study.contrasts("upper").after.eq(220).all()
    assert m.assets[-1] == 180


def test_rankings_direction_and_top_mass_are_independent_checks():
    data = pd.DataFrame(dict(status=["ok", "ok"], group_0=[2., 1.], group_1=[1., 2.],
                             upper_mass=[0., 0.0001], welfare=[0., 0.00002]))
    assert _rankings(data, ["group_0", "group_1"], 1e-4, True).ranking.iloc[0] == "reversal"
    assert _assess(data, ["welfare"], 1e-4, .01, 1e-6).verdict.iloc[0] == "boundary"
    assert _assess(data, ["welfare"], 1e-4, .01, .1).verdict.iloc[0] == "unresolved"
    data["welfare"] = [-1e-9, 1e-9]
    assert _assess(data, ["welfare"], 1e-4, .01, .1).verdict.iloc[0] == "unresolved"


@pytest.mark.parametrize("kwargs", [
    {"grids": []}, {"grids": [140, 140]}, {"grids": [2]}, {"grids": [True]},
    {"grids": [50000]}, {"horizons": [1]}, {"horizons": [5.5]},
    {"tolerances": [np.nan]}, {"tolerances": [0]}, {"upper_bounds": [0]},
    {"outcomes": ["type_welfare"]}, {"outcomes": []}, {"stability_pp": -1},
    {"threshold_percent": -0.5}, {"upper_mass_tol": 2}, {"grids": 240},
])
def test_reject_incoherent_experiments(kwargs):
    with pytest.raises(ValueError):
        dp.load_economy(MODEL).robustness(**kwargs)


def test_refuse_policy_changes_and_stale_sources(tmp_path):
    m = dp.load_economy(MODEL)
    with pytest.raises(ValueError, match="duration"):
        replace(m, paths={"tau": .09}).robustness(horizons=[160, 220])
    with pytest.raises(ValueError, match="transition"):
        replace(m, periods=0).robustness()
    mod = tmp_path/"policy.mod"
    mod.write_bytes(MODEL.read_bytes())
    loaded = pm.load(mod)
    mod.write_text(mod.read_text()+"\n// revised\n")
    with pytest.raises(ValueError, match="changed"):
        loaded.robustness()
