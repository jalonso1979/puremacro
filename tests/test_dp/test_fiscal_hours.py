"""Labor supply, incidence and policy derivatives for two debt closures."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tools.reference_validation import fiscal_hours as study


@pytest.fixture(scope="module")
def comparison():
    return study.compare(periods=40, nodes=160)


def test_common_allocation_and_earnings_tax_base(comparison):
    report, runs = comparison
    cuts, tax = runs["transfer_cut"], runs["payroll_tax"]
    assert max(report["maximum_initial_discrepancies"].values()) < 1e-9
    for run in runs.values():
        p = run.path
        assert_allclose(p.B.iloc[:2], [.2, .225], rtol=0., atol=1e-9)
        assert_allclose(p.opening, np.r_[.2, p.B.iloc[:-1]], rtol=0., atol=1e-9)
        assert_allclose(p.correction, .4*(p.opening-.2), rtol=0., atol=1e-9)
        assert_allclose(p.B + p.tau*p.w*p.L, (1+p.r)*p.opening+p.rebate, rtol=0., atol=1e-9)
        assert_allclose(p.Y + .92*p.K, p.C + p.next_assets-p.B, rtol=0., atol=1e-9)
        for key in study.GROUPED:
            assert_allclose(p[key], .35*p[f"{key}_impatient"]+.65*p[f"{key}_patient"], atol=1e-10)
        assert_allclose((p.L-p.labor), 0., atol=1e-9)
        assert run.initial.levels.H < run.initial.levels.L
    assert_allclose(cuts.path.tau, .05, rtol=0., atol=1e-10)
    assert_allclose(tax.path.tau.iloc[:2], .05, rtol=0., atol=1e-9)
    x, y = cuts.path.iloc[2], tax.path.iloc[2]
    assert_allclose(.05*x.w*x.L - .2*x.r - x.rebate, .01, atol=1e-9)
    assert_allclose((y.tau-.05)*y.w*y.L, .01, atol=1e-9)
    for key in ("H", "H_impatient", "H_patient", "L"):
        assert y[key] < cuts.initial.levels[key] < x[key]


def test_state_utility_and_type_welfare_have_different_rankings(comparison):
    report, runs = comparison
    for key in study.RULES:
        audit = report["closures"][key]["audit"]
        assert max(audit["max_discrepancies"].values()) < 1e-8
        assert max(audit["max_euler_error"].values()) < 3e-4
        assert max(audit["max_hours_foc_error"].values()) < 1e-10
        assert 0 < audit["min_hours"] < audit["max_hours"] < 1
    # Welfare before observing wealth and productivity can favor the rule
    # that a minority of the type's initial state distribution prefers.
    assert min(report["tax_minus_cut_type_welfare_pp"].values()) > 0
    preferences = report["initial_mass_preferring_each_rule_by_type"]
    assert preferences["impatient"]["transfer_cut"] > .5
    assert preferences["patient"]["payroll_tax"] > .5
    assert runs["payroll_tax"].type_welfare.loc["impatient", "losers"] > .6
    for shares in preferences.values():
        assert_allclose(sum(shares.values()), 1., atol=1e-12)


def test_independent_audit_rejects_corrupt_reports(comparison):
    _, runs = comparison
    run = runs["payroll_tax"]
    model = study.load("payroll_tax", periods=40)
    for key in ("disposable_patient", "labor_impatient", "H_patient", "euler_max"):
        p = run.path.copy()
        p.loc[2, key] += .001
        with pytest.raises(AssertionError):
            study.audit(model, replace(run, path=p))
    with pytest.raises(AssertionError):
        study.audit(model, replace(run, cev_percent=run.cev_percent+.001))
    with pytest.raises(AssertionError):
        study.audit(model, replace(run, hours=run.hours*.99))


def test_reference_crosses_both_grids_and_horizons():
    report = json.loads(Path(study.__file__).with_suffix(".json").read_text())
    for path in (study.SOURCE, Path(study.__file__)):
        assert report["file_sha256"][path.relative_to(study.ROOT).as_posix()] == sha256(path.read_bytes()).hexdigest()
    for key, periods, nodes in (("baseline", 120, 160), ("extended_horizon", 180, 160),
                                ("finer_grid", 120, 320), ("extended_finer_grid", 180, 320)):
        case = report[key]
        assert (case["periods"], case["nodes"]) == (periods, nodes)
        assert max(case["maximum_initial_discrepancies"].values()) < 1e-9
        assert min(case["tax_minus_cut_type_welfare_pp"].values()) > 0
        for rule, row in case["closures"].items():
            assert row["terminal_debt_gap"] < .001
            assert max(row["audit"]["max_discrepancies"].values()) < 1e-8
            assert max(row["audit"]["max_euler_error"].values()) < (3e-4 if nodes == 160 else 1e-4)
            horizon = report["horizon_sensitivity"][str(nodes)][rule]
            assert horizon["first_40_max_abs_difference"] < 1e-7
            assert horizon["type_welfare_max_abs_difference_pp"] < 1e-7
            grid = report["grid_sensitivity"][str(periods)][rule]
            assert grid["type_welfare_max_abs_difference_pp"] < 3e-4
    for rule in study.RULES:
        row = report["changing_baseline_derivatives"][rule]
        assert (row["periods"], row["date"], row["baseline_stimulus"]) == (40, 1, .025)
        assert set(row["maximum_error_by_output"]) == set(study.OUTPUTS)
        assert row["maximum_absolute_slope_error"] < 1e-5
        slopes = row["first_five_slopes"]
        assert_allclose(slopes["B"][:2], [0, 1], rtol=0., atol=1e-8)
        for key in ("H", "H_impatient", "H_patient", "L"):
            assert (slopes[key][2] < 0) == (rule == "payroll_tax")


@pytest.mark.reference
@pytest.mark.parametrize("rule", study.RULES)
def test_live_reform_derivative_matches_nonlinear_resolves(rule):
    assert study.derivatives(rule)["maximum_absolute_slope_error"] < 1e-5
