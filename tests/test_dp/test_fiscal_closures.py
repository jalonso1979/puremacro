"""Repayment rules at common debt, prices and inherited wealth."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tools.reference_validation import fiscal_closures as study


@pytest.fixture(scope="module")
def comparison():
    return study.compare(periods=40, nodes=160)


def test_same_borrowing_and_initial_law_different_repayment_incidence(comparison):
    report, results = comparison
    cuts, tax = results["transfer_cut"], results["payroll_tax"]
    assert_allclose(cuts.initial.distribution, tax.initial.distribution, rtol=0, atol=1e-12)
    assert_allclose(cuts.initial.consumption, tax.initial.consumption, rtol=0, atol=1e-10)
    for run in (cuts, tax):
        p = run.path
        assert_allclose(p.issuance.iloc[:2], [0, .025], atol=1e-9)
        assert_allclose(p.opening, np.r_[.2, p.B.iloc[:-1]], atol=1e-9)
        assert_allclose(p.correction.iloc[:3], [0., 0., .01], atol=1e-9)
        assert_allclose(p.B + p.revenue, (1+p.r)*p.opening+p.rebate, atol=1e-9)
        assert_allclose(p.C, .35*p.C_impatient+.65*p.C_patient, atol=1e-9)
        assert_allclose(p.primary_surplus, p.r*.2 + p.correction-p.stimulus, atol=1e-9)
    # At date 2 a one-cent correction is spread equally under one rule
    # and proportional to earnings under the other.
    assert_allclose(cuts.path.tau, .05, atol=1e-10)
    at_two = cuts.path.iloc[2]
    assert_allclose(.05*at_two.w*at_two.L - .2*at_two.r - at_two.rebate, .01, atol=1e-9)
    at_two = tax.path.iloc[2]
    assert_allclose((at_two.tau - .05)*at_two.w*at_two.L, .01, atol=1e-9)
    assert max(report["closures"]["payroll_tax"]["maximum_independent_discrepancies"].values()) < 1e-8


def test_type_welfare_is_ex_ante_and_initial_mass_is_conditional(comparison):
    report, results = comparison
    for key, x in results.items():
        assert report["closures"][key]["maximum_independent_discrepancies"]["type_welfare_percent"] < 1e-9
        for i, group in enumerate(("impatient", "patient")):
            weights = x.distributions[:-1, i]
            consumption = (weights*x.consumption[:, i]).sum(axis=(1, 2))/weights.sum(axis=(1, 2))
            assert_allclose(x.path[f"C_{group}"], consumption, rtol=0, atol=1e-10)
            assert_allclose(sum(x.welfare_shares(household_type=group).values()), 1, atol=1e-10)
    # With this calibration an ex-ante gain can coexist with a majority of
    # households experiencing a conditional loss.
    impatient = results["transfer_cut"].type_welfare.loc["impatient"]
    assert impatient.welfare_percent > 0 and impatient.losers > .5
    for group, row in report["initial_mass_preferring_each_rule_by_type"].items():
        assert_allclose(sum(row.values()), 1., atol=1e-10)
        assert report["tax_minus_cut_type_welfare_pp"][group] > 0
        assert 0 < row["transfer_cut"] < row["payroll_tax"] < 1


@pytest.mark.parametrize("rule", study.RULES)
def test_dated_slope_at_actual_issue_matches_two_nonlinear_resolves(rule):
    model = study.load(rule, periods=40)
    columns = ["K", "B", "C_impatient", "C_patient", "tau", "rebate"]
    j = model.transition_jacobian(inputs=["stimulus"], dates=[1], outputs=columns)
    assert j.intervention_levels.loc[(1, "stimulus")] == pytest.approx(.025)
    slope = j.jacobian[1, "stimulus"].unstack("output")[columns]
    assert_allclose(slope.B.iloc[:2], [0, 1], atol=1e-8)
    assert_allclose(slope.tau.iloc[0], 0., atol=1e-8)
    if rule == "transfer_cut":
        assert_allclose(slope.tau, 0., atol=1e-10)
    else:
        assert slope.tau.iloc[2] > 0.
    h = 2e-5
    up, down = (
        model.transition(periods=40, paths={"stimulus": [0, .025+sign*h]}) for sign in (1, -1)
    )
    assert_allclose(slope, (up.path[columns]-down.path[columns])/(2*h), atol=1e-4, rtol=0)


def test_reference_keeps_full_horizon_and_grid_comparisons():
    report = json.loads(Path(study.__file__).with_suffix(".json").read_text())
    for path in (study.SOURCE, Path(study.__file__)):
        digest = report["file_sha256"][path.relative_to(study.ROOT).as_posix()]
        assert digest == sha256(path.read_bytes()).hexdigest()
    for key, T, n in (("baseline", 120, 160), ("extended_horizon", 180, 160),
                      ("finer_grid", 180, 320)):
        case = report[key]
        assert (case["periods"], case["nodes"]) == (T, n)
        assert all(gain > 0 for gain in case["tax_minus_cut_type_welfare_pp"].values())
        for rule in study.RULES:
            row = case["closures"][rule]
            assert all(len(values) == 5 for values in row["first_five_dates"].values())
            assert row["terminal_debt_gap"] < .001
            assert max(row["maximum_independent_discrepancies"].values()) < 1e-8
    for key in study.RULES:
        assert report["horizon_sensitivity"][key]["first_40_max_abs_difference"] < 1e-7
        d = report["changing_baseline_derivatives"][key]
        assert d["all_intervention_dates"] == list(range(40))
        assert d["baseline_stimulus"] == [0., .025] + [0.]*38
        assert max(d["max_discrepancies_vs_individual_dated_columns"].values()) < 1e-7
        slopes = d["first_five_consumption_slopes_to_date_one_transfer"]
        for outcome, total in slopes["jacobian"].items():
            assert_allclose(np.array(slopes["direct"][outcome]) + slopes["feedback"][outcome],
                            total, rtol=0, atol=1e-10)
        assert len(d["nonlinear_resolves"]) == 4
        assert max(x["maximum_absolute_slope_error"] for x in d["nonlinear_resolves"]) < 1e-4
        for timings in d["timing"]["seconds"].values():
            assert len(timings) == 3 and min(timings) > 0
