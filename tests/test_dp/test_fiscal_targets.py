"""Calibrate hours once, then change policy and the physical time constraint."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import puremacro as pm
from puremacro.dp._labor import _allocation
from tools.reference_validation import fiscal_targets as study


@pytest.mark.parametrize("gamma,nu", [(2., 1.), (2., 4.), (.8, .6), (3.5, 1.3), (1., 1000.)])
def test_static_hours_match_bisection_including_corner_and_negative_budget(gamma, nu):
    # Match both the serial and batched solver layouts, and exercise the
    # fallback for a large exponent ratio near a zero-consumption boundary.
    wage = np.array([[[[.65, 1.3, 2.1]], [[.55, 1.1, 1.9]]]])
    resources = np.array([-.99, -.62, -.2, 0., .5, 3., 70.])[:, None]*wage
    resources = np.concatenate([resources, resources + .1], axis=0)
    args = resources, wage, gamma, 4., nu
    c, hours = _allocation(*args)
    assert np.any(hours == 1.) and np.any(hours < 1.)
    assert_allclose((c, hours), study._bisection(*args), rtol=0., atol=1e-12)
    assert_allclose(c, resources + wage*hours, rtol=0., atol=1e-12)
    gap = 1 - 4*hours**nu*c**gamma/wage
    assert_allclose(np.where(hours == 1., np.minimum(0., gap), gap), 0., atol=1e-9)
    a = _allocation(resources[1, 0], wage[0, 0, 0], gamma, 4., nu)
    assert_allclose(a, [c[1, 0], hours[1, 0]], atol=1e-12, rtol=0.)


def test_target_recovery_and_fixed_cap_in_physical_units():
    fit = study.calibrate(.5)
    assert fit["target"]["initial"] == 7
    assert fit["chi"] == pytest.approx(8., abs=1e-7)
    assert fit["dH_dchi"] < 0
    # Hours now measure a fraction of the available .6 units of time.
    model = pm.load(study.SOURCE, params={"Tmax": .6, "chi": 8.})
    assert not model.spec.calibration.fitted
    assert model.spec.calibration.targets.loc["chi", "residual"] < -.002
    ss = model.steady_state()
    h = .6*ss.hours
    assert_allclose((ss.distribution*h).sum(), ss.levels.H, atol=1e-11)
    assert_allclose((ss.distribution*h*np.exp(model.spec.efficiency)).sum(), ss.levels.L, atol=1e-9)
    assert_allclose((ss.distribution*(h == .6)).sum(), ss.levels.at_cap, atol=1e-11)
    assert .10 < ss.levels.at_cap < .12
    wage = (1-ss.levels.tau)*ss.levels.w*np.exp(model.spec.efficiency)
    wedge = wage/ss.consumption**2 - 8*h**2
    assert np.all(wedge[h == .6] >= -1e-10)
    assert_allclose(wedge[h < .6], 0., atol=1e-10)


@pytest.fixture(scope="module")
def evidence():
    return json.loads(Path(study.__file__).with_suffix(".json").read_text())


def test_reference_keeps_fits_fixed_and_subgroups_add_back(evidence):
    for file in (study.SOURCE, Path(study.__file__), Path(study.fiscal_hours.__file__)):
        digest = evidence["file_sha256"][file.relative_to(study.ROOT).as_posix()]
        assert digest == sha256(file.read_bytes()).hexdigest()
    index = {(x["frisch"], x["Tmax"], x["nodes"], x["periods"]) for x in evidence["cases"]}
    assert index == set(study.designs())
    for row in evidence["cases"]:
        e = row["frisch"]
        if row["Tmax"] == 1.:
            fit = evidence["calibrations"][str(e)]
            assert row["chi"] == fit["chi"]
            assert abs(fit["target"]["residual"]) < 1e-9
            assert fit["rank"] == 1 and fit["dH_dchi"] < 0
            if row["nodes"] == 160:
                assert abs(row["fixed_chi_target_error"]) < 1e-8
            assert row["paired"]
            assert (row["tax_minus_cut_type_welfare_pp"]["impatient"] < 0) == (e == 1.)
            assert row["tax_minus_cut_type_welfare_pp"]["patient"] > 0
        for closure in row["closures"].values():
            if closure["passed"]:
                assert max(closure["audit"]["max_discrepancies"].values()) < 1e-8
                assert max(closure["audit"]["max_euler_error"].values()) < .01
        if row["paired"]:
            assert row["max_initial_discrepancy"] < 1e-9
            for kind, partitions in row["initial_state_comparison"].items():
                for group in partitions.values():
                    assert_allclose(sum(cell["share"] for cell in group.values()), 1., atol=1e-10)
                    contribution = sum(cell["contribution_pp"] for cell in group.values())
                    assert_allclose(contribution, row["tax_minus_cut_type_welfare_pp"][kind],
                                    atol=2e-10, rtol=0.)
    for e in study.ELASTICITIES:
        for rule in study.RULES:
            limits = evidence["horizon_sensitivity"][str(e)][rule]
            assert limits["type_welfare_max_abs_difference_pp"] < 1e-7
            assert limits["first_40_max_abs_difference"] < 1e-7


def test_cap_refinement_distinguishes_a_failed_path_from_a_valid_comparison(evidence):
    for key in study.RULES:
        assert max(evidence["slack_cap_max_differences"][key].values()) < 1e-8
    rows = {c["nodes"]: c for c in evidence["cases"] if c["Tmax"] == .6}
    assert rows[160]["closures"]["payroll_tax"]["passed"]
    assert not rows[160]["paired"]
    assert "Euler violation" in rows[160]["closures"]["transfer_cut"]["reason"]
    assert "tax_minus_cut_type_welfare_pp" not in rows[160]
    for n in (320, 640):
        assert rows[n]["paired"]
        assert .10 < rows[n]["initial"]["at_cap"] < .12
        assert rows[n]["chi"] == 8.
