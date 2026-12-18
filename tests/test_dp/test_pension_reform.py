"""Calendar incidence and exact log-utility checks for the pension example."""
from __future__ import annotations

import numpy as np
import pytest

from tools.reference_validation.pension_reform import run_pension_reform


@pytest.fixture(scope="module")
def paths():
    return run_pension_reform()


def test_retirement_and_payroll_timing(paths):
    # One unit worker pays for two unit retirees. At t=1 only the oldest
    # recipient qualifies for the grandfathered pension.
    bills = {"baseline": [.36, .36, .36], "all": [.36, .24, .24],
             "grandfathered": [.36, .30, .24]}
    for rule, cohorts in paths.items():
        for t, bill in enumerate(bills[rule]):
            worker = cohorts[t]
            assert worker.pension[0] == 0
            revenue = worker.tax[0] * (1 if t == 0 else 1.05)
            assert revenue == pytest.approx(bill)
            payments = sum(cohorts[b].pension[t - max(0, b)] for b in [t - 1, t - 2])
            assert payments == pytest.approx(revenue)
    np.testing.assert_allclose(paths["grandfathered"][-1].pension, [.18, .18])
    np.testing.assert_allclose(paths["grandfathered"][0].pension, [0, .12, .12])
    np.testing.assert_allclose(paths["all"][-1].pension, [.18, .12])


def test_preannouncement_savings_survival_and_remaining_welfare(paths):
    # Pre-announcement households solved the same three-age baseline problem.
    old = paths["baseline"][0]
    for cohorts in paths.values():
        for birth, row in cohorts.items():
            dates = np.arange(max(0, birth), birth + 3)
            np.testing.assert_array_equal(row.dates, dates)
            assert row.assets[0] == pytest.approx(old.assets[max(0, -birth)])
            assert row.assets[-1] == pytest.approx(0)
            assert np.all((row.assets[1:-1] > 0) & (row.assets[1:-1] < 1))
            assert np.all(row.c > 0)
            np.testing.assert_allclose(row.c[1:] / row.c[:-1], .96 * 1.04, atol=1e-12, rtol=0)

            def wealth(path):
                earnings = (dates == birth) * np.where(dates == 0, 1, 1.05) * (1 - path.tax)
                income = earnings + path.pension
                np.testing.assert_allclose(path.c + path.assets[1:],
                                           1.04 * path.assets[:-1] + income, atol=1e-12, rtol=0)
                return 1.04 * path.assets[0] + sum(income / 1.04**np.arange(len(dates)))

            # In this interior log optimum, the CEV also equals the change
            # in remaining present-value resources, including inherited savings.
            expected = wealth(row) / wealth(paths["baseline"][birth]) - 1
            assert row.cev_percent == pytest.approx(100 * expected, abs=1e-11)


def test_announcement_and_grid_sensitivity(paths):
    protected, cut = paths["grandfathered"], paths["all"]
    assert cut[-2].cev_percent == pytest.approx(0)
    assert protected[-1].cev_percent == pytest.approx(0)
    assert cut[-1].c[0] < protected[-1].c[0]  # t=0 reaction before benefits fall
    assert cut[0].cev_percent == pytest.approx(protected[0].cev_percent)
    assert protected[1].cev_percent < 0 < cut[1].cev_percent
    assert protected[2].cev_percent == pytest.approx(cut[2].cev_percent)
    coarse = run_pension_reform(nodes=17)
    for rule, cohorts in paths.items():
        for birth, row in cohorts.items():
            other = coarse[rule][birth]
            assert max(row.max_c_error, other.max_c_error) < 1e-12
            np.testing.assert_allclose(row.c, other.c, atol=1e-12, rtol=0)
            assert row.cev_percent == pytest.approx(other.cev_percent, abs=1e-11)
