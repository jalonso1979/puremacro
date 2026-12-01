"""Gertler-Karadi (2011) percent-deviation scorecard and credit-policy regimes.

``GertlerKaradiResult.to_frame()`` holds level deviations ``x_t - x_ss`` (the
model is linearised in levels); ``to_frame(units="pct")`` holds
``100 * (x_t - x_ss) / x_ss`` (docs/ADVISORY.md, 2026-09-30).

Every expected percent below is a level deviation divided by its steady state,
times 100, at the canonical calibration: capital -0.28663 / 5.66010 = -5.06%,
net worth -0.67884 / 1.38109 = -49.15%, investment -0.01005 / 0.14148 = -7.10%.
Q (steady state 1) and the credit spread, a rate shown in annualised basis
points (level x 40000), preserve their exact scales under both conventions.
"""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.dsge.gertler_karadi import GK2011_PARAMS, solve_gertler_karadi

#: Default solve (OccBin, -5% capital-quality shock, nu_g = 10):
#: variable -> (impact %, trough/peak %, quarter of trough/peak, final % at t=40).
EXPECTED_SCORECARD = {
    "Y": (-1.60, -2.82, 4, -0.32),
    "I": (-7.10, -9.89, 3, 3.80),
    "C": (-0.65, -3.89, 14, -1.51),
    "Q": (-7.68, -7.68, 1, -0.02),
    "N": (-49.15, -49.15, 1, -7.44),
    "K": (-5.06, -13.49, 7, -3.52),
}
EXPECTED_SPREAD_BPS = (255.8, 255.8, 1, 20.2)

#: Credit-policy regimes: (impact Y %, trough Y %, impact N %, spread bps,
#: cumulative Y loss as the sum of the 40 quarterly percent deviations, active quarters).
EXPECTED_POLICY = {
    0: (-2.15, -3.63, -61.72, 603.7, -44.06, 11),
    10: (-1.60, -2.82, -49.15, 255.8, -43.99, 14),
    20: (-1.49, -2.65, -46.87, 192.9, -43.95, 15),
}


def _peak_and_quarter(series: np.ndarray) -> tuple[float, int]:
    lo, hi = float(np.min(series)), float(np.max(series))
    peak = lo if abs(lo) > abs(hi) else hi
    quarter = int(np.argmax(np.abs(series))) + 1
    return peak, quarter


def test_gertler_karadi_scorecard_reports_percent_deviations():
    """Verify default OccBin Gertler-Karadi scorecard in percent deviations."""
    res = solve_gertler_karadi()
    pct = res.to_frame(units="pct")
    lvl = res.to_frame(units="level")

    for var, (impact, peak, quarter, final) in EXPECTED_SCORECARD.items():
        s = pct[var].to_numpy()
        got_peak, got_q = _peak_and_quarter(s)
        assert float(s[0]) == pytest.approx(impact, abs=0.006), (var, "impact")
        assert got_peak == pytest.approx(peak, abs=0.006), (var, "trough/peak")
        assert got_q == quarter, (var, "quarter")
        assert float(s[39]) == pytest.approx(final, abs=0.006), (var, "final")

    prem_bps = lvl["prem"].to_numpy() * 40_000.0
    sp_peak, sp_q = _peak_and_quarter(prem_bps)
    assert (float(prem_bps[0]), sp_peak, sp_q, float(prem_bps[39])) == pytest.approx(
        EXPECTED_SPREAD_BPS, abs=0.06
    )


@pytest.mark.parametrize("nu_g,expected", sorted(EXPECTED_POLICY.items()))
def test_gertler_karadi_policy_table_reports_percent_deviations(nu_g: int, expected: tuple):
    """Verify credit-policy comparison across nu_g = 0, 10, 20 in percent deviations."""
    params = {k: v for k, v in GK2011_PARAMS.items() if k != "prem_trigger"}
    params["nu_g"] = float(nu_g)
    res = solve_gertler_karadi(params=params)
    pct = res.to_frame(units="pct")
    lvl = res.to_frame(units="level")

    y_pct = pct["Y"].to_numpy()
    n_pct = pct["N"].to_numpy()
    prem_bps = lvl["prem"].to_numpy() * 40_000.0

    got = (
        float(y_pct[0]),
        float(np.min(y_pct)),
        float(n_pct[0]),
        float(prem_bps[0]),
        float(np.sum(y_pct[:40])),
    )
    assert list(got) == pytest.approx(list(expected[:5]), abs=0.06), (nu_g, got)
    assert res.binding_periods == expected[5], (nu_g, "active quarters", res.binding_periods)
