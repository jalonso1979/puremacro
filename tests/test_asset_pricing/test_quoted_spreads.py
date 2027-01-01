"""Offline checks of the quote disclosure, date alignment and observed summary."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.reference_validation import quoted_spreads as study
from tools.reference_validation.investable_portfolio import COHORT


def disclosure(**kwargs):
    detail = dict(visible=True, formattedAsOfDate="Dec 31, 2026", formattedValue="0.03%",
                  infoBubble="10 second interval 30 calendar days midpoint of the NBBO "
                             "rounded to the nearest hundredth")
    return '"thirtyDayMedianBidAskSpread":' + json.dumps({**detail, **kwargs})


def test_quote_preserves_displayed_basis_points_and_rejects_changed_disclosures():
    assert study.quote_bps(disclosure()) == 3
    assert study.quote_bps(disclosure(formattedValue="1.20%")) == 120
    for page in ("", disclosure() * 2, disclosure(visible=False), disclosure(infoBubble=""),
                 disclosure(formattedAsOfDate="Dec 30, 2026"), disclosure(formattedValue="0.003%")):
        with pytest.raises(ValueError):
            study.quote_bps(page)


def test_exact_calendar_and_adjustment_on_all_four_prices():
    rows = [dict(t=str(day.date()), o=100, h=105, l=90, c=100,
                 a=95 if day.day < 15 else 100) for day in study.SESSIONS[::-1]]
    raw, adjusted = study.bars(json.dumps({"data": rows}))
    assert len(raw) == 21 and "2026-12-24" in raw.index and "2026-12-25" not in raw.index
    np.testing.assert_allclose(adjusted.iloc[0], [95, 99.75, 85.5, 95])
    pd.testing.assert_frame_equal(adjusted.loc["2026-12-15":], raw.loc["2026-12-15":])
    sections = [{"name": key, "fullName": f"performance.distributions.table.{key}", "value": value}
                for key, value in (("exDate", [20261215]), ("totalDistribution", [5.]))]
    page = json.dumps(sections, separators=(",", ":"))
    assert study.distribution_check(page, raw, adjusted) == ["2026-12-15"]
    with pytest.raises(ValueError, match="factor"):
        study.distribution_check(page.replace("20261215", "20261216"), raw, adjusted)
    for bad in (rows[1:], [rows[1]] + rows[1:], [{**rows[0], "t": "2026-12-25"}] + rows[1:],
                [{**rows[0], "a": 0}] + rows[1:], [{**rows[0], "h": None}] + rows[1:]):
        with pytest.raises(ValueError):
            study.bars(json.dumps({"data": bad}))


def test_observed_cross_section_is_reconstructible_without_any_vendor_files():
    report = json.loads(Path(study.__file__).with_suffix(".json").read_bytes())
    rows = pd.DataFrame.from_dict(report["per_fund"], orient="index")
    assert set(rows.index) == set(COHORT)
    assert report["design"]["sessions"] == study.SESSIONS.strftime("%Y-%m-%d").tolist()
    quoted = rows.median_quoted_full_bps
    assert report["median_quoted_full_bps"] == quoted.median() == 4
    for case, col, negatives, median in [
        ("raw", "signed_edge_full_bps", 14, 48.275658),
        ("adjusted", "adjusted_signed_edge_full_bps", 13, 44.558384),
    ]:
        signed = rows[col]
        assert report[case]["negative_estimates"] == (signed < 0).sum() == negatives
        assert report[case]["median_magnitude_bps"] == np.median(abs(signed))
        assert abs(report[case]["median_magnitude_bps"] - median) < 1e-6
        rho = np.corrcoef(quoted.rank(), signed.abs().rank())[0, 1]
        assert report[case]["spearman_magnitude_vs_quote"] == pytest.approx(rho)
        assert report["checks"]["oracle_max_error_bps"][case] < 1e-8
    sources = report["sources"]["per_fund"]
    pins = json.loads(study.BASE.read_bytes())["sources"]["per_fund"]
    assert sum(len(item["positive_ex_dates"]) for item in sources.values()) == 14
    for ticker, info in sources.items():
        assert info["issuer_sha256"] == pins[ticker]["nav_and_actions_sha256"]
        assert info["daily_sha256"] == pins[ticker]["daily_sha256"]
