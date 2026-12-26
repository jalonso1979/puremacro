"""San Francisco Fed event windows and independent historical PCE estimates."""
import numpy as np
import pytest

from puremacro.hfi import quarterly_surprises, usmpd_events
from puremacro.models.observed_consumption import event_consumption_projection


@pytest.mark.parametrize("window, count, ambiguous", [
    ("statement", 281, 21), ("conference", 97, 0), ("combined", 281, 21), ("minutes", 176, 1),
])
def test_events_account_for_every_observed_rate(window, count, ambiguous):
    events = usmpd_events(window)
    assert len(events) == count
    assert events.index.is_unique and events.index.is_monotonic_increasing
    assert events.attrs["source"]["vintage"] == "2026-12-18"
    assert events.unclassified.sum() == ambiguous
    assert events.loc[events.unclassified, "same_pp"].eq(0).all()
    assert events.loc[events.unclassified, "opposite_pp"].eq(0).all()
    q = quarterly_surprises(window)
    assert q.event_count.sum() == count
    assert q.unclassified_count.sum() == ambiguous
    for frame in (q, events):
        np.testing.assert_allclose(frame.surprise_pp, frame.opposite_pp + frame.same_pp
                                   + frame.unclassified_pp, atol=1e-14, rtol=0)
    assert q.index.equals(events.index.to_period("Q").unique())


def test_no_future_price_or_missing_equity_substitution():
    events = usmpd_events()
    assert events.at["1994-02-04", "surprise_pp"] == pytest.approx(.07908757632852936)
    assert events.at["2026-12-09", "surprise_pp"] == pytest.approx(.005283535400733705)
    assert events.sp500_sign.isna().sum() == 17
    assert (events.sp500_sign == 0).sum() == 4
    assert events.at["2008-01-22", "unclassified"]
    assert quarterly_surprises().loc["2008Q1", "unclassified_count"] == 1
    assert "2008-01-22" not in usmpd_events(scheduled_only=True).index
    assert quarterly_surprises().loc["1994Q1", "unclassified_count"] == 2


def test_classification_precedes_quarterly_aggregation():
    meetings = usmpd_events(scheduled_only=True).loc["1996":"2019"]
    assert (len(meetings), meetings.opposite_pp.ne(0).sum(), meetings.same_pp.ne(0).sum()) == (192, 122, 70)
    q = quarterly_surprises(scheduled_only=True).loc["1996Q1":"2019Q4"]
    assert q.event_count.value_counts().to_dict() == {1: 6, 2: 84, 3: 6}
    assert (q.opposite_pp.ne(0) & q.same_pp.ne(0)).any()
    for name, direction in (("same_pp", 1), ("opposite_pp", -1)):
        contribution = meetings.surprise_pp.where(
            np.sign(meetings.surprise_pp)*meetings.sp500_sign == direction, 0.
        )
        np.testing.assert_allclose(q[name], contribution.groupby(meetings.index.to_period("Q")).sum())


def test_historical_pce_contrast_with_full_covariance():
    # Raw workbook and published mps.csv joined independently by event date.
    # statsmodels OLS with HAC(5), Bartlett kernel and no df adjustment.
    table = event_consumption_projection(horizons=[0, 4, 8])
    assert table.attrs["meetings"] == 192
    rows = table.loc[4]
    assert rows["first"].eq("1997Q1").all() and rows["last"].eq("2018Q4").all()
    assert rows.n.eq(88).all()
    np.testing.assert_allclose(rows.response, [.4608830523, .4562512751, .4781999634, -.0219486883],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(rows.se, [.3206547616, .3844922758, .6303489348, .7654803724],
                               rtol=0, atol=1e-9)
    assert rows.loc["difference", "lower"] < 0 < rows.loc["difference", "upper"]
    assert rows.loc["difference", "se"] != pytest.approx(np.hypot(rows.se.opposite, rows.se.same))
    alt = event_consumption_projection(window="statement", horizons=[4], scale_bp=-5).loc[4]
    assert alt.loc["difference", "response"] == pytest.approx(-.0781303601)
    assert alt.loc["difference", "se"] == pytest.approx(.4343958970)
    old = event_consumption_projection(vintage="2020Q1", horizons=[4]).loc[4]
    assert old.loc["difference", "response"] == pytest.approx(-.1377986, abs=1.e-6)


@pytest.mark.parametrize("kw", [
    {"window": "minutes"}, {"window": "conference"}, {"start": "1995Q4"},
    {"end": "2020Q1"}, {"start": "2019Q1"}, {"horizons": [5, 4]},
    {"lags": True}, {"scale_bp": 0}, {"vintage": "latest"}, {"horizons": []},
])
def test_reject_invalid_or_incomplete_design(kw):
    with pytest.raises(ValueError):
        event_consumption_projection(**kw)


def test_event_window_and_source_guards(tmp_path, monkeypatch):
    from puremacro.hfi import usmpd
    with pytest.raises(ValueError):
        usmpd_events("minutes", scheduled_only=True)
    with pytest.raises(ValueError):
        usmpd_events("all")
    base = usmpd.files("puremacro.hfi").joinpath("_observed")
    folder = tmp_path / "_observed"
    folder.mkdir()
    for name in ("usmpd.csv", "usmpd_sources.json"):
        (folder/name).write_bytes(base.joinpath(name).read_bytes())
    with (folder/"usmpd.csv").open("ab") as f:
        f.write(b"\n")
    monkeypatch.setattr(usmpd, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        usmpd_events()
