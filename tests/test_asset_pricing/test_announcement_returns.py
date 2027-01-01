"""Disclosure-time boundaries, trading calendars and paired comparisons."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.asset_pricing.event_returns import post_release_returns
from tools.reference_validation import announcement_returns as study

ZONE = "America/New_York"


def _prices():
    closes = pd.DatetimeIndex(
        ["2024-03-07 16:00", "2024-03-08 16:00", "2024-03-11 16:00",
         "2024-03-12 16:00", "2024-03-13 16:00", "2024-03-14 16:00"], tz=ZONE)
    changes = pd.DataFrame({"a": [.09, .04, -.03, .07, .02],
                            "b": [-.08, -.06, .04, .02, -.01]}, index=closes[1:])
    return changes, pd.Series(closes[:-1], index=closes[1:])


def test_pre_open_news_excludes_the_whole_straddling_return_even_across_dst():
    r, starts = _prices()
    events = pd.DatetimeIndex(["2024-03-08 08:30", "2024-03-12 08:30"], tz=ZONE)
    out = post_release_returns(r, events.tz_convert("UTC"), interval_starts=starts, as_of=r.index[-1])
    assert list(out.starts) == [r.index[0], r.index[2]]
    assert list(out.ends) == [r.index[1], r.index[3]]
    assert out.ends.iloc[0] - out.starts.iloc[0] == pd.Timedelta(hours=71)
    assert_allclose(out.returns, r.iloc[[1, 3]])
    assert out.returns.index.equals(events.tz_convert("UTC"))
    assert out.summary()
    # Release-session and any later unobserved rows have no influence.
    r.iloc[[0, 2, 4]] = np.nan
    revised = post_release_returns(r, events, interval_starts=starts, as_of=r.index[3])
    assert_allclose(revised.returns, out.returns)


def test_start_exactly_at_release_is_excluded_and_horizon_compounds():
    r, starts = _prices()
    out = post_release_returns(r, r.index[[0]], interval_starts=starts, as_of=r.index[3],
                               max_delay="3D", horizon=2)
    assert out.starts.iloc[0] == r.index[1] and out.ends.iloc[0] == r.index[3]
    assert_allclose(out.returns.iloc[0], (1 + r.iloc[2]) * (1 + r.iloc[3]) - 1)
    with pytest.raises(ValueError, match="max_delay"):
        post_release_returns(r, r.index[[0]], interval_starts=starts, as_of=r.index[-1])


def test_known_incomplete_window_and_future_announcement_have_distinct_treatment():
    r, starts = _prices()
    announcements = r.index[[1, 4]] - pd.Timedelta(hours=4)
    seen = post_release_returns(r, announcements, interval_starts=starts, as_of=r.index[2])
    assert list(seen.returns.index) == [announcements[0]]
    for cutoff in [announcements[0], r.index[4]]:
        with pytest.raises(ValueError, match="incomplete"):
            post_release_returns(r, announcements, interval_starts=starts, as_of=cutoff)


def test_noncontiguous_and_overlapping_returns_rejected():
    r, starts = _prices()
    events = r.index[1:3] - pd.Timedelta(hours=3)
    with pytest.raises(ValueError, match="overlapping"):
        post_release_returns(r, events, interval_starts=starts, as_of=r.index[-1], horizon=2)
    starts.iloc[3] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="contiguous"):
        post_release_returns(r, events[:1], interval_starts=starts, as_of=r.index[-1], horizon=2)
    starts.iloc[3] -= pd.Timedelta(minutes=2)
    with pytest.raises(ValueError, match="overlap"):
        post_release_returns(r, events, interval_starts=starts, as_of=r.index[-1])


@pytest.mark.parametrize("issue", ["zone", "order", "starts", "missing", "scale", "loss", "cutoff"])
def test_ambiguous_timestamps_or_invalid_selected_returns_fail(issue):
    r, starts = _prices()
    events = r.index[1:3] - pd.Timedelta(hours=3)
    cutoff = r.index[-1]
    if issue == "zone":
        events = events.tz_localize(None)
    elif issue == "order":
        events = events[::-1]
    elif issue == "starts":
        starts = starts.iloc[1:]
    elif issue == "missing":
        r.iloc[2] = np.nan
    elif issue == "scale":
        r.iloc[2] = 3.
    elif issue == "loss":
        r.iloc[2] = -1.1
    else:
        cutoff = cutoff.tz_localize(None)
    with pytest.raises(ValueError):
        post_release_returns(r, events, interval_starts=starts, as_of=cutoff,
                             check_scale=issue != "loss")


def test_market_holiday_starts_monday_and_full_month_includes_all_days():
    # Good Friday 2020 was a CPI publication date while US equities were closed.
    dates = pd.DatetimeIndex(["2020-03-31 16:00", "2020-04-09 16:00",
                              "2020-04-13 16:00", "2020-04-14 16:00", "2020-04-30 16:00"], tz=ZONE)
    daily = pd.DataFrame({"a": [.01, .09, .08, -.06, .02]}, index=dates)
    monthly = pd.DataFrame({"a": [.12]}, index=pd.DatetimeIndex(["2020-04-01"]))
    event = pd.DataFrame({"surprise": [.01]}, index=pd.DatetimeIndex(["2020-04-10 08:30"], tz=ZONE))
    out, panels = study.matched_samples(daily, monthly, event)
    assert out.starts.iloc[0] == dates[2] and out.ends.iloc[0] == dates[3]
    assert panels["after_release"].iloc[0, 0] == -.06
    assert panels["release_month"].iloc[0, 0] == .12


def test_paired_resampling_matches_explicit_date_draws(monkeypatch):
    monkeypatch.setattr(study, "DRAWS", 50)
    rng = np.random.default_rng(2)
    x, broad, after = rng.normal(size=(3, 19))
    observed = study.paired(x, broad, after)
    draws = np.random.default_rng(study.SEED)
    delta = []
    for _ in range(study.DRAWS):
        starts = draws.integers(19, size=4)
        indices = [(i+j) % 19 for i in starts for j in range(6)][:19]
        corr = np.corrcoef([x[indices], broad[indices], after[indices]])
        delta.append(corr[0, 2] - corr[0, 1])
    assert_allclose(observed, np.quantile(delta, [.025, .975]))


def test_fixed_periods_and_release_count():
    record = json.loads(Path(study.__file__).with_suffix(".json").read_text())
    result = record["study"]
    assert record["sources"]["xnys_closes_sha256"] == study.CLOCK_SHA
    assert result["same_day_starts"] == 129 and result["observations"] == 131
    assert result["development"]["events"] == 61 and result["evaluation"]["events"] == 70
    assert [r[0][:10] for r in result["delayed_starts_release_start_end"]] == [
        "2017-04-14", "2020-04-10"]
