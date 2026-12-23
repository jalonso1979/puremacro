"""An external instrument is paired with the data by date, or not at all.

Every expected value is the same estimate on a sample aligned by hand.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.instruments import Instrument
from puremacro.var.identify import proxy_svar, proxy_svar_ar_set
from puremacro.var.panel import mean_group_svar
from puremacro.var.svar import svar_proxy

T_FULL = 300
MONTHS = pd.date_range("1994-01-01", periods=T_FULL, freq="MS")


@pytest.fixture(scope="module")
def sample() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(1)
    eps = rng.standard_normal((T_FULL, 2))
    Y = np.zeros((T_FULL, 2))
    for t in range(1, T_FULL):
        Y[t] = 0.5 * Y[t - 1] + np.array([[1.0, 0.3], [-1.2, 1.0]]) @ eps[t]
    z = eps[:, 0] + 0.3 * rng.standard_normal(T_FULL)
    return pd.DataFrame(Y, index=MONTHS, columns=["rate", "output"]), pd.Series(z, index=MONTHS)


def _instrument(series: pd.Series) -> Instrument:
    return Instrument(series=series, name="z", source="synthetic", category="monetary_hfi", frequency="M")


KW = dict(p=2, horizon=3, n_boot=10, seed=0)


def test_instrument_that_outlives_the_data_is_matched_by_date(sample):
    """The data end in 2010-08; the instrument runs to 2018-12."""
    Y, z = sample
    short = Y.iloc[:200]
    expected = proxy_svar(short.to_numpy(), z.to_numpy()[:200], **KW)
    # By position the last T - p values would be used: a different sample.
    wrong = proxy_svar(short.to_numpy(), z.to_numpy()[-200:], **KW)
    assert expected.first_stage_F > 100 > 10 > wrong.first_stage_F
    for got in (proxy_svar(short, z, **KW), _instrument(z).to_proxy_svar(short, **KW)):
        np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
        np.testing.assert_allclose(got.irf_upper, expected.irf_upper, rtol=1e-8)
        assert got.first_stage_F == pytest.approx(expected.first_stage_F)
        assert got.n_proxy_obs == 198


def test_equal_lengths_with_different_dates_are_matched_by_date(sample):
    """Same number of rows, shifted by one year: lengths alone look fine."""
    Y, z = sample
    data, proxy = Y.iloc[:240], z.iloc[12:252]
    by_hand = z.to_numpy()[:240].copy()
    by_hand[:12] = np.nan
    expected = proxy_svar(data.to_numpy(), by_hand, **KW)
    got = proxy_svar(data, proxy, **KW)
    np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
    assert got.n_proxy_obs == 228


@pytest.mark.parametrize("relabel", [
    lambda s: s.set_axis(s.index.to_period("M")),
    lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0)),
    lambda s: s.iloc[::-1],
    lambda s: s.to_frame("z"),
])
def test_month_labels_do_not_matter(sample, relabel):
    Y, z = sample
    expected = proxy_svar(Y.iloc[:200].to_numpy(), z.to_numpy()[:200], **KW)
    got = proxy_svar(Y.iloc[:200], relabel(z), **KW)
    np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
    by_period = proxy_svar(Y.iloc[:200].set_axis(MONTHS[:200].to_period("M")), relabel(z), **KW)
    np.testing.assert_allclose(by_period.B, expected.B, rtol=1e-10)


def test_every_proxy_route_uses_the_same_dates(sample):
    Y, z = sample
    short = Y.iloc[:200]
    z_hand = z.to_numpy()[:200]
    a = svar_proxy(short, z, p=2, horizon=2, n_boot=0)
    b = svar_proxy(short.to_numpy(), z_hand, p=2, horizon=2, n_boot=0)
    np.testing.assert_allclose(a.B0, b.B0, rtol=1e-10)
    c = proxy_svar_ar_set(short, z, 2, horizon=2, target_var=1)
    d = proxy_svar_ar_set(short.to_numpy(), z_hand, 2, horizon=2, target_var=1)
    np.testing.assert_allclose(c.to_frame().select_dtypes("number"), d.to_frame().select_dtypes("number"))


@pytest.mark.parametrize("length", [197, 199, 201, 300])
@pytest.mark.parametrize("dated", [False, True])
def test_undated_ambiguous_lengths_are_refused(sample, length, dated):
    """T = 200 and p = 2: only 200 or 198 values have one reading."""
    Y, z = sample
    proxy = z.iloc[:length] if dated else z.to_numpy()[:length]
    with pytest.raises(ValueError, match="length"):
        proxy_svar(Y.to_numpy()[:200], proxy, **KW)
    with pytest.raises(ValueError, match="length"):
        _instrument(z.iloc[:length]).to_proxy_svar(Y.to_numpy()[:200], **KW)


def test_calendars_that_cannot_be_matched_are_refused(sample):
    Y, z = sample
    with pytest.raises(ValueError, match="no value in the periods"):
        proxy_svar(Y.iloc[:100], z.iloc[150:], **KW)
    quarterly = z.resample("QS").sum()
    with pytest.raises(ValueError, match="quarterly and the data are monthly"):
        proxy_svar(Y, quarterly, **KW)
    daily = pd.Series(1.0, index=pd.date_range("1994-01-01", "2018-12-31", freq="D"))
    with pytest.raises(ValueError, match="[Aa]ggregate"):
        proxy_svar(Y, daily, **KW)


def test_to_lp_iv_matches_period_and_timestamp_labels(sample):
    """The PeriodIndex that ``aggregate_to_period`` returns used to match no
    row of a DatetimeIndex frame and gave NaN for every horizon."""
    Y, z = sample
    kw = dict(y="output", x="rate", horizons=range(3), n_lags=1)
    expected = _instrument(z).to_lp_iv(Y, **kw)
    assert np.isfinite(expected["beta"]).all()
    got = _instrument(z.set_axis(z.index.to_period("M"))).to_lp_iv(Y, **kw)
    pd.testing.assert_frame_equal(got, expected)
    with pytest.raises(ValueError, match="no value"):
        _instrument(z.iloc[200:]).to_lp_iv(Y.iloc[:100], **kw)
    with pytest.raises(ValueError, match="no value"):
        _instrument(z).to_lp_iv(Y.reset_index(drop=True), **kw)


def test_aggregated_surprises_are_matched_by_month(sample):
    """``method="gk2015"`` carries part of each surprise into the next month, so
    the series runs one month past the last announcement and past the data."""
    from puremacro.hfi import aggregate_to_period

    Y, z = sample
    announcements = MONTHS + pd.Timedelta(days=14)
    monthly = aggregate_to_period(z.to_numpy(), announcements, freq="M", method="gk2015")
    assert len(monthly) == T_FULL + 1
    expected = proxy_svar(Y.to_numpy(), monthly.to_numpy()[:T_FULL], **KW)
    got = proxy_svar(Y, monthly, **KW)
    np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
    with pytest.raises(ValueError, match="length"):
        proxy_svar(Y, monthly.to_numpy(), **KW)


def test_narrative_instrument_passes_its_dates(sample):
    from puremacro.narrative import NarrativeInstrument

    quarters = pd.date_range("1960-01-01", periods=160, freq="QS")
    rng = np.random.default_rng(4)
    e = rng.standard_normal((160, 2))
    Y = pd.DataFrame(np.cumsum(e, axis=0) * 0.1 + e, index=quarters, columns=["g", "y"])
    series = pd.Series(e[:, 0], index=quarters)
    inst = NarrativeInstrument(
        events=[], target="both", announcement_series=series, implementation_series=series,
        aggregation="sum", metadata={})
    got = inst.to_proxy_svar(Y.iloc[:120], p=1, horizon=2, n_boot=5)
    expected = proxy_svar(Y.iloc[:120].to_numpy(), e[:120, 0], p=1, horizon=2, n_boot=5)
    np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
    lp = inst.to_lp_iv(Y.set_axis(quarters.to_period("Q")), y="y", x="g", horizons=range(2))
    assert np.isfinite(lp["beta"]).all()


def test_panel_proxy_matches_dates_and_warns_when_it_cannot(sample):
    Y, z = sample
    panel = {"A": Y.iloc[:200], "B": Y.iloc[:250]}
    got = mean_group_svar(panel, p=2, horizon=2, identification="proxy", instrument_series=z)
    for k, T in enumerate((200, 250)):
        one = proxy_svar(Y.to_numpy()[:T], z.to_numpy()[:T], p=2, horizon=2, n_boot=1)
        np.testing.assert_allclose(got.country_irfs[k], one.irf_point, rtol=1e-9)
    arrays = {k: v.to_numpy() for k, v in panel.items()}
    with pytest.warns(UserWarning, match="last"):
        mean_group_svar(arrays, p=2, horizon=2, identification="proxy", instrument_series=z.to_numpy())


def test_matching_positions_still_work_without_a_warning(sample):
    Y, z = sample
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = proxy_svar(Y.to_numpy(), z.to_numpy(), **KW)
        tail = proxy_svar(Y.to_numpy(), z.to_numpy()[2:], **KW)
        mixed = proxy_svar(Y, z.to_numpy(), **KW)
    np.testing.assert_array_equal(full.B, tail.B)
    np.testing.assert_allclose(full.B, mixed.B, rtol=1e-12)


def _on(index, values):
    """The first rows of ``values`` on ``index``: a frame for 2-D, a series for 1-D."""
    values = np.asarray(values)[: len(index)]
    if values.ndim == 1:
        return pd.Series(values, index=index)
    return pd.DataFrame(values, index=index, columns=["rate", "output"])


@pytest.mark.parametrize("index", [
    pd.date_range("2000-01-01", periods=240, freq="h"),
    pd.date_range("2000-01-01", periods=240, freq="30min"),
    pd.date_range("2000-01-01", periods=240, freq="h").to_period("h"),
    # The clock goes back on 29 October: 01:00 occurs twice in local time.
    pd.date_range("2000-10-25", periods=240, freq="h", tz="America/New_York"),
], ids=["hourly", "30min", "hourly-period", "hourly-dst"])
def test_intraday_rows_are_matched_by_time_stamp(sample, index):
    """Several rows share a day; each still has its own instrument value."""
    Y, z = (s.to_numpy() for s in sample)
    data, proxy = _on(index, Y), _on(index, z)
    expected = proxy_svar(Y[:240], z[:240], **KW)
    np.testing.assert_allclose(proxy_svar(data, proxy, **KW).B, expected.B, rtol=1e-10)
    # The instrument outlives the data, so positions no longer say which rows match.
    short = proxy_svar(Y[:200], z[:200], **KW)
    got = proxy_svar(data.iloc[:200], proxy, **KW)
    np.testing.assert_allclose(got.B, short.B, rtol=1e-10)
    assert got.n_proxy_obs == 198

    a = svar_proxy(data, proxy, p=2, horizon=2, n_boot=0)
    b = svar_proxy(Y[:240], z[:240], p=2, horizon=2, n_boot=0)
    np.testing.assert_allclose(a.B0, b.B0, rtol=1e-10)
    c = proxy_svar_ar_set(data, proxy, 2, horizon=1, target_var=1)
    d = proxy_svar_ar_set(Y[:240], z[:240], 2, horizon=1, target_var=1)
    np.testing.assert_allclose(c.to_frame().select_dtypes("number"), d.to_frame().select_dtypes("number"))
    kw = dict(y="output", x="rate", horizons=range(2), n_lags=1)
    monthly = _instrument(_on(MONTHS[:240], z)).to_lp_iv(_on(MONTHS[:240], Y), **kw)
    np.testing.assert_allclose(_instrument(proxy).to_lp_iv(data, **kw)["beta"], monthly["beta"], rtol=1e-10)


def test_hours_with_and_without_a_time_zone_are_not_compared(sample):
    """08:00 without a zone may be local or UTC; guessing would shift the rows."""
    Y, z = (s.to_numpy() for s in sample)
    naive = pd.date_range("2000-01-01", periods=240, freq="h")
    aware = naive.tz_localize("UTC").tz_convert("Asia/Tokyo")
    with pytest.raises(ValueError, match="time zone"):
        proxy_svar(_on(naive[:200], Y), _on(aware, z), **KW)


@pytest.mark.parametrize("anchor", ["W-FRI", "W-SUN"])
def test_weekly_periods_match_the_time_stamps_inside_them(sample, anchor):
    """A Friday stamp belongs to the week that ends that Friday (W-FRI) and to
    the Monday-to-Sunday week around it (W-SUN)."""
    Y, z = (s.to_numpy() for s in sample)
    fridays = pd.date_range("2000-01-07", periods=240, freq="W-FRI")
    weeks = fridays.to_period(anchor)
    expected = proxy_svar(Y[:200], z[:200], **KW)
    for data_index, z_index in ((fridays, weeks), (weeks, fridays), (weeks, weeks)):
        got = proxy_svar(_on(data_index[:200], Y), _on(z_index, z), **KW)
        np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)
        assert got.n_proxy_obs == 198


def test_fiscal_periods_match_the_time_stamps_inside_them(sample):
    """Fiscal quarter Q-JAN runs from November to January. Its last day is in
    calendar quarter 1 and its first in calendar quarter 4, so matching both
    sides by calendar quarter would shift the instrument by one row."""
    Y, z = (s.to_numpy() for s in sample)
    quarters = pd.period_range("1950Q1", periods=240, freq="Q-JAN")
    ends = quarters.to_timestamp(how="end").normalize()
    expected = proxy_svar(Y[:200], z[:200], **KW)
    for data_index, z_index in ((quarters, ends), (ends, quarters)):
        got = proxy_svar(_on(data_index[:200], Y), _on(z_index, z), **KW)
        np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)


def test_irregular_dates_are_matched_exactly_when_both_sides_share_them(sample):
    """Meeting dates about 45 days apart: two of them can fall in one month."""
    Y, z = (s.to_numpy() for s in sample)
    gaps = np.where(np.arange(240) % 8 == 0, 29, 47)
    meetings = pd.Timestamp("1990-01-02") + pd.to_timedelta(np.cumsum(gaps), unit="D")
    assert meetings.to_period("M").has_duplicates
    expected = proxy_svar(Y[:200], z[:200], **KW)
    for proxy in (_on(meetings, z), _on(meetings, z).iloc[:200]):
        got = proxy_svar(_on(meetings[:200], Y), proxy, **KW)
        np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)


def test_time_zones_do_not_shift_the_match(sample):
    """Month starts in UTC fall on the last evening of the previous month in New York."""
    Y, z = (s.to_numpy() for s in sample)
    utc = MONTHS.tz_localize("UTC")
    expected = proxy_svar(Y[:200], z[:200], **KW)
    for z_index in (utc, utc.tz_convert("America/New_York"), MONTHS):
        got = proxy_svar(_on(utc[:200], Y), _on(z_index, z), **KW)
        np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)


def test_daily_closing_and_opening_stamps_are_the_same_day(sample):
    Y, z = (s.to_numpy() for s in sample)
    days = pd.date_range("2000-01-03", periods=240, freq="B")
    expected = proxy_svar(Y[:200], z[:200], **KW)
    got = proxy_svar(_on(days[:200] + pd.Timedelta(hours=16), Y), _on(days, z), **KW)
    np.testing.assert_allclose(got.B, expected.B, rtol=1e-10)


def test_calendars_of_different_density_are_refused_or_reported(sample):
    Y, z = (s.to_numpy() for s in sample)
    hours = pd.date_range("2000-01-01", periods=240, freq="h")
    days = pd.date_range("2000-01-01", periods=240, freq="D")
    fridays = pd.date_range("2000-01-07", periods=34, freq="W-FRI")
    # 24 values for each daily row: neither the first nor the last is the day's value.
    with pytest.raises(ValueError, match="[Aa]ggregate"):
        proxy_svar(_on(days[:120], Y), _on(hours, z), **KW)
    # One value for 24 hourly rows.
    with pytest.raises(ValueError, match="daily and the data"):
        proxy_svar(_on(hours, Y), _on(days, z), **KW)
    with pytest.raises(ValueError, match="several rows for the same date"):
        proxy_svar(_on(days[:120].repeat(2), Y), _on(days, z), **KW)
    with pytest.raises(ValueError, match="weekly and the data"):
        proxy_svar(_on(days, Y), _on(fridays.to_period("W-FRI"), z), **KW)
    # Daily shocks on weekly data: Fridays match, the other six days are lost.
    with pytest.warns(UserWarning, match="between the rows of the data"):
        proxy_svar(_on(fridays, Y), _on(days, z), p=1, horizon=1, n_boot=5, block_size=2)
