"""Tests for matched evaluations at a fixed age after first publication."""
import numpy as np
import pandas as pd
import pytest

from puremacro.forecast import backtest_vintages


@pytest.fixture
def panel():
    # February's first edition is month-end. March's is mid-month, with
    # changes either side of the anniversary. April is right-censored.
    return pd.DataFrame([
        ("2019-12-01", "2020-01-31", 1),
        ("2019-12-01", "2020-05-14", 900),
        ("2020-02-01", "2020-02-29", 2),
        ("2020-02-01", "2020-03-31", 4),
        ("2020-02-01", "2020-04-01", 6),
        ("2020-03-01", "2020-03-18", 3),
        ("2020-03-01", "2020-04-13", 5),
        ("2020-03-01", "2020-04-19", 7),
        ("2020-04-01", "2020-04-30", 100),
        ("2020-04-01", "2020-05-15", 200),
    ], columns=["date", "vintage", "value"]).sample(frac=1, random_state=5)


SCHEDULE = [("2020-02-10", f"2020-0{m}-01") for m in (2, 3, 4)]


def last(s, target):
    return s.iloc[-1]


def test_requested_vs_available_vintages_and_matched_sample(panel):
    seen = []

    def record(s, target):
        seen.append(s.tolist())
        return 0

    result = backtest_vintages(panel, reversed(SCHEDULE), {"last": last, "zero": record},
                               revision_months=np.int64(1))
    # Models run once for every forecast, even those missing fixed-age outcomes.
    assert seen == [[1], [1], [1]]
    d = result.details.loc["last"]
    assert d.prediction.tolist() == [1, 1, 1]
    assert d.revision_months.eq(1).all()
    assert d.archive_end.eq(pd.Timestamp("2020-05-15")).all()
    assert d.fixed_cutoff.tolist() == list(pd.to_datetime(["2020-03-31", "2020-04-18", "2020-05-31"]))
    assert d.fixed_vintage.tolist() == list(pd.to_datetime(["2020-03-31", "2020-04-13", None]))
    assert d.fixed_censored.tolist() == [False, False, True]
    np.testing.assert_allclose(d.fixed, [4, 5, np.nan])
    np.testing.assert_allclose(d.error_fixed, [3, 4, np.nan])
    assert d.error_first.tolist() == [1, 2, 99]
    assert d.error_latest.tolist() == [5, 6, 199]
    assert d.revision.tolist() == [4, 4, 100]

    scores = result.summary()
    assert scores.n_total.eq(3).all() and scores.n_censored.eq(1).all()
    assert scores.n_obs.eq(2).all()
    assert scores.loc["last"].index.tolist() == ["first", "fixed", "latest"]
    np.testing.assert_allclose(scores.loc["last", "mae"], [1.5, 3.5, 5.5])
    np.testing.assert_allclose(scores.loc["zero", "mae"], [2.5, 4.5, 6.5])
    assert scores.loc[("last", "fixed"), "rmse"] == pytest.approx(np.sqrt(12.5))
    assert "wis_fixed" not in d


def test_extended_archive_with_irregular_editions_and_repeated_target(panel):
    # An archive of changes can cover dates after its final update.
    result = backtest_vintages(panel, SCHEDULE + [("2020-04-02", "2020-04-01")],
                               {"last": last}, revision_months=1, archive_end="2020-05-31")
    d = result.details
    assert d.fixed.tolist() == [4, 5, 200, 200]
    assert d.fixed_vintage.iloc[-1] == pd.Timestamp("2020-05-15")
    assert d.archive_end.eq(pd.Timestamp("2020-05-31")).all()
    assert not d.fixed_censored.any()
    assert result.summary().n_obs.eq(4).all()
    assert d.prediction.tolist() == [1, 1, 1, 3]


def test_later_updates_change_only_latest_for_mature_forecasts(panel):
    before = backtest_vintages(panel, SCHEDULE, {"last": last}, revision_months=1)
    updates = pd.DataFrame([
        ("2020-02-01", "2020-06-30", 501),
        ("2020-03-01", "2020-06-30", 502),
    ], columns=panel.columns)
    after = backtest_vintages(pd.concat([panel, updates]), SCHEDULE, {"last": last},
                              revision_months=1)
    mature = before.details.index[~before.details.fixed_censored]
    stable = ["prediction", "first", "fixed", "fixed_cutoff", "fixed_vintage", "error_fixed"]
    pd.testing.assert_frame_equal(before.details.loc[mature, stable], after.details.loc[mature, stable])
    assert after.details.latest.tolist() == [501, 502, 200]
    # The third anniversary is now observable even without another April update.
    assert after.details.fixed.tolist() == [4, 5, 200]
    assert after.summary().n_obs.eq(3).all()


def test_zero_months_and_unchanged_default_schema(panel):
    base = backtest_vintages(panel, SCHEDULE, {"last": last})
    same = backtest_vintages(panel, SCHEDULE, {"last": last}, revision_months=0)
    assert base.summary().index.get_level_values("vintage").tolist() == ["first", "latest"]
    assert "fixed" not in base.details and "n_censored" not in base.summary()
    pd.testing.assert_frame_equal(same.details[base.details.columns], base.details)
    assert same.details.fixed.equals(same.details["first"])
    assert same.details.fixed_vintage.equals(same.details.first_vintage)
    assert same.details.fixed_cutoff.equals(same.details.first_vintage)
    pd.testing.assert_series_equal(same.summary().loc["last", "first"],
                                   same.summary().loc["last", "fixed"], check_names=False)


def test_quantile_losses_and_all_censored(panel):
    def degenerate(s, target):
        return pd.Series({.1: 5., .5: 5., .9: 5.})

    result = backtest_vintages(panel, SCHEDULE, {"fan": degenerate}, revision_months=1)
    # For a point mass WIS equals absolute error.
    np.testing.assert_allclose(result.details.wis_fixed, [1, 0, np.nan])
    np.testing.assert_allclose(result.summary().mean_wis, [2.5, .5, 1.5])
    assert result.details.wis_latest.iloc[-1] == 195
    empty = backtest_vintages(panel, SCHEDULE, {"fan": degenerate}, revision_months=12)
    pd.testing.assert_frame_equal(result.quantiles, empty.quantiles)
    assert empty.details[["fixed", "fixed_vintage", "error_fixed", "wis_fixed"]].isna().all().all()
    assert empty.details.fixed_censored.all()
    scores = empty.summary()
    assert scores.n_obs.eq(0).all() and scores.n_censored.eq(3).all()
    assert scores[["mean_error", "mae", "rmse", "mean_wis"]].isna().all().all()
    with pytest.raises(ValueError, match="eligible"):
        empty.plot()


def test_intraday_cutoff_and_leap_year():
    panel = pd.DataFrame([
        ("2019-01-01", "2019-03-01", 1),
        ("2020-01-01", "2020-01-30T12:00:00.000000001", 2),
        ("2020-01-01", "2020-02-29T12:00:00.000000001", 3),
        ("2020-01-01", "2020-02-29T12:00:00.000000002", 4),
    ], columns=["date", "vintage", "value"])
    result = backtest_vintages(panel, [("2020-01-20", "2020-01-01")], {"last": last},
                               revision_months=1)
    d = result.details.iloc[0]
    assert d.fixed_cutoff == d.fixed_vintage == pd.Timestamp("2020-02-29 12:00:00.000000001")
    assert d.fixed == 3 and d.latest == 4


def test_month_end_enters_leap_year_with_no_prior_revision():
    panel = pd.DataFrame([
        ("2018-10-01", "2018-11-15", 1),
        ("2019-01-01", "2019-02-28", 2),
        ("2019-01-01", "2020-02-29", 3),
    ], columns=["date", "vintage", "value"])
    args = (panel, [("2019-01-15", "2019-01-01")], {"last": last})
    early = backtest_vintages(*args, revision_months=11).details.iloc[0]
    assert early.fixed == 2 and early.fixed_vintage == early.first_vintage
    final = backtest_vintages(*args, revision_months=12).details.iloc[0]
    assert final.fixed == 3 and final.fixed_cutoff == final.archive_end == final.fixed_vintage


@pytest.mark.parametrize("months", [-1, 1., True, np.bool_(False), "1", 10**20])
def test_invalid_age(panel, months):
    with pytest.raises(ValueError, match="revision_months"):
        backtest_vintages(panel, SCHEDULE, {"last": last}, revision_months=months)


@pytest.mark.parametrize("end", ["2020-05-14", "today", 20200515, pd.NaT, "2020-05-15T23:00:00Z"])
def test_invalid_archive_end(panel, end):
    with pytest.raises(ValueError, match="archive_end"):
        backtest_vintages(panel, SCHEDULE, {"last": last}, revision_months=1, archive_end=end)


def test_archive_end_requires_age(panel):
    with pytest.raises(ValueError, match="revision_months"):
        backtest_vintages(panel, SCHEDULE, {"last": last}, archive_end="2020-05-31")
