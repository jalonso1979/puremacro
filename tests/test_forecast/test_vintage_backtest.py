"""Real-time replay must never fit on a target or a later revision."""
import numpy as np
import pandas as pd
import pytest

from puremacro.forecast import VintageBacktestResult, backtest_vintages, score_quantiles


@pytest.fixture
def panel():
    # The January value is revised on the second forecast date. March's
    # first and later estimates reverse the two forecasts' ranking.
    return pd.DataFrame([
        ("2019-12-01", "2020-01-10", 4),
        ("2020-01-01", "2020-02-01", 1),
        ("2020-01-01", "2020-03-20", 3),
        ("2020-02-01", "2020-03-20", 2),
        ("2020-03-01", "2020-04-01", 2),
        ("2020-03-01", "2020-05-01", 5),
        ("2020-01-01", "2020-05-01", 999),
    ], columns=["date", "vintage", "value"]).sample(frac=1, random_state=42)


SCHEDULE = [("2020-03-10", "2020-03-01"), ("2020-03-20", "2020-03-01")]


def last(s, target):
    return s.iloc[-1]


def test_paired_predictions_and_revision_reversal(panel):
    seen = []

    def record(s, target):
        assert target == pd.Timestamp("2020-03-01")
        seen.append(s.tolist())
        s.iloc[:] = -1
        return 5

    result = backtest_vintages(panel, reversed(SCHEDULE), {"five": record, "last": last})
    assert isinstance(result, VintageBacktestResult)
    assert seen == [[4, 1], [4, 3, 2]]
    d = result.details.loc["last"]
    assert list(d.index.names) == ["origin", "target"]
    assert d.prediction.tolist() == [1, 2]
    assert d.n_train.tolist() == [2, 3]
    assert d.last_date.tolist() == list(pd.to_datetime(["2020-01-01", "2020-02-01"]))
    assert d.last_vintage.tolist() == list(pd.to_datetime(["2020-02-01", "2020-03-20"]))
    assert d.first_vintage.eq(pd.Timestamp("2020-04-01")).all()
    assert d.latest_vintage.eq(pd.Timestamp("2020-05-01")).all()
    assert d.revision.tolist() == [3, 3]
    assert d.error_first.tolist() == [1, 0]
    assert d.error_latest.tolist() == [4, 3]
    assert result.quantiles is None
    scores = result.summary()
    assert scores.loc[("last", "first"), "rmse"] == pytest.approx(np.sqrt(.5))
    assert scores.loc[("last", "latest"), "mae"] == 3.5
    assert scores.loc[("five", "first"), "mean_error"] == -3
    assert scores.loc[("five", "latest"), "rmse"] == 0
    assert "mean_wis" not in scores
    assert (scores.n_obs == 2).all()


def test_new_editions_do_not_change_issued_forecasts(panel):
    old = backtest_vintages(panel[panel.vintage < "2020-05-01"], SCHEDULE, {"last": last})
    new = backtest_vintages(panel, SCHEDULE, {"last": last})
    pd.testing.assert_series_equal(old.details.prediction, new.details.prediction)
    pd.testing.assert_series_equal(old.details.error_first, new.details.error_first)
    assert old.details.revision.eq(0).all()
    assert new.details.error_latest.ne(old.details.error_latest).all()


def test_single_edition_and_earlier_targets(panel):
    result = backtest_vintages(panel, SCHEDULE, {"n": lambda s, t: len(s)}, history="edition")
    assert result.details.n_train.tolist() == [1, 2]
    assert result.details.prediction.tolist() == [1, 2]
    # The February value appears on March 20. Two targets share one origin.
    out = backtest_vintages(panel, [SCHEDULE[0], ("2020-03-10", "2020-02-01")], {"x": last})
    assert out.details["first_vintage"].min() == pd.Timestamp("2020-03-20")


def test_quantile_backtest_and_exports(panel):
    import matplotlib.pyplot as plt

    def fan(s, target):
        return pd.Series({.9: 8., .1: 0., .5: last(s, target)})

    result = backtest_vintages(panel, SCHEDULE, {"fan": fan, "shift": lambda s, t: fan(s, t) + 1})
    d = result.details
    assert result.quantiles.index.equals(d.index)
    assert list(result.quantiles.columns) == [.1, .5, .9]
    np.testing.assert_equal(d.loc["fan"].prediction.to_numpy(), [1, 2])
    for name in ["first", "latest"]:
        ref = score_quantiles(d[name], result.quantiles)
        np.testing.assert_allclose(d["wis_" + name], ref.wis)
        assert result.summary().loc[("fan", name), "mean_wis"] == pytest.approx(ref.wis.loc["fan"].mean())
    pd.testing.assert_frame_equal(result.to_frame(), result.summary().reset_index())
    for text in (result.to_latex(), result.to_typst(), result.to_markdown()):
        assert "fan" in text and "latest" in text
    fig = result.plot(metric="mean_wis")
    assert result.plot(ax=fig.axes[0]) is fig.axes[0]
    plt.close(fig)


@pytest.mark.parametrize("schedule,match", [
    ([], "schedule"), (SCHEDULE * 2, "duplicate"), ([(None, "2020-01-01")], "origin"),
    ([(20200320, "2020-03-01")], "origin"), ([("2020-03-20", "2020-02-01")], "already"),
    ([("2020-03-20", "2020-04-01")], "target"), ([("2019-12-01", "2020-02-01")], "history"),
])
def test_bad_schedule(panel, schedule, match):
    with pytest.raises(ValueError, match=match):
        backtest_vintages(panel, schedule, {"x": last})


def test_no_silent_splices_or_drops(panel):
    for bad in (pd.concat([panel, panel]), panel.assign(value=np.nan),
                panel.assign(provider=range(len(panel))), panel.assign(vintage=None),
                panel.drop(columns="date"), panel.assign(country=["A"] * 6 + ["B"])):
        with pytest.raises(ValueError):
            backtest_vintages(bad, SCHEDULE, {"x": last})
    with pytest.raises(ValueError, match="history"):
        backtest_vintages(panel, SCHEDULE, {"x": last}, history="all")
    with pytest.raises(ValueError, match="models"):
        backtest_vintages(panel, SCHEDULE, {})
    with pytest.raises(ZeroDivisionError, match="failed fit"):
        def broken(s, t):
            raise ZeroDivisionError("failed fit")
        backtest_vintages(panel, SCHEDULE, {"broken": broken})


@pytest.mark.parametrize("bad", [
    lambda s, t: np.inf, lambda s, t: [1, 2],
    lambda s, t: pd.Series([3., 2., 1.], index=[.1, .5, .9]),
    lambda s, t: pd.Series([1., 2., 3.], index=[.1, .5, .9] if len(s) == 2 else [.2, .5, .8]),
    lambda s, t: 7. if len(s) == 2 else pd.Series({.1: 1., .5: 2., .9: 3.}),
])
def test_bad_predictions(panel, bad):
    with pytest.raises(ValueError):
        backtest_vintages(panel, SCHEDULE, {"bad": bad})


@pytest.mark.parametrize("origin", ["03/10/2020", "today", "now", "2020-03-10T00:00:00Z"])
def test_reject_ambiguous_dynamic_or_zoned_dates(panel, origin):
    with pytest.raises(ValueError, match="origin"):
        backtest_vintages(panel, [(origin, "2020-03-01")], {"last": last})


def test_intraday_origin_does_not_see_midnight_revision(panel):
    panel.loc[panel.vintage == "2020-03-20", "vintage"] = "2020-03-20T00:00:00"
    end = pd.Timestamp("2020-03-20") - pd.Timedelta(1, unit="ns")
    result = backtest_vintages(panel, [(end, "2020-03-01"), (pd.Timestamp("2020-03-20"), "2020-03-01")],
                               {"last": last})
    assert result.details.prediction.tolist() == [1, 2]


def test_quantile_grid_shared_across_models_before_pandas_coercion(panel):
    def fan(s, t):
        return pd.Series({.1: 0., .5: 1., .9: 1.})

    with pytest.raises(ValueError, match="forecast"):
        backtest_vintages(panel, SCHEDULE, {"fan": fan, "bad": lambda s, t: fan(s, t).astype(bool)})
    with pytest.raises(ValueError, match="grid"):
        backtest_vintages(panel, SCHEDULE, {"fan": fan, "other": lambda s, t: fan(s, t).set_axis([.2, .5, .8])})


def test_median_is_numeric_even_for_categorical_levels(panel):
    levels = pd.CategoricalIndex([.1, .9, .5], categories=[.1, .9, .5], ordered=True)
    result = backtest_vintages(panel, SCHEDULE, {
        "fan": lambda s, t: pd.Series([0., 8., 1.], index=levels)
    })
    assert result.details.prediction.eq(1.).all()


def test_large_finite_summary(panel):
    panel["value"] = 6e307
    schedule = SCHEDULE + [("2020-03-30", "2020-03-01")]
    result = backtest_vintages(panel, schedule, {
        "zeros": lambda s, t: pd.Series({.4: 0., .5: 0., .6: 0.})
    })
    np.testing.assert_allclose(result.summary()[["mae", "rmse", "mean_wis"]], 6e307)
