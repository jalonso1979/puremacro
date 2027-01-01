"""Vintage cutoffs and predictive distributions in real-time nowcast scores."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import t

from puremacro.lp.bayesian import bayesian_lp
from puremacro.nowcast import backtest_realtime_nowcast
from puremacro.nowcast.backtest import _student_t_step_prediction
from puremacro.nowcast.scoring import crps_ensemble, crps_gaussian


@pytest.mark.parametrize("months, expected", [(0, 20.0), (1, 10.0)])
def test_fixed_change_includes_revisions_to_lag_through_exact_cutoff(months, expected):
    # January's own observation never changes. December is revised exactly
    # at the month-end anniversary and again one second later.
    panel = pd.DataFrame([
        ("2019-11-01", "2019-12-20", 70),
        ("2019-12-01", "2020-01-20", 100),
        ("2020-01-01", "2020-02-29T12:00:00", 120),
        ("2019-12-01", "2020-03-31T12:00:00", 110),
        ("2019-12-01", "2020-03-31T12:00:01", 115),
    ], columns=["date", "vintage", "value"]).assign(variable="y")
    draws = np.array([5., 8., 11., 14.])
    result = backtest_realtime_nowcast(
        panel, target_variable="y", transforms="diff", revision_months=months,
        schedule=[("2020-02-15", "2020-01-01")],
        models={"normal": lambda w, d: (8., 2.), "draws": lambda w, d: {"draws": draws}},
    )
    details = result.details
    cutoff = pd.Timestamp("2020-03-31 12:00" if months else "2020-02-29 12:00")
    assert details.fixed_cutoff.eq(cutoff).all()
    assert details.fixed_vintage.eq(pd.Timestamp("2020-02-29 12:00")).all()
    assert details["first"].eq(20).all() and details.latest.eq(5).all()
    assert details.fixed.eq(expected).all()
    assert result.scores.loc[("normal", "fixed"), "mae"] == abs(expected - 8)
    for edition, value in (("first", 20), ("fixed", expected), ("latest", 5)):
        assert result.scores.loc[("normal", edition), "mean_crps"] == pytest.approx(
            crps_gaussian(np.array([value]), np.array([8.]), np.array([2.]))[0]
        )
        assert result.scores.loc[("draws", edition), "mean_crps"] == pytest.approx(
            crps_ensemble(np.array([value]), draws[None, :], fair=True)[0]
        )


def _integrated_crps(distribution, y):
    left = quad(lambda x: distribution.cdf(x) ** 2, -np.inf, y, epsabs=1e-12)[0]
    right = quad(lambda x: distribution.sf(x) ** 2, y, np.inf, epsabs=1e-12)[0]
    return left + right


@pytest.mark.parametrize("df, z", [(2.05, -2.5), (3., 0.), (7.5, 1.25), (250., -0.5)])
def test_student_crps_matches_integrated_predictive_cdf(df, z):
    mu, scale = 2., 1.25
    pred = _student_t_step_prediction(mu, scale, df, [0.1, 0.5, 0.9])
    y = mu + scale * z
    expected = _integrated_crps(t(df, loc=mu, scale=scale), y)
    assert pred.crps(y) == pytest.approx(expected, rel=1e-10)


def test_bayesian_lp_scores_its_predictive_t_for_all_editions():
    dates = pd.date_range("2019-01-01", periods=18, freq="MS")
    y = np.array([1., 3., 2., 4., 3., 5., 0., 3., 4., 1., 2., -1., 4., 2., 0., 3., 1., 2.])
    panel = pd.DataFrame([
        *((d, d + pd.Timedelta(days=15), v) for d, v in zip(dates, y)),
        ("2020-07-01", "2020-08-01", 1.),
        ("2020-07-01", "2020-09-01", 3.),
        ("2020-07-01", "2020-10-01", -1.),
    ], columns=["date", "vintage", "value"]).assign(variable="y")
    panel["date"] = pd.to_datetime(panel["date"])
    panel["vintage"] = pd.to_datetime(panel["vintage"])
    result = backtest_realtime_nowcast(
        panel, target_variable="y", revision_months=1,
        schedule=[("2020-07-15", "2020-07-01")],
        models={"blp": {"type": "bayesian_lp", "lags": 1, "prior_lambda": 0.5}},
    )
    row = result.details.iloc[0]
    # Reconstruct the univariate direct projection's predictive law from
    # its posterior regression parameters, independently of the backtester.
    x = np.r_[0., np.diff(y)]
    post = bayesian_lp(y, x, horizons=[1], lags=1, prior_lambda=0.5).prior_by_horizon[1]
    reg = np.array([1., x[-1], x[-2], y[-2]])
    df = post["nu_post"]
    mu = y[-2] + reg @ post["b_post"]
    scale = np.sqrt((1 + reg @ post["V_post"] @ reg) * post["s_post"] / df)
    dist = t(df, loc=mu, scale=scale)
    for edition, value in (("first", 1.), ("fixed", 3.), ("latest", -1.)):
        expected = _integrated_crps(dist, value)
        assert row[f"crps_{edition}"] == pytest.approx(expected, rel=1e-10)
        assert result.scores.loc[("blp", edition), "mean_crps"] == row[f"crps_{edition}"]
        assert result.loss_matrix(vintage=edition).iloc[0, 0] == row[f"crps_{edition}"]


def test_mexican_gdp_growth_agrees_for_complete_editions_and_revision_only_history():
    """An archive storing only changes must score the same as every monthly edition."""
    from hashlib import sha256
    from tools.reference_validation.gdp_vintages import SOURCE, SHA256

    assert sha256(SOURCE.read_bytes()).hexdigest() == SHA256
    raw = pd.read_csv(SOURCE, dtype={"edition": str})
    data = raw.loc[(raw.code == "MEX") & raw.date.between("2009Q1", "2016Q3")
                   & raw.edition.between("201501", "201711")].copy()
    nov = data.loc[data.edition == "201711"].set_index("date").value
    observed = 100 * (nov["2016Q3"] / nov["2015Q3"] - 1)
    data["date"] = pd.PeriodIndex(data.date, freq="Q").to_timestamp()
    data["vintage"] = pd.to_datetime(data.pop("edition"), format="%Y%m") + pd.offsets.MonthEnd()
    data["provider"] = "oecd_stes"
    data = data.sort_values(["date", "vintage"])
    changes = data.loc[data.groupby("date").value.diff().ne(0)]
    results = []
    for archive in (data, changes):
        run = backtest_realtime_nowcast(
            archive, transforms="yoy", schedule=[("2016-09-30", "2016-07-01")],
            revision_months=12, archive_end="2017-11-30",
            models={"last": lambda wide, _: (wide.gdp_real.dropna().iloc[-1], 1.)},
        )
        row = run.details.iloc[0]
        assert row.fixed == pytest.approx(observed, abs=1e-12)
        assert row.fixed_cutoff == pd.Timestamp("2017-11-30")
        results.append(row)
    assert results[0].fixed_vintage == pd.Timestamp("2017-11-30")
    assert results[1].fixed_vintage == pd.Timestamp("2017-06-30")
    assert results[0].crps_fixed == pytest.approx(results[1].crps_fixed, abs=1e-12)
