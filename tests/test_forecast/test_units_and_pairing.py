"""Forecast evaluation and combination: units of the data, dates and missing values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from puremacro.forecast import (
    combine_forecasts,
    crps_ensemble,
    crps_gaussian,
    diebold_mariano,
    forecast_penalized,
    giacomini_white,
    klic_amisano_giacomini,
    losses_from_forecasts,
    model_confidence_set,
)
from puremacro.nowcast import combine as nc
from puremacro.nowcast import scoring
from puremacro.nowcast.evaluation import pit_uniformity_test


def _variance_forecasts(sd=1.0, T=1000):
    """Squared errors of four variance forecasts of returns with standard deviation ``sd``."""
    rng = np.random.default_rng(0)
    h = np.exp(np.cumsum(rng.normal(size=T) * 0.05) * 0.5)
    h /= h.mean()
    F = np.column_stack([h, h * 1.6, np.full(T, 2.2), h * np.exp(0.2 * rng.normal(size=T))])
    return sd ** 2 * F, sd ** 2 * h * rng.normal(size=T) ** 2


def _exact_weights(E):
    S = E.T @ E
    w = np.linalg.solve(S / np.trace(S), np.ones(S.shape[0]))
    return w / w.sum()


# --------------------------------------------------------------------------- #
# Units                                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sd", [1e-4, 7e-3, 1.0, 1e4])
def test_combination_weights_match_the_formulas_in_any_unit(sd):
    F, y = _variance_forecasts(sd)
    E = F - y[:, None]
    mse = (E ** 2).mean(axis=0)
    inverse = (1.0 / mse) / (1.0 / mse).sum()
    for got, want in (
        (combine_forecasts(F, "bates_granger", E)["weights"], _exact_weights(E)),
        (nc.bates_granger(F, y)["weights"], _exact_weights(E)),
        (combine_forecasts(F, "inv_mse", E)["weights"], inverse),
        (nc.inverse_mse(F, y)["weights"], inverse),
    ):
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_rolling_combination_weights_do_not_depend_on_the_unit():
    F, y = _variance_forecasts(T=80)
    E = F - y[:, None]
    for method in ("bates_granger", "inv_mse"):
        base = combine_forecasts(F, method, E, rolling=20)["weights"]
        small = combine_forecasts(F * 1e-8, method, E * 1e-8, rolling=20)["weights"]
        # The first windows have fewer errors than models, so their matrix is
        # invertible only through the ridge and the weights are less accurate.
        np.testing.assert_allclose(small, base, atol=1e-4)


def test_a_model_without_error_takes_all_the_weight():
    y = np.arange(1.0, 21.0)
    F = np.column_stack([y, y + 1.0, y - 2.0])
    np.testing.assert_allclose(nc.inverse_mse(F, y)["weights"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        combine_forecasts(F, "inv_mse", F - y[:, None])["weights"], [1.0, 0.0, 0.0])


@pytest.mark.parametrize("statistic", ["tmax", "tr", "tsq"])
def test_confidence_set_does_not_depend_on_the_unit_of_the_losses(statistic):
    F, y = _variance_forecasts(T=400)
    losses = (F - y[:, None]) ** 2
    base = model_confidence_set(losses, statistic=statistic, n_boot=300, seed=0)
    for k in (1e-16, 1e-12, 1e8):
        res = model_confidence_set(losses * k, statistic=statistic, n_boot=300, seed=0)
        assert res["included"].tolist() == base["included"].tolist()
        np.testing.assert_allclose(res["pvalues"], base["pvalues"], atol=0.01)


def test_confidence_set_of_variance_forecasts_in_decimals_matches_arch():
    bootstrap = pytest.importorskip("arch.bootstrap")
    F, y = _variance_forecasts(sd=0.001)
    losses = (F - y[:, None]) ** 2
    ref = bootstrap.MCS(losses * 1e12, 0.10, reps=1000, method="max", seed=0)
    ref.compute()
    res = model_confidence_set(losses, alpha=0.10, seed=0)
    assert res["included"].tolist() == sorted(ref.included)
    assert len(res["included"]) < losses.shape[1]


# --------------------------------------------------------------------------- #
# Dates and missing values                                                    #
# --------------------------------------------------------------------------- #
def _errors(start="1990Q1", T=60, seed=0):
    index = pd.period_range(start, periods=T, freq="Q")
    return pd.Series(np.random.default_rng(seed).normal(size=T), index=index)


_PAIRED = [
    pytest.param(lambda a, b: diebold_mariano(a, b), id="diebold_mariano"),
    pytest.param(lambda a, b: giacomini_white(a, b), id="giacomini_white"),
    pytest.param(lambda a, b: klic_amisano_giacomini(a, b), id="klic_amisano_giacomini"),
]


@pytest.mark.parametrize("test", _PAIRED)
def test_tests_of_equal_accuracy_need_the_same_dates(test):
    a, b = _errors(seed=1), _errors(seed=2)
    want = test(a.to_numpy(), b.to_numpy())
    assert test(a, b) == want
    # The dates of a quarter are the quarter.
    assert test(a, b.to_timestamp(how="end")) == want
    assert test(a.to_timestamp(), b) == want
    # A default row number is not a date, and arrays have no labels.
    assert test(a.reset_index(drop=True), b) == want
    assert test(a, b.to_numpy()) == want
    for other in (_errors("1991Q1", seed=2), b.iloc[::-1]):
        with pytest.raises(ValueError, match="different row labels"):
            test(a, other)


@pytest.mark.parametrize("label", [
    lambda q: q.to_timestamp(how="end"),
    lambda q: pd.Index([str(p) for p in q]),
    lambda q: pd.Index([d.date() for d in q.to_timestamp()]),
    lambda q: q.to_timestamp().tz_localize("UTC"),
], ids=["last day", "text", "date objects", "time zone"])
def test_labels_of_another_kind_can_be_converted_as_the_message_says(label):
    """The rows may be the same periods, and joining the series would leave no rows."""
    a, b = _errors(seed=1), _errors(seed=2)
    want = diebold_mariano(a, b)
    a.index, b.index = a.index.to_timestamp(), label(b.index)
    with pytest.raises(ValueError, match="e1 and e2 have different row labels") as error:
        diebold_mariano(a, b)
    advice = 'pd.PeriodIndex(e1.index, freq="Q")'
    assert advice in str(error.value)
    a.index, b.index = (eval(advice, {"pd": pd, "e1": e}) for e in (a, b))
    assert diebold_mariano(a, b) == want


@pytest.mark.parametrize("test", _PAIRED)
def test_tests_of_equal_accuracy_count_the_missing_values(test):
    a, b = _errors(seed=1), _errors(seed=2)
    b.iloc[[7, 20]] = np.nan
    with pytest.raises(ValueError, match=r"has 2 missing or infinite value\(s\), the first in row 1991Q4"):
        test(a, b)
    with pytest.raises(ValueError, match="the first in row 7"):
        test(a.to_numpy(), b.to_numpy())
    with pytest.raises(ValueError, match="same number of rows"):
        test(a.to_numpy(), b.to_numpy()[:-1])


def test_giacomini_white_checks_the_conditioning_variables():
    a, b = _errors(seed=1), _errors(seed=2)
    z = pd.DataFrame({"z": _errors(seed=3)})
    ok = giacomini_white(a, b, conditioning_vars=z)
    assert np.isfinite(ok["p_value"])
    with pytest.raises(ValueError, match="e1 and conditioning_vars have different row labels"):
        giacomini_white(a, b, conditioning_vars=z.set_axis(_errors("1995Q1").index))
    with pytest.raises(ValueError, match="1 missing or infinite"):
        giacomini_white(a, b, conditioning_vars=z.assign(z=z["z"].where(z["z"] < z["z"].max())))
    with pytest.raises(ValueError, match="needs 60 complete rows"):
        giacomini_white(a, b, conditioning_vars=z.to_numpy()[1:])


def test_scores_and_combinations_need_the_same_dates():
    y, mu = _errors(seed=1), _errors("1991Q1", seed=2)
    one = pd.Series(1.0, index=y.index)
    F = pd.DataFrame({"a": mu, "b": mu + 1.0})
    for call in (
        lambda: forecast_penalized(F, y),
        lambda: crps_gaussian(y, mu, one),
        lambda: crps_ensemble(y, F),
        lambda: losses_from_forecasts(F, y),
        lambda: model_confidence_set(forecasts=F, realized=y),
        lambda: combine_forecasts(F, "inv_mse", F.set_axis(y.index)),
        lambda: nc.inverse_mse(F, y),
        lambda: nc.bates_granger(F, y),
        lambda: nc.rank_weight(F, y),
        lambda: nc.model_confidence_set(F, y),
        lambda: scoring.crps_gaussian(y, mu, one),
        lambda: scoring.crps_ensemble(y, F),
        lambda: scoring.log_score_gaussian(y, mu, one),
        lambda: scoring.brier_score(y > 0, (mu > 0) * 1.0),
        lambda: scoring.pit_histogram(y, F),
        lambda: pit_uniformity_test(y, F),
    ):
        with pytest.raises(ValueError, match="different row labels"):
            call()


# --------------------------------------------------------------------------- #
# CRPS of a point forecast                                                    #
# --------------------------------------------------------------------------- #
def test_crps_gaussian_is_the_integral_and_the_absolute_error_of_a_point():
    y = np.array([0.3, -1.0, 2.0, 0.7])
    mu = np.array([0.0, 0.5, 2.0, 0.2])
    sigma = np.array([0.5, 2.0, 0.0, 0.0])
    want = [quad(lambda x: (norm.cdf(x, m, s) - (x >= v)) ** 2, -30, 30, points=[v], limit=200)[0]
            for v, m, s in zip(y[:2], mu[:2], sigma[:2])]
    np.testing.assert_allclose(crps_gaussian(y, mu, sigma), [*want, 0.0, 0.5], atol=1e-7)
    with pytest.raises(ValueError, match="must not be negative"):
        crps_gaussian(y, mu, -sigma)
    y[1] = np.nan
    assert np.isnan(crps_gaussian(y, mu, sigma)).tolist() == [False, True, False, False]
