"""Check weighted interval scores against independent quantile losses."""
import numpy as np
import pandas as pd
import pytest

from puremacro.forecast import (
    QuantileScoreResult,
    interval_score,
    pinball_loss,
    score_quantiles,
)


def test_tails_endpoints_and_weighted_score_by_hand():
    y = pd.Series([-1, 0, 1, 2, 4], index=pd.date_range("2020-01-01", periods=5))
    q = pd.DataFrame({.9: 2, .1: 0, .5: 1}, index=y.index)
    result = score_quantiles(y, q)
    assert isinstance(result, QuantileScoreResult)
    assert result.wis.index.equals(y.index)
    assert list(result.pinball.columns) == [.1, .5, .9]
    assert result.interval_scores.columns.equals(result.calibration.index)
    np.testing.assert_allclose(result.wis, np.array([2.2, .7, .2, .7, 3.7]) / 1.5)
    np.testing.assert_allclose(result.interval_scores[.8], [12, 2, 2, 2, 22])
    np.testing.assert_allclose(interval_score(y, q[.1], q[.9], .2), [12, 2, 2, 2, 22])
    np.testing.assert_allclose(pinball_loss(y, q[.1], .1), [.9, 0, .1, .2, .4])
    assert result.calibration.loc[.8].to_dict() == pytest.approx({
        "coverage": .6, "mean_width": 2, "mean_interval_score": 8,
        "below": .2, "above": .2,
    })


def test_wis_equals_twice_mean_pinball_for_asymmetric_distributions():
    rng = np.random.default_rng(777)
    levels = np.array([.025, .1, .35, .5, .65, .9, .975])
    index = pd.MultiIndex.from_product([[1, 2, 3], [1, 2]])
    q = pd.DataFrame(np.sort(rng.lognormal(size=(6, 7))), index=index, columns=levels)
    y = pd.Series(rng.normal(size=6), index=index)
    result = score_quantiles(y, q)
    errors = y.to_numpy()[:, None] - q.to_numpy()
    check = np.maximum(levels * errors, (levels - 1) * errors)
    np.testing.assert_allclose(result.pinball, check)
    np.testing.assert_allclose(result.wis, 2 * check.mean(axis=1))
    np.testing.assert_allclose(result.calibration.index, [.3, .8, .95])
    scaled = score_quantiles(100 * y + 10, 100 * q + 10)
    np.testing.assert_allclose(scaled.wis, 100 * result.wis)
    np.testing.assert_allclose(scaled.interval_scores, 100 * result.interval_scores)
    pd.testing.assert_series_equal(scaled.calibration.coverage, result.calibration.coverage)


def test_bracher_published_correction_figure_three():
    """Reproduce the two WIS values in https://doi.org/10.1371/journal.pcbi.1010592."""
    from scipy.stats import nbinom

    lower = np.r_[.01, .025, np.arange(.05, .5, .05)]
    levels = np.r_[lower, .5, 1 - lower[::-1]]
    forecasts = pd.DataFrame([
        nbinom.ppf(levels, size, size / (size + mean))
        for mean, size in [(60, 4), (80, 10)]
    ], columns=levels)
    scores = score_quantiles(pd.Series([190, 190]), forecasts)
    np.testing.assert_allclose(scores.wis, [105.3, 88.9], atol=.05, rtol=0)


def test_degenerate_distribution_reduces_to_absolute_error():
    # A floating-point grid may not sum to exactly 1 for every pair.
    levels = np.arange(.1, 1, .1)
    q = pd.DataFrame(np.full((3, len(levels)), 2), columns=levels)
    result = score_quantiles(pd.Series([1, 2, 4]), q)
    np.testing.assert_allclose(result.wis, [1, 0, 2])
    np.testing.assert_allclose(result.calibration.coverage, 1 / 3)


@pytest.mark.parametrize("levels", [
    [.5], [.1, .9], [.1, .5, .8], [.1, .4, .9], [.1, .1, .5, .9, .9],
    [0, .5, 1], [.1, .5, np.nan], ["0.1", "0.5", "0.9"],
    [1e-20, .5, np.nextafter(1., 0.)], [.5, .5 + 1e-16, .5 + 2e-16],
])
def test_invalid_quantile_grid(levels):
    with pytest.raises(ValueError):
        score_quantiles(pd.Series([0]), pd.DataFrame([np.arange(len(levels))], columns=levels))


def test_reject_misaligned_or_invalid_forecasts():
    y = pd.Series([1., 2.])
    q = pd.DataFrame({.1: [0, 1], .5: [1, 2], .9: [2, 3]})
    with pytest.raises(ValueError, match="index"):
        score_quantiles(y, q.iloc[::-1])
    for labels in [[0, 0], [0, np.nan]]:
        with pytest.raises(ValueError, match="index"):
            score_quantiles(y.set_axis(labels), q.set_axis(labels))
    with pytest.raises(ValueError, match="cross"):
        score_quantiles(y, q.rename(columns={.1: .9, .9: .1}))
    with pytest.raises(ValueError):
        score_quantiles(y.iloc[:0], q.iloc[:0])
    with pytest.raises(ValueError):
        score_quantiles(y, q.replace(3, np.inf))
    with pytest.raises(ValueError):
        score_quantiles(y.replace(1, np.nan), q)


@pytest.mark.parametrize("p", [0, 1, np.nan, "0.1", [.2]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        interval_score([1], [0], [2], p)
    with pytest.raises(ValueError):
        pinball_loss([1], [0], p)


def test_no_implicit_broadcast_or_clipping():
    with pytest.raises(ValueError):
        pinball_loss([1, 2], [1], .5)
    with pytest.raises(ValueError):
        interval_score([1], [0], [[2]], .1)
    with pytest.raises(ValueError):
        interval_score([1], [2], [0], .1)
    with pytest.raises(ValueError, match="index"):
        pinball_loss(pd.Series([1]), pd.Series([1], index=["b"]), .5)


def test_extreme_scores():
    with pytest.raises(ValueError, match="range"):
        pinball_loss([1e308], [-1e308], .9)
    with pytest.raises(ValueError, match="range"):
        interval_score([1e308], [0.], [1.], .1)
    y = pd.Series([1e308] * 5)
    q = pd.DataFrame({.1: 0., .5: 0., .9: 1e308}, index=y.index)
    result = score_quantiles(y, q)
    assert result.calibration.loc[.8, "mean_width"] == pytest.approx(1e308)
    np.testing.assert_allclose(result.wis, 4e307)
    assert "4e+307" in result.summary()


def test_report_and_calibration_plot():
    import matplotlib.pyplot as plt

    q = pd.DataFrame({.1: [0, 1], .5: [1, 2], .9: [2, 3]})
    result = score_quantiles(pd.Series([1, 5]), q)
    assert "WIS" in result.summary()
    pd.testing.assert_frame_equal(result.to_frame(), result.calibration)
    for rendered in (result.to_markdown(), result.to_latex(), result.to_typst()):
        assert "coverage" in rendered
    fig = result.plot()
    try:
        assert result.plot(ax=fig.axes[0]) is fig.axes[0]
    finally:
        plt.close(fig)
