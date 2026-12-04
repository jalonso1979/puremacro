import numpy as np
import pandas as pd

from tools.reference_validation.treasury_spread.holdout import (
    holdout_forecasts,
    holdout_scores,
    load_extended_panel,
)


def test_frozen_holdout_scores_and_forecast_dates():
    panel = load_extended_panel()
    assert panel.index.to_period("M").equals(pd.period_range("2015-01", "2026-11", freq="M"))
    forecasts = holdout_forecasts(panel)
    assert forecasts["origin"].min() == pd.Timestamp("2025-01-31")
    assert forecasts["target"].max() == pd.Timestamp("2026-11-30")
    periods = forecasts["target"].dt.to_period("M").array.asi8 - forecasts["origin"].dt.to_period("M").array.asi8
    np.testing.assert_array_equal(periods, forecasts["horizon"])
    np.testing.assert_array_equal(forecasts["training_months"], panel.index.get_indexer(forecasts["origin"]) + 1)
    np.testing.assert_array_equal(forecasts["actual"], (panel["10 Yr"] - panel["3 Mo"]).reindex(forecasts["target"]))
    scores = holdout_scores(forecasts)
    assert list(scores.index) == [(h, m) for h in (1, 3, 6) for m in ("DNS", "Last spread")]
    np.testing.assert_array_equal(scores["n"], [22, 22, 20, 20, 17, 17])
    np.testing.assert_array_equal(scores["covered"], [18, 22, 18, 20, 15, 17])
    np.testing.assert_allclose(scores["rmse_bp"], [26.14, 20.74, 41.28, 25.63, 52.07, 40.28], atol=.005)
    np.testing.assert_allclose(scores["width_bp"], [82.09, 83.18, 119.19, 146.98, 145.89, 235.75], atol=.005)
    np.testing.assert_allclose(scores["interval_score_bp"], [113.42, 83.18, 164.37, 146.98, 177.89, 235.75], atol=.005)
