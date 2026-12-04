import numpy as np
import pandas as pd

from tools.reference_validation.treasury_spread.backtest import backtest, load_panel, score


def test_frozen_treasury_spread_backtest_scores():
    panel = load_panel()
    assert panel.shape == (120, 8)
    forecasts = backtest(panel)
    np.testing.assert_array_equal(
        forecasts["target"].dt.to_period("M").array.asi8 - forecasts["origin"].dt.to_period("M").array.asi8,
        forecasts["horizon"],
    )
    truth = (panel["10 Yr"] - panel["3 Mo"]).reindex(forecasts["target"]).to_numpy()
    np.testing.assert_allclose(forecasts["actual"], truth)
    results = score(forecasts)
    np.testing.assert_array_equal(results["n"], [60, 60, 58, 58, 55, 55])
    np.testing.assert_allclose(results["rmse_bp"], [32.45, 32.31, 53.54, 60.63, 65.68, 86.59], atol=0.005)
    np.testing.assert_allclose(results["coverage_pct"], [71.67, 73.33, 68.97, 68.97, 70.91, 67.27], atol=0.005)
    np.testing.assert_allclose(results["width_bp"], [71.24, 72.21, 105.60, 124.30, 125.82, 175.97], atol=0.005)


def test_future_yields_cannot_change_prior_forecasts_or_bands():
    panel = load_panel().iloc[:66].copy()
    before = backtest(panel)
    # Perturb every out-of-sample ten-year observation after the first fit.
    panel.iloc[60:, panel.columns.get_loc("10 Yr")] += 2
    after = backtest(panel)
    first = before.origin == panel.index[59]
    assert first.sum() == 6
    np.testing.assert_allclose(after.loc[first, "actual"] - before.loc[first, "actual"], 2)
    pd.testing.assert_frame_equal(before.loc[first].drop(columns="actual"), after.loc[first].drop(columns="actual"))
