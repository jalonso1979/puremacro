"""Macroeconomic forecasting, forecast evaluation and model comparison."""
from puremacro.forecast.quantiles import (
    QuantileScoreResult,
    interval_score,
    pinball_loss,
    score_quantiles,
)
from puremacro.forecast.ranking import ForecastRankingResult, forecast_rankings
from puremacro.forecast.vintage import VintageBacktestResult, backtest_vintages
from puremacro.forecast.penalized import (
    PenalizedForecastResult,
    forecast_penalized,
)
from puremacro.forecast.mcs import (
    model_confidence_set,
    losses_from_forecasts,
)
from puremacro.forecast.compare import (
    diebold_mariano,
    giacomini_white,
)
from puremacro.forecast.density import (
    pit,
    pit_uniformity_test,
    crps_gaussian,
    crps_ensemble,
    klic_amisano_giacomini,
    combine_forecasts,
    berkowitz_test,
)
from puremacro.nowcast.evaluation import PITUniformityResult

__all__ = [
    "QuantileScoreResult",
    "interval_score",
    "pinball_loss",
    "score_quantiles",
    "ForecastRankingResult",
    "forecast_rankings",
    "VintageBacktestResult",
    "backtest_vintages",
    "PenalizedForecastResult",
    "forecast_penalized",
    "model_confidence_set",
    "losses_from_forecasts",
    "diebold_mariano",
    "giacomini_white",
    "pit",
    "pit_uniformity_test",
    "PITUniformityResult",
    "crps_gaussian",
    "crps_ensemble",
    "klic_amisano_giacomini",
    "combine_forecasts",
    "berkowitz_test",
]
