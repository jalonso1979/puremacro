"""Macro-finance, portfolio research, valuation and heterogeneous beliefs.

Returns and risk (:mod:`.returns`), value at risk and its backtests, the
time-series (GRS) and Fama-MacBeth factor tests, linear stochastic discount
factor GMM, the Hansen-Jagannathan distance and the Hansen-Singleton
consumption CAPM. The moment-based estimators are built on
:func:`puremacro.inference.gmm`. No asset data are bundled; see
:mod:`puremacro.fetch.kenfrench_factors` and :mod:`.macro_data`.

Experimental research APIs add lagged portfolio accounting, constrained
allocation, technical indicators, availability-dated fundamentals and cash-flow
valuation, and Brock-Hommes belief dynamics. These operate on explicit supplied
inputs; numerical validation is separate from empirical investment performance.
"""
from .returns import (
    annualize_return,
    annualize_volatility,
    compound,
    excess_returns,
    to_returns,
)
from .risk import expected_shortfall, risk_summary, value_at_risk, var_backtest
from .factor_tests import fama_macbeth, time_series_test
from .sdf import hj_distance, sdf_gmm
from .ccapm import ccapm
from .macro_data import fred_consumption_growth, fred_risk_free
from .event_returns import EventReturnResult, post_release_returns
from .releases import match_inflation_releases
from .corporate_actions import TotalReturnPanel, total_return_panel
from .spreads import edge_spread
from .execution import ExecutionCosts
from .shortfall import ExecutionReport, implementation_shortfall
from .backtest import (BacktestResult, PortfolioState, backtest_portfolio,
                       backtest_policy, walk_forward_weights, replay_backtest)
from .allocation import (CovarianceResult, PortfolioAllocationResult, estimate_covariance,
                         equal_weight, optimize_portfolio, efficient_frontier)
from .tail_risk import ExpectedShortfallResult, optimize_expected_shortfall, compare_expected_shortfall
from .shrinkage import ConditionalShrinkageResult, conditional_shrinkage
from .rebalance import RebalanceResult, rebalance_expected_shortfall
from .macro_exposure import MacroExposureResult, MacroScenarios, fit_macro_exposures
from .technical import technical_indicators, momentum_weights, StrategyComparisonResult, compare_strategies
from .fundamentals import (fundamentals_asof, fundamental_ratios, ValuationResult,
                           discounted_cash_flow, dividend_discount, valuation_sensitivity)
from .beliefs import BeliefSimulationResult, simulate_brock_hommes
from .yield_curve import (
    DNSForecastContrastResult,
    DNSForecastResult,
    DNSResult,
    fit_dns,
    forecast_dns,
    forecast_dns_contrast,
    nelson_siegel_loadings,
    svensson_loadings,
)
from ._results import (
    CCAPMResult,
    FamaMacBethResult,
    HJDistanceResult,
    SDFResult,
    RiskSummaryResult,
    TimeSeriesTestResult,
    VaRBacktestResult,
)

__all__ = [
    "to_returns",
    "excess_returns",
    "compound",
    "annualize_return",
    "annualize_volatility",
    "risk_summary",
    "RiskSummaryResult",
    "value_at_risk",
    "expected_shortfall",
    "var_backtest",
    "VaRBacktestResult",
    "time_series_test",
    "TimeSeriesTestResult",
    "fama_macbeth",
    "FamaMacBethResult",
    "sdf_gmm",
    "SDFResult",
    "hj_distance",
    "HJDistanceResult",
    "ccapm",
    "CCAPMResult",
    "fred_consumption_growth",
    "fred_risk_free",
    "EventReturnResult", "post_release_returns",
    "match_inflation_releases",
    "TotalReturnPanel", "total_return_panel",
    "ExecutionCosts", "edge_spread",
    "ExecutionReport", "implementation_shortfall",
    "BacktestResult",
    "PortfolioState", "backtest_policy",
    "backtest_portfolio",
    "walk_forward_weights",
    "replay_backtest",
    "CovarianceResult", "PortfolioAllocationResult", "estimate_covariance",
    "equal_weight", "optimize_portfolio", "efficient_frontier",
    "ExpectedShortfallResult", "optimize_expected_shortfall", "compare_expected_shortfall",
    "ConditionalShrinkageResult", "conditional_shrinkage",
    "MacroExposureResult", "MacroScenarios", "fit_macro_exposures",
    "RebalanceResult", "rebalance_expected_shortfall",
    "technical_indicators", "momentum_weights", "StrategyComparisonResult", "compare_strategies",
    "fundamentals_asof", "fundamental_ratios", "ValuationResult", "discounted_cash_flow",
    "dividend_discount", "valuation_sensitivity",
    "BeliefSimulationResult", "simulate_brock_hommes",
    "DNSResult", "DNSForecastResult", "DNSForecastContrastResult",
    "nelson_siegel_loadings", "svensson_loadings", "fit_dns", "forecast_dns", "forecast_dns_contrast",
]
