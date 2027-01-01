"""Offline input checks and independent execution examples for the fixed cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.reference_validation import execution_portfolio as study


def monthly_page(months=study.MONTHS, close=35):
    title = "iShares MSCI Japan ETF (EWJ) price history"
    labels = "<th>Adjusted price</th><th>Real price</th>"
    return (title + labels + "".join(
        f'<td>{date.strftime("%B %Y")} </td>\n'
        '<td><span title="15.100123 USD">$15.10</span></td>\n'
        f'<td><span title="{close} USD">$35.00</span></td>' for date in months)).encode()


def test_market_prices_are_not_dividend_adjusted_or_rounded_for_display():
    prices = study.monthly_prices("EWJ", monthly_page())
    assert (prices.close == 35).all()
    assert (prices.adjusted == 15.100123).all()
    with pytest.raises(ValueError, match="identity"):
        study.monthly_prices("EWA", monthly_page())
    with pytest.raises(ValueError, match="2021-06"):
        study.monthly_prices("EWJ", monthly_page(study.MONTHS.delete(6)))
    with pytest.raises(ValueError, match="duplicate"):
        study.monthly_prices("EWJ", monthly_page(study.MONTHS.append(study.MONTHS[:1])))
    with pytest.raises(ValueError, match="invalid price"):
        study.monthly_prices("EWJ", monthly_page(close=0))


def events_page(ex, pay, amount):
    return json.dumps([
        {"name": name, "fullName": "performance.distributions.table." + name, "value": values}
        for name, values in [("exDate", ex), ("payableDate", pay), ("totalDistribution", amount)]
    ], separators=(",", ":"))


def test_issuer_cash_requires_coherent_dates_and_counts_positive_amounts_once():
    page = events_page([20211213, 20211230, 20221202], [20211217, 20220105, 20221209], [1, 2, 0])
    records = study.distributions(page)
    assert records.cash.sum() == 3 and len(records) == 2
    assert records.pay.iloc[1] == pd.Timestamp("2022-01-05")
    with pytest.raises(ValueError, match="payment"):
        study.distributions(events_page([20211230], [20211229], [1]))
    with pytest.raises(ValueError, match="distribution"):
        study.distributions(events_page([20211230, 20211230], [20220105, 20220105], [1, 1]))


def test_daily_coverage_and_official_calendar_validation():
    daily = pd.Series(50., index=study.MONTHS[12:].to_timestamp("M"))
    prices = pd.DataFrame({"close": 50., "adjusted": 19.}, index=study.MONTHS)
    events = study.distributions(events_page([20211213], [20211217], [1.]))
    official = pd.Series(0., index=range(2021, 2026))
    assert study.verify("EWJ", prices, daily, events, official)["max_close_discrepancy_usd"] == 0
    with pytest.raises(ValueError, match="disagree"):
        study.verify("EWJ", prices, daily + 1., events, official)
    with pytest.raises(ValueError, match="distributions"):
        study.verify("EWJ", prices, daily, events, official + .01)
    missing_ex = study.distributions(events_page([20221213], [20221219], [1.]))
    with pytest.raises(ValueError, match="missing ex-date"):
        study.verify("EWJ", prices, daily, missing_ex, official)
    with pytest.raises(ValueError, match="archived"):
        study.daily_closes("EWJ", b'{"data":[{"t":"2022-04-29","c":50.0}]}')


def test_previous_holder_receives_delayed_distribution_after_exit():
    # The November decision buys B at the December close. It cannot spend
    # A's December receivable until the payment in January.
    closes = pd.DataFrame({"A": [10., 10., 10.], "B": [10., 10., 20.]},
                          index=pd.period_range("2021-11", periods=3, freq="M").to_timestamp("M"))
    events = pd.DataFrame({"ticker": ["A"], "ex": [pd.Timestamp("2021-12-30")],
                           "pay": [pd.Timestamp("2022-01-05")], "cash": [1.]})
    orders = pd.DataFrame({"A": [1., 0.], "B": [0., 1.]},
                          index=pd.to_datetime(["2021-10-31", "2021-11-30"]))
    base, _ = study.share_ledger(closes, events, orders, 0)
    restricted, trades = study.share_ledger(closes, events, orders, 0, defer=True)
    np.testing.assert_allclose(base.net_return, [.1, 1.])
    np.testing.assert_allclose(restricted.net_return, [.1, 1. / 1.1])
    np.testing.assert_allclose(restricted.restricted, [.1 / 1.1, 0.])
    np.testing.assert_allclose(restricted.cash, [0., .1 / 2.1])
    np.testing.assert_allclose(trades.iloc[-1], np.array([-1., 1.]) / 1.1)
    with pytest.raises(ValueError, match="opening price"):
        study.share_ledger(closes.iloc[1:], events, orders, 0)


@pytest.mark.parametrize("cost_bps", [0., 10., 50.])
def test_independent_share_replay_reconciles_with_the_library(cost_bps):
    dates = pd.period_range("2021-05", periods=6, freq="M").to_timestamp("M")
    closes = pd.DataFrame({"A": [10., 11., 9., 8., 9., 12.], "B": [11., 12., 13., 12., 13., 15.]},
                          index=dates)
    events = pd.DataFrame({"ticker": ["A", "A"], "ex": pd.to_datetime(["2021-07-06", "2021-07-21"]),
                           "pay": pd.to_datetime(["2021-07-09", "2021-07-29"]), "cash": [.3, .7]})
    targets = pd.DataFrame({"A": [.8, 0.], "B": [.2, 1.]}, index=dates[::3])
    ledger, trades = study.share_ledger(closes.iloc[1:], events, targets, cost_bps, defer=True)
    gross = closes.copy()
    gross.loc[dates[2], "A"] += 1.
    returns = gross.div(closes.shift()).sub(1).iloc[1:]
    # The decision precedes the first market interval. The early cash row
    # has no risky position and does not affect either ledger.
    run = study.ap.backtest_portfolio(returns.reindex(dates, fill_value=0.), targets,
                                      execution_lag=2, cost_bps=cost_bps)
    np.testing.assert_allclose(run.trades.iloc[2:], trades, rtol=0, atol=1e-12)
    for key in ["turnover", "net_return", "cost"]:
        np.testing.assert_allclose(run.ledger[key].iloc[2:], ledger[key], rtol=0, atol=1e-12)
    assert ledger.turnover.iloc[0] == pytest.approx(1 / (1 + cost_bps / 10_000))


def test_frozen_output_preserves_roster_decisions_and_labels_unobserved_data():
    data = json.loads(Path(study.__file__).with_suffix(".json").read_bytes())
    assert set(data["sources"]["per_fund"]) == set(study.nav.COHORT)
    coverage = data["coverage"]
    assert coverage["scheduled_fund_closes"] == 17 * len(study.EARN)
    assert coverage["price_boundaries_including_entry"] == 17 * (len(study.SCORE) + 1)
    assert coverage["missing_monthly_closes"] == coverage["observed_bid_ask_pairs"] == 0
    assert coverage["observed_fills"] == coverage["observed_settlements"] == 0
    schedule = data["design"]["schedule"]
    for row, decision in zip(schedule, study.nav.DECISIONS, strict=True):
        assert row["decision_month"] == str(decision)
        close = pd.Timestamp(row["close"])
        assert close.to_period("M") == decision + 1
        assert row["first_return_month"] == str(decision + 2)
        assert row["settlement_lag"] == (2 if close < study.SETTLEMENT_CHANGE else 1)
        assert close < pd.Timestamp(row["indicative_due"])
    for fee, result in data["market_by_fee_bps"].items():
        assert set(result) == set(study.rules.METHODS)
        for row in result.values():
            assert row["annual_trading_cost_bps"] == pytest.approx(
                float(fee) * row["annual_gross_turnover"])


def test_lagged_estimates_preserve_missing_coverage_and_match_fixed_cost_control():
    from tools.reference_validation import spread_portfolio

    data = json.loads(Path(spread_portfolio.__file__).with_suffix(".json").read_bytes())
    observed = json.loads(Path(study.__file__).with_suffix(".json").read_bytes())
    assert data["sources"]["raw_sha256"] == {
        k: v["daily_sha256"] for k, v in observed["sources"]["per_fund"].items()
    }
    design = data["design"]
    assert design["fallback_months"] == ["2021-06", "2021-09", "2021-12"]
    assert design["estimates"] == len(study.nav.COHORT) * len(data["windows"]) == 255
    for window, date in zip(data["windows"], observed["design"]["schedule"][3:], strict=True):
        assert window["first_bar"] < window["last_bar"] < window["execution_close"] == date["close"]
        assert window["max_abs_error"] < 1e-12
    fee = str(int(study.rules.COST_BPS))
    for name, row in data["results"]["flat"].items():
        control = observed["market_by_fee_bps"][fee][name]
        for field in ("net_cagr", "net_monthly_es_10pct", "annual_gross_turnover"):
            assert row[field] == pytest.approx(control[field], abs=1e-12)
        absolute = data["results"]["absolute"][name]["annual_trading_cost_bps"]
        truncated = data["results"]["zero_negative"][name]["annual_trading_cost_bps"]
        assert 0 < truncated <= absolute
