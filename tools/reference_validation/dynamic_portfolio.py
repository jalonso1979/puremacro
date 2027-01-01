"""Compare state-aware and fixed-schedule portfolios on a frozen French panel.

From the source root run
    python -m tools.reference_validation.dynamic_portfolio --output ../dynamic-comparison.json

Use the local HTTP cache or supply --portfolios-zip and --factors-zip. The
archives must match portfolio_selection.json. No downloads or raw data exports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro
from puremacro import asset_pricing as ap
from puremacro.fetch.kenfrench_factors import DATASETS
from tools.reference_validation import portfolio_selection as reference
from tools.reference_validation.portfolio_selection import ALPHA, CAP, COST_BPS, LAG, SCORE, STEP, WINDOW


DATES = SCORE.to_timestamp("M")
DECISIONS = (SCORE[::STEP] - LAG).to_timestamp("M")
BASELINE = Path(reference.__file__).with_suffix(".json")


def audit_execution(risky, rf, run, orders, states):
    """Check decisions against post-return holdings, and orders against fills."""
    if not pd.DatetimeIndex(states).equals(DECISIONS):
        raise AssertionError("Missing or out-of-order decisions")
    expected = pd.DataFrame(orders).T.reindex(risky.index)
    pd.testing.assert_frame_equal(run.targets.reindex(risky.index), expected, check_freq=False,
                                  check_exact=True)
    replay = ap.replay_backtest(run.to_json())
    if replay.input_sha256 != run.input_sha256:
        raise AssertionError("Policy recipe changed on replay")
    for field in ("ledger", "weights", "trades", "targets"):
        pd.testing.assert_frame_equal(getattr(run, field), getattr(replay, field), check_exact=True)
    ledger = run.ledger
    pd.testing.assert_index_equal(ledger.index, risky.index)
    # Reconstruct the previous close from reported post-trade weights and
    # observed returns, independently of the execution engine's account state.
    gross = (run.weights * risky).sum(axis=1) + (1 - run.weights.sum(axis=1)) * rf
    close = (run.weights * (1 + risky)).div(1 + gross, axis=0)
    before = close.shift(1, fill_value=0.)
    filled = expected.shift(LAG).fillna(before)
    trades = filled.mul(1 - ledger.cost, axis=0) - before
    net = (1 + gross) * (1 - ledger.cost) - 1
    for observed, calculated in (
        (run.weights, filled), (run.trades, trades),
        (ledger.turnover, trades.abs().sum(axis=1)),
        (ledger.cost, ledger.turnover * COST_BPS / 10_000),
        (ledger.net_return, net), (ledger.wealth, (1 + net).cumprod()),
    ):
        np.testing.assert_allclose(observed, calculated, atol=1e-12, rtol=1e-12)
    for date, (weights, cash, wealth) in states.items():
        np.testing.assert_allclose(weights, close.loc[date], atol=1e-12, rtol=0)
        np.testing.assert_allclose([cash, wealth], [1 - weights.sum(), ledger.wealth.loc[date]],
                                   atol=1e-12, rtol=1e-12)


def evaluate(risky, rf, fixed_policy=None):
    """Only the trailing history and decision-close portfolio enter the policy."""
    states, orders, quotes = {}, {}, {}

    def policy(history, state):
        date = state.date
        if date.to_period("M") + LAG > SCORE[-1]:
            return None
        if date != DECISIONS[len(states)] or not state.pending.empty:
            raise AssertionError("Unexpected decision date or outstanding order")
        pd.testing.assert_frame_equal(history, risky.loc[:date].tail(WINDOW), check_exact=True)
        pd.testing.assert_index_equal(state.weights.index, risky.columns)
        states[date] = (state.weights.copy(), state.cash_weight, state.wealth)
        if fixed_policy is None:
            quote = ap.rebalance_expected_shortfall(
                history, previous_weights=state.weights, cost_bps=COST_BPS,
                max_cash=0., max_weight=CAP, alpha=ALPHA,
            )
            quotes[date] = (quote.turnover, quote.fee)
            if not quote.trade_required:
                return None
            target = quote.as_series()
        else:
            target = fixed_policy(history)
        if target.max() > CAP + 1e-10 or abs(target.sum() - 1) > 1e-10:
            raise AssertionError("Unexpected post-cost target cap or budget")
        orders[date] = target.copy()
        return target

    run = ap.backtest_policy(
        risky, policy, min_history=WINDOW, window=WINDOW, rebalance_every=STEP,
        execution_lag=LAG, cost_bps=COST_BPS, cash_returns=rf,
    )
    audit_execution(risky, rf, run, orders, states)
    ledger = run.ledger.loc[DATES]
    net = ledger.net_return
    wealth = np.r_[1., (1 + net).cumprod()]
    metrics = {
        "months": len(net), "decisions": len(states), "orders": len(orders),
        "no_order_decisions": len(states) - len(orders),
        "months_with_trades": int((ledger.turnover > 0).sum()),
        "annual_gross_turnover": float(12 * ledger.turnover.mean()),
        "annual_trading_cost_bps": float(12 * 10_000 * ledger.cost.mean()),
        "net_cagr": float(wealth[-1] ** (12 / len(net)) - 1),
        "net_max_drawdown": float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
        "net_monthly_es_10pct": reference.realized_es(net.to_numpy()),
        "backtest_input_sha256": run.input_sha256, "exact_replay_verified": True,
    }
    if quotes:
        quoted_turnover, quoted_fee = np.array(list(quotes.values())).T
        np.testing.assert_allclose(quoted_fee, COST_BPS * quoted_turnover / 10_000, atol=1e-12)
        actual_fee = ledger.loc[DATES[::STEP], "cost"].to_numpy()
        metrics["decision_close_estimates"] = {
            "annual_gross_turnover": float(12 * quoted_turnover.sum() / len(net)),
            "annual_trading_cost_bps": float(12 * 10_000 * quoted_fee.sum() / len(net)),
            "mean_absolute_fee_error_bps_per_decision": float(10_000 * np.abs(actual_fee - quoted_fee).mean()),
        }
    return metrics, net


def compare(risky, rf, previous):
    policies = {
        "equal_weight": lambda h: ap.equal_weight(h.columns),
        "ledoit_wolf_min_variance": reference.minimum_variance,
        "nominal_es": lambda h: reference.tail_weights(h, 0.),
        "cost_aware_es": None,
    }
    results, returns = {}, {}
    for name, policy in policies.items():
        metrics, net = evaluate(risky, rf, policy)
        if policy is not None:
            # Independently rebuild the old sparse target schedule. The legacy
            # recipe omits two trailing decision dates, so its input checksum
            # can differ from that of a full-calendar policy run.
            legacy, old_net = reference.evaluate(risky, rf, policy)
            prior = previous["results"][name]
            if legacy["backtest_input_sha256"] != prior["backtest_input_sha256"]:
                raise AssertionError(f"Legacy recipe changed for {name}")
            pd.testing.assert_series_equal(net, old_net, check_exact=True)
            metrics["max_abs_net_difference_vs_legacy"] = float((net - old_net).abs().max())
            for metric, value in prior.items():
                if metric != "backtest_input_sha256":
                    np.testing.assert_allclose(metrics[metric], value, atol=1e-12, rtol=1e-12)
            metrics["verified_legacy_input_sha256"] = legacy["backtest_input_sha256"]
        results[name], returns[name] = metrics, net

    panel = pd.DataFrame(returns)
    bootstrap = dict(block_length=12, n_boot=4999, confidence=.95, seed=1234)
    comparisons = {}
    for benchmark in ("ledoit_wolf_min_variance", "nominal_es"):
        strategies = (panel.drop(columns=benchmark) if benchmark == "ledoit_wolf_min_variance"
                      else panel[["cost_aware_es"]])
        diff = ap.compare_expected_shortfall(strategies, panel[benchmark], alpha=ALPHA, **bootstrap)
        for name, delta in diff.difference.items():
            metric = "net_monthly_es_10pct"
            np.testing.assert_allclose(delta, results[name][metric] - results[benchmark][metric], atol=1e-12)
        comparisons[benchmark] = diff.to_dict(orient="index")
    return results, {
        **bootstrap, "pointwise_percentiles_by_benchmark": comparisons,
        "interpretation": "Strategy minus benchmark monthly ES. Negative means smaller loss. "
                          "Paired circular blocks condition on realized net series without refitting.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolios-zip", type=Path)
    parser.add_argument("--factors-zip", type=Path)
    parser.add_argument("--output", type=Path, default=Path("../dynamic-comparison.json"))
    args = parser.parse_args()
    if (args.portfolios_zip is None) != (args.factors_zip is None):
        parser.error("Supply both zip files or neither")
    raw = reference.archives(args.portfolios_zip, args.factors_zip)
    hashes = {DATASETS[k]: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    previous = json.loads(BASELINE.read_text(encoding="utf-8"))
    if hashes != previous["archive_sha256"]:
        raise ValueError("This comparison requires the archive vintage in portfolio_selection.json")
    risky, rf = reference.panel(raw)
    package = Path(puremacro.__file__).resolve().parent
    files = [package / name for name in previous["module_sha256"]]
    files += [package / "asset_pricing/rebalance.py", BASELINE, Path(reference.__file__), Path(__file__)]
    checksums = {str(path.resolve().relative_to(package.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in files}
    results, paired = compare(risky, rf, previous)
    design = {k: v for k, v in previous["design"].items() if k != "illustrative_wasserstein_radius"}
    design.update(
        first_decision=str(DECISIONS[0].to_period("M")), last_decision=str(DECISIONS[-1].to_period("M")),
        cash_target=0., execution="At the next close using drifted holdings. A decision through t "
        "first earns the return in t+2. A skipped order leaves holdings to drift.",
        costs="The cost-aware policy estimates costs at the decision close. Performance includes "
        "actual execution costs between portfolios, including entry, excluding internal trading.",
    )
    report = {
        "source": previous["source"], "scope": previous["scope"], "design": design,
        "archive_sha256": hashes, "file_sha256": checksums,
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "results": results, "paired_es": paired,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
