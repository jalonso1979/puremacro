"""Offline walk-forward comparison on Ken French's 25 US size/BM portfolios.

Run from the source root with
    python -m tools.reference_validation.portfolio_selection
or supply --portfolios-zip 25_Portfolios_5x5_CSV.zip and
--factors-zip F-F_Research_Data_Factors_CSV.zip from the French data library.
The default reads the local PureMacro cache without refreshing it. Only summary
statistics and checksums are emitted. Revisions can change historical returns.

These are academic portfolios. Costs model trading between portfolios only.
Retrospective results do not establish real-time availability or investability.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro
from puremacro import asset_pricing as ap
from puremacro._http_cache import cache_key, default_cache_dir
from puremacro.fetch import kenfrench_factors as french


SCORE = pd.period_range("1990-01", "2025-12", freq="M")
WINDOW, LAG, STEP = 120, 2, 3
ALPHA, CAP, RADIUS, COST_BPS = .10, .20, .001, 10.


def archives(portfolios: Path | None, factors: Path | None) -> dict[str, bytes]:
    if portfolios is not None and factors is not None:
        return {"25_size_bm": portfolios.read_bytes(), "ff3": factors.read_bytes()}
    # cache_read can bootstrap a schema or migrate files. Use a closed snapshot
    # for a strictly read-only, age-independent lookup of these two archives.
    db = default_cache_dir() / "cache.db"
    hint = "Supply --portfolios-zip and --factors-zip for an offline run."
    if not db.is_file() or any(Path(f"{db}-{s}").exists() for s in ("wal", "journal")):
        raise RuntimeError(f"Missing or active cache. {hint}")
    raw = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        for name in ("25_size_bm", "ff3"):
            url = french._BASE + french.DATASETS[name]
            row = conn.execute("SELECT body FROM http_cache WHERE key = ? AND url = ?",
                               (cache_key(url), url)).fetchone()
            if row is None:
                raise RuntimeError(f"{french.DATASETS[name]} absent from cache. {hint}")
            raw[name] = row[0]
    return raw


def panel(raw: dict[str, bytes]) -> tuple[pd.DataFrame, pd.Series]:
    risky = french._parse(raw["25_size_bm"], "M", value_weighted=True)
    rf = french._parse(raw["ff3"], "M", value_weighted=False)["RF"]
    # A November 1989 decision uses December 1979 through November 1989.
    # It trades at the December close and first earns the January 1990 return.
    months = pd.period_range(SCORE[0] - (WINDOW + LAG - 1), SCORE[-1], freq="M")
    dates = months.to_timestamp()
    risky, rf = risky.reindex(dates), rf.reindex(dates)
    if (risky.shape[1] != 25 or not np.isfinite(risky.to_numpy()).all()
            or not np.isfinite(rf.to_numpy()).all()):
        raise ValueError("Need all 25 portfolios and RF for each month of the fixed sample")
    # French labels months by their first day. The backtester dates each row
    # by the close of the interval whose return it contains.
    risky.index = rf.index = months.to_timestamp("M")
    return risky, rf


def minimum_variance(history: pd.DataFrame) -> pd.Series:
    covariance = ap.estimate_covariance(history, method="ledoit_wolf")
    return ap.optimize_portfolio(covariance, max_weight=CAP).as_series()


def tail_weights(history: pd.DataFrame, radius: float) -> pd.Series:
    return ap.optimize_expected_shortfall(
        history, alpha=ALPHA, max_weight=CAP, wasserstein_radius=radius,
    ).as_series()


def realized_es(net: np.ndarray) -> float:
    """Mean loss over exactly the worst 10%, including a fractional last row."""
    losses = np.sort(-net)[::-1]
    mass = ALPHA * len(losses)
    weights = np.clip(mass - np.arange(len(losses)), 0., 1.)
    return float(losses @ weights / mass)


def evaluate(risky: pd.DataFrame, rf: pd.Series, policy) -> tuple[dict, pd.Series]:
    targets = ap.walk_forward_weights(
        risky.iloc[:-LAG], policy, min_history=WINDOW, window=WINDOW, rebalance_every=STEP,
    )
    decisions = targets.dropna(how="all")
    if not (decisions.index.to_period("M") + LAG).equals(SCORE[::STEP]):
        raise AssertionError("Unexpected decision schedule")
    if decisions.max().max() > CAP + 1e-10 or not np.allclose(
            decisions.sum(axis=1), 1., atol=1e-10, rtol=0):
        raise AssertionError("Target violated budget or cap")
    run = ap.backtest_portfolio(
        risky, targets, execution_lag=LAG, cash_returns=rf, cost_bps=COST_BPS,
    )
    ledger = run.ledger.loc[SCORE.to_timestamp("M")]
    if ledger.accounting_residual.max() > 1e-12 * run.ledger.wealth.max():
        raise AssertionError("Backtest accounting residual exceeded tolerance")
    net = ledger.net_return.to_numpy()
    # Rebase immediately before the first trade, keeping the entry charge and
    # excluding the returns on cash over the training period.
    wealth = np.r_[1., np.cumprod(1. + net)]
    return {
        "months": len(net),
        "decisions": len(decisions),
        "net_cagr": float(wealth[-1] ** (12 / len(net)) - 1),
        "net_max_drawdown": float(np.max(1. - wealth / np.maximum.accumulate(wealth))),
        "net_monthly_es_10pct": realized_es(net),
        "annual_gross_turnover": float(12 * ledger.turnover.mean()),
        "annual_trading_cost_bps": float(12 * 10_000 * ledger.cost.mean()),
        "backtest_input_sha256": run.input_sha256,
    }, ledger.net_return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolios-zip", type=Path)
    parser.add_argument("--factors-zip", type=Path)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Write summary JSON here instead of stdout")
    args = parser.parse_args()
    if (args.portfolios_zip is None) != (args.factors_zip is None):
        parser.error("Provide both zip files or neither")
    raw = archives(args.portfolios_zip, args.factors_zip)
    risky, rf = panel(raw)
    policies = {
        "equal_weight": lambda h: ap.equal_weight(h.columns),
        "ledoit_wolf_min_variance": minimum_variance,
    }
    if not args.baselines_only:
        policies.update({
            "nominal_es": lambda h: tail_weights(h, 0.),
            "wasserstein_es": lambda h: tail_weights(h, RADIUS),
        })
    runs = {key: evaluate(risky, rf, policy) for key, policy in policies.items()}
    net = pd.DataFrame({key: returns for key, (_, returns) in runs.items()})
    benchmark = "ledoit_wolf_min_variance"
    resampling = dict(block_length=12, n_boot=4999, confidence=.95, seed=1234)
    comparison = ap.compare_expected_shortfall(
        net.drop(columns=benchmark), net[benchmark], alpha=ALPHA, **resampling)
    for name, (metrics, _) in runs.items():
        independent = metrics["net_monthly_es_10pct"]
        if abs(ap.expected_shortfall(net[name], ALPHA, method="fractional") - independent) > 1e-12:
            raise AssertionError("Realized tail loss does not match the sorted reference")
    package = Path(puremacro.__file__).resolve().parent
    implementation = ["_tail_risk.py", "asset_pricing/tail_risk.py", "asset_pricing/allocation.py",
                      "asset_pricing/backtest.py", "asset_pricing/risk.py", "fetch/kenfrench_factors.py"]
    report = {
        "source": "Kenneth French data library, monthly value-weighted US size/BM portfolios and FF3 RF",
        "scope": "Retrospective academic portfolios, no point-in-time availability guarantee",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "module_sha256": {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                          for name in implementation},
        "archive_sha256": {french.DATASETS[k]: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "design": {
            "history_start": str(risky.index[0].to_period("M")),
            "score_start": str(SCORE[0]), "score_end": str(SCORE[-1]),
            "rolling_months": WINDOW, "execution_lag_rows": LAG, "rebalance_months": STEP,
            "max_target_weight": CAP, "cost_bps_per_purchase_or_sale": COST_BPS,
            "tail_probability": ALPHA, "illustrative_wasserstein_radius": RADIUS,
            "turnover": "Purchases plus sales divided by pretrade wealth, including entry",
        },
        "results": {key: metrics for key, (metrics, _) in runs.items()},
        "paired_es": {"benchmark": benchmark, **resampling,
                      "pointwise_percentiles": comparison.to_dict(orient="index")},
    }
    summary = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(summary + "\n", encoding="utf-8")
    else:
        print(summary)


if __name__ == "__main__":
    main()
