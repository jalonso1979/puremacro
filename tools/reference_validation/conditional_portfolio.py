"""Offline chronological test of shrinkage toward equal-weight portfolios.

Run from the source root with
    python -m tools.reference_validation.conditional_portfolio --output /tmp/comparison.json

Use the local cache or supply --portfolios-zip and --factors-zip. The archives
must match portfolio_selection.json. No downloads or return series exports.
Earlier studies already used 2016 to 2025. This is a retrospective holdout for
the fixed rules below, with sequential updating as completed outcomes arrive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import ceil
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
from puremacro.fetch import kenfrench_factors as french
from tools.reference_validation import portfolio_selection as reference
from tools.reference_validation.portfolio_selection import ALPHA, CAP, COST_BPS, LAG, SCORE, STEP, WINDOW


# Lock the rule, split and fee grid before looking at conditional performance.
SPLIT = pd.Period("2016-01", "M")
SAMPLES = {"earlier": SCORE[SCORE < SPLIT], "holdout": SCORE[SCORE >= SPLIT]}
FEES = (0., COST_BPS, 50.)
VALIDATION, STATE_WINDOW, BANDWIDTH = 40, 12, 1.
BLOCK, DRAWS, SEED = 12, 4999, 1234
EQUAL, GMV, HALF = "equal_weight", "ledoit_wolf_min_variance", "fixed_half"
UNCONDITIONAL, CONDITIONAL = "unconditional_shrinkage", "conditional_shrinkage"
METHODS = (EQUAL, GMV, HALF, UNCONDITIONAL, CONDITIONAL)
DECISIONS = SCORE[::STEP] - LAG
# An old target dated d has earned a full quarter only after d + lag + 2.
# The previous quarter is still incomplete at the next quarterly decision.
MATURITY = ceil((LAG + STEP - 1) / STEP)
FIRST = DECISIONS[0] - STEP * (VALIDATION + MATURITY - 1)
BASELINE = Path(reference.__file__).with_suffix(".json")


def extended_panel(raw, risky):
    """Supply 40 matured quarterly observations before the first scored order."""
    dates = pd.period_range(FIRST - WINDOW + 1, SCORE[-1], freq="M")
    frame = french._parse(raw["25_size_bm"], "M", value_weighted=True).reindex(dates.to_timestamp())
    frame.index = dates.to_timestamp("M")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Incomplete warm-up for a fixed investment universe")
    pd.testing.assert_frame_equal(frame.loc[risky.index], risky, check_exact=True)
    return frame


def audit_fit(fit, date, known, compounded):
    """Rebuild holding returns and check the optimum via a covariance matrix."""
    end = date.to_period("M") - MATURITY * STEP + LAG + STEP - 1
    ends = pd.period_range(end - STEP * (VALIDATION - 1), end, freq="M")[::STEP]
    origins = (ends - (LAG + STEP - 1)).to_timestamp("M")
    audit = fit.validation
    if (fit.n_obs != VALIDATION or fit.last_outcome.to_period("M") != end
            or not audit.index.equals(origins)
            or not pd.DatetimeIndex(audit.outcome_date).equals(ends.to_timestamp("M"))):
        raise AssertionError("Invalid number or dates of completed training quarters")
    holdings = compounded.loc[ends.to_timestamp("M")].to_numpy()
    equal = holdings.mean(axis=1)
    candidate = (known.loc[origins].to_numpy() * holdings).sum(axis=1)
    np.testing.assert_allclose(audit.candidate_return, candidate, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(audit.equal_weight_return, equal, atol=1e-12, rtol=0.)
    cov = np.cov([candidate, equal], aweights=audit.kernel_weight, ddof=0)
    # Right derivative of variance at zero weight in 1/N. A positive value
    # favors the pure GMV endpoint in this convex two-portfolio problem.
    slope = 2 * (cov[0, 1] - cov[0, 0])
    unconstrained = None
    if not 0 <= fit.shrinkage <= 1:
        raise AssertionError("Nonconvex combination of candidate and equal weights")
    if not fit.degenerate:
        spread = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        unconstrained = float(-slope / (2 * spread))
        np.testing.assert_allclose(fit.shrinkage, np.clip(unconstrained, 0., 1.), atol=1e-10)
    return slope, unconstrained


def build_targets(history):
    """Fit each dated GMV portfolio once. Slice both inputs at every decision."""
    equal = ap.equal_weight(history.columns)
    errors, diagnostics = [], []
    dates = DECISIONS.to_timestamp("M")
    targets = {key: pd.DataFrame(np.nan, index=dates, columns=history.columns) for key in METHODS}
    targets[EQUAL].iloc[:] = equal.to_numpy()
    # Record failures, never substitute equal weights or silently drop an order.
    cached = pd.DataFrame(np.nan, index=history.index, columns=history.columns)
    for date in history.index[WINDOW - 1::STEP]:
        if date > dates[-1]:
            break
        train = history.loc[:date].tail(WINDOW).copy()
        try:
            cached.loc[date] = reference.minimum_variance(train)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            errors.append(dict(method=GMV, decision=date.date().isoformat(), error=str(exc)))
    targets[GMV] = cached.loc[dates].copy()
    targets[HALF] = .5 * targets[EQUAL] + .5 * targets[GMV]
    # Independent trailing-quarter returns used only by the audit.
    compounded = 1 + history
    for shift in range(1, STEP):
        compounded *= 1 + history.shift(shift)
    compounded -= 1
    for date in dates:
        past = history.loc[:date]
        known = cached.loc[:date]
        for method, bandwidth in ((UNCONDITIONAL, None), (CONDITIONAL, BANDWIDTH)):
            try:
                fit = ap.conditional_shrinkage(
                    past, known, execution_lag=LAG, horizon=STEP, state_window=STATE_WINDOW,
                    validation_window=VALIDATION, min_observations=VALIDATION, bandwidth=bandwidth,
                )
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                errors.append(dict(method=method, decision=date.date().isoformat(), error=str(exc)))
                continue
            slope, optimum = audit_fit(fit, date, known, compounded.loc[:date])
            weight = fit.shrinkage
            target = fit.as_series()
            np.testing.assert_allclose(target, weight * equal + (1 - weight) * known.loc[date],
                                       rtol=0., atol=1e-12)
            targets[method].loc[date] = target
            diagnostics.append(dict(method=method, decision=date, shrinkage=weight, slope=slope,
                                    unconstrained=optimum,
                                    effective_n=fit.effective_n, degenerate=fit.degenerate))
    for name, frame in targets.items():
        missing = frame.isna().any(axis=1)
        if missing.any():
            errors.append(dict(method=name, error="Incomplete targets", missing=int(missing.sum())))
        if (frame.min().min() < 0 or frame.max().max() > CAP + 1e-10 or
                not np.allclose(frame.loc[~missing].sum(axis=1), 1., atol=1e-10, rtol=0.)):
            raise AssertionError(f"Invalid target budget or weight cap for {name}")
    return targets, pd.DataFrame(diagnostics), errors


def summarize(ledger):
    net = ledger.net_return.to_numpy()
    wealth = np.r_[1., (1 + net).cumprod()]
    return dict(
        net_cagr=float(wealth[-1] ** (12 / len(net)) - 1),
        net_annual_variance=float(12 * net.var(ddof=1)),
        net_monthly_es_10pct=reference.realized_es(net),
        net_max_drawdown=float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
        annual_gross_turnover=float(12 * ledger.turnover.mean()),
        annual_trading_cost_bps=float(12 * 10_000 * ledger.cost.mean()),
    )


def paired_intervals(net):
    """Resample calendar blocks jointly and recalculate each strategy's tail."""
    n, m = net.shape
    a = net.to_numpy()
    ix = net.columns.get_loc(CONDITIONAL)
    mass = ALPHA * n
    weights = np.clip(mass - np.arange(n), 0., 1.) / mass
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, size=(DRAWS, (n + BLOCK - 1) // BLOCK))
    draws = np.empty((DRAWS, m, 3))
    for i in range(0, DRAWS, 64):
        batch = starts[i:i + 64]
        positions = ((batch[:, :, None] + np.arange(BLOCK)) % n).reshape(len(batch), -1)[:, :n]
        sample = a[positions]
        draws[i:i + len(batch), :, 0] = 12 * sample.var(axis=1, ddof=1)
        draws[i:i + len(batch), :, 1] = -np.einsum("btn,t->bn", np.sort(sample, axis=1), weights)
        draws[i:i + len(batch), :, 2] = np.expm1(12 * np.log1p(sample).mean(axis=1))
    delta = draws[:, ix:ix+1] - draws
    lower, upper = np.quantile(delta, [.025, .975], axis=0)
    metrics = ("net_annual_variance", "net_monthly_es_10pct", "net_cagr")
    results = {}
    for j, name in enumerate(net.columns):
        if name == CONDITIONAL:
            continue
        results[name] = {key: {"lower": float(lower[j, k]), "upper": float(upper[j, k])}
                         for k, key in enumerate(metrics)}
    return results


def fit_statistics(fits):
    """Count both endpoints without classifying a small positive share as zero."""
    valid = fits.unconstrained.dropna()
    return dict(
        mean_equal_weight_share=float(fits.shrinkage.mean()),
        zero_equal_weight_share_count=int((fits.shrinkage == 0).sum()),
        full_equal_weight_share_count=int((fits.shrinkage == 1).sum()),
        minimum_variance_slope_at_zero_share=float(fits.slope.min()),
        minimum_unconstrained_share=float(valid.min()) if len(valid) else None,
        maximum_unconstrained_share=float(valid.max()) if len(valid) else None,
        mean_effective_quarters=float(fits.effective_n.mean()),
        minimum_effective_quarters=float(fits.effective_n.min()),
        degenerate_fits=int(fits.degenerate.sum()),
    )


def score(risky, rf, targets, diagnostics, baseline):
    results, recipes = {}, {}
    for fee in FEES:
        # Execute the same decisions at each fee. No reset or free trade at
        # the split, and no re-estimation in response to alternative fees.
        runs = {}
        for name, target in targets.items():
            run = ap.backtest_portfolio(
                risky, target.reindex(risky.index[:-LAG]), execution_lag=LAG,
                cost_bps=fee, cash_returns=rf,
            )
            if fee == COST_BPS and name in (EQUAL, GMV):
                if run.input_sha256 != baseline["results"][name]["backtest_input_sha256"]:
                    raise AssertionError(f"Changed baseline inputs for {name}")
            if run.ledger.accounting_residual.max() > 1e-12 * run.ledger.wealth.max():
                raise AssertionError(f"Accounting error for {name}")
            runs[name] = run
        recipes[f"{fee:g}"] = {key: r.input_sha256 for key, r in runs.items()}
        for split, months in SAMPLES.items():
            ledgers = {k: r.ledger.loc[months.to_timestamp("M")] for k, r in runs.items()}
            record = results.setdefault(split, dict(first=str(months[0]), last=str(months[-1]),
                                                     months=len(months), decisions=len(months[::STEP]),
                                                     results_by_fee_bps={}))
            values = {key: summarize(ledger) for key, ledger in ledgers.items()}
            record["results_by_fee_bps"][f"{fee:g}"] = values
            if fee == COST_BPS:
                net = pd.DataFrame({k: v.net_return for k, v in ledgers.items()})
                intervals = paired_intervals(net)
                for name, metrics in intervals.items():
                    for key, item in metrics.items():
                        item["difference"] = values[CONDITIONAL][key] - values[name][key]
                record["conditional_minus_benchmark"] = intervals
                stats = {}
                for method in (UNCONDITIONAL, CONDITIONAL):
                    fits = diagnostics[(diagnostics.method == method) & diagnostics.decision.isin(
                        (months[::STEP] - LAG).to_timestamp("M"))]
                    if len(fits) != len(months[::STEP]):
                        raise AssertionError("Training coverage incomplete")
                    stats[method] = fit_statistics(fits)
                record["fit_diagnostics"] = stats
    return results, recipes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolios-zip", type=Path)
    parser.add_argument("--factors-zip", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.portfolios_zip is None) != (args.factors_zip is None):
        parser.error("Supply both zip files or neither")
    raw = reference.archives(args.portfolios_zip, args.factors_zip)
    hashes = {french.DATASETS[k]: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if hashes != baseline["archive_sha256"]:
        raise ValueError("Require the archive vintage in portfolio_selection.json")
    risky, rf = reference.panel(raw)
    history = extended_panel(raw, risky)
    package = Path(puremacro.__file__).resolve().parent
    files = [Path(__file__), BASELINE, Path(reference.__file__), Path(french.__file__)]
    files += [package / "asset_pricing" / f"{n}.py" for n in ("backtest", "allocation", "shrinkage")]
    checksums = {str(p.resolve().relative_to(package.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in files}
    targets, fits, errors = build_targets(history)
    report = {
        "source": baseline["source"], "archive_sha256": hashes, "file_sha256": checksums,
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "scope": "Retrospective chronological holdout. Earlier comparisons already saw these years. "
                 "Revised research portfolios omit trading within each portfolio.",
        "design": {
            "methods": METHODS, "first_input": str(history.index[0].to_period("M")),
            "first_training_decision": str(FIRST), "first_scored_decision": str(DECISIONS[0]),
            "holdout_start": str(SPLIT), "final_month": str(SCORE[-1]),
            "execution_lag_months": LAG, "rebalance_months": STEP,
            "max_position": CAP, "ledoit_wolf_months": WINDOW, "fixed_equal_weight_share": .5,
            "validation_quarters": VALIDATION, "minimum_quarters": VALIDATION,
            "state": "Sample standard deviation of equal-weight monthly returns",
            "state_months": STATE_WINDOW, "gaussian_bandwidth_in_training_sd": BANDWIDTH,
            "unconditional_bandwidth": None, "primary_cost_bps": COST_BPS, "cost_grid_bps": FEES,
            "tail_probability": ALPHA,
            "fit_audit": "Rebuild both gross quarterly return series and their weighted covariance "
                         "matrix. Check the fitted share against the clipped unconstrained optimum. "
                         "The slope at zero measures the variance change per unit share shifted to 1/N.",
            "chronology": "Choose the equal-weight share by minimizing pre-cost quarterly variance "
                          "using only completed outcomes through each close. Rules are fixed across "
                          "both periods. Carry holdings across the split and keep updating the "
                          "training window. Purchases and sales pay the same fee, including entry.",
        },
        "paired_uncertainty": {
            "cost_bps": COST_BPS, "block_months": BLOCK, "draws": DRAWS, "seed": SEED,
            "confidence": .95, "method": "Pointwise percentiles from paired circular blocks of "
            "realized net returns. No refitting or model-selection adjustment. Few tail months and "
            "structural changes can make these intervals unreliable.",
        },
        "candidate_errors": errors,
    }
    if not errors:
        report["samples"], report["backtest_input_sha256"] = score(risky, rf, targets, fits, baseline)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if errors:
        raise SystemExit("Candidate failure recorded. Comparison withheld.")


if __name__ == "__main__":
    main()
