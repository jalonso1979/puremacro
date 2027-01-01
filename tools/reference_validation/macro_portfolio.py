"""Offline macro exposure and tail-risk comparison for 25 US research portfolios.

Run from the source root with
    python -m tools.reference_validation.macro_portfolio --output /tmp/macro.json

The French archives must match portfolio_selection.json. Use the local cache
or supply --portfolios-zip and --factors-zip. Only summary results are emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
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
from scipy.optimize import linprog

import puremacro
from puremacro import asset_pricing as ap
from puremacro.fetch import kenfrench_factors as french
from puremacro.hfi import usmpd_events
from tools.reference_validation import portfolio_selection as reference


PACKAGE = Path(puremacro.__file__).resolve().parent
CPI = PACKAGE / "datasets/data/CPIAUCSL.csv"
EVENTS = PACKAGE / "hfi/_observed/usmpd.csv"
BASELINE = Path(reference.__file__).with_suffix(".json")
MONTHS = pd.period_range("1995-01", "2025-12", freq="M")
FREEZE = "2027-01-01"
UNITS = {"rate": "pp", "inflation": "pp"}
LAGS, QUANTILE = 3, .90
ALPHA, CAP = reference.ALPHA, reference.CAP


def panel(raw):
    portfolios, _ = reference.panel(raw)
    events = usmpd_events("combined")
    months = events.index.to_period("M")
    if MONTHS[0] < months.min() or MONTHS[-1] > months.max():
        raise ValueError("The event calendar must cover the requested study")
    rate = events.surprise_pp.groupby(months).sum().reindex(MONTHS, fill_value=0.)

    cpi = pd.read_csv(CPI, index_col="observation_date", parse_dates=True).CPIAUCSL
    cpi.index = cpi.index.to_period("M")
    # A full calendar keeps a missing CPI level from producing two-month
    # growth or shifting later observations into earlier months.
    cpi = cpi.reindex(pd.period_range(MONTHS[0] - 14, MONTHS[-1] - 1, freq="M"))
    growth = 100 * (cpi / cpi.shift(1) - 1)
    proxy = growth - growth.shift(1).rolling(12, min_periods=12).mean()
    proxy.index = proxy.index + 1
    factors = pd.DataFrame({"rate": rate, "inflation": proxy.reindex(MONTHS)})
    missing = factors.index[factors.inflation.isna()]
    complete = factors.drop(index=missing)
    if not complete.index.equals(pd.period_range(complete.index[0], complete.index[-1], freq="M")):
        raise ValueError("Interior gaps would change the spacing of HAC lags")
    used = events[months.isin(complete.index)]
    sample = {
        "requested_first": str(MONTHS[0]), "requested_last": str(MONTHS[-1]),
        "first": str(complete.index[0]), "last": str(complete.index[-1]), "n_months": len(complete),
        "missing_cpi_levels": list(map(str, cpi.index[cpi.isna()])),
        "excluded_return_months": list(map(str, missing)),
        "exclusion": "A missing CPI level breaks both the current and the next growth calculation. "
                     "The return-month proxy uses lagged growth and its previous 12-month mean. "
                     "No level or growth is filled.",
        "combined_events": len(used), "unscheduled_events": int(used.unscheduled.sum()),
        "no_event_months": int(len(complete) - used.index.to_period("M").nunique()),
        "event_vintage": events.attrs["source"]["vintage"],
    }
    complete.index = complete.index.to_timestamp("M")
    return portfolios.loc[complete.index], complete, sample


def audit_exposures(fit, returns, factors):
    """Independently solve OLS and calculate a dense Bartlett covariance."""
    pd.testing.assert_frame_equal(fit.shocks, factors, check_freq=False, check_exact=True)
    n = len(returns)
    x = np.column_stack((np.ones(n), factors))
    y = returns.to_numpy()
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ coefficients
    r2 = 1 - (residuals**2).sum(axis=0) / ((y - y.mean(axis=0))**2).sum(axis=0)
    distances = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    kernel = np.maximum(0., 1 - distances / (LAGS + 1))
    bread = x @ np.linalg.inv(x.T @ x)
    influence = (bread[:, 1:, None] * residuals[:, None, :]).reshape(n, -1)
    se = np.sqrt((influence * (kernel @ influence)).sum(axis=0)).reshape(2, -1).T
    errors = {}
    for name, actual, expected in (
        ("loadings", fit.loadings.loc[returns.columns, factors.columns], coefficients[1:].T),
        ("standard_errors", fit.standard_errors.loc[returns.columns, factors.columns], se),
        ("intercepts", fit.intercept.loc[returns.columns], coefficients[0]),
        ("residuals", fit.residuals.loc[returns.index, returns.columns], residuals),
        ("r_squared", fit.r_squared.loc[returns.columns], r2),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-11)
        errors[name] = float(np.abs(actual.to_numpy() - expected).max())
    return errors


def dual_loss(returns):
    """Maximize the minimum capped allocation loss under admissible tail masses.

    For a vector of scenario masses q bounded by 1/(alpha*T), asset losses
    are -R' q. The capped simplex dual has threshold b and nonnegative excess
    variables z with b - z <= -R' q, maximizing b - cap*sum(z).
    """
    t, n = returns.shape
    solution = linprog(
        np.r_[np.zeros(t), -1., np.full(n, CAP)],
        A_ub=np.column_stack((returns.T, np.ones(n), -np.eye(n))), b_ub=np.zeros(n),
        A_eq=np.r_[np.ones(t), np.zeros(n + 1)][None, :], b_eq=[1.],
        bounds=[(0., 1 / (ALPHA * t))] * t + [(None, None)] + [(0., None)] * n,
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return -float(solution.fun)


def compare(fit, returns, factors):
    quantiles = factors.quantile(QUANTILE)
    historical = fit.scenarios()
    stressed = fit.scenarios(quantiles, units=UNITS)
    # Replace one factor at a time, leaving the other at its realized value.
    # Row i always uses residual vector i, including the cross-asset covariance.
    scenarios = {"historical": returns}
    for name in UNITS:
        change = np.outer(quantiles[name] - factors[name], fit.loadings.loc[returns.columns, name])
        scenarios[name + "_only"] = returns + change
    # Check the common stress via intercept, new factor contributions and the
    # original joint residuals, independently of the return-change identity.
    scenarios["joint"] = fit.residuals + fit.intercept + fit.loadings @ quantiles
    portfolios = {"equal_weight": ap.equal_weight(returns.columns)}
    checks = {}
    for name, distribution in (("historical", historical), ("joint", stressed)):
        expected = scenarios[name]
        pd.testing.assert_frame_equal(distribution.returns, expected, check_freq=False, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(distribution.probabilities, np.full(len(expected), 1 / len(expected)),
                                   atol=1e-14, rtol=0.)
        result = distribution.optimize(alpha=ALPHA, max_weight=CAP)
        w = result.as_series()
        pd.testing.assert_index_equal(w.index, expected.columns)
        if w.min() < 0. or w.max() > CAP + 1e-10 or abs(w.sum() - 1.) > 1e-10:
            raise AssertionError("Portfolio failed its budget or cap")
        es = reference.realized_es((expected @ w).to_numpy())
        dual = dual_loss(expected.to_numpy())
        np.testing.assert_allclose([result.expected_shortfall, dual], es, rtol=0., atol=1e-8)
        checks[name] = {
            "max_abs_return_error": float(np.abs(distribution.returns - expected).to_numpy().max()),
            "dual_loss": dual, "absolute_dual_gap": abs(es - dual),
        }
        portfolios[name] = w

    results = {}
    for name, w in portfolios.items():
        risk = {}
        for setting, scenario in scenarios.items():
            net = (scenario @ w).to_numpy()
            risk[setting] = dict(monthly_mean=float(net.mean()), monthly_es_10pct=reference.realized_es(net))
        results[name] = {"weights": w.to_dict(), "factor_loadings": (w @ fit.loadings).to_dict(),
                         "risk_by_scenario": risk}
    trades = portfolios["joint"] - portfolios["historical"]
    risk = {name: item["risk_by_scenario"] for name, item in results.items()}
    return {
        "joint_stress_pp": quantiles.to_dict(), "portfolios": results,
        "historical_to_joint": {
            "purchases": float(trades.clip(lower=0).sum()),
            "sales": float(-trades.clip(upper=0).sum()),
            "gross_turnover": float(trades.abs().sum()),
            "monthly_es_change_bps": {
                setting: 10_000 * (risk["joint"][setting]["monthly_es_10pct"]
                                   - risk["historical"][setting]["monthly_es_10pct"])
                for setting in scenarios
            },
        },
        "independent_scenario_checks": checks,
    }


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
        raise ValueError("The archive vintage must match portfolio_selection.json")
    files = [Path(__file__), Path(reference.__file__), BASELINE, Path(french.__file__),
             CPI, EVENTS, EVENTS.with_name("usmpd_sources.json"), PACKAGE / "hfi/usmpd.py",
             Path(inspect.getfile(ap.fit_macro_exposures)), PACKAGE / "inference/hac.py",
             PACKAGE / "_linalg.py", PACKAGE / "_tail_risk.py",
             PACKAGE / "asset_pricing/tail_risk.py", PACKAGE / "asset_pricing/allocation.py"]
    checksums = {str(p.resolve().relative_to(PACKAGE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in files}
    returns, factors, sample = panel(raw)
    available = pd.Series(pd.Timestamp(FREEZE), index=returns.index)
    fit = ap.fit_macro_exposures(returns, factors, available_at=available, as_of=FREEZE,
                                 units=UNITS, hac_lags=LAGS)
    checks = audit_exposures(fit, returns, factors)
    exposure = pd.DataFrame({
        "intercept": fit.intercept, "r_squared": fit.r_squared,
        "residual_rmse": np.sqrt((fit.residuals**2).mean(axis=0)),
        **{f"{key}_loading": fit.loadings[key] for key in UNITS},
        **{f"{key}_hac_se": fit.standard_errors[key] for key in UNITS},
    })
    report = {
        "source": "25 value-weighted US French size/BM portfolios, SF Fed USMPD, FRED CPIAUCSL",
        "scope": "In-sample associations on revised data. No causal identification, real-time "
                 "availability or forecasting claim. Academic portfolios omit internal trading.",
        "archive_sha256": hashes, "file_sha256": checksums,
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "sample": sample,
        "design": {
            "as_of": FREEZE, "available_at": "Every row uses the joint study freeze. Original "
                                             "release dates are unavailable in this design.",
            "returns": "Monthly simple decimal portfolio returns, no RF subtraction",
            "rate": "Sum of combined-event surprise_pp on the one-year yield scale. "
                    "Include unscheduled events and assign zero to months without events.",
            "inflation": "Revised seasonally adjusted monthly CPI growth in percentage points "
                         "for month t-1 less its mean over t-13 through t-2. Unannualized proxy "
                         "for month t, without a survey forecast or release-vintage data.",
            "factor_units": UNITS, "hac_lags": LAGS, "tail_probability": ALPHA,
            "weight_cap": CAP, "stress_quantile": QUANTILE,
            "stress": "Replace the specified factor or both with their separate sample quantiles. "
                      "Assume the same dated residual vectors apply to the changed factors with "
                      "uniform row probabilities. "
                      "The joint setting is judgmental, with no assigned probability of occurrence.",
            "turnover": "Purchases plus sales between two optimized targets at common prices. "
                        "Risk excludes transaction costs.",
        },
        "r_squared_summary": {"minimum": float(fit.r_squared.min()), "median": float(fit.r_squared.median()),
                              "maximum": float(fit.r_squared.max())},
        "exposures": exposure.to_dict(orient="index"),
        "independent_ols_hac_max_abs_error": checks,
        **compare(fit, returns, factors),
    }
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(summary, encoding="utf-8")
    else:
        print(summary, end="")


if __name__ == "__main__":
    main()
