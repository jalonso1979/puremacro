"""Check the calibrated Galí measurement against a closed-form likelihood on GDPC1.

Use the original Dynare 7.2 examples folder. The input hash pins the coefficients
used in the independent derivation below. This exercise fits no prior or DSGE
parameter. The linear trend is estimated on the full historical window.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import puremacro as pm
from puremacro.datasets import load_macro_quarterly
from puremacro.datasets.loaders import _resolve


def evaluate(examples: Path) -> dict:
    source = examples / "estimation/gali_2015.mod"
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != "2ca3b3c80aa981608e4ee1161ce6c911948525fdcad1d78ca4042f4c9d17cde5":
        raise ValueError("Expected the unchanged Galí file from Dynare 7.2")

    file = _resolve("GDPC1.csv")
    panel = load_macro_quarterly().real_gdp.loc["1985Q1":"2019Q4"]
    raw = pd.read_csv(file, index_col="observation_date", parse_dates=True)
    raw.index = raw.index.to_period("Q")
    dates = pd.period_range("1985Q1", "2019Q4", freq="Q")
    assert panel.index.equals(dates)
    np.testing.assert_array_equal(panel, raw.loc[dates, "GDPC1"])
    log_gdp = np.log(panel)
    t = np.arange(len(panel))
    gap = log_gdp - np.polyval(np.polyfit(t, log_gdp, 1), t)
    result = pm.dynare.observed(source, data=gap.to_frame("yhat"))
    if result.excluded_states != 1 or result.theory.moments is not None:
        raise ValueError("The unobserved price level should have a unit root")

    # Only the monetary policy innovation has positive variance. For y=b*nu
    # the NKPC implies pi/y=kappa/(1-beta*rho). Substitute this ratio in
    # the IS curve and the Taylor rule to obtain b and the exact AR(1) score.
    alpha, theta, beta, rho = .25, .75, .99, .5
    omega = (1-alpha)/(1-alpha+alpha*9)
    kappa = (1-theta)*(1-beta*theta)/theta * omega * (1+(5+alpha)/(1-alpha))
    coefficient = -1 / (1-rho + .125 + (1.5-rho)*kappa/(1-beta*rho))
    impact = .0025 * coefficient
    errors = gap.to_numpy().copy()
    errors[1:] -= rho * gap.to_numpy()[:-1]
    variances = np.full(len(panel), impact**2)
    variances[0] /= 1-rho**2
    expected = -.5 * (np.log(2*np.pi*variances) + errors**2/variances)
    np.testing.assert_allclose(result.innovations.yhat, errors, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.contributions, expected, atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.model_covariance, variances[0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(result.theory.irfs["yhat_eps_nu"], impact*rho**np.arange(40),
                               atol=1e-13, rtol=0)
    alias = pm.dynare.bind("sim_data", gap.to_frame("yhat"),
                           units={"yhat": "log real GDP minus full-window linear trend"})
    comparison = pm.dynare.observed_windows(source, data=alias, system_priors={"kappa": (.03, .02)})
    if comparison.windows.line.tolist() != [163, 175] or comparison.windows.nobs.tolist() != [1, 100]:
        raise AssertionError("Unexpected sample positions")
    for window, nobs in zip(comparison.contributions, (1, 100)):
        assert window.index.equals(dates[:nobs])
        np.testing.assert_allclose(window, expected[:nobs], rtol=0, atol=1e-9)
    restriction = comparison.restrictions.loc["kappa"]
    np.testing.assert_allclose(restriction.value, kappa, rtol=0, atol=1e-14)
    np.testing.assert_allclose(restriction.log_density, norm.logpdf(kappa, .03, .02), rtol=0, atol=1e-12)
    return dict(
        binding=comparison.binding, declared_windows=[
            dict(line=int(row.line), first=str(row.first), last=str(row.last), nobs=int(row.nobs),
                 loglik=float(row.loglik)) for row in comparison.windows.itertuples()],
        kappa=kappa, separate_prior_factor=float(restriction.log_density),
        puremacro=pm.__version__, source_sha256=digest, GDPC1_sha256=sha256(file.read_bytes()).hexdigest(),
        first=str(dates[0]), last=str(dates[-1]), observations=len(panel),
        measurement="Log real US GDP minus a full-window linear trend, an illustrative proxy for yhat",
        interpretation="In-sample fixed calibration. No real-time forecasts or posterior estimates.",
        sample_sd=float(gap.std()), model_sd=float(np.sqrt(variances[0])),
        loglik=result.loglik, analytic_loglik=float(expected.sum()),
        max_abs_contribution_error=float(np.max(np.abs(result.contributions.to_numpy() - expected))),
        max_abs_innovation_error=float(np.max(np.abs(result.innovations.yhat.to_numpy() - errors))),
        excluded_states=result.excluded_states,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(args.examples), indent=2, allow_nan=False) + "\n")
