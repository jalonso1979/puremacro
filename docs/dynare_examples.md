> 🇬🇧 English · 🇪🇸 [Español](es/dynare_examples.md)

# Running original Dynare files

[Download the notebook](tutorials/dynare_examples.ipynb) · [Migration guide](dynare_migration.md)

**PureMacro 7.5.0.** Install the package in a local Python environment. Download and unpack the [Dynare 7.2 source archive](https://www.dynare.org/release/source/dynare-7.2.tar.xz) beside this notebook. The examples below read the original files. Running them in PureMacro requires Python only.

## What did the model request?

Two files with identical equations can ask different questions. One can ask for a policy response while another can request an artificial sample for estimation. First inspect the program, including active macro branches and required inputs.

```python
from pathlib import Path
import numpy as np
import puremacro as pm

examples = Path("dynare-7.2/examples")
source = examples / "estimation" / "schorfheide_2000.mod"
check = pm.dynare.inspect(source)
assert "DATA_REQUIRED" in check.compatibility()["findings"]
ready = pm.dynare.inspect(source, data=source.parent)
assert ready.exit_code == 0, ready.suggestions()
print(ready.declarations, ready.source_hashes.keys())
```

The first check asks for permission to read a data file. The second reads a historical table from `schorfheide_2000_data.m`. PureMacro reads one finite numeric matrix, named column selections, scalar scaling, elementwise ratios and the functions `diff` and `log`. It checks the entire file and rejects other statements. A caller-supplied DataFrame takes precedence. Keep the inputs together and pass the smallest directory containing the declared files.

The [Schorfheide replication](https://doi.org/10.15456/jae.2022314.0708799949) starts with 193 quarterly levels. Log differences of the deflator and real GDP per person produce 192 observations, 1950Q1 through 1997Q4. The data reader does not infer a calendar from comments. Use `pm.dynare(source, data=source.parent).estimation` to run the original estimation, including its 20,000 posterior draws. This can take several minutes. A beta density diverges at its boundary. The optimum is local and the library withholds Laplace evidence. Inspect the chains before quoting posterior summaries.

## How do I avoid generating observations?

The next example is a theoretical exercise. It preserves the file's request for 500 periods in the result, and calculates analytical moments and eight response dates.

The theoretical path is \(x_h=0.02(0.7)^h\), conditional on the single shock at \(h=0\).

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as scratch:
    path = Path(scratch) / "prices.mod"
    path.write_text("""
    var x;
    varexo u;
    model(linear);
      x = 0.7*x(-1) + u;
    end;
    shocks;
      var u; stderr 0.02;
    end;
    stoch_simul(order=1, irf=8, periods=500) x;
    """)
    theory = pm.dynare.theoretical(path)
    print(theory.route, theory.omissions)
    np.testing.assert_allclose(theory.irfs["x_u"], 0.02 * 0.7**np.arange(8))
    assert theory.requested_periods == 500
```

The same route works on the original Galí file. Its later commands would save and fit a generated sample and invoke host plotting functions. PureMacro explicitly omits that part. The model has a nominal unit root. A finite response to a monetary shock does not imply stationary price levels.

```python
gali = pm.dynare.theoretical(examples / "estimation" / "gali_2015.mod")
print(gali.omissions)
print(gali.irfs["yhat_eps_nu"].head())
assert len(gali.irfs["yhat_eps_nu"]) == 40
```

`pm.dynare(path)` attempts ordered execution. `pm.dynare.theoretical(path)` is an explicit request for a partial study. For an ordinary `stoch_simul` program, it uses the declared order at a fixed calibration (first order for `model(linear)`), respects the variable list and computes 40 response dates if the file requests zero. The CLI equivalent is `puremacro-dynare execute model.mod --theoretical --outdir results`. Inspect `command_summary.json` before using the CSV files.

## How well does this calibration describe observed output?

Galí's `yhat` is a model deviation from steady state. As an illustrative proxy, subtract a fitted linear trend from log U.S. real GDP (the bundled FRED series GDPC1). The choice of trend matters. This calculation uses a full-sample trend, so it cannot evaluate real-time forecasts.

```python
from puremacro.datasets import load_macro_quarterly

gdp = np.log(load_macro_quarterly().real_gdp.loc["1985Q1":"2019Q4"])
t = np.arange(len(gdp))
gap = (gdp - np.polyval(np.polyfit(t, gdp, 1), t)).to_frame("yhat")
score = pm.dynare.observed(examples / "estimation/gali_2015.mod", data=gap)
assert len(score.contributions) == len(gap) == 140
assert score.excluded_states == 1
print(score.sample_covariance, score.model_covariance)
print(score.loglik, score.innovations.abs().nlargest(3, "yhat"))
```

The standard deviation of the proxy is about 3.89% in log units. The calibrated model implies only 0.30%. Only the policy innovation has positive variance in this file. The discrepancy is a reason to revisit the measurement equation, active shocks and sample before estimating. This exercise gives no estimate of a structural parameter.

Supply one column per measured endogenous variable, in model units and at equally spaced dates. All finite rows enter a first-order Gaussian score at the calibration. `periods` and `drop` refer to generated observations and do not trim your data. A nonstationary state can be removed only if it has no effect on any measurement. The routine refuses a price-level observation here, as well as singular forecast covariance. In a terminal, run `puremacro-dynare execute model.mod --observed --data observations.csv --outdir results` with dates in the first column. Inspect the individual contributions in `loglik.csv`. The later Galí system priors and estimation commands remain outside this calculation.

**Check the score independently.** Since only the monetary shock is active, the output deviation follows an AR(1) with persistence 0.5. The script `tools/reference_validation/check_dynare_observed.py` derives its innovation variance directly from the Phillips curve, the IS equation and the policy rule. It checks every quarterly score and the input GDP levels. From the checkout, run `PYTHONPATH=. python tools/reference_validation/check_dynare_observed.py dynare-7.2/examples --out observed.json`.

### Which observations would enter each estimation command?

Galí's file names a sample `sim_data`. Line 163 asks for one observation and line 175 asks for 100. Bind the same name to the measured GDP gap above. The observations must already use the model's units. The units field records the transformation you chose.

```python
bound = pm.dynare.bind("sim_data", gap, units={"yhat": "log GDP minus linear trend"})
program = examples / "estimation/gali_2015.mod"
study = pm.dynare.observed_windows(
    program, data=bound, system_priors={"kappa": (.03, .02)}
)
print(study.windows[["line", "first", "last", "scored", "loglik"]])
print(study.restrictions, study.binding, study.omissions)
assert study.windows.nobs.tolist() == [1, 100]
for scores, count in zip(study.contributions, (1, 100)):
    np.testing.assert_allclose(scores, score.contributions.iloc[:count])
assert np.isclose(study.restrictions.loc["kappa", "value"], .1716666666666667)
```

The first window ends in 1985Q1 and the second in 2009Q4. They overlap. Adding their log likelihoods would count 1985Q1 twice. Each window restarts the filter from the stationary distribution of the observed system. `first_obs` is a one-based position, `nobs` is a row count and `presample` conditions the filter without entering the sum. Sample options retain their most recent explicit values. Each command must declare the same `datafile`.

The Phillips curve slope `#kappa` combines several parameters. Its separate `log_density` is about −22.094 under a normal restriction with mean 0.03 and standard deviation 0.02. This measures the restriction at the calibration. The comparison omits diffuse initialization, host routines and posterior fitting. It stops if the calibration changes or an intervening command cannot be interpreted safely.

For the command line, save `gap.to_csv('gap.csv')` with quarterly dates in the first column. Read `windows.csv`, `loglik.csv`, `system_priors.csv` and `command_summary.json`.

```bash
puremacro-dynare execute dynare-7.2/examples/estimation/gali_2015.mod \
  --observed-windows sim_data --data gap.csv --units "yhat=log GDP minus linear trend" \
  --system-prior kappa=.03,.02 --outdir windows
```

## What changes at second order?

```python
file = examples / "stochastic_simulations/collard_2001_simulated_moments.mod"
second = pm.dynare.theoretical(file)
first = pm.dynare.theoretical(file, order=1)
assert second.requested_periods == 2000 and second.order == 2
assert second.requested_order == first.requested_order == 2
assert first.order == 1
print(second.moments.moments.loc[["y", "c", "k"]])
print(second.irfs["y_e"].iloc[0], first.irfs["y_e"].iloc[0])
```

The Collard example defaults to order two. The analytical mean incorporates the risk correction. Without `pruning` the covariance uses the first-order rule. The IRF subtracts the zero-shock path from the response to one innovation using the pruned rule. It is a deterministic comparison. The command's 2,000 generated dates and 200-date burn-in do not enter these moments. The corresponding CLI flags are `--theoretical` and optionally `--order 1`.

## Which checks matter?

| Question | Start here | Check before drawing a conclusion |
| --- | --- | --- |
| Does each plot match the table? | [Quarterly reports](dynare_reporting.md) | Impact date, shock order, pruned response convention |
| Do the fiscal responses identify persistence? | [Three matching studies](dynare_irf_studies.md) | Weights, units and possible exchange of parameter labels |
| How fast does investment adjust? | [Polynomial adjustment costs](dynare_pac.md) | Forecast weights and observed sample dates |
| Do inherited promises affect welfare? | [Ramsey commitment](dynare_commitment.md) | Initial multipliers, discounting and order |
| How does a fiscal shock propagate through households? | [Heterogeneous agents](dynare_heterogeneity.md) | Household residuals, market clearing and horizon sensitivity |

## Reproduce the compatibility check

In the 23-file Dynare 7.2 examples directory, with local inputs authorized, **16 programs completed in order**. Six requested generated observations and were excluded from replay. The PAC program requests a panel through 3005Q1. Its structural weights are available, while estimation requires real inputs for the declared dates. All seven have a separate structural solution. Two of them request household histories, two request Ramsey simulations, and the others are the Galí, Collard and PAC examples. None of those seven is counted as a complete program. The computed two-asset HANK example completed at its declared horizon, but its impact response is sensitive to that horizon. Read the [numerical warning](dynare_heterogeneity.md) before using the result.

From the 7.5.0 checkout run `python tools/reference_validation/audit_dynare_native.py dynare-7.2/examples --local-inputs --structural --out audit.json`. Only run this command on trusted files. The first flag allows declared files in each model directory. The second records a structural attempt separately for programs that request samples or lack PAC observations. Removing both flags gives the strict audit with no additional data. It forbids child processes. A completed study is evidence of execution. Numerical comparisons, statistical identification and stability need their own checks.

The supported subset does not include a general MATLAB interpreter. Preserve the original source directory when moving models and inspect every active branch separately.
