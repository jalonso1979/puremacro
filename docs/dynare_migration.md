> 🇬🇧 English · 🇪🇸 [Español](es/dynare_migration.md)

# Bring a research model from Dynare to Python

[Download the notebook](tutorials/dynare_migration.ipynb) · [Dynamic models](dynamic_models.md)

The examples use PureMacro 7.4.0. Start with an unchanged program, inspect the inputs, and test a number that has an independent economic interpretation. No external solver is required.

## 1. Check the project before solving

Keep your `.mod`, includes and scalar helpers in their original relative locations. Replace `source` with the path to your model when ready. The ordinary inspector reads syntax and optional data schemas. The OccBin reader also builds the regime equations and checks its calibration. Neither executes the numerical program.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import load_sw07_data

refs = files("puremacro.dsge").joinpath("_references")
source = refs.joinpath("price_signal.mod")
report = pm.dynare.inspect(source)
print(report.compatibility())
print(*report.suggestions(), sep="\n")
assert "DATA_REQUIRED" in report.compatibility()["findings"]
```

`exit_code` is 0 for a clear inspection, 1 for findings and 2 for incomplete inspection. A clear report says nothing about equilibrium existence or identification. Read `report.summary()` for the exact statements and `report.to_json()` for the machine-readable record. To inspect a macro branch, use the same `defines=` dictionary that you will pass to `pm.dynare`.

### Find commands after a host statement

A research file often mixes equations with MATLAB checks. Insert a matrix assignment and an assertion into a temporary copy of the inflation example. The matrix contains a row separator and the apostrophe transposes it. The inspector still finds the subsequent estimation request.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    mixed = Path(folder) / "study.mod"
    text = source.read_text(encoding="utf8")
    script = "row = [M_.params(1); M_.params(2)]';\nassert(row(1) > 0);\n"
    mixed.write_text(text.replace("estimation(", script + "estimation(", 1), encoding="utf8")
    inventory = pm.dynare.inspect(mixed)
    print(inventory.summary())
    assert inventory.compatibility()["status"] == "blocked"
    assert inventory.compatibility()["commands"] == ["estimation"]
    assert "HOST_SCRIPT" in inventory.compatibility()["findings"]
```

Check the source lines in the report. PureMacro leaves the host operations unevaluated and blocks execution, even when inspection reaches the end of the file. A balanced matrix, a quoted semicolon or an index such as `A(1:end)` stays inside the enclosing statement. Commands inside host control flow or a `verbatim` block also stay there. An ambiguous boundary or a malformed model equation can still stop inspection. Review what the script changes before moving those steps into Python. Continue below with the original file.

With `pm.load(path).structure()` you can still inspect the equations before a trailing host study, such as the prior loop in Smets–Wouters. The reader stops if later declarations or recalibration would change the specification. Calling `run()` still checks the entire file.

## 2. Choose the observed data

Here the only missing input is a series. Pass the historical Smets–Wouters panel. Its quarterly index starts in 1966Q1. The file selects inflation, starts at the 41st observation and keeps 116 quarters.

```python
data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
check = pm.dynare.inspect(source, data=data)
assert check.exit_code == 0, check.summary()
print(check.data_check, check.source_hashes)
run = pm.dynare(source, data=data)
print(run.commands_executed)
fit = run.estimation
assert len(fit.observations) == 116
print(fit.forecast_mean.infl)
```

The eight forecasts start after the observed sample. For a declared `datafile` you can alternatively authorize its directory with `data=Path("project")` after importing `Path` from `pathlib`. Keep a record of the data vintage, macro switches and source hashes. Preprocess external data scripts into a checked table. PureMacro accepts a numeric CSV or supported MAT file and never invokes a host script to obtain data.

### Bind a named data source

To verify the name `historical` in the estimation command, bind it to a table containing exactly the `varobs` columns. The binding retains a snapshot and records dates, frequency, units and a checksum. A misspelled alias or missing quarter stops the study before estimation.

```python
import pandas as pd

prices = data[["infl"]].copy()
prices.index = pd.PeriodIndex(prices.index, freq="Q")
bound = pm.dynare.bind("historical", prices, units={"infl": "100 times quarterly log change"})
assert pm.dynare.inspect(source, data=bound).exit_code == 0
checked = pm.dynare(source, data=bound).estimation
print(checked.metadata["binding"])
np.testing.assert_allclose(checked.log_scores, fit.log_scores)
```

For older files, PureMacro preserves the original bytes and accepts Windows-1252 comments with ASCII code. For `stoch_simul(irf=20)`, `invocation.selected_result.irfs` and the ordered CSV show 20 dates starting at impact. The full Python result also includes horizon 20.

### Why can inflation have a variance when the price level has none?

Consider a one percent innovation to inflation. Each quarter 60 percent of the previous response survives. Inflation returns to zero, while the log price level approaches a permanent change of `0.01 / (1 − 0.6) = 0.025`. We can check both implications without drawing shocks.

```python
with TemporaryDirectory() as folder:
    path = Path(folder) / "prices.mod"
    path.write_text("""
var inflation p;
varexo u;
model(linear);
  inflation = .6*inflation(-1) + u;
  p = p(-1) + inflation;
end;
shocks; var u; stderr .01; end;
stoch_simul(order=1, periods=0, irf=8) inflation p;
""", encoding="utf-8")
    report = pm.dynare(path).invocations[-1].selected_result

moments = report.theoretical_moments.moments
assert np.isclose(moments.loc["inflation", "Variance"], .01**2 / (1 - .6**2))
assert np.isnan(moments.loc["p", "Variance"])
np.testing.assert_allclose(report.irfs["p_u"], np.cumsum(.01 * .6**np.arange(8)))
print(moments)
```

The unit-root warning is expected. The unconditional standard deviation of inflation is 0.0125. The price level has no finite unconditional variance. Its `NaN` is meaningful, and replacing it by zero would imply certainty. The ordered runner keeps finite response paths and finite-horizon variance shares. It withholds unconditional moments and infinite-horizon shares for variables exposed to a unit root. This applies to unfiltered `stoch_simul(order=1, periods=0)`. Direct full-system moment calculations still require stationarity.

## 3. Match fiscal impulse responses

How persistent is the response of government spending to an unexpected increase? This small model matches published empirical responses from the [Dynare 7.2 examples](https://www.dynare.org/release/source/dynare-7.2.tar.xz). The file `examples/estimation/rbc_irf_matching_data.csv` reports estimates from a structural VAR using the Blanchard–Perotti approach. We use its first 24 quarterly responses and inverse pointwise variances. The model equations below are a separate teaching specification.

Spending follows an AR(2) with ordered roots. Output responds to spending and lagged output. The impact on spending is fixed at one percent by identification. We therefore match output from period 1 and spending from period 2. Dynare's first period corresponds to the impact row `h=0` of a PureMacro impulse response.

```python
path = refs.joinpath("fiscal_responses.mod")
print(path.read_text(encoding="utf8"))
audit = pm.dynare.inspect(path)
assert audit.exit_code == 0, audit.summary()
study = pm.dynare(path)
match = study.method_of_moments
print(match.summary())
print(match.parameters)
print(match.targets.head())
assert len(match.targets) == 47
assert match.jacobian_rank == 4 and not match.active_bounds
np.testing.assert_allclose(match.targets.weighted_squared_error.sum(),
                           match.objective, rtol=1e-12)
```

The objective is \(\sum_i w_i(r_i(\theta)-\hat r_i)^2\). Bounded least squares reduces it from about 201.44 to 7.81. The four estimates differ by at most 0.000009 from an independent Dynare 7.2 fit. Compare parameters and the same weighted sum at both optima. Dynare's reported criterion uses a different normalization. A full-rank local Jacobian cannot rule out other optima. Inverse pointwise variances ignore covariance across horizons, so these weights do not by themselves justify confidence intervals.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
for ax, (name, frame) in zip(axes, match.targets.groupby("variable", sort=False)):
    ax.plot(frame.period, frame.empirical, "o", label="SVAR", markersize=4)
    ax.plot(frame.period, frame.model, label="Model")
    ax.set(title=name, xlabel="t", ylabel="%")
    ax.axhline(0, color=".6", lw=.6)
    ax.legend()
fig.tight_layout()
print(match.targets.nlargest(3, "weighted_squared_error"))
```

**Exercise.** Which quarters receive the largest weights? Compare their contributions to the total error. Then lower the upper bound on the slow root to .95 in a separate copy. Inspect `active_bounds` and the change in the fit before interpreting the estimated persistence.

## 4. Compatibility guide

| Dynare source | Native scope in this preview | Check next |
|---|---|---|
| `var`, `model`, `steady_state_model`, `#`, `@#include` | Named equations, calibrated parameters, bounded macros, recognized scalar helper files | [Timing, substitutions and helpers](dynare_port.md) |
| `trend_var`, `var(deflator=...)` | Supported growth laws and homogeneous equations | [Capital per unit of technology](dynare_trends.md) |
| `steady`, `check`, `resid`, `model_info` | Ordered static diagnostics | [Inspection](dsge_mod_inspection.md) |
| `stoch_simul` | Perturbation through third order with supported options. Check shock order and nonlinear response definitions | [Correctness advisories](ADVISORY.md) |
| `shocks(learnt_in=...)`, `endval`, `rplot` | Dated revisions on a fixed horizon | [Conditional plans](dynare_native.md) |
| `occbin_constraints` | One or two constraints, piecewise first-order approximation | [Original equation errors](occbin_mod.md) |
| `osr`, `ramsey_model` | First-order feedback rules and linear-quadratic commitment | [Policy](dynare_policy.md) |
| `estimated_params`, `estimation` | Selected first-order likelihood, mode, posterior, filtering and forecast options | [Estimation](dynare_estimation_workflow.md) and [posterior checks](dynare_posterior.md) |
| `matched_irfs`, `method_of_moments` | First-order fits with positive diagonal weights, bounded parameters and optional beta priors | [Three fiscal studies](dynare_irf_studies.md) |

Use one scalar per date or range for IRF matching. A single scalar applies to all dates. Weights default to one. Declare the matched series in `varobs` and give the innovation an explicit standard deviation or variance. PureMacro holds the shock covariance at its declared value when changing structural parameters. The optimizer rescales all weights by the same factor for numerical stability and reports the original weighted sum. For a local identification check it compares the singular values of the column-normalized response Jacobian with \(10^{-7}\) times its largest singular value. For example, if two parameters enter only as a product, these responses cannot distinguish them. The [three-study RBC example](dynare_irf_studies.md) also uses CSV inputs, vector targets, a scaling function, slice sampling and a posterior mode. Off-diagonal weights remain unsupported.

For general MATLAB scripts, external reporting, PAC models and specialized heterogeneous-agent declarations, expect a diagnostic and check the [Dynare language reference](https://www.dynare.org/manual/the-model-file.html). Matching a selected set of examples does not imply compatibility with every option.
