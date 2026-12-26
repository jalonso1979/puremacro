> 🇬🇧 English · 🇪🇸 [Español](es/dynare_pac.md)

# Estimating investment adjustment costs

[Download the notebook](tutorials/dynare_pac.ipynb)

How much of the gap between actual and desired investment closes in a quarter? In this polynomial adjustment cost (PAC) example, desired investment is 15 percent of real GDP. This share and the forecasting rule are illustrative assumptions. We estimate the adjustment coefficients on US quarterly GDP and investment observations.

## Solve the forecast rule

The auxiliary VAR forecasts growth of the target. The investment equation uses last quarter's gap and investment growth. Its forward term depends on the same adjustment parameters, so changing either parameter changes the forecast weights.

```python
import pandas as pd
from puremacro.datasets import load_macro_quarterly
from puremacro.dsge import read_pac

source = """
var x z;
varexo u e;
parameters k b r a;
k=.3; b=.95; r=.6; a=.2;
var_model(model_name=forecast, eqtags=['output']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
 [name='output'] diff(log(x)) = r*diff(log(x(-1))) + u;
 [name='adjustment'] diff(log(z)) = k*(log(x(-1))-log(z(-1)))
                  + a*diff(log(z(-1))) + pac_expectation(invest) + e;
end;
pac.initialize('invest');
pac.update.expectation('invest');
"""
model = read_pac(source)
print(model.companion, model.weights, model.transition, sep="\n")
```

For this scalar growth process the forecast weight is
\(h=kr(1-a b^2 r)/(1+(k-1-a)br+a b^2 r^2)\).
The solver sums the infinite forecast series using a matrix polynomial. It checks convergence and handles a constant state without dividing by the difference between one and a unit root.

## Fit the equation on observed levels

```python
us = load_macro_quarterly()
panel = pd.DataFrame({"x": .15*us.real_gdp, "z": us.real_investment})
fit = model.fit(panel, initial={"k": .1, "a": .3}, first="1960Q1", last="2019Q4")
assert fit.nobs == 240
print(fit.estimates, fit.standard_errors, fit.ssr)
print(fit.solution.weights)
```

The offline data give an estimated correction rate near 0.046 and a lag coefficient near 0.206. These estimates are conditional on the chosen investment share, forecast rule and discount. The initial solution remains available in `model`. The standard errors follow Dynare's PAC nonlinear least squares convention. The covariance uses Bartlett weights on the residual scores up to the nearest integer to the fourth root of the sample size. Compare `fit.standard_errors` with `fit.homoskedastic_standard_errors` for the conventional local approximation. Both are unavailable if the correction rate reaches a bound. The result also contains the dependent variable in differences (`lhs`), `fitted`, `residuals`, `covariance`, `student`, `s2` and `r_squared`.

Keep presample observations in the frame. Supply contiguous dates, positive values for logged variables and no observed PAC innovation. The estimator recomputes the forecast weights at each trial. To execute the same study from a file, append these statements to the model and pass the panel as `data=panel` to `pm.dynare.inspect(path)` and `pm.dynare(path)`.

```text
clear guesses
guesses.k=.1;
guesses.a=.3;
pac.estimate.nls('adjustment', guesses, panel, 1960Q1:2019Q4, 'fmincon');
```

The result is in `run.estimation`. For the supported `fmincon` and `lsqnonlin` requests, SciPy solves the bounded nonlinear least squares problem with its trust-region reflective algorithm. The error correction coefficient lies between zero and one. File commands use a quarterly `PeriodIndex` and inclusive dates.

## Read a composite target

Pass Dynare 7.2's unchanged `examples/semistructural/pac_model.mod` to `read_pac(path)`. The target combines a stationary level (`ll`) and a growing component forecast in changes (`dd`). The solver also accepts a growing component forecast in levels (`dl`). Only the nonstationary components and constant enter the lagged gap. Each row of `weights` precedes aggregation and any growth correction. The level equations use `intercept`, `transition` and `impact` in declared variable and shock order, with lags stacked from most recent to oldest.

## Check the original estimation window

The file requests `2005Q1:2005Q1+4000`. The upper date is 3005Q1. Counting both endpoints gives **4,001 quarters**, with three more quarters of history from 2004Q2. Inspection reports `DATA_REQUIRED` at the estimation line. A panel ending in 2026 receives `DATA_SCHEMA`. The command retains the original dates and never truncates the sample, fills gaps or relabels observations.

For this specific sequence of commands, `data=` supplies an observed panel in place of the generated `TrueData`. The initial conditions and `simul_backward_model` remain visible as replaced data sources. Neither is executed. The parser checks the copy into `edata` and the instruction to mark the PAC innovation `ez` missing. The caller's frame is unchanged. Transformations such as differences, logarithms and lagged growth still come from the model. Other scripts or data transformations stop execution.

Try a **separate exercise** with an explicitly chosen window available in the US data. Here the observed federal funds rate stands in for the stationary variable `y`. The choice illustrates the commands without claiming that it estimates the original artificial experiment.

For the optional final block, unpack the Dynare 7.2 source archive beside the notebook.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import puremacro as pm

path = Path("dynare-7.2/examples/semistructural/pac_model.mod")
if path.is_file():
    observed = panel.assign(y=us.fed_funds)
    report = pm.dynare.inspect(path, data=observed)
    print(report.suggestions())
    assert report.issues[0].code == "DATA_SCHEMA"

    with TemporaryDirectory() as folder:
        study = Path(folder) / "observed.mod"
        study.write_text(path.read_text().replace("2005Q1+4000", "2019Q4"))
        run = pm.dynare(study, data=observed)
        assert run.estimation.nobs == 60
        print(run.commands_executed, run.estimation.estimates)
```

To run structural commands alone, end a program after `pac.update.expectation` or `pac.print`. The update's invocation contains the solution and the print command returns a coefficient table.

## How does a moving trend change the forecast?

Suppose a target `x` returns gradually to a random walk `tau`. In `trend_component_model`, `eqtags` orders the forecasting equations and `targets` identifies the random walks by equation tag. Here `x` closes 30 percent of the previous gap, with a separate contribution from its own momentum. A share `m` of agents follows the optimizing rule. The remaining share responds to `e`.

```python
import numpy as np

trend_source = '''
var z tau x;
varexo e w u;
parameters a p k b m;
a=-.3; p=.4; k=.2; b=.8; m=.65;
trend_component_model(model_name=forecast, eqtags=['dx','permanent'],
                      targets=['permanent']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
  [name='permanent'] tau = tau(-1) + w;
  [name='dx'] diff(x) = a*(x(-1)-tau(-1)) + p*diff(x(-1)) + u;
  [name='change'] diff(z) = m*(k*(x(-1)-z(-1)) + pac_expectation(invest)) + (1-m)*e;
end;
pac.initialize('invest');
pac.update.expectation('invest');
'''
trend = read_pac(trend_source)
print(trend.companion, trend.weights, trend.transition, trend.impact, sep="\n")
np.testing.assert_allclose(trend.companion.iloc[0], [1.1, .3, -.4, 0])
np.testing.assert_allclose(trend.impact.loc["z"], [.35, 0., 0.])
```

**Read the first row.** Substituting \(\Delta x_{t-1}=x_{t-1}-x_{t-2}\) gives \(x_t=1.1x_{t-1}+0.3\tau_{t-1}-0.4x_{t-2}+u_t\). A single lag of growth therefore needs two lags of levels. The companion follows `eqtags` and the full transition follows `var`. Dynare's default `dd` filter for trend components acts on the integrated companion. Differencing the columns again would change the forecast.

**Check timing independently.** With no lagged adjustment in `z`, the first forecast uses \(H\). Each extra horizon receives a factor \(b(1-k)=0.64\). Changing `m` alone leaves the forecast weights unchanged and changes how strongly the aggregate responds.

```python
H = trend.companion.to_numpy()
forecast = sum(.2 * .64**j * np.linalg.matrix_power(H, j+1)[0] for j in range(150))
np.testing.assert_allclose(trend.weights.iloc[0], forecast, atol=1e-13)
other_share = read_pac(trend_source, params={"m": .85})
np.testing.assert_allclose(other_share.weights, trend.weights)
np.testing.assert_allclose(other_share.impact.loc["z", "e"], .15)
```

**Try an original file.** Unpack the `tests/pac` directory from Dynare 7.2 beside the earlier `examples` directory. The following structural request leaves the original script's artificial sample unexecuted. The full command route blocks at the script.

```python
upstream = Path("dynare-7.2/tests/pac/trend-component-1/example1.mod")
if upstream.is_file():
    study = pm.dynare.theoretical(upstream)
    assert study.solution.weights.shape == (1, 12)
    assert study.solution.inspection.issues[0].code == "PAC_SCRIPT"
    print(study.solution.weights, study.omissions, sep="\n")
```

The structural reader accepts one tagged trend system with driftless random walks, lagged error corrections, first or second differences and consistent logs. An optimizing bracket may be combined with a complementary rule and affine controls. The readout separates the forecast weights from the aggregate coefficients. To fit a trend equation, supply observed levels, including the trend series, to `fit` or an explicit `pac.estimate.nls` call. Estimation holds the forecast parameters and optimizing share fixed. It never derives an unobserved trend from the dependent series.

Composite targets remain available for VARs. Mixed agents with a growth correction, model-consistent expectations and joint estimation of the forecasting system remain outside this implementation. The optional `tools/reference_validation/compare_dynare_pac_trends.py` check compares forecast and transition coefficients with Dynare 7.2 on reviewed structural prefixes and reports the zero-lag analytical comparison separately.

## Using a quarterly CSV

For an original trend file, run `puremacro-dynare execute example1.mod --theoretical --outdir results`. Check `command_summary.json` for omitted operations. Compare `weights.csv` with the forecast formula. The columns of `transition.csv` give the responses to lagged variables and `impact.csv` gives the contemporaneous effects of innovations. The export also includes `companion.csv`, `intercept.csv`, `shock_covariance.csv` and `growth_corrections.csv`. A model without a growth correction produces a header only in the last file.

To run the 60-quarter exercise from the terminal, retain the copy ending in 2019Q4 and write `observed.to_csv('panel.csv')`. Use quarter labels such as `2004Q2` in the first column. Run `puremacro-dynare execute observed.mod --data panel.csv --outdir results`. Read the robust covariance in `covariance.csv` and check the dates in `residuals.csv`. Missing date labels or a missing quarter in the required window stop estimation.
