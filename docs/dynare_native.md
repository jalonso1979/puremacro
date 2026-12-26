> 🇬🇧 English · 🇪🇸 [Español](es/dynare_native.md)

# When does a dividend announcement change the price?

[Download the notebook](tutorials/dynare_native.ipynb) · [Dynamic models](dynamic_models.md)

A dividend arrives in period 5. Investors learn in period 3 that the payment will be larger than expected. Should the price jump when the firm pays or when it announces the change? Run the original `.mod` program with PureMacro 7.4.0, then recover what investors knew at each date.

## 1. Run the file from Python

Install PureMacro 7.4.0 in a local Python environment. For your own file the whole call is `study = pm.dynare("my_model.mod")`. You can omit the extension. Keep includes and helper files in their original relative directories. This example comes with the library.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import inspect_mod

refs = files("puremacro.dsge").joinpath("_references")
source = refs.joinpath("dividend_news.mod")
print(source.read_text(encoding="utf8"))
report = inspect_mod(source, ordered=True)
assert report.exit_code == 0, report.summary()
study = pm.dynare(source)
print(study.commands_executed)
pf = study.perfect_foresight
assert pf.converged and pf.residual_norm < 1e-10
print(pf.path.round(4))
```

Inspection checks syntax and command order. The call to `pm.dynare` runs the numerical commands in Python. `study.invocations` keeps each command's inputs and outputs, including repeated commands. To work with the equations separately, use `pm.load(source)`. The [porting tutorial](dynare_port.md) explains the distinction.

## 2. Reconstruct the information set

The price satisfies \(q_t=d_t+\beta E_t q_{t+1}\) with \(\beta=0.9\). Installed capacity adjusts gradually according to \(k_t=0.6k_{t-1}+0.4q_t\). Before the announcements, a permanent dividend of one values the firm at ten. The first plan already incorporates payments of 1.2 in period 5 and 1.4 in period 8.

```python
initial = pm.dynare(source, defines={"NO_REVISIONS": 1}).perfect_foresight
assert tuple(pf.plans) == (1, 3, 6)
np.testing.assert_allclose(initial.path, pf.plans[1])
np.testing.assert_allclose(pf.path.loc[:2], initial.path.loc[:2])
for date, plan in pf.plans.items():
    print(date, plan.q.round(4).to_dict())
print(pf.terminal_levels)
```

`shocks(learnt_in=3)` sets the date of the announcement. Inside that block `periods 5` sets the payment date and `add .3` raises the payment to 1.5. The surprise in the price is \(0.3(0.9)^2=0.243\). In period 6, `endval(learnt_in=6)` resets dividends to 1.1 permanently. This supersedes the earlier plan for period 8. The new terminal price is eleven. The surprise is \(1-0.4(0.9)^2=0.676\).

## 3. Verify the economics

Compare the realized price with the previous period's forecast. To test the pricing equation at date 2, use the forecast formed at date 2. Inserting the realized price at date 3 would give investors knowledge of tomorrow's news.

```python
errors = pf.forecast_errors.q
print(errors.round(6))
np.testing.assert_allclose(errors.loc[[3, 6]], [.243, .676], atol=1e-12)
np.testing.assert_allclose(errors.drop([3, 6]), 0, atol=1e-12)
dividends = pf.path.q - .9 * pf.expected_next.q
np.testing.assert_allclose(dividends, [1]*4 + [1.5] + [1.1]*7, atol=1e-12)
np.testing.assert_allclose(pf.terminal_levels.q, [10, 10, 11])
ax = study.invocations[-1].result.plot(xlabel="t", ylabel="q, k")
pf.plans[1].q.plot(ax=ax, linestyle="--", label="q | t=1", legend=True)
```

The final `rplot q k` returns the requested columns. From the project directory, `puremacro-dynare execute dividend_news.mod --outdir results` also writes a PNG, forecast errors and the plans as CSV files. A plan starts at its information date. Its last row is period 12. The boundary in `terminal_levels` belongs to period 13.

**Try a different discount factor.** With `params={"beta": .8}`, predict the price response at date 3 before running the next cell. Does the date 5 payment create another surprise?

```python
alternative = pm.dynare(source, params={"beta": .8}).perfect_foresight
np.testing.assert_allclose(alternative.forecast_errors.q.loc[[3, 5]], [.3*.8**2, 0], atol=1e-12)
```

## 4. What else can the same call do?

For a model with irreversible investment, [OccBin](occbin_mod.md) reads the nonlinear equations and approximates each regime around a common steady state. Check the residuals of both the approximation and the original equations. For [estimation](dynare_estimation_workflow.md), pass the authors' observed quarterly inflation series. This second example evaluates a fixed parameter vector and forecasts eight quarters.

```python
from puremacro.dsge import load_sw07_data

floor = pm.dynare(refs.joinpath("irreversible_growth.mod"))
print(floor.binding_periods, floor.max_residual, floor.max_nonlinear_residual)
assert floor.converged and floor.max_residual < 1e-12
observed = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
fit = pm.dynare(refs.joinpath("price_signal.mod"), data=observed).estimation
assert len(fit.observations) == 116 and len(fit.forecast_mean) == 8
print(fit.forecast_mean.infl)
```

The dividend exercise is a deterministic counterfactual. The inflation example uses the historical sample. To authorize an existing `datafile`, pass `data=Path("project")` after importing `Path` from `pathlib`. The model resolves a CSV or numeric MAT file relative to its own folder inside that directory.

## 5. Compatibility boundaries

- Use one `perfect_foresight_with_expectation_errors_setup(periods=...)` and its matching solver. Specify positive integer information dates within the fixed horizon. Give one value per date or range. Parenthesize arithmetic expressions. Changes with `add` or `multiply` use the previous plan. Use levels for date 1. PureMacro limits the horizon to 100,000 dates and stored conditional plans to five million variable and shock entries.
- A permanent update recomputes the terminal equilibrium. It cannot recalibrate structural parameters. Distinguish a revised deterministic plan from a stochastic expectations operator. General `EXPECTATION` expressions and a rolling terminal date are outside this implementation.
- A conventional `name_steadystate.m` next to `name.mod` can supply a [checked calibration](dynare_port.md), including small equation systems and the parameter and variable transfer patterns used by Dynare's `nk_baseline` example. PureMacro translates matched expressions to Python operations. General MATLAB loops, arbitrary `eval`, scripts and workspace commands are unsupported. There is no automatic fallback to external software.
- The [Dynare manual](https://www.dynare.org/manual/the-model-file.html) describes the full language. For a specific project inspect the actual commands, check residuals and compare the economically relevant outputs against independent evidence.
