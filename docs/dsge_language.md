> 🇬🇧 English · 🇪🇸 [Español](es/dsge_language.md)

# Write, diagnose and solve a DSGE model

[Download the notebook](tutorials/dsge_language.ipynb) · [Dynamic model guide](dynamic_models.md)

A central bank raises its policy rate when inflation rises. Does the rule pin down a unique equilibrium? Write the rule once, inspect which equations must be solved together and check what happens when the policy response weakens. The example is a theoretical quarterly economy. Rates are in decimal units. The notebook requires PureMacro 7.4.0 and its numerical dependencies. It works offline.

## 1. Start with the model file

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import ModExecutionError, inspect_mod, read_mod

references = files("puremacro.dsge").joinpath("_references")
path = references.joinpath("nk_policy.mod")
source = path.read_text(encoding="utf-8")
print(source)
report = inspect_mod(path, ordered=True)
assert report.exit_code == 0, report.summary()
model = pm.load(path)
print(model.structure().to_frame())
```

Each equation ends in a semicolon. A bare name means today, `(+1)` means next quarter and `(-1)` means the previous quarter. The lead in the IS equation represents a conditional expectation in the local rational-expectations solution. Use `#` for a model-local expression. The solver substitutes the expression when it compiles each equation. Equation labels reappear in residuals and diagnostics.

```text
model;
    # neutral = 1/beta - 1;
    [name='Demand'] demand = rho*demand(-1) + eps;
    [name='IS'] gap = gap(+1) - (rate - inflation(+1) - neutral) + demand;
    [name='Phillips'] inflation - pi_bar = beta*(inflation(+1) - pi_bar) + kappa*gap;
    [name='Taylor rule'] rate = neutral + pi_bar + phi*(inflation - pi_bar);
end;
```

Demand is the only lagged state. The output gap and inflation are forward-looking. The interest rate appears only today. Holding leads, lags and innovations fixed, the first block determines demand. The other three equations form a simultaneous block. `model.structure()` uses a maximum matching between equations and current variables, then groups mutually dependent variables. `structural_rank` counts matched variables. Exact cancellation or a special parameter value can still make a numerical Jacobian singular.

## 2. Tie a parameter to a target

A quarterly real rate of 1% implies a discount factor of \(1/1.01\). A top-level assignment like `beta=.99;` supplies an initial value. To maintain the relation when the rate changes, put it inside the analytical steady-state block.

```text
steady_state_model;
    beta = 1/(1 + real_rate);
    gap = 0;
    demand = 0;
    inflation = pi_bar;
    rate = real_rate + pi_bar;
end;
```

```python
base = model.spec
higher = base.recalibrate({"real_rate": .02})
assert base.calibrated_parameters == ("beta",)
np.testing.assert_allclose(base.parameter_values["beta"], 1 / 1.01)
np.testing.assert_allclose(higher.parameter_values["beta"], 1 / 1.02)
np.testing.assert_allclose([base.steady()["rate"], higher.steady()["rate"]], [.015, .025])
print(higher.parameter_values)
```

`recalibrate` returns a new specification. It recomputes the block in source order, including parameters, endogenous levels, initial guesses and declared shock scales. Assign each computed parameter once, before its first use. Override inputs such as `real_rate`. Trying to override `beta` directly raises an error. Top-level expressions are evaluated when the file is read. Use a valid baseline for each input and keep reusable identities inside the block or in a parameter-only model local. A helper name within the block takes precedence over a model local.

## 3. Separate residuals, determinacy and the solution

The shipped program first reports structure, then executes `steady; resid; check; model_diagnostics;`. Its last command, `stoch_simul(order=1, irf=8, nograph) gap inflation rate demand;`, computes theoretical moments and responses. The default `periods=0` generates no sample. `model.run()` executes the file in order. For a local policy alone, use `model.solve(order=1)`.

```python
out = model.run()
print(out.to_frame())
print(out.check.to_frame())
assert out.resid.abs().max() < 1e-12
assert out.model_diagnostics.static_rank == 4
assert out.check.is_determinate
assert out.check.n_forward == out.check.n_explosive == 2
assert out.stoch_simul.simulated_moments is None
```

Two roots lie outside the unit circle and the stable subspace spans the one predetermined direction. The `check;` command eliminates static columns before counting roots. The existing Python method on a solved model, `solution.check()`, reports a stacked system that can include additional infinite roots. Compare stable modes and economic implications across representations.

Check the gap response by hand. Write \(x_t=a d_t\) and \(\pi_t-\bar\pi=b d_t\), where demand has persistence \(\rho\). The Phillips curve gives \(b=\kappa a/(1-\beta\rho)\). Substituting the policy rule into the IS equation gives

\[
a = \left[1-\rho+\frac{(\phi-\rho)\kappa}{1-\beta\rho}\right]^{-1}.
\]

```python
p = base.parameter_values
a = 1 / (1 - p["rho"] + (p["phi"] - p["rho"]) * p["kappa"] / (1 - p["beta"] * p["rho"]))
response = out.stoch_simul.irfs["gap_eps"]
np.testing.assert_allclose(response.loc[0:7], .01 * a * p["rho"] ** np.arange(8), atol=1e-12)
print(response.loc[0:7])
```

Impact is about 0.01863. PureMacro labels it horizon zero. The first eight entries correspond to Dynare periods 1 through 8. The repository compares all four steady levels, three complex roots and 32 response entries against an independent Dynare 7.2 run. To refresh the checked-in references, use `tools/reference_validation/export_dynare_policy.m` in Octave with `DYNARE_MATLAB` pointing to your installation's `matlab` directory.

## 4. Find the first failing statement

Insert a residual check before solving. `initval` deliberately starts the interest rate and inflation at zero. `resid(non_zero)` filters the displayed series. The full series remains available in the invocation.

```python
probe = read_mod(source.replace("steady;", "resid(non_zero); steady;", 1))
attempt = probe.execute_mod_commands()
before = attempt.invocations[1]
print(before.selected_result)
assert len(before.result) == 4 and before.result.abs().max() > .001
assert attempt.resid.abs().max() < 1e-12

try:
    base.recalibrate({"phi": .75}).execute_mod_commands()
except ModExecutionError as exc:
    partial = exc.results
    print(partial.check.bk_status)
    print(partial.invocations[-1].error)
    assert partial.check.n_explosive == 1 and not partial.check.is_determinate
    assert partial.invocations[-1].command == "stoch_simul"
else:
    raise AssertionError("Expected indeterminacy")
```

The weaker rule leaves one explosive root for two forward-looking variables. A stationary point still exists. It no longer determines a unique local equilibrium. The earlier diagnostics remain accessible when the requested policy solve fails. To investigate the roots alone, finish the file with `check;`. On the command line, `puremacro-dynare execute nk_policy.mod --outdir results` saves numbered reports, including completed diagnostics when a later command fails.

## 5. Remove the lag or move to a larger model

A forward-looking price can respond immediately to an independent innovation even with no lagged state. In this example the unique bounded solution is \(y_t=2e_t\). The standard deviation of the innovation is 0.3.

```python
price = read_mod("""
var y; varexo e;
model; y=.5*y(+1)+2*e; end;
steady; check;
shocks; var e; stderr .3; end;
stoch_simul(order=1, irf=3, nograph);
""")
small = price.execute_mod_commands()
assert small.stoch_simul.dr.ghx.shape == (1, 0)
np.testing.assert_allclose(small.stoch_simul.irfs["y_e"], [.6, 0, 0, 0], atol=1e-12)

large = pm.load(references.joinpath("sw07_pfeifer.mod")).structure()
print(large.summary())
assert large.structural_rank == 40
print([row.name for row in large.equations if "pinf" in row.forward])
```

Purely forward-looking and static systems use first order. Specify `order=1` because a bare `stoch_simul;` requests order two. The final example reads the equations of the bundled Smets–Wouters model and reports their structure. Its external scripts and estimation commands are outside this exercise.

See the [ordered command reference](dsge_mod_inspection.md) for option limits, [nonlinear equations](dsge_nonlinear.md) for boundary problems and [observed-data estimation](dynare_estimation_workflow.md) for a likelihood example.
