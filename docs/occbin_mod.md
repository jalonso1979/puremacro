> 🇬🇧 English · 🇪🇸 [Español](es/occbin_mod.md)

# When does investment hit zero?

[Download the notebook](tutorials/occbin_mod.ipynb) · [Dynare commands](dsge_language.md)

An adverse shock can make the unrestricted solution prescribe negative gross investment. Solve the original Dynare `.mod` file twice and see when irreversibility changes the response. Both experiments use one deterministic shock declared in the file. No observations are generated.

## 1. Run the original file

The packaged `investment_floor.mod` is byte-for-byte identical to `curso/modelos/a4_inversion_occbin.mod`. Replace `path` with your own file path to run a model in the same subset. No companion file is required.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

path = files("puremacro.dsge").joinpath("_references/investment_floor.mod")
model = pm.load(path)
print(model.kind, model.spec.constraint_name, model.spec.shock, model.spec.shock_size)
print(path.read_text(encoding="utf-8"))
productivity = model.run()
assert productivity.converged and productivity.binding_periods == 0
np.testing.assert_allclose(productivity.path, productivity.linear_path, atol=1e-12, rtol=0)
```

The default innovation is `e_a = log(0.90)`. The first-period value of `j` is about −0.0120. Here `j` measures investment relative to its steady level, scaled by steady capital. Gross investment per unit of steady capital is `delta + j`. With `delta = .025`, the floor is `j = -.025`, so investment remains positive.

## 2. Change the macro switch

Dynare's `-DCHOQUE_EQUIPO=1` selects a fall in the efficiency of investment. Use `defines` for the preprocessor switch and `params` for economic calibrations. The file uses `@#ifdef`, so defining the macro as zero also selects the equipment shock. Omit the definition to return to the default.

```python
other = pm.load(path, defines={"CHOQUE_EQUIPO": 1})
assert other.source_hashes == model.source_hashes
equipment = other.run()
assert equipment.converged
bound = equipment.path.index[equipment.regime_history == 1].tolist()
assert bound == [1, 2, 3]
table = equipment.path[["j", "xi"]].copy()
table["j_linear"] = equipment.linear_path["j"]
table["regime"] = equipment.regimes
print(table.head())
```

The innovation `e_q = log(0.70)` would push `j` to −0.03929 on impact. The binding equation sets `j = -delta` in periods 1–3. The multiplier `xi` falls from 0.10671 to 0.02327 over those periods and returns to zero in period 4. Dates begin at one.

From a terminal in the folder containing `investment_floor.mod`, run either command below. The export contains `occbin_piecewise.csv`, `occbin_linear.csv`, `occbin_regimes.csv` and `command_summary.json`. The first three files share the same one-based period index.

```bash
puremacro-dynare execute investment_floor.mod --outdir productivity
puremacro-dynare execute investment_floor.mod -DCHOQUE_EQUIPO=1 --outdir equipment
```

## 3. Check the economics and the equations

The restriction is \(I_t/\bar K=\delta+j_t\geq 0\). The multiplier satisfies \(\xi_t\geq 0\) and \(\xi_t(\delta+j_t)=0\). A positive multiplier therefore requires zero gross investment.

```python
delta = other.spec.parameter_values["delta"]
for result in (productivity, equipment):
    investment = delta + result.path["j"]
    multiplier = result.path["xi"]
    assert investment.min() >= -1e-9 and multiplier.min() >= -1e-9
    np.testing.assert_allclose(investment * multiplier, 0., atol=1e-9)
    print(result.binding_periods, result.max_residual)
    assert result.max_residual < 1e-12
```

The last check evaluates the selected equations at every date, including the final lead from the unrestricted decision rule. In a separate comparison against Dynare 7.2 with Octave 11.3.0, the maximum absolute difference over both shocks, eight variables and 160 dates was below 1.52 × 10⁻¹⁵ for the constrained paths and 2.38 × 10⁻¹⁵ for the unrestricted paths. The comparison tests use `tests/fixtures/dynare_irf/occbin_investment.json` and a tolerance of 10⁻¹².

## 4. What changes when two floors bind together?

In `two_floors.mod` a demand contraction lowers the output gap `x`. Monetary policy can cut the interest rate only so far. Gross investment has its own lower bound. The model measures the rate `r` and investment `inv` as deviations from their steady levels. Both obey floors, \(r_t \geq -\bar r\) and \(inv_t \geq -\bar i\). A temporary transfer offsets 5% of the demand contraction only when **both** floors bind.

```text
[name='relief',relax='RATE'] support=0;
[name='relief',bind='RATE',relax='INV'] support=0;
[name='relief',bind='RATE,INV'] support=-rebate*g;
```

These are three variants of the same equation. The first covers either state of `INV` whenever `RATE` is slack. The other two cover each case when `RATE` binds. Every named equation must have exactly one applicable variant in each regime. Order within `occbin_constraints` assigns the codes. Here 0 means neither, 1 means only the rate floor, 2 means only the investment floor and 3 means both.

```python
pair = files("puremacro.dsge").joinpath("_references/two_floors.mod")
floors = pm.load(pair)
print(floors.spec.constraint_names)
joint = floors.run()
room = pm.load(pair, defines={"RATE_ROOM": 1}).run()
assert joint.converged and room.converged
print(joint.binding_history.head(6))
assert joint.binding_history.sum().to_dict() == {"RATE": 5, "INV": 3}
assert joint.binding_periods == 5
assert joint.regimes[:6] == [3, 3, 3, 1, 1, 0]
assert room.regimes[:3] == [2, 0, 0]
np.testing.assert_allclose(joint.path.support.iloc[:4], [.002, .0015, .001125, 0.])
```

The two limits overlap for the first three quarters. Only the interest rate remains at its floor in quarters 4 and 5. The five dates counted by `binding_periods` each have at least one binding constraint. When `RATE_ROOM` increases the feasible rate cut from 0.0125 to 0.06, the rate stays above its floor. The investment floor binds for one quarter and the transfer never activates.

## 5. When do agents learn the next shock?

The `DATED` branch declares six innovations on five dates. A range applies the same value to each period, so both 6 and 7 receive a demand shock of −0.02. At date 3 the demand and monetary policy shocks arrive together.

```text
shocks(surprise);
    var e; periods 1, 3, 6:7; values (-.04), (.035), (-.02);
    var policy_shock; periods 3, 5; values (-.02), (.01);
end;
```

At each surprise, the solver starts from the state inherited from the previous date, applies that date's shocks and forms a conditional forecast with zero subsequent innovations. Future surprises can change later choices. The first two decisions must agree with the earlier experiment.

```python
dated = pm.load(pair, defines={"DATED": 1})
print(dated.spec.surprises)
response = dated.run()
assert response.converged and response.max_residual < 1e-12
np.testing.assert_allclose(response.path.loc[:2], joint.path.loc[:2], atol=1e-12, rtol=0)
forecast = response.expected_next.loc[2, "x"]
realized = response.path.loc[3, "x"]
print(forecast, realized)
assert forecast < -.06 and realized > .05
np.testing.assert_allclose(
    response.path.pi,
    .99 * response.expected_next.pi + .08 * response.path.x,
    atol=1e-12, rtol=0,
)
```

The date 2 forecast for the output gap at date 3 is about −0.06871. After the two surprises it reaches +0.05200. The Phillips curve at date 2 uses expected inflation from `expected_next`. Substituting realized inflation from date 3 would give households advance knowledge. The residual check uses the conditional lead throughout. The unrestricted path uses the same sequence of surprise dates.

Run `puremacro-dynare execute two_floors.mod -DDATED=1 --outdir dated` from the directory containing the model. The export adds `occbin_expected_next.csv` with rows indexed by **forecast origin**, `bind_RATE` and `bind_INV` in the regime table, and the innovation list in the JSON summary. All three branches were checked against Dynare 7.2 under Octave 11.3.0. The largest absolute difference over each of the 40 dates and eight variables was below \(10^{-15}\) for both paths. The exporter `tools/reference_validation/export_dynare_two_floors.m` rebuilds the fixture from the bundled file.

## 6. What if the equations are nonlinear?

The growth model in `irreversible_growth.mod` has fixed labor, log utility and production \(Y_t=\exp(z_t)K_{t-1}^\alpha\). Investment must cover a fraction \(\phi\) of its steady level. The default sets \(\phi=0\). The `REPLACEMENT` branch requires 80 percent. A negative productivity surprise arrives in period 1. The `LATER` switch adds a recovery in period 3.

The source uses `model;` and provides `steady_state_model;`. PureMacro computes the relaxed equilibrium once. Every regime uses the same expansion point. At that point the binding equation has residual \((1-\phi)\bar I\). Keeping this constant in the approximation gives the right floor. Dropping it would impose steady investment whenever the floor bound.

```python
growth = files("puremacro.dsge").joinpath("_references/irreversible_growth.mod")
zero_floor = pm.load(growth).run()
replacement = pm.load(growth, defines={"REPLACEMENT": 1}).run()
recovery = pm.load(growth, defines={"REPLACEMENT": 1, "LATER": 1}).run()
assert all(r.converged for r in (zero_floor, replacement, recovery))
print(replacement.steady_state)
print(replacement.path[["k", "inv", "mu"]].head(12))
floor = .8 * replacement.steady_state["inv"]
np.testing.assert_allclose(replacement.path.loc[:11, "inv"], floor, atol=1e-12)
assert replacement.path.loc[12, "inv"] > floor
assert zero_floor.binding_periods == recovery.binding_periods == 2
np.testing.assert_allclose(recovery.expected_next.loc[2], replacement.path.loc[3], atol=1e-12)
print(replacement.max_residual, replacement.max_nonlinear_residual)
assert replacement.max_residual < 1e-12
assert replacement.max_nonlinear_residual > .16
```

With the higher floor, investment stays at the limit for eleven periods. The unanticipated recovery cuts that spell to two. The paths, including `expected_next`, use the levels declared in the file. Subtract `replacement.steady_state` from `replacement.path` to inspect differences from equilibrium.

**Two residuals answer different questions.** The value of `max_residual` checks the selected first-order equations. The value of `max_nonlinear_residual` plugs those paths and their one-step forecasts into the original equations. The latter is a local diagnostic. It does not integrate over future uncertainty. Here a large shock of −0.35 makes the distinction visible. At impact the approximation gives \(0.65\bar Y\), while the production function gives \(\exp(-0.35)\bar Y\). The gap is about 0.165 units. Both solvers agree to within \(2\times10^{-13}\) on the piecewise-linear paths. Such agreement alone cannot establish the accuracy of a first-order approximation.

## 7. Open the original Dynare RBC example

If you have the Dynare 7.2 source distribution, use this optional example from its parent directory. The [Dynare manual](https://www.dynare.org/manual/the-model-file.html#occasionally-binding-constraints-occbin) explains the switching syntax. No Dynare installation is required for the Python calls.

```text
from pathlib import Path
import puremacro as pm

example = Path("dynare-7.2/examples/occbin/rbc_occbin.mod")
rbc = pm.load(example).run()
print(rbc.binding_history.sum())
print(rbc.graph_frame().head())
rbc.plot_declared().savefig("investment.png")
```

The original file uses two restrictions on the same log investment series. In the validated 200 periods, `IRR` binds on five dates and `INEG` on 89. PureMacro matched both histories and all eight variables in both solutions within \(10^{-15}\) of Dynare 7.2 under Octave 11.3. Octave completed the numerical solve but lacked a graphics toolkit. The graph was rendered in Python. The independent comparison script `tools/reference_validation/compare_dynare_occbin.py` in the source repository checks the solver outputs. Pass `--official` with the path to the unchanged file, a new `--outdir` and `--trusted` only after reviewing the native inputs.

## Supported files

- `read_occbin_mod(path)` and `pm.load(path)` accept `model(linear)` or smooth `model` equations with at most one lead and lag and one or two named constraints. Supply `steady_state_model` for analytical levels or `initval` for a numerical solve at run time. If neither is present, the relaxed equations must hold at zero. Use the result's `constraints` for cutoffs that require a numerical steady state.
- A `bind` or `relax` comparison can use one current variable plus or minus a scalar offset. Scalars may refer to `STEADY_STATE(variable)`. For instance, `log_Invest-log(steady_state(Invest))<log(phi)` compares log investment with its steady level plus a buffer. For a condition involving several variables, define an auxiliary equation. An omitted `relax` uses the complement of `bind` evaluated on the current level. Provide a separate exit condition on a multiplier if the active equation pins the tested variable to its limit.
- Write a `shocks(surprise)` block and finish with `occbin_setup; occbin_solver(simul_periods=40);`. A `steady;` command can precede or follow the surprises. An ordinary `shocks` block with independent `stderr` declarations sets the reference covariance. The dated shocks use the supplied values directly. Dates start at one. Use one scalar per date or inclusive range, with expressions in parentheses. Repeated assignments on the same date and dates after the horizon are rejected.
- Optional `simul_check_ahead_periods` puts a lower bound on the forecast window at each surprise. A trailing `occbin_graph` list can select endogenous variables and declared surprises. Use `graph_frame()` for the data and `plot_declared()` for a figure. The maximum horizon, forecast window and number of dated innovations are each 100,000. Total work is bounded by \(\sum_t \max(T-t+1,H)(n_y^2+n_e)\leq 20\,000\,000\), with \(H\) the requested minimum forecast window or zero. The sum includes date 1 and each later date with at least one nonzero innovation.

If a conditional forecast fails to converge or still binds in its last checked period, use the result only as a diagnostic. Increase the forecast window and check convergence again.
