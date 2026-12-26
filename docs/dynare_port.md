> 🇬🇧 English · 🇪🇸 [Español](es/dynare_port.md)

# Bring an existing Dynare file to PureMacro

[Download the notebook](tutorials/dynare_port.ipynb) · [Dynamic models](dynamic_models.md)

Suppose a colleague sends you a Dynare growth model. You want to reproduce its policy response, understand its steady state and try a global solution. Keep a single copy of the equations. This lesson uses PureMacro 7.4.0 and the same source file used to produce the Dynare 7.2 reference.

## 1. Open the file as written

For your own study, replace the assignment to `path` with `path = Path("my_model.mod")`. Leave relative includes in their original folders. Reading the model compiles its equations. Calling `run()` executes the supported numerical commands in source order. PureMacro runs its own solvers in Python. You do not need to install Dynare to run these examples.

```python
from pathlib import Path
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import inspect_mod

refs = files("puremacro.dsge").joinpath("_references")
path = refs.joinpath("tagged_growth.mod")
report = inspect_mod(path, ordered=True)
print(report.summary())
assert report.exit_code == 0
model = pm.load(path)
run = model.run()
print(run.commands_executed)
print(run.steady)
print(run.stoch_simul.irfs["k_e"].head(8))
```

Use `inspect_mod` for ordinary Dynare programs. Exit code 0 means the reader recognizes the requested workflow. Code 1 lists findings, including required data. Code 2 means inspection could not finish. The [compatibility guide](dsge_mod_inspection.md) covers locations, remedies and ordered execution. The [linear OccBin reader](occbin_mod.md) has a separate grammar selected by `pm.load`. It checks one or two constraints and a dated sequence of surprise shocks.

| Goal | Call | What happens |
|---|---|---|
| Read equations | `pm.load(path)` | Keep the calibration, include hashes and file locations. |
| Execute commands | `model.run()` | Follow the declared commands, including diagnostics. An unsupported command prevents a partial replay. |
| Compute a local rule | `model.solve(order=1)` | Use the compiled model at the loaded calibration. This skips the command sequence. |
| Change a parameter | `pm.load(path, params={"rho": .7})` | Override the numerical input and reevaluate dependent steady-state formulas. |
| Select a macro branch | `pm.load(path, defines={"CASE": 1})` | Initialize the preprocessor before reading the file, like `-DCASE=1`. |
| Change solution method | `model.compare_methods(...)` | Compare methods on common coordinates and a fixed calibration. |

Macro switches accept finite numbers or booleans. A zero value is still defined for `@#ifdef`. Omit the key to select the undefined branch. Reload after changing any source file. Keep Python parameter overrides separate from macros. For example, a change to `rho` cannot switch an equation that was selected during preprocessing.

## 2. Understand which equation is being solved

The example uses this [Dynare convention](https://www.dynare.org/manual/the-model-file.html) for partial analytical steady states.

```text
# share = alpha*beta;
[dynamic, name='Euler'] 1/c=share*y(+1)/(k*c(+1));
[static, name='steady saving'] k=share*y;
```

The household has log utility and capital depreciates fully. At a stationary allocation consumption is constant, so multiplying the Euler equation by consumption and capital yields `k = alpha*beta*y`. The simpler equation determines steady saving. The dynamic equation still governs expectations, derivatives and impulse responses. If you have multiple replacements, the first static row takes the first dynamic slot and so on. Ordinary equations enter both systems.

```python
static = model.structure(static=True)
dynamic = model.structure(all_dates=True)
print(static.equations[1])
print(dynamic.equations[1])
print(dynamic.incidence(1))
print(static.blocks, dynamic.blocks)
assert static.equations[1].name == "steady saving"
assert dynamic.equations[1].name == "Euler"
assert dynamic.incidence(1).loc["Euler", "c"]
```

`model_info(incidence,block_dynamic)` uses lead and lag dependencies to group equations after matching current variables. `block_static` collapses dates and applies replacements. Bare `model.structure()` groups current dependencies only. PureMacro reports strongly connected components. Dynare can group consecutive recursive equations into a single block, so block counts and numbering can differ. A complete structural matching cannot establish numerical rank or determinacy.

## 3. Check an off-equilibrium point

At the steady state, production and saving imply \(y=k^\alpha\) and \(k=\alpha\beta y\). Combine them to obtain the positive root \(k=(\alpha\beta)^{1/(1-\alpha)}\).

At the initial guess, output is 0.6 and capital is 0.2. With `alpha=.33` and `beta=.95` the saving residual should be `.2 - .33*.95*.6 = .0119`. Both equations have zero residual at the solution. Checking only the solution could miss an implementation that used the wrong equation.

```python
before, after = [x.result for x in run.invocations if x.command == "resid"]
print(before, after)
np.testing.assert_allclose(before["Euler"], .0119, atol=1e-13)
assert after.abs().max() < 1e-12
assert run.check.is_determinate
assert run.model_diagnostics.static_rank == 4
np.testing.assert_allclose(run.steady.k, (.33*.95)**(1/(1-.33)), atol=1e-12, rtol=0)
```

Like Dynare, `resid` displays the dynamic row label even when it evaluates the static replacement. For the exact source line of that replacement, use `static.equations[1].line`. `check` verifies the expansion point against both systems before examining the roots. A computed steady state alone does not establish a unique solution.

## 4. Try a global policy without changing the file

Local perturbation needs only the Dynare equations. A global approximation also needs decisions, information timing and domains. Put them in a separate `.pm` companion. It can refer to an equation by a quoted label or by its one-based dynamic row number. The same input file remains usable in Dynare.

```python
extended = pm.load(path, companion=refs.joinpath("projection_growth.pm"))
assert extended.source_hashes["model"] == model.source_hashes["model"]
solution = extended.solve(method="declared")
point = np.array([.18, .02])
saving = solution(point)[0]
exact = .33*.95*np.exp(point[1])*point[0]**.33
print(saving, exact)
assert solution.converged and abs(saving-exact) < 2e-6
```

Continue with [nonlinear solution methods](dsge_methods.md) to test 195 states, then [compare accuracy and computing time](method_comparison.md). To specify a household objective, use the [PureMacro Bellman language](dp_unified.md) in a separate file. Dynare does not need to parse any of these extensions.

### Check shock order and the comparison window

With correlated innovations, `stoch_simul(order=1)` takes each impulse from a column of the lower Cholesky factor of the shock covariance, in `varexo` order. If `e_m` and `e_h` have standard deviations 0.007 and correlation 0.66, the first impulse moves market productivity by 0.007 and home productivity by 0.00462. The second moves home productivity by \(0.007\sqrt{1-0.66^2}\) and leaves market productivity unchanged. Reversing the declaration changes these experiments. The model's `fevd()` uses the same ordering for variance shares. The standalone `compute_fevd` requires orthogonal shocks.

At orders two and three, `stoch_simul` uses the same columns for its pruned impulse paths. It applies each vector jointly, preserving nonlinear cross terms. The reported variance shares use the first-order rule at every order. Higher-order response paths here start at the steady state. Dynare’s averaging over random paths can produce different responses.

Use `model.solve(order=1).irf("e_m", size=.007)` on a model containing `e_m` to hold all other innovations at zero. An explicit `sigma` in first-order `stoch_simul` also replaces the declared covariance with independent innovations. PureMacro retains named series for inactive shocks. For a Dynare horizon of 40, compare the first 40 entries, starting at impact. PureMacro includes the additional observation at horizon 40. Compare decision-rule levels against `oo_.dr.ys`, especially if the file omits `steady;`.

## 5. Keep a scalar production function in its own file

A paper may define production outside the model. Here the author calls `net_output` twice, once on inherited capital and once at the steady state. A one-standard-deviation productivity innovation changes output on impact by `.01 * kbar**.33` to first order. Predetermined capital cannot adjust at impact. This gives us an independent check on both the derivative and the timing.

```python
from tempfile import TemporaryDirectory

helper = """function y = net_output(k, z, alpha)
    productive = k.^alpha;
    y = exp(z).*productive;
end
"""
growth = """var y k z;
varexo e;
parameters alpha beta rho;
alpha = 0.33;
beta = 0.95;
rho = 0.8;
external_function(name=net_output, nargs=3);
model;
    y = net_output(k(-1),z,alpha);
    k = beta*alpha*y;
    z = rho*z(-1)+e;
end;
steady_state_model;
    z = 0;
    k = (alpha*beta)^(1/(1-alpha));
    y = net_output(k,z,alpha);
end;
shocks; var e; stderr 0.01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
with TemporaryDirectory() as folder:
    project = Path(folder)
    source = project / "port_growth.mod"
    source.write_text(growth, encoding="utf8")
    (project / "net_output.m").write_text(helper, encoding="utf8")
    compiled = pm.load(source)
    solved = compiled.run()
    response = solved.stoch_simul.irfs["y_e"]
    print(response.head(4))
    kbar = (.33 * .95)**(1 / (1 - .33))
    np.testing.assert_allclose(response.iloc[0], .01 * kbar**.33, atol=1e-12, rtol=0)
```

The Python reader expands `external_function(name=..., nargs=...)` into the equation tree and differentiates it. It reads the neighboring `name.m` as text. Inspect the source hashes and reload after changing a helper.

### A piecewise rule and a scalar root

Output reverts to its long-run level, with bounded feedback for large gaps. Between −0.5 and 0.5 the rule is \(0.55x+0.02x^2\). Its slope at zero is 0.55 and its second derivative is 0.04. Both can be checked without generating data. A second helper solves \(y^2=4\) from a positive starting value. This simple case lets us check that the initial guess leads to the intended root.

```python
MODEL = """var y;
varexo e;
parameters ybar rho;
ybar=2; rho=.55;
external_function(name=feedback,nargs=2);
model;
    [name='output'] y=ybar+feedback(y(-1)-ybar,rho)+e;
end;
steady_state_model;
    y=positive_root(ybar^2);
end;
shocks; var e; stderr .01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
FEEDBACK = """function response=feedback(gap,b)
    change=b*gap;
    if gap <= -0.5
        change=-0.5*b;
    elseif gap < 0.5
        change=curved(gap,b);
    else
        change=0.5*b;
    end
    response=change;
end
function q=curved(x,b)
    q=b*x+0.02*x.^2;
end
"""
ROOT = """function level=positive_root(a)
options=optimset('Display','Final','TolX',1e-10,'TolFun',1e-10);
level=fsolve(@(level)level^2-a,1,options);
"""
with TemporaryDirectory() as folder:
    project = Path(folder)
    source = project / "response_rule.mod"
    source.write_text(MODEL, encoding="utf8")
    (project / "feedback.m").write_text(FEEDBACK, encoding="utf8")
    (project / "positive_root.m").write_text(ROOT, encoding="utf8")
    report = inspect_mod(source, ordered=True)
    assert report.exit_code == 0 and len(report.source_hashes) == 3
    rule = pm.load(source)
    run = rule.run()
    np.testing.assert_allclose(run.steady.y, 2)
    np.testing.assert_allclose(run.stoch_simul.irfs["y_e"], .01*.55**np.arange(9))
    dr = rule.solve(order=2).decision_rules()
    np.testing.assert_allclose(dr.ghxx, [[.04]], atol=1e-12)
    print(dr.ghxx)
```

`feedback` appears in the model and needs a declaration at the top. `positive_root` is used only in `steady_state_model`. The reader finds its sibling file without a declaration. Inspection checks both files without evaluating the root. Loading the model solves the equation using SciPy and requires both convergence and an absolute residual within tolerance. When there are several roots, the initial value matters.

- Use distinct scalar arguments. Assign one output at the end of every path. You can reassign temporary variables and call local functions defined later in the same file. Write each expression on one line and parenthesize chained powers.
- Use a single scalar comparison per `if` or `elseif`. Only the active branch is evaluated. At a switching threshold, perturbation requires compatible derivatives through the requested order. A local approximation describes the neighborhood of the steady state. To study regime crossings, review the scope of the [piecewise solution](occbin_mod.md).
- A separate steady-state helper may contain one anonymous `fsolve` equation with a starting value and optional `optimset` settings for `TolX`, `TolFun` and `Display`. The Python solver runs quietly. Matrices, loops, file access inside a function and supplied derivative routines fall outside the grammar.

### Check a published example

Two original Dynare 7.2 examples use the same Collard growth model. `collard_2001_analytical_steady_state.mod` solves a nonlinear labor equation in a sibling `.m` file, while `collard_2001_theoretical_moments.mod` supplies initial values. Solving both unchanged gives steady labor of 0.29175631. With the shocks correlated at 0.1, the variance shares of capital are 55% and 45%. Dropping the covariance would yield 50% and 50%.

Against Dynare 7.2 in Octave 11.3, the largest absolute differences across both files were below `1.5e-14` for steady levels and theoretical means, `5.1e-14` for covariances, `3.6e-14` for five lagged correlation matrices and `7.2e-13` percentage points for variance shares. Each file supplied 240 comparisons at order two. These checks exclude impulse paths. The optional source script `tools/reference_validation/compare_dynare_collard.py` records source hashes and both engines' values. Review the external execution precautions below before using it.

### A steady state supplied by the model author

If `nk_baseline.mod` and `nk_baseline_steadystate.m` share a directory, `pm.dynare("nk_baseline")` reads both. Inspect `report.source_hashes` before comparing calibrations. For this Dynare 7.2 example, the largest absolute difference was below `5e-13` across 28 equilibrium levels and below `1.1e-13` across 400 first-order impulse responses.

The reader accepts a regular UTF-8 file up to 64 KiB. It recognizes the example's parameter and variable transfer loops, or explicit indexed transfers matching the declared names and positions. Scalar assignments run in order. Supported operations include arithmetic, `exp`, `log`, `sqrt`, rejection guards and a scalar `fzero` with a checked residual. With multiple roots, compare the selected equilibrium at each calibration. The Python bracketing method can select a different root. General loops and execution of arbitrary file contents remain outside the language.

### Does filtering the graph change the economic result?

A one percent innovation raises employment on impact. Each quarter 80 percent of the gap persists. Net hiring is the change in employment. Why does hiring turn negative in quarter two even though employment remains above its steady state? Compare two commands applied to the same equations.

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    file = Path(tmp) / "hiring.mod"
    file.write_text("""
var employment (long_name='Employment gap') hiring;
varexo innovation;
parameters retention;
retention=.8;
model(linear);
  employment=retention*employment(-1)+innovation;
  hiring=employment-employment(-1);
end;
shocks; var innovation; stderr .01; end;
write_latex_parameter_table;
write_latex_dynamic_model;
write_latex_definitions;
collect_latex_files;
stoch_simul(order=1,irf=8,irf_plot_threshold=.011) employment hiring;
stoch_simul(order=1,irf=8,irf_plot_threshold=0) employment hiring;
""", encoding="utf-8")
    study = pm.dynare(file)

document, first, second = study.invocations[-3:]
assert "Employment gap" in document.result
a, b = first.selected_result, second.selected_result
np.testing.assert_allclose(a.to_frame(), b.to_frame())
np.testing.assert_allclose(b.irfs["employment_innovation"], .01*.8**np.arange(8))
assert a.plot() is None
fig = b.plot()
print(b.to_frame("innovation").head(3))
```

At date two the employment gap is 0.008 and net hiring is −0.002. Both series peak in absolute value at 0.01. The first graph therefore has no panels. The second has two. `irf_plot_threshold` keeps a panel when the largest absolute response over the requested dates meets or exceeds the threshold. The default is `1e-10`. Zero includes flat responses to active shocks. The software draws a figure only when you call `plot()`. The data and CSV retain all selected series. The first plotted date is 1 and the first array index is 0.

The three LaTeX writers return strings. `collect_latex_files` combines the latest of each kind from this run in `document.result`. Save it with `Path("hiring.tex").write_text(document.result, encoding="utf-8")`. No directory is scanned. Review mathematical labels before compiling a document from another project.

### Try a published calibration

Download the [pinned DSGE_mod revision](https://github.com/JohannesPfeifer/DSGE_mod/tree/26c21f79e4c6a6b19b18e6330edc5b23489907a4) into `DSGE_mod`. Keep `Gali_2010_calib_target.mod`, its `_steadystate.m` and `solve_calibration.m` together. Run the following optional exercise in that directory's parent.

```text
from puremacro.dsge import read_mod
p = Path("DSGE_mod/Gali_2010/Gali_2010_calib_target.mod")
base = read_mod(p)
for case in (base, base.recalibrate({"hiring_cost_share": .02})):
    assert len(case.source_hashes) == 3
    assert max(abs(case.static_residuals(case.steady_state))) < 1e-10
    result = case.execute_mod_commands().invocations[-1].selected_result
    print(case.parameter_values["psi"], result.irfs["urhat_eps_nu"].iloc[0])
```

The target is hiring costs relative to wages. The routine solves for four quantities and returns zero deviations for the linear equations. A zero residual in a deviation model alone cannot verify the calibration. Check the level identities too. With `q = 1 − β(1 − δ)`, marginal revenue product `m` and target `s`, the wage satisfies `w = m − qG`. Hence hiring costs satisfy `G = sm/(1 + sq)`. The tests independently recover the remaining quantities and check the response to a change in the target.

PureMacro recognizes specific scalar solver calls with guards, a two to four equation square solver with a checked sibling function, and a column solve `(I−P)x=b` of size at most eight. It checks terminal log conversions and zero-deviation transfers. It uses the portable tolerance branch of the recognized version test. Console diagnostics are checked silently. General MATLAB conditionals and matrix programs still require a separate port.

The validation scripts under `tools/reference_validation` check the pinned inputs before comparison. `compare_dynare_direct.py` records the Octave reference changes separately. Octave cannot run the original MATLAB version check for the target calibration and its solver also needed another starting point. The Python run used all three original files. `check_chari_steady.py` tests the Chari steady state alone with an intercept computed in Python.

## 6. Run a reviewed project in Dynare

**Optional, with host execution.** The next two examples are manual alternatives. Review the whole project first. Setting `trusted=True` or `--trusted` runs host code with your account's permissions. A working copy protects against accidental relative writes to your source, but code can still access your other files and the network. Ordinary `pm.load` and `run` never dispatch to the host.

Save the `growth` and `helper` strings from the first exercise in section 5 as `external/port_growth.mod` and `external/net_output.m`. Install Dynare and Octave, then set `DYNARE_MATLAB` to the folder containing `dynare.m` or pass `dynare_path`. Choose a new output directory. By default only the model file is copied. Specify a dedicated `project_root` for helpers, data and includes. Projects with symbolic links are refused.

```text
from puremacro.dsge import run_dynare

path = Path("external/port_growth.mod")
native = run_dynare(path, trusted=True, project_root=path.parent, outdir="review")
print(native.compare(pm.load(path)))
```

```bash
puremacro-dynare external external/port_growth.mod --trusted --project-root external --outdir review_cli --compare --tol 1e-10
```

The reviewed example ran under Dynare 7.2 and Octave 11.3. The largest difference among the 24 responses was below `7e-14`. The `engine="matlab"` adapter still needs a live MATLAB test. Omit `--compare` for scripts that require host code. Inspect the native log and project outputs. The returned `steady` and `irfs` summarize the final `oo_.dr.ys` and `oo_.irfs` when available. A successful host exit alone says nothing about Python compatibility.

`compare` requires the same source hashes, defines and selected labels, no parameter overrides, and one final first-order `stoch_simul` with zero simulated periods. It reports the largest absolute differences by quantity over common dates, with impact at zero. Choose a tolerance that reflects the units and conditioning of the model. A missing series or horizon mismatch requires investigation.

## 7. Pick the next check

- For [linear OccBin files](occbin_mod.md), compare the path to the unconstrained solution and inspect the dates on which each constraint binds. A surprise in period 3 must leave the forecasts made in period 2 intact.
- For [estimation](dynare_estimation_workflow.md), authorize the directory containing the declared CSV with `run(data=Path("curso"))`. Check the exact series and sample before interpreting [posterior estimates](dynare_posterior.md). Different random generators give different draws even with a shared seed.
- For other programs, review all findings from `inspect_mod`. Keep the original file, execute the command sequence with `run` and check [numerical agreement](dynare_comparison.md) before relying on a port.
