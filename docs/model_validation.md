> 🇬🇧 English · 🇪🇸 [Español](es/model_validation.md)

# How much confidence should I place in a policy?

Start here after installing the candidate in a fresh Python 3.11+ environment. From the directory containing the wheel run `python -m pip install ./puremacro-7.1.0rc1-py3-none-any.whl matplotlib`. The examples below use packaged models and work outside the checkout. Once a stable release containing these features is available, use `python -m pip install "puremacro>=7.1" matplotlib`.

## Diagnose a model before committing to a long solve

Load a growth problem. Try a deliberately unsuitable method. The income-fluctuation EGM implementation requires an affine asset budget. Capital enters the planner's production technology nonlinearly.

```python
from importlib.resources import files
import puremacro as pm

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("growth.mod")
model = pm.load(source, params={"nodes": 101})
print(model.diagnose())
probe = model.diagnose(method="egm")
print(probe)
assert not probe.passed
```

`load` rejects invalid syntax. On a parsed model, `diagnose` checks the proposed solve without computing a dynamic policy. Read the scope messages. A large payoff array can exceed the preflight budget. A continuous effort control is sampled at three points. A price interval test checks the endpoints. A Dynare file may require a static steady-state solve. Static rank is a local numerical test, and a missing normalization or a unit root can also explain a weak direction.

## Check accuracy on two grids

Interpret the next tolerance as 0.005 units of capital. In this example the 101-node solution passes the discrete optimality test but changes too much when we add nodes.

```python
solution = model.solve(method="policy_iteration")
print(solution.report())
fine = pm.load(source, params={"nodes": 201}).solve(method="policy_iteration")
check = solution.validate(refined=fine, policy="k(+1)",
                          tolerances={"refinement": .005},
                          required=["optimality", "refinement"])
print(check)
assert not check.passed and solution.validate().passed
```

`validate()` returns a structured report. `report()` formats it as text. A pass applies to the tests actually run. Warnings and unavailable tests stay visible. Use `required` to fail if a specific check is missing. `strict=True` or `check.require()` raises on failure. Unknown tolerance names raise an error. Limits are absolute in the stated units. A smaller iteration tolerance cannot add grid points.

Refinement compares stationary single-state solutions of the same DP file. Keep the shock process and calibration fixed apart from the node count. The check interpolates the fine policy at the coarse nodes. Use it for continuous quantities. For discrete switching dates use `dp.refine_decision`. A small policy difference supplies evidence of stability, while a common modeling error can affect both grids.

## Keep failed evidence

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    path = check.export(Path(folder) / "growth.json")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    assert evidence["metadata"]["source_hashes"] == model.source_hashes
    print(evidence["metadata"]["versions"])
    print([c for c in evidence["checks"] if c["status"] == "fail"])
```

The temporary directory keeps this example repeatable. Use `solution.export("run-001.json")` for a lasting file. Existing files are protected. Export the report itself to preserve custom tolerances and the comparison. The record includes versions, SHA-256 fingerprints by input role, fixed overrides, solver settings and check results. Keep the original inputs with it. It cannot reconstruct arbitrary Python callbacks. Review parameters, innovations and estimation targets before sharing. A change to a Dynare include requires reloading the model.

## Check the economics

```python
household = pm.load(examples.joinpath("household.mod")).solve()
print(household.validate(required=["euler", "stationarity"], strict=True))
portfolio = pm.load(examples.joinpath("portfolio.mod")).solve()
print([c for c in portfolio.validate().checks if c.status == "fail"])
assert portfolio.raw.converged and not portfolio.validate().passed
```

The one-asset report uses the same on-grid checks as `puremacro.validation.audit_result`, including the Euler inequality at the borrowing limit and a forward step of the distribution. The two-asset report also tests midpoint portfolios between grid nodes. On the deliberately coarse example, iteration converges but the worst midpoint violation is about 0.072 against a 0.01 target. [Refine the portfolio](dp_portfolio.md) and examine upper-bound mass separately.

| Result | What to inspect |
| --- | --- |
| Discrete Bellman | `bellman` is the solver's recorded residual. `optimality` recomputes the best action on eligible stationary grids up to two million entries. Some engines provide only the recorded residual. |
| One or two assets | `euler` uses normalized marginal conditions. The portfolio midpoint test samples up to 32 intervals per axis. Reported boundary mass is a reason to extend a grid. |
| Dynare | Local checks cover determinacy and linear equations when available. `compare()` assesses global KKT residuals and domain closure. Local approximation errors appear separately. |
| HA, OLG and named markets | Inspect signed market and resource errors, terminal discrepancies and borrowing constraints where available. The summary uses recorded economic residuals. Enter signed checks such as `treasury=revenue-rebate;`. |
| Distributional welfare | Read gains, losses and unresolved mass together. Tighten the solve and vary the reporting threshold before interpreting a reform. |

## Check what the data can distinguish

```python
jobs = pm.load(examples.joinpath("job_flows.mod"))
print(jobs.diagnose(parameters=["beta", "find"], moments=["U"]))
fit = jobs.estimate(bounds={"beta": (.90, .98)}, targets={"U": .17})
print(fit.report())
assert fit.rank == 0 and not fit.validate().passed
```

Two parameters and one moment fail the order condition. Even with one parameter, the unemployment rate can be locally flat in patience. Rank zero means that the reported estimate is not informative about that parameter here. For automated fits use `puremacro-dp job_flows.mod --fit design.json --format json --require-identified`. Exit status 2 indicates deficient rank, 1 indicates an execution error, and 0 indicates success. Full local rank does not establish global identification. [Build an estimation design](dp_estimation.md) or [compare four solution methods](methods_lab.md).
