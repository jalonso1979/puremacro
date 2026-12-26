> 🇬🇧 English · 🇪🇸 [Español](es/dp_robustness.md)

# Can you tell who gains from the reform?

[Download the notebook](tutorials/dp_robustness.ipynb) · [Dynamic model guide](dynamic_models.md)

This development example needs the checkout containing `Economy.robustness`. Run `python -m pip install -e . matplotlib` from its root in the notebook environment. The published 7.1.0 wheel supports [the underlying economy](dp_economy.md).

Raise the payroll tax from 5% to 10% and return the proceeds equally. In the packaged model, the first two tax rates are 5% and about 7.14%. At date 2 the rate reaches 10% permanently. Can the government claim that households in **every** initial productivity group gain on average?

## Separate three questions

1. Does the reform raise welfare before initial wealth and productivity are known? `welfare` measures the permanent percentage change in baseline consumption that gives the same expected utility as the reform.
2. How many people gain? `winners`, `losers` and `unresolved` are percentages of the initial population. A household with an absolute consumption equivalent at or below 0.0001% enters the unresolved group.
3. Which initial groups gain on average? For shock state \(j\), the study calculates
   \[
   g_j=\frac{\sum_{i,a}\mu_0(i,a,j)\,\mathrm{CEV}(i,a,j)}
                   {\sum_{i,a}\mu_0(i,a,j)} .
   \]
   \(i\) indexes permanent household types when present. This conditional mean of individual consumption equivalents generally differs from the equivalent computed from group expected utility. Here `group_2` is the highest initial efficiency state. Inspect `study.metadata["efficiency"]` for other models.

```python
from importlib.resources import files
from pathlib import Path

import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/redistribution.mod")))
model = pm.load(source, params={"reform_tax": 0.10})
study = model.robustness(
    grids=[240, 480], horizons=[160, 220], tolerances=[1e-8],
    outcomes=["welfare", "winners", "group_welfare"],
    threshold_percent=0.0001, stability_pp=0.01,
)
print(study.summary())
print(study.runs[["nodes", "periods", "status", "group_2", "market_error", "euler_max"]])
assert study.runs.status.eq("ok").all()
assert study.assessment.loc["welfare", "verdict"] == "stable"
assert study.assessment.loc["group_2", "direction"] == "sign change"
```

Each combination starts from its own stationary equilibrium. The number of nodes changes inside the grid constructor alone, preserving curvature and endpoints. Other equations, parameters and the reform calendar stay fixed. The tolerance controls market clearing. Household EGM, Euler and terminal tolerances remain those of the model. Tightening market clearing alone can leave approximation error nearly unchanged.

## Hold everything else fixed

```python
import matplotlib.pyplot as plt

print(study.sensitivity())
for axis in ("nodes", "periods"):
    changes = study.contrasts(axis)
    print(axis, changes[["before", "after", "ok", "welfare", "group_2"]])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, outcome in zip(axes, ("welfare", "group_2")):
    study.plot(outcome, ax=ax)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
plt.show()
```

`study.sensitivity()` reports the largest absolute change for each axis and counts the matched pairs that solved. Every difference in `contrasts` is the second value minus the first in percentage points. Grid size, horizon and upper bound increase. Tolerances go from looser to tighter. An unsuccessful cell breaks the comparison on both sides. Inspect `study.runs.error` for the solver's explanation. For instance, `model.robustness(horizons=[4, 160])` reports the terminal mismatch at four dates. Lengthening the simulation lets the distribution approach its new stationary value.

To reproduce the full experiment, set `grids=[240, 480, 960, 1920]` and `tolerances=[1e-8, 1e-10]` in the first cell. With 220 dates and tolerance \(10^{-8}\), we obtain the following rounded values.

| Asset nodes | Ex-ante CEV (%) | Mean CEV in group 2 (%) | Winners (%) |
|---:|---:|---:|---:|
| 240 | 0.351869 | +0.001216 | 84.738 |
| 480 | 0.350701 | −0.000254 | 84.663 |
| 960 | 0.350720 | +0.000020 | 84.627 |
| 1,920 | 0.350659 | −0.000012 | 84.682 |

Across all 16 runs the aggregate gain remains near 0.35%. The two finest grids put the highest group's mean inside the reporting band, on opposite sides of zero. A claim that every initial group gains would go beyond the evidence. The ordering of the three group means survives all 16 solves. A stable ordering can coexist with an uncertain sign.

## Decide what is precise enough

- `threshold_percent` sets the indifference band for each household. It also flags near-zero welfare means and close pairwise rankings. `stability_pp` sets the largest acceptable range across runs in percentage points. Decide on these values from the question you intend to answer. Neither provides a proof of convergence.
- A single successful run is `untested`. A failed run makes the study `incomplete`. A large probability at the highest asset node triggers `boundary`. For permanent types the test uses the largest within-type probability. Try `upper_bounds=[180, 240]`, which rescales the distance from the borrowing limit. Raise the node count as well to check the effect of spacing.
- `study.rankings` compares pairs within the same family. Add `"type_welfare"` to `outcomes` for [a model with different discount factors](dp_household_types.md). Those entries are ex-ante consumption equivalents within each type. A reversal requires observing both orderings beyond the band.
- The method supports coupled one-asset economies with a declared transition. Automatic changes in node count require a single three-argument `linspace`, `geomspace` or `logspace` in the asset expression. A temporary scalar intervention that lasts until the horizon would change the experiment. Supply its dated vector before varying the horizon.

## Save a replication record

```python
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    root = Path(folder)
    study.export(root / "runs.csv")
    table = study.export(root / "robustness.tex")
    report = study.export(root / "study.json")
    print(table.read_text(encoding="utf-8"))
    print(json.loads(report.read_text(encoding="utf-8"))["metadata"]["source_hashes"])
```

Replace the temporary directory with a project directory to keep the outputs. CSV stores every attempt, LaTeX summarizes the results, and JSON adds rankings, thresholds, calibration and software versions. Loading through `pm.load` also records file hashes and overrides. Archive the actual model files alongside the report.

**Exercise.** Suppose the question is whether a majority gains. Even when the exact winning share varies by more than 0.01 percentage points, do its extremes ever straddle 50%? Repeat with a larger indifference band. Explain which findings depend on the reporting convention.
