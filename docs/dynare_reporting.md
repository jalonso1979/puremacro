> 🇬🇧 English · 🇪🇸 [Español](es/dynare_reporting.md)

# Check an impulse response before sharing the report

[Download the notebook](tutorials/dynare_reporting.ipynb)

A shock raises productivity on impact. How much of that change survives a year? Use PureMacro 7.4.0 to carry the dates, graph and table from a Dynare file into Python. The curve is a model prediction. It uses no historical observations.

## Start with an answer you can verify

Suppose log productivity follows an AR(1) with persistence 0.8. A one-standard-deviation shock moves productivity by 0.01 log points. The effect after three more quarters should be 0.00512. Use the file unmodified with `pm.dynare` and test that prediction against the table.

At horizon \(h\), the response is \(0.01(0.8)^h\), with \(h=0\) at impact.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import puremacro as pm

folder = TemporaryDirectory()
source = Path(folder.name) / "productivity.mod"
source.write_text("""
var a;
varexo e;
parameters rho;
rho = 0.8;
model(linear);
  a = rho*a(-1) + e;
end;
shocks;
  var e; stderr 0.01;
end;
stoch_simul(order=1, irf=12) a;
send_irfs_to_workspace;
s = dseries();
s = [s dseries(a_e, 2025Q1, 'productivity')];
r = report();
r = r.addPage('title', 'Productivity');
r = r.addSection('cols', 1);
r = r.addGraph('data', s.productivity, 'title', 'a', ...
               'showZeroLine', true, 'yTickLabelPrecision', 4);
r = r.addTable('range', 2025Q1:2025Q4, 'precision', 5);
r = r.addSeries('data', s.productivity);
r.write();
r.compile();
""", encoding="utf-8")

inspection = pm.dynare.inspect(source)
assert inspection.exit_code == 0, inspection.suggestions()
result = pm.dynare(source)
table = result.report.tables[0]
print(table)
np.testing.assert_allclose(table.productivity, 0.01 * 0.8**np.arange(4))
```

The last row of 2025 reports **three** quarters after impact. For the effect after four quarters, inspect `result.report.series["s.productivity"].iloc[4]`. It is 0.004096. The quarterly table keeps its numerical precision even when the PDF rounds the displayed values.

## Export on your terms

The Dynare statements `write()` and `compile()` produce PDF bytes in memory. A Python caller selects the file destination. To keep the report, choose a permanent path before the last cell removes the temporary directory.

```python
pdf = Path(folder.name) / "productivity.pdf"
result.report.save(pdf)
assert pdf.read_bytes().startswith(b"%PDF-")
print(result.report.pages, len(result.report.series["s.productivity"]))
```

The command line also exports the PDF and one CSV per table with `puremacro-dynare execute productivity.mod --outdir results`. The reporting grammar accepts named quarterly series, page titles, graph and table sections, vertical space, date ranges and display precision. The Python layout uses Matplotlib. It does not run TeX, write a MATLAB workspace or execute arbitrary methods. Unsupported options and ambiguous shock names stop inspection.

## Separate the model from the request for a sample

The next file requests 500 periods. Ask for the theoretical response explicitly. The code never calls the command that generates a sample.

```python
request = Path(folder.name) / "sample.mod"
request.write_text(source.read_text().split("stoch_simul")[0] +
                   "stoch_simul(order=1, periods=500, irf=12) a;")
study = pm.dynare.theoretical(request)
assert study.requested_periods == 500
np.testing.assert_allclose(study.irfs["a_e"], result.report.series["s.productivity"])
print(study.omissions)
folder.cleanup()
```

`pm.dynare.theoretical(path)` reads the structure through the first `stoch_simul` and applies the declared order. Use `order=1` to request linear responses explicitly. The horizon defaults to 40 if the file requests zero. Check `omissions` and `requested_periods`. Subsequent estimation, plotting or host commands are outside this calculation. A unit root can allow a response path when unconditional moments do not exist.

## Check the original Dynare example

Run `pm.dynare("dynare-7.2/examples/reporting/collard_2001_reporting.mod")` on the original [Dynare 7.2 examples](https://www.dynare.org/release/source/dynare-7.2.tar.xz). The two pages each contain six graphs and a nine-quarter table. Index 30 is 2022Q1 because the impact date is 2014Q3. Preserve the declared shock order for the recursive covariance factorization.

At second order the convention matters. PureMacro evaluates a pruned decision rule on one impulse and subtracts the zero-shock baseline. Dynare's usual higher-order IRF calculation averages over random histories. For a like-for-like comparison, `tools/reference_validation/compare_dynare_theoretical.py` uses Dynare's pruned decision rule and the same deterministic baseline. In this case the largest absolute difference over the 108 table entries was below `7e-15`. The comparison checks numerical values. The PDF layout can differ from the TeX report.

See [running original files](dynare_examples.md) for estimation, adjustment costs, Ramsey policy and heterogeneous households.
