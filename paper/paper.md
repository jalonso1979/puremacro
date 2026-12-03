---
title: "puremacro: macroeconometrics and quantitative macroeconomics on the core scientific-Python stack"
tags:
  - Python
  - macroeconomics
  - econometrics
  - structural VAR
  - local projections
  - heterogeneous agents
  - reproducibility
  - Pyodide
authors:
  - given-names: Jorge
    surname: Alonso Ortiz
    orcid: 0000-0002-5941-9928
    corresponding: true
    affiliation: 1
affiliations:
  - name: Instituto Tecnológico Autónomo de México (ITAM), Mexico City, Mexico
    index: 1
    ror: 029md1766
date: 3 December 2026
bibliography: paper.bib
---


<!-- Release evidence refers to v6.7.0 (03fc0512). Refresh measurements on the
     submission revision following RELEASING.md §6.5. -->

# Summary

`puremacro` is a Python library for empirical macroeconomics and for solving
quantitative macroeconomic models (\autoref{fig:graphical_abstract}). It gives
researchers, instructors and students one consistent interface to the field's
standard methods, and a way to check the library's numbers on the machine that
produces them.

![Empirical and structural methods in the library and the Python packages they use.\label{fig:graphical_abstract}](figures/graphical_abstract.png){ width=100% }

For example, a researcher can estimate how output responds to a tax change,
compare the response across methods, or examine what a household saving model
predicts about wealth inequality. The library covers vector autoregressions
[@sims1980], structural identification [@blanchardquah1989; @uhlig2005;
@rubioramirez2010; @antolindiaz2018; @mertensravn2013], and local projections
[@jorda2005]. In version 6.7.0 a researcher can also condition a forecast on a
specified path for one variable or examine how weak instruments affect confidence
sets for a shock response.

For models of household decisions, researchers write down states, choices, rewards,
and constraints as equations. The library can solve such models by value-function
iteration or endogenous grids [@carroll2006], among other methods. A model with
aggregate risk can use a Krusell–Smith iteration [@krusellsmith1998]. The data
layer reads survey microdata and their replicate weights so users can quantify
sampling uncertainty in the moments they compare with a model.

The estimators and solvers use NumPy [@numpy2020], SciPy [@scipy2020], pandas
[@mckinney2010] and Matplotlib [@hunter2007]. The library ships no native
extensions of its own. Pyodide [@pyodide] supplies WebAssembly builds of the
numerical dependencies, making it possible to run the same examples in a browser.

# Statement of need

An applied macroeconomist's toolkit typically spans several ecosystems.
Python's statsmodels [@statsmodels2010], arch [@arch] and linearmodels
[@linearmodels] cover time series and panel econometrics. Researchers also use
MATLAB toolboxes or R packages such as vars and lpirfs for time series
[@pfaff2008; @adammer2019], Dynare under MATLAB or GNU Octave for DSGE
analysis [@dynare2024], and Python toolkits for heterogeneous-agent models
[@auclert2021; @carroll2018hark; @quantecon2024]. Each tool
has its strengths, but combining them requires several installations, languages
and conventions, sometimes with a commercial licence. Installation problems
consume class time, and students' managed laptops or tablets may not support
the full stack.

`puremacro` is written for instructors, students and applied researchers in
macroeconomics. It puts common estimators and models behind one
set of conventions (shared arguments such as `lags`, `horizon` and `ci`, and
immutable result objects with plotting and table export) and ships the evidence
needed to trust its output: galleries of checks that users can run themselves.
For instance, a structural model and a household survey can both expose a
weighted distribution to the same moment estimators. This lets a researcher
compare wealth concentration under a common definition and trace a discrepancy
back to the model, data, or estimator.

# State of the field

statsmodels, arch and linearmodels are the reference Python implementations of
reduced-form time series, conditional volatility and panel and
instrumental-variable estimation. `puremacro` uses outputs from these packages as
numerical reference points. Its structural methods include sign, sign–zero,
narrative and external-instrument restrictions. For economic models, Dynare, the
sequence-space Jacobian toolkit, HARK and QuantEcon.py provide specialised
solvers. Dolo [@dolo] lets researchers declare models in files and solve them by
time iteration. The contribution of `puremacro` is to make empirical and model
calculations available together under the dependency constraints described below.

The browser presents an additional constraint. Each dependency that uses
compiled code needs a compatible WebAssembly build. Sharing the scientific stack
already provided by Pyodide limits the number of separately distributed builds
required to run a course exercise or reproduce a calculation.

Contributing individual estimators upstream would leave each host package with
its own dependency graph. Maintaining a common library lets us test the full
path from survey or time-series data to model comparisons in one environment.

# Software design

The overall modular architecture is illustrated in \autoref{fig:architecture}.

![Domain interfaces call numerical routines shared across CPython and Pyodide.\label{fig:architecture}](figures/architecture_schematic.png){ width=90% }

**An import invariant.** Library modules import NumPy, SciPy, pandas and
Matplotlib (plus requests, in the data layer) at module scope; anything else is
imported only when available. Two tests enforce the rule against the packages most
likely to leak in.
The first imports each of the 773 shippable library modules (examples, teaching helpers,
text-scraping sources and optional Numba kernels are excluded) and fails if
statsmodels, linearmodels, arch or the scraping packages bs4, pdfplumber and pypdf
have entered `sys.modules`. The second repeats the sweep with those packages
blocked, so a module that needs them fails in continuous integration (CI) even
where they are installed. The
wheel is pure Python, and its base install adds only requests to the four core
libraries.

**Oracles that do not ship.** Several optional packages serve as references for the test suite. Repository scripts run statsmodels, arch, linearmodels and
esda once on fixed inputs and store their outputs as package data, so the
validation gallery can compare against them without importing them; an opt-in test
marker recomputes the stored outputs with the installed packages to detect drift.

**Degrading rather than failing.** Where an external tool does better, `puremacro`
uses it if present: seasonal adjustment calls X-13ARIMA-SEATS through statsmodels
when both are installed and otherwise falls back to a native X-11. A `runtime`
module detects the host (CPython or Pyodide) and the four capabilities that differ
away from a workstation (sockets, Parquet, threads and a
writable filesystem), and offers opt-in adaptations such as a browser `fetch`
transport. Some solvers have optional Numba kernels and experimental MLX and CuPy
paths; NumPy remains the reference path, tested in CI.

**Costs.** Keeping a NumPy implementation requires maintaining numerical kernels that other
toolkits compile with a just-in-time compiler. Some model derivatives must also
be coded by hand. The browser is a
best-effort target rather than a supported one: Parquet and Excel files need
engines that not every Pyodide distribution provides. On December 3, 2026, a Node.js harness installed the published 6.7.0 wheel
and ran all 116 validation-gallery cases in Pyodide 0.28.3. Every case passed.
This exercises the numerical runtime. Browser interaction and rendering require
separate checks.

**Scale.** Release 6.7.0 contains 997 package Python modules and approximately
391,000 lines of Python, including 773 shippable library modules checked by the
import sweep. The default suite collected more than 24,800 tests. CI runs the
default selection on Linux, macOS and Windows under Python 3.11–3.13; slow,
reference and replication tests run weekly and on release tags, where they gate publication.
Before each release tag, a script checks the suite against a recorded baseline,
the import invariant and a snapshot of the public API.

## Verification

These counts describe the 6.7.0 release.

The validation gallery, `puremacro.validation.scorecard()`, runs 116 checks across
16 subsystems using bundled reference data. All passed on the release tree (\autoref{fig:scorecard}). The checks differ in strength, and each records
its reference. Twenty-two compare against an external reference: stored outputs of
statsmodels, arch, linearmodels and esda, SciPy results computed at run time, or a
published table. Agreement with independent implementations is typically at
machine precision (median relative difference of order $10^{-15}$); the exception
is GARCH, whose estimates differ from arch's by up to 0.35% because the two
packages use different optimisers. Thirty-one checks compare against analytical
results and 63 test internal consistency.

A separate replication gallery, `puremacro.replication.scorecard()`, reproduces
published estimates of the return to schooling [@card1995], a textbook logit of
married women's labour-force participation on Mroz's [-@mroz1987] data, and the
output effect of tax changes [@romer2010], and two qualitative predictions of
incomplete-markets models [@huggett1993; @aiyagari1994]: the equilibrium interest
rate lies below the rate of time preference and falls as income risk rises. Most model solvers (sequence-space, continuous-time, spatial,
and climate) are covered by unit tests but not yet by gallery checks.

![The validation gallery of `puremacro`: 116 checks in 16 subsystems, by kind of reference; all pass. *External reference*: stored outputs of statsmodels, arch, linearmodels or esda, SciPy computed at run time, or a published table. *Analytical result*: a closed form, or an effect planted in simulated data. *Internal consistency*: agreement between alternative algorithms, identities that correct output must satisfy, or recovery of parameters from simulated data. Regenerate with `python paper/make_scorecard_fig.py`.\label{fig:scorecard}](scorecard.png){ width=80% }

# Research impact statement

*Developer-produced analysis.* The released
[SCF calibration example](https://github.com/jalonso1979/puremacro/blob/v6.7.0/puremacro/examples/scf_aiyagari.py)
compares an Aiyagari economy [@aiyagari1994] with the Survey of Consumer Finances.
It chooses the discount factor to match median household wealth divided by
median household income. In the documented 2025 survey run, the resulting model
Gini was 0.591 against the survey estimate of 0.824. The example reports this
untargeted discrepancy alongside survey standard errors and records whether
each calibration target was attainable. This is a worked application supplied by
the developer. The author knows of no separate research paper or research workflow
using the package as of December 2026.

*Teaching.* The library was written for, and is used in, the author's course
*Macroeconomía Avanzada* at ITAM, whose Fall 2026 edition builds its computational
material on it. The course's 22 Spanish lesson notebooks are in the repository
(`notebooks/course`), and 20 of them call `puremacro` directly.

*Reproducible material.* The repository contains 77 bilingual (English/Spanish)
pairs of worked-example notebooks; all of them, with the lesson notebooks, are also
published as a JupyterLite [@jupyterlite] site that runs them in the browser.

*Community readiness.* The package is released on PyPI under the MIT licence, with
documentation at <https://jalonso1979.github.io/puremacro/>, contribution
guidelines, and CI on three operating systems.

# AI usage disclosure

Anthropic's Claude models through Claude Code generated or co-wrote code,
tests, documentation, notebooks and drafts of this manuscript. In the
6.7.0 release history, 513 of 1,013 commits carry a Claude co-author
trailer. Those trailers identify Claude Opus 5, Opus 5.5, Fable 5, Fable
5.1 and Sonnet 5.5. Google's Jules coding agent contributed 28 commits,
including refactoring and test improvements. OpenAI Codex (GPT-6) assisted
with software development, tests, documentation, and manuscript revision
during development toward 7.0.0. Automated checks compare numerical results
with stored reference outputs, published values, and analytical identities.

<!-- AUTHOR: Complete the disclosure for the private development period and
     public work without trailers, including any additional tools, versions,
     uses and the Jules model/version if known. Confirm the human review,
     editing and validation actually performed and who made the core design
     decisions. Record these facts in the disclosure after review. Confirm
     identity/ORCID, funding and potential conflicts, and review the evidence
     of actual research use with the screening criteria in RELEASING.md §6.
     Update the date on the submission revision. -->

# Acknowledgements

The author thanks the scientific-Python and Pyodide communities, whose work makes
a browser-capable macroeconomics library possible.

# References
