---
title: "puremacro: macroeconometrics and quantitative macroeconomics on the core scientific-Python stack"
tags:
  - Python
  - macroeconomics
  - econometrics
  - DSGE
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
date: 25 December 2026
bibliography: paper.bib
---


<!-- Release evidence refers to v7.3.0 (2026-12-25). Set front-matter date to
     25 January 2027 (or the submission date) and record the tagged commit hash
     on the submission revision following RELEASING.md §6.5. -->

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
@rubioramirez2010; @antolindiaz2018; @mertensravn2013; @stockwatson2018], and
local projections [@jorda2005], together with conditional scenario forecasts and
weak-instrument-robust confidence sets [@andersonrubin1949; @oleapflueger2013].

For dynamic equilibrium and household models, version 7.3.0 provides two entry
points requiring no external solver runtime. `puremacro.dynare` parses and executes
a documented subset of Dynare `.mod` programs [@dynare2024] in pure Python—covering
pruned perturbations up to third order, multi-constraint occasionally binding
regimes, polynomial adjustment costs, and exact diffuse Kalman likelihoods with
analytical scores—without MATLAB or GNU Octave. `puremacro.load` and
`puremacro.dp` compile declarative Bellman and general-equilibrium specifications
to value-function iteration, policy iteration, or endogenous grids [@carroll2006],
alongside multi-state one- and two-asset sequence-space heterogeneous-agent New
Keynesian (HANK) solvers [@auclert2021], implicit continuous-time upwind
Hamilton–Jacobi–Bellman (HJB) schemes [@achdou2022], and Krusell–Smith aggregate
risk [@krusellsmith1998]. Survey microdata readers preserve replicate weights so
users can quantify sampling uncertainty in moments compared against a model.

The estimators and solvers use NumPy [@numpy2020], SciPy [@scipy2020], pandas
[@mckinney2010] and Matplotlib [@hunter2007]. The library ships no native
extensions of its own, and Pyodide [@pyodide] supplies WebAssembly builds of the
numerical stack so examples also run in a browser.

# Statement of need

An applied macroeconomist's toolkit typically spans several ecosystems:
statsmodels [@statsmodels2010], arch [@arch] and linearmodels [@linearmodels] in
Python; R packages such as vars and lpirfs [@pfaff2008; @adammer2019]; Dynare
under MATLAB or GNU Octave for DSGE analysis [@dynare2024]; and specialised Python
toolkits for heterogeneous-agent models [@auclert2021; @carroll2018hark;
@quantecon2024]. Combining them requires multiple installations, languages and
conventions, sometimes with a commercial licence. Installation friction consumes
class time, and students' managed laptops or tablets may not support the full
stack.

`puremacro` puts common estimators and structural solvers behind shared argument
conventions (`lags`, `horizon`, `ci`) and immutable result objects implementing a
common tabular export protocol (`.summary()`, `.to_frame()`, `.to_latex()`,
`.to_typst()`, `.to_markdown()`) across over 93% of result classes, paired with
self-validation galleries users can run locally. Zero-pickle `.pmstudy` archives
(`puremacro.study`) package specifications, data digests and diagnostics, while a
standard-library Model Context Protocol server (`puremacro-mcp`) exposes 22
bounded inspection, estimation and auditing tools over stdio. Because structural
models and household surveys both expose weighted distributions to the same moment
estimators, users can compare wealth concentration under a single definition and
trace discrepancies to the model, data, or estimator.

# State of the field

statsmodels, arch and linearmodels are the reference Python implementations of
reduced-form time series, conditional volatility and panel or
instrumental-variable estimation; `puremacro` uses their outputs as numerical
reference points while adding sign, sign–zero, narrative and external-instrument
SVAR and local-projection methods. For quantitative models, Dynare, the
sequence-space Jacobian toolkit, HARK, QuantEcon.py and Dolo [@dolo] provide
specialised solvers. `puremacro` contributes a unified pure-Python environment
combining empirical estimators, native execution of supported Dynare `.mod`
programs (`puremacro.dynare`), and declarative household and general-equilibrium
solvers (`puremacro.load`) within the dependency budget required by WebAssembly.

In a browser, every dependency with compiled code requires a matching WebAssembly
build. Restricting runtime dependencies to the scientific stack already distributed
with Pyodide allows one pure-Python wheel to support empirical and structural
workflows from survey or time-series data to model evaluation.

# Software design

The modular architecture is shown in \autoref{fig:architecture}.

![Domain interfaces call numerical routines shared across CPython and Pyodide.\label{fig:architecture}](figures/architecture_schematic.png){ width=90% }

**An import invariant.** Library modules import only NumPy, SciPy, pandas and
Matplotlib (plus requests in the data layer) at module scope; optional packages
are imported lazily. Subpackage hubs use PEP 562 lazy attribute loading, keeping
cold subpackage imports within 25 internal modules and deferring Matplotlib until
`.plot()` is called. Two CI tests enforce the rule across all 893 shippable
library modules (excluding examples, teaching helpers, text-scraping connectors and
optional accelerator kernels): the first fails if importing any shippable module
loads statsmodels, linearmodels, arch, bs4, pdfplumber or pypdf into
`sys.modules`, and the second repeats the sweep with those packages blocked.

**Oracles that do not ship.** Repository scripts run statsmodels, arch,
linearmodels and esda once on fixed inputs and bundle their outputs as package
data, allowing the validation gallery to check parity without importing them; an
opt-in `reference` marker recomputes those references to detect upstream drift.

**Degrading rather than failing.** Seasonal adjustment calls X-13ARIMA-SEATS
through statsmodels when available and falls back to native X-11 otherwise. A
`runtime` module detects CPython versus Pyodide capabilities (sockets, Parquet,
threads and writable filesystems) and provides zero-pickle `.pmz` archives.
Optional Numba, MLX and CuPy kernels (`puremacro[accel]`) accelerate two-asset
HANK, sovereign-default and particle-filter hotspots while NumPy remains the
CI-verified reference path.

**Costs.** Pure-Python and NumPy execution requires maintaining vectorised kernels
and analytical derivatives by hand, and browser execution remains best effort where
Pyodide distributions omit Parquet or Excel engines. On December 3, 2026, a
Node.js harness ran all 116 validation cases then shipped in the published 6.7.0
wheel under Pyodide 0.28.3 with zero failures, and the release workflow gates
publication on a Node-hosted Pyodide smoke suite exercising empirical estimators,
`puremacro.load` and `puremacro.dynare`.

**Scale.** Release 7.3.0 comprises 1,111 package Python modules (~456,000 lines of
Python), including 893 shippable modules checked by the import sweep. The default
suite collects 28,613 tests (28,888 including opt-in markers). CI runs across
Linux, macOS and Windows on Python 3.11–3.14; slow, reference and replication
suites, floor static typing, wheel hygiene and public-API snapshots gate tagged
releases.

## Verification

These counts describe release 7.3.0.

The validation gallery, `puremacro.validation.scorecard()`, executes 141 checks
across 21 subsystems against bundled reference data; all 141 pass on the release
tree (\autoref{fig:scorecard}). Twenty-two compare against external references
(stored outputs of statsmodels, arch, linearmodels and esda, runtime SciPy calls,
or published tables), typically agreeing near machine precision ($10^{-15}$ median
relative difference; up to 0.35% in GARCH due to optimiser differences). Forty-six
compare against analytical solutions and 73 verify internal consistency, covering
multi-state one- and two-asset HANK Jacobians and fiscal closures [@auclert2021],
pure-Python Dynare third-order perturbations, exact diffuse Kalman likelihoods and
multi-constraint OccBin paths [@dynare2024], continuous-time upwind HJB and adjoint
Kolmogorov equations [@achdou2022], quantitative spatial and dynamic migration
equilibria [@allenarkolakis2014], and empirical and DICE climate-economy identities
[@nordhaus2018; @golosov2014].

A separate replication gallery, `puremacro.replication.scorecard()`, reproduces
instrumental-variable schooling returns [@card1995], Mroz's [-@mroz1987]
labour-force logit, narrative tax multipliers [@romer2010], and qualitative
incomplete-markets predictions [@huggett1993; @aiyagari1994].

![The validation gallery of `puremacro`: 141 checks in 21 subsystems, by kind of reference; all pass. *External reference*: stored outputs of statsmodels, arch, linearmodels or esda, SciPy computed at run time, or a published table. *Analytical result*: a closed form, or an effect planted in simulated data. *Internal consistency*: agreement between alternative algorithms, identities that correct output must satisfy, or recovery of parameters from simulated data. Regenerate with `python paper/make_scorecard_fig.py`.\label{fig:scorecard}](scorecard.png){ width=80% }

# Research impact statement

*Use in research.* The author uses PureMacro in ongoing macroeconomic research. The
packaged
[SCF calibration example](https://github.com/jalonso1979/puremacro/blob/main/puremacro/examples/scf_aiyagari.py)
calibrates an Aiyagari [@aiyagari1994] discount factor to the Survey of Consumer
Finances median wealth-to-income ratio (yielding a 0.591 model Gini versus 0.824 in
the 2025 survey run, reported alongside replicate-weight standard errors and
target-attainability diagnostics).

*Teaching.* PureMacro underpins the author's graduate course *Macroeconomía
Avanzada* at ITAM (Fall 2026), which ships 22 Spanish lesson notebooks
(`notebooks/course`, 20 calling `puremacro` directly) and eight slide decks with
reproducible Python scripts (`curso`).

*Reproducible material.* The repository provides 77 numbered bilingual
(English/Spanish) showcase notebook pairs (`notebooks`), 53 bilingual dynamic-model
tutorial notebooks (`docs/tutorials`), 211 bilingual user-guide pages, and a
browser-executable JupyterLite [@jupyterlite] playground.

*Community readiness.* PureMacro is MIT-licensed on PyPI with documentation at
<https://jalonso1979.github.io/puremacro/>, contribution guidelines, and three-OS
CI.

# AI usage disclosure

Anthropic's Claude models through Claude Code, OpenAI Codex, Google's Jules coding
agent, and Google Gemini / Antigravity agents generated or co-wrote code, native
Dynare and structural solvers, tests, bilingual documentation, notebooks and
manuscript revisions through release 7.3.0. In the audited 6.7.0 git history, 513
of 1,013 commits carried a Claude co-author trailer (identifying Claude Opus 5,
Opus 5.5, Fable 5, Fable 5.1 and Sonnet 5.5) and 28 commits were authored by Jules.
Automated checks compare numerical outputs against stored references, published
results, and analytical identities across 21 subsystems.

<!-- AUTHOR: Complete the disclosure for the private development period, the
     7.0.0–7.3.0 commit history (refreshing exact commit-trailer counts via
     RELEASING.md §6.5 after git packfile hydration), and public work without
     trailers, including any additional tools, versions, uses and the Jules
     model/version if known. Confirm the human review, editing and validation
     actually performed and who made the core design decisions. Record these facts
     in the disclosure after review. Confirm identity/ORCID, funding and potential
     conflicts, and review the evidence of actual research use with the screening
     criteria in RELEASING.md §6. Update the front-matter date to 25 January 2027
     (or the submission date) on the submission revision. -->

# Acknowledgements

The author thanks the scientific-Python and Pyodide communities, whose work makes
a browser-capable macroeconomics library possible.

# References
