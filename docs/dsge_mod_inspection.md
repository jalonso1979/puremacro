# Inspecting and executing `.mod` command programs

`inspect_mod` inventories the syntax and execution support of a Dynare-style
file without evaluating calibration or steady-state expressions, compiling
residuals/derivatives, solving, estimating, simulating, importing plotting tools,
or changing the RNG. It reads the source and its explicitly requested local
macro includes. This is a compatibility report, not a determinacy, numerical
accuracy or economic-validity check.

```python
from puremacro.dsge import inspect_mod

report = inspect_mod("study.mod", ordered=True)
print(report.summary())
print(report.to_json())
```

```bash
puremacro-dynare inspect study.mod --ordered
puremacro-dynare inspect study.mod --ordered --format json
puremacro-dynare inspect study.mod --entry-point load_mod --output report.txt
puremacro-dynare execute study.mod --outdir out/
puremacro-dynare study.mod --ordered --outdir out/
```

The CLI writes only to stdout unless `--output` is supplied. Exit codes are
`0` for a complete report without findings, `1` for compatibility findings or
required caller input, and `2` for incomplete inspection or unreadable input.
JSON and text expose the same statements and findings; JSON also provides the
complete source hashes, option statuses and provenance records.

The default entry point is `execute_mod_commands`; `load_mod` and
`load_hank_mod` can be selected explicitly. Loading a model does not itself run
its `stoch_simul`, smoothing or decomposition commands. An option accepted by
the parser is reported as supported only if the selected runner consumes it.
Unknown scripts, MATLAB control flow, unsupported options, `EXPECTATION`, and
`STEADY_STATE` applied to an exogenous variable receive named findings.
`hetagent_block` is identified as a puremacro extension requiring the HANK
entry point, not as native Dynare syntax. That loader uses its configured
built-in household unless `household_model` is supplied. Fields retained but
not consumed by HANKModel receive separate findings.

Each statement includes its original source location, expanded location,
excerpt, status, explicit options and requested variables. Equation and
model-local entries are children of the enclosing model block. Comments are
inventoried too. Macro directives, including inactive branches, follow the
expanded statement inventory and carry original positions rather than an
invented expanded position. Included lines retain their include chain. Loop
expansions have distinct instance identifiers even when they originate from
the same source line. Columns are `null` when interpolation prevents an exact
mapping; a statement spanning multiple origins also carries the individual
origin spans. Input hashes use SHA-256 of the original UTF-8 bytes, including
line endings; parsing normalizes LF, CRLF and CR separately. Reports contain no timestamps.

Macro preprocessing is the only expression-evaluation step in inspection;
it uses the existing macro engine with a work budget (`macro_limit=100_000`)
and 2 MB source/expansion limits. Oversized expansions, failed includes,
malformed syntax, and incomplete blocks produce incomplete coverage. Reports
never substitute a successful compatibility verdict for those failures.
Parameter expressions remain unevaluated, including invalid numerical
expressions such as `log(-1)`; a clear report therefore does not establish that
calibration or a solve will succeed.

For smoothing and decomposition, `data=` optionally checks the DataFrame's
columns, numeric conversion, duplicates and infinities. NaNs are allowed.
The likelihood and identification are not evaluated. Without data, the report
names the missing input. A `datafile` option does not implicitly read a file.

## Diagnostics before a local solution

Follow the [DSGE walkthrough](dsge_language.md) with `pm.load(path).run()`
or `read_mod(source).execute_mod_commands()`. Neither entry point needs a
prior decision rule. Each option below applies to one invocation. These
commands accept no variable list.

| Command | Full result |
|---|---|
| `model_info;` | `.model_info` gives timing, source lines and current-date equation blocks. |
| `resid;` | `.resid` gives signed residuals in file order. `resid(non_zero);` omits exact zeros only in `selected_result`. |
| `steady(tolf=1e-10);` | `.steady` stores the equilibrium at the active boundary. `tol` is also accepted in place of `tolf`. |
| `check;` | `.check` gives the reduced spectrum and checks the Blanchard–Kahn count and rank conditions. |
| `model_diagnostics;` | `.model_diagnostics` reports static rank, equation and variable findings, and unit roots. |

Before `steady;` the active `initval` or `endval` supplies levels following
the program's inheritance rules. Without either block, diagnostics use the
analytical declaration when available and zeros otherwise. `check;` requires
a maximum absolute residual at most `1e-8`. PureMacro accepts
`check(qz_criterium=1.000001);` to change the cutoff. A unit root or a split
that changes the stable count relative to the unit circle prevents a
determinacy certificate. A completed command may report indeterminacy.
Inspect `.check.is_determinate` and `.model_diagnostics.passed`.

If a later solve fails, `ModExecutionError.results` keeps earlier invocations.
`puremacro-dynare execute` also saves those reports. A final fixed-calibration
estimation can follow diagnostics within the supported linear subset. That
estimation excludes parameters assigned by `steady_state_model`. For [paired static and dynamic equations](dynare_port.md), `steady` and `resid` evaluate the replacements. Use `model_info(incidence,block_static)` for that system and `model_info(incidence,block_dynamic)` to include leads and lags. The [OccBin adapter](occbin_mod.md) validates its separate grammar when loading the file.

## Beginning-of-period stocks

Following [Dynare's timing convention](https://www.dynare.org/manual/the-model-file.html),
`predetermined_variables k;` dates capital by when it is available for use.
PureMacro translates the model to end-of-period dates before it infers states
and creates auxiliary variables. For example, these two formulations agree.

| With `predetermined_variables k;` | Default timing |
| --- | --- |
| `k(+1) = .9*k + e;` | `k = .9*k(-1) + e;` |
| `y = k;` | `y = k(-1);` |

`read_mod(...).timing["k"]` is `(-1, 0)` in both models. With a unit shock,
reported capital rises by one on impact and output rises by one a period later.
The [reference comparison](dsge_parity_surface.md#53-first-order-irfs-from-the-command-line)
checks both models against Dynare. Other lagged variables remain eligible as
states. The shift applies inside dynamic equations and model locals. Steady
state levels and boundary assignments retain their original dates.

If an older PureMacro file used this declaration only to select states while
writing end-of-period equations, remove the declaration. Use
`load_mod(..., states=["k", "a"])` for an explicit state order.

## Opt-in ordered execution

Use ordered loading to reject unsupported programs **before any solve**:

```python
from puremacro.dsge import load_mod

model = load_mod("study.mod", command_mode="ordered")
results = model.execute_mod_commands(ordered=True, data=data)
for invocation in results.invocations:
    print(invocation.command, invocation.explicit_options,
          invocation.effective_options, invocation.requested_variables)
    # Full numerical result and selected presentation are kept separately.
    full = invocation.result
    selected = invocation.selected_result
```

For a simulation-only program, omit `data`. Ordered loading returns a
first-order `LinearModel`; each `stoch_simul` invocation requests its own order
through the existing solver. Do not pass `order=2` or `order=3` to ordered
loading itself. The loader consumes the expanded source snapshot that was
inspected, and later execution uses that report even if an included file
changes. Macro programs must be loaded with `command_mode="ordered"` to retain
this provenance. For plain text, `execute_mod_commands(ordered=True)` can also
check an already loaded model, but loading has already performed its solve.

The stochastic subset supports repeated `stoch_simul`, `calib_smoother` and
`shock_decomposition` at a fixed or mid-script updated calibration. The extension
introduced in 5.7.0 also replays deterministic boundary blocks, shock declarations,
interleaved parameter reassignments, and repeated perfect-foresight setup/solver
commands, including mixed deterministic and stochastic programs. Use
`read_mod(source).execute_mod_commands()` (or `puremacro-dynare execute study.mod`) to start
without an implicit steady-state or perturbation solve; see the
[nonlinear model guide](dsge_nonlinear.md) for the supported options and snapshots.
Policy commands and HANK commands remain unsupported in ordered execution. Known
incompatibilities, supplied data schema and requested samples are checked before
the first numerical command.

| Command | Supported explicit options | Effective behavior |
|---|---|---|
| `stoch_simul` | `order`, `irf`, `periods`, `ar`, `drop`, `hp_filter`, `pruning`, `nograph` | Initial defaults: order 2, irf 40, periods 0, ar 5, drop 100, no filter; `nograph` must be enabled. |
| `calib_smoother` | `prefilter`, `first_obs`, `nobs` | Default prefilter off, first observation 1, all remaining observations. |
| `shock_decomposition` | `first_obs`, `nobs` | Uses the supplied sample and full underlying state system. |
| [`estimation`](dynare_estimation_workflow.md) | `order=1`, `silent_optimizer` | One terminal estimation in levels or logs. Use `mode_compute=0`, `5` or `8` for likelihood with `cova_compute=0`. Use `4`, `5` or `8` with independent priors and `cova_compute=1` for a [posterior mode](dynare_posterior.md). |

Options use literal values in this subset. A symbolic value is unresolved in
inspection, rather than silently evaluated or substituted. `first_obs` is
one-based and `nobs` is a count. Shock standard deviations can be overridden
with `execute_mod_commands(sigma=...)`; the override reaches all three handlers.

Supported settings persist within one program, with two explicit exceptions:
**omitting `order` on each `stoch_simul` resets it to 2**, and **omitting an
output-variable list selects all available outputs for that invocation**.
`ar`, `irf`, filtering and simulation settings otherwise persist; sample
settings `first_obs`/`nobs` are shared by smoothing and decomposition.
`prefilter` persists too. Because the native decomposition method does not
implement prefiltering, a decomposition following `calib_smoother(prefilter=1)`
is rejected unless a preceding smoother explicitly resets `prefilter=0`.
Independent executions start from fresh option defaults.

For example:

```text
stoch_simul(order=1, irf=3, ar=1) y;
stoch_simul(order=1, irf=7) x;
stoch_simul(irf=9);
```

This produces three entries, with `(order, irf, ar)` equal to `(1,3,1)`,
`(1,7,1)`, and `(2,9,1)`. Their selected outputs are `y`, `x`, and all variables.
A `stoch_simul` selected result narrows displayed moments/IRFs but retains the
complete decision rules. Smoother selections narrow available state/observable
presentation frames; a requested variable absent from both is rejected before
execution. Decomposition selections narrow component tables.

Each `DynareCommandInvocation` retains source location, explicit/effective
options, requested selection, input/calibration fingerprint, status, and result
snapshots. `results.stoch_simul`, `.smoother`, and `.shock_decomposition` remain
conveniences for the **last successful full result** of that kind. Results from
earlier calls are not overwritten. `ModExecutionError.results` retains all
completed entries and the failed invocation if a numerical method fails;
`ModCompatibilityError.report` contains the preflight findings.

The legacy defaults remain available: `load_mod(...)` and
`execute_mod_commands()` still aggregate by command category. Inspection names
that mode's repeated-command collapse and ignored output-variable selections.

## External evidence and limits

The small offline corpus in `tests/fixtures/dynare_commands/` stores a Dynare
7.0 generated MATLAB driver excerpt and its source hash. It verifies per-command
order reset, persistent `ar`/`irf`, fresh output selections, and shared sample
settings. It is **preprocessor evidence**, not a numerical Dynare comparison.
Tests additionally compare each supported puremacro invocation with its direct
Python numerical method and exercise partial failures and unsupported sequences.

The [Dynare manual](https://www.dynare.org/manual/the-model-file.html#stoch_simul)
describes output selections and defaults. The fixed Dynare 7.2
[statement writer](https://git.dynare.org/api/v4/projects/25/repository/blobs/3e5412a2ec69318ae70da8c3b46f3133333c122e/raw)
and [runtime](https://git.dynare.org/api/v4/projects/26/repository/blobs/557e89c0fcf2b5fe8ca7cf8b8afd4f7408c37bd6/raw)
also establish why defaults must not be interpreted as resetting every option.
This subset does not claim general Dynare command-program parity, global
MATLAB `options_` compatibility, or support for scripts and mutable model
programs.

## Helper files and constraints

The [scalar function reader](dynare_port.md) parses adjacent `.m` text without executing it. For a declared CSV or numeric MAT file, specify `--data-root curso` or `inspect_mod(path, ordered=True, data=Path("curso"))`. Check hashes for the model, helpers and data. Files outside the authorized directory are refused. See [dividend announcements](dynare_native.md) for inspection and solution of dated revisions.

At the command line, `puremacro-dynare inspect two_floors.mod --ordered -DDATED=1 --format json` selects the [OccBin](occbin_mod.md) reader and lists constraints, horizon and individual innovations without solving. In Python, use `read_occbin_mod` for that grammar. Inspection never enables host execution.
