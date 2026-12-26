# PureMacro MCP Server

> 🇬🇧 English · 🇪🇸 [Español](es/mcp_server.md)

`puremacro.mcp_server` is a zero-extra-dependency **Model Context Protocol (MCP)** stdio server exposing **22 bounded, read-only computational tools**, **4 declarative resources**, and **5 guided workflow prompts** across empirical macroeconometrics, native pure-Python Dynare/DP/HANK solvers, real-time nowcasting, multi-country tariff analysis, connector freshness audits, and reproducible `.pmstudy` v3 study archives.

## Features

- **Zero extra dependencies**: Runs on the Python standard library JSON-RPC 2.0 transport with lazy `puremacro.*` imports inside tool handlers (preserving PureMacro's `< 30 ms` stdlib-only top-level import invariant).
- **Dual stdio framing**: Auto-detects and preserves both newline-delimited JSON and `Content-Length` headers over `stdin`/`stdout`.
- **Full MCP 2.0 Surface**: Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`, and `prompts/get`.
- **Read-only sandboxing**: Accepts inline JSON tables (`rows` / `columns`) or read-only `.csv`, `.json`, `.npz`, `.pmz`, `.pmstudy`, `.mod`, `.pm`, and `.sqlite` files strictly inside an explicit `--allowed-root` (or `PUREMACRO_MCP_ALLOWED_ROOT`). Path traversal, symlinks escaping the root, oversized files (> 16 MiB), and code evaluation (`eval`/`exec`) are disabled.
- **Strict JSON output**: Sanitizes `NaN`, `Inf`, NumPy arrays, Pandas DataFrames, and dataclasses with `allow_nan=False`.

## Quick Start

Verify installation and print all 22 tool schemas:

```bash
python -m puremacro.mcp_server --list-tools
```

Start the stdio server with read-only file access restricted to a data directory:

```bash
python -m puremacro.mcp_server --allowed-root /path/to/workspace/data
```

You can also pass `PUREMACRO_MCP_ALLOWED_ROOT=/path/to/workspace/data` in the environment. If neither `--allowed-root` nor `PUREMACRO_MCP_ALLOWED_ROOT` is provided, tools accept inline JSON payloads only and reject local file paths.

---

## Client Configuration

Replace `/path/to/puremacro/.venv/bin/python` (or `python`) and `/path/to/data` with your environment paths.

### Claude Code

Register via the CLI or add `.mcp.json` to your project root:

```bash
claude mcp add puremacro -- /path/to/puremacro/.venv/bin/python -m puremacro.mcp_server --allowed-root /path/to/data
```

```json
{
  "mcpServers": {
    "puremacro": {
      "command": "/path/to/puremacro/.venv/bin/python",
      "args": ["-m", "puremacro.mcp_server", "--allowed-root", "/path/to/data"],
      "env": {
        "PYTHONPATH": "/path/to/puremacro"
      }
    }
  }
}
```

### Antigravity

Add a server entry under `mcpServers` in your Antigravity MCP configuration (`mcp_config.json`):

```json
{
  "mcpServers": {
    "puremacro": {
      "command": "/path/to/puremacro/.venv/bin/python",
      "args": ["-m", "puremacro.mcp_server", "--allowed-root", "/path/to/data"],
      "env": {
        "PYTHONPATH": "/path/to/puremacro"
      }
    }
  }
}
```

### Cursor

Add `.cursor/mcp.json` in your workspace (or global Cursor MCP settings):

```json
{
  "mcpServers": {
    "puremacro": {
      "command": "/path/to/puremacro/.venv/bin/python",
      "args": ["-m", "puremacro.mcp_server", "--allowed-root", "/path/to/data"],
      "env": {
        "PYTHONPATH": "/path/to/puremacro"
      }
    }
  }
}
```

---

## Tool Reference (22 Tools)

| Tool | PureMacro API | Purpose | Key Parameters |
|---|---|---|---|
| `preflight_panel` | `puremacro.data.preflight_panel` | Audit panel/time-series schema, duplicates, gaps, missingness, stationarity, and seasonality | `rows` / `columns` / `data_path`, `unit_col`, `time_col`, `variables`, `freq`, `min_obs`, `include_markdown` |
| `lp_hac` | `puremacro.lp.lp_hac` | Jordà (2005) local projections with Newey–West Bartlett HAC standard errors (`h + 1` lags) | `rows` / `columns` / `data_path`, `y`, `x`, `controls`, `time_col`, `horizons` / `horizon`, `n_lags` / `lags`, `ci` / `alpha` |
| `lp_sensitivity_grid` | `puremacro.lp.sensitivity.lp_sensitivity_grid` | Bounded LP specification sensitivity across lags, horizons, CI levels, or allowlisted estimators (`lp_hac`, `lp_iv`, `la_lp`, `smooth_lp`, `panel_lp`, `panel_lp_dk`, `lp_did`) | `rows` / `columns` / `data_path`, `y`, `x`, `grid` (max 64 specs), `estimator`, `baseline_spec`, `base_kwargs`, `unit_col`, `time_col`, `on_error` |
| `compare_irfs` | `puremacro.reports.compare_irfs` | Compare IRFs across specifications (point paths, bands, peaks, cumulative sums, RMSE, sign agreement) | `results` / `data_path`, `baseline`, `horizon_align`, `ci`, `cumulative`, `include_markdown` |
| `score_irf_against_targets` | `puremacro.dsge.validation_scorecard.score_irf_against_targets` | Score model IRFs vs empirical targets with Wald $\chi^2$ (`covariance`/`diagonal`), RMSE, MAE, sign concordance, band coverage | `model_irf` / `model_irf_path`, `targets` / `targets_path`, `shock`, `variables`, `horizons`, `weight_mode`, `hank_unit_mode`, `include_markdown` |
| `tariff_scenario_batch` | `puremacro.trade.scenarios.CompositeTariffScenario` | Compose single/nested tariffs, audit overlaps (`on_conflict`), solve general equilibrium, and report Hicksian EV/CV | `scenarios` (max 16), `model_source` (`oecd_icio` / `synthetic` / `file`), `data_path`, `sigma`, `method`, `resolve_only`, `include_markdown` |
| `connector_freshness_report` | `puremacro.fetch.freshness.connector_freshness_report` | Audit connector cohort provenance, domain identities, revisions, and staleness (`openWorldHint: true` in `live` mode) | `mode` (`cache` / `recorded` / `live`), `sources`, `as_of`, `db_path`, `max_requests` (1–5), `min_interval_seconds`, `timeout_seconds`, `lang`, `include_markdown` |
| `validation_scorecard` | `puremacro.validation.scorecard` | List or run self-contained mathematical validation gallery cases by subsystem or case ID | `subsystem`, `case_ids`, `list_only` |
| `hank_fiscal_closures` | `puremacro.models.hank_fiscal.compare_fiscal_closures` | Compare non-linear sequence-space HANK fiscal transitions across balanced-budget and debt-rule closures (`proportional` vs `lump_sum` taxes) | `horizon` (1–120), `n_a` (20–150), `a_max`, `phi_B`, `phi_G`, `g_ss`, `tol`, `include_unfinanced`, `shock_seq`, `include_markdown` |
| `cce_mg_panel_lp` | `puremacro.lp.cce.cce_panel_lp` | Estimate Pesaran Common Correlated Effects Mean Group or Pooled panel local projections controlling for unobserved factors | `rows` / `columns` / `data_path`, `y`, `x`, `unit_col`, `time_col`, `controls`, `estimator` (`mean_group` / `pooled`), `horizons` / `horizon`, `n_lags` / `lags`, `min_obs`, `ci` / `alpha`, `include_markdown` |
| `identification_robust_set` | `puremacro.structural.robust` | Evaluate point-null moment restriction tests, exact 1D quadratic confidence set inversions, or sampled moment grids | `targets` (`values`, `covariance`, `labels`, `units`), `model_moments`, `covariance`, `curve`, `domain`, `grid`, `grid_moments`, `alpha`, `calibration`, `include_markdown` |
| `run_workbench_dossier` | `puremacro.workbench.run_empirical_structural_workbench` | Run the unified preflight, LP/sensitivity, IRF comparison, scorecard, and identification-robust workbench pipeline | `rows` / `columns` / `data_path`, `y`, `x`, `unit_col`, `time_col`, `controls`, `horizons`, `lags`, `ci`, `estimator`, `model_irf`, `targets`, `moment_test_targets`, `model_moments`, `moment_curve`, `moment_domain`, `moment_grid`, `lang`, `include_markdown` |
| `var_conditional_forecast` | `puremacro.var.scenario.conditional_forecast` | Compute Waggoner–Zha (1999) conditional VAR forecasts and APR (2021) structural scenarios with modesty diagnostics | `rows` / `columns` / `data_path`, `time_col`, `variables` (max 16), `lags` (1–24), `horizon` (1–120), `conditions`, `linear_conditions` (200 combined), `free_shocks`, `non_driving`, `bands`, `include_markdown` |
| `proxy_svar_ar_set` | `puremacro.var.identify.proxy_robust.proxy_svar_ar_set` | Compute weak-IV-robust Montiel Olea–Stock–Watson (2021) Anderson–Rubin confidence sets and first-stage effective $F$ for Proxy-SVARs | `rows` / `columns` / `data_path`, `time_col`, `variables` (max 16), `instrument`, `lags` (1–24), `horizon` (0–120), `target_vars`, `normalize_var`, `level`, `hac`, `bandwidth`, `include_markdown` |
| `dsge_inspect_mod` | `puremacro.dsge` | Read-only syntax, macro, command, and data-requirement compatibility preflight for `.mod` / `.pm` sources | `mod_text` / `mod_path`, `defines`, `ordered`, `entry_point`, `rows` / `columns` / `data_path` |
| `dsge_solve_and_audit` | `puremacro.dsge.model.read_mod` | Solve native Dynare `.mod` models in pure Python (perturbation orders 1–3, OccBin, PAC) with numerical quality audits | `mod_text` / `mod_path`, `defines`, `params`, `order` (`1`/`2`/`3`), `irf_periods`, `audit` |
| `dp_solve_mod` | `puremacro.dp.modfile.solve_mod` | Inspect, explain, solve, and simulate declarative Dynamic Programming `.mod` specifications | `mod_text` / `mod_path`, `params`, `explain_only`, `simulate_periods` (0–500), `seed` |
| `hank_distributional_bridge` | `puremacro.models.hank_distributional_bridge.bridge_hank_distributional` | Solve one-asset HANK household transitions (`< 1e-10` adding-up check) and score group IRFs against distributional LPs | `empirical_targets` or (`rows` / `columns` / `data_path`, `shock`, `bin_cols`), `groups`, `closure`, `tax_type`, `horizon`, `n_a`, `response_type`, `lang`, `include_markdown` |
| `structural_minimum_distance` | `puremacro.structural.bridge.fit_structural` | Fit structural parameters via optimal covariance minimum distance + Andrews–Gentzkow–Shapiro (2017) sensitivity | `targets` or `lp_targets`, `parametric_model` / `moment_grid` / `dsge_model`, `max_nfev`, `assume_correct_specification`, `include_markdown` |
| `realtime_nowcast_news` | `puremacro.nowcast.realtime_nowcast` | Run real-time Kalman DFM or MF-VAR nowcasting with exact Bańbura–Modugno (2014) news and revision attribution | `country`, `target_variable`, `method` (`dfm`/`mfvar`), `rows` / `columns` / `data_path` / `cartridge_path`, `as_of`, `previous_vintage`, `decompose_news`, `lang`, `include_markdown` |
| `registry_discover_sources` | `puremacro.fetch.registry.sources` | Query registered external connectors, real-time vintage catalogs, and offline datasets by kind, country, auth, or license | `kind`, `provider`, `country`, `auth`, `redistributable`, `query`, `include_vintages`, `include_datasets`, `limit`, `include_markdown` |
| `study_run_and_compare` | `puremacro.study.run_study` | Run declarative 14-method `StudySpec` workflows, verify `.pmstudy` v3 archives, and enforce estimand-compatible comparisons | `specs`, `study_paths`, `rows` / `columns` / `data_path`, `time_col`, `compare`, `comparison_note`, `lang`, `include_markdown` |

Use `linear_conditions` in `var_conditional_forecast` to impose exact linear restrictions across future horizons (horizons start at 1):

```json
{"linear_conditions": [{"target": 2.0, "terms": [
  {"variable": "rate", "h": 1, "weight": 0.5},
  {"variable": "rate", "h": 2, "weight": 0.5}
]}]}
```

### MCP Resources & Prompts

`puremacro-mcp` exposes 4 read-only **Resources** (`resources/list`, `resources/read`):

- `puremacro://dsge/references` — Catalog of bundled pure-Python Dynare `.mod` and `.pm` reference models.
- `puremacro://registry/sources` — Declarative external data connector registry (`series`, `panel`, `vintage`, `micro`, `text`).
- `puremacro://datasets/catalog` — Bundled offline macroeconomic, narrative shock, trade ICIO, and DSGE datasets.
- `puremacro://docs/signal_contract` — Specification of `RiskIndex` `SignalQualityReport` and document-draw uncertainty propagation.

And 5 guided **Prompts** (`prompts/list`, `prompts/get`):

- `dynare_migration_audit` (`mod_text`) — Audit and migrate a Dynare `.mod` specification to 100% pure Python.
- `empirical_to_structural_bridge` (`shock`, `target_vars`) — End-to-end LP/SVAR to DSGE moment-scoring pipeline.
- `empirical_to_hank_validation` (`shock`, `bin_cols`, `closure`) — Distributional LP adding-up estimation bridged to HANK group incidence.
- `proxy_svar_weak_iv_audit` (`variables`, `instrument`, `normalize_var`) — Weak-IV-robust quadratic Anderson–Rubin and Olea–Pflueger $F_{\text{eff}}$ audit.
- `latam_realtime_nowcast_brief` (`country`, `as_of`, `lang`) — Real-time DFM nowcasting and Bańbura–Modugno news attribution briefing.

### Resource Caps

To keep interactive tool calls bounded and responsive:

- **Maximum table input**: 50,000 rows × 200 columns; file reads capped at 16 MiB; `.mod` text capped at 512 KiB.
- **Local Projections, CCE & Studies**: horizons in `[0, 120]`, lag order in `[0, 40]`, sensitivity grids capped at 64 combinations, up to 16 `StudySpec` runs per call.
- **VAR scenarios & Proxy-SVARs**: up to 16 variables, lag order in `[1, 24]`, horizons capped at `120`, and up to 200 hard scenario conditions.
- **HANK fiscal & distributional bridges**: horizon capped at `120` (`[1, 120]`), asset grid size `n_a` capped at `150` (`[20, 150]`), up to 20 household bins.
- **Minimum-distance & robust moments**: moment vector dimension capped at `64`, up to 16 structural parameters (`max_nfev <= 200`), sampled moment grid capped at `250` nodes.
- **Trade equilibrium batches**: up to 16 scenarios per call (composite nesting depth up to 5).
- **Live connector probes**: capped at 5 requests per call (`max_requests` in `[1, 5]`); use `mode="recorded"` or `mode="cache"` for offline checks.

## Unified CLI Subcommands

`puremacro.cli` (`puremacro` console script) provides unified terminal subcommands supporting `--lang {en,es}` and `--format {markdown,json,html}`:

```bash
puremacro study run --data macro.csv --spec lp_spec.json --save-archive baseline.pmstudy --lang en --format markdown
puremacro study inspect baseline.pmstudy --lang es --format html -o report_es.html
puremacro study compare baseline.pmstudy la_lp.pmstudy --lang en --format json
puremacro study verify baseline.pmstudy --format json
puremacro monitor --mode recorded --lang es --format markdown
puremacro nowcast --country MEX --input mex_vintages.csv --lang es --format html -o mex_nowcast.html
```

## Python API

The registry and dispatcher can also be embedded directly in Python:

```python
from puremacro.mcp_server import (
    PUREMACRO_MCP_TOOLS,
    call_tool,
    get_prompt,
    list_prompts,
    list_resources,
    list_tools,
    read_resource,
    serve_stdio,
)

specs = list_tools()
sources = call_tool("registry_discover_sources", {"kind": "vintage", "country": "MEX"})
```
