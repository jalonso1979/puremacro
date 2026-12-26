# Servidor MCP de PureMacro

> 🇬🇧 [English](../mcp_server.md) · 🇪🇸 Español

`puremacro.mcp_server` es un servidor **Model Context Protocol (MCP)** por `stdio` sin dependencias adicionales que expone **22 herramientas computacionales acotadas de solo lectura**, **4 recursos declarativos** y **5 plantillas guiadas (prompts)** para macroeconometría empírica, solucionadores nativos Dynare/DP/HANK en Python puro, pronósticos en tiempo real (*nowcasting*), escenarios arancelarios multipaís, auditoría de frescura de conectores y archivos reproducibles `.pmstudy` v3.

## Características

- **Cero dependencias extra**: Implementado sobre JSON-RPC 2.0 con biblioteca estándar de Python e importaciones perezosas (`lazy imports`) de `puremacro.*` dentro de cada manejador (respetando el invariante `< 30 ms` de importación superior para Pyodide).
- **Doble entramado `stdio`**: Detecta y preserva automáticamente JSON delimitado por saltos de línea y cabeceras `Content-Length` en `stdin`/`stdout`.
- **Superficie completa MCP 2.0**: Soporta `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list` y `prompts/get`.
- **Aislamiento de solo lectura**: Acepta tablas inline en JSON (`rows` / `columns`) o archivos `.csv`, `.json`, `.npz`, `.pmz`, `.pmstudy`, `.mod`, `.pm` y `.sqlite` estrictamente dentro de `--allowed-root` (o `PUREMACRO_MCP_ALLOWED_ROOT`). Bloquea recorridos `../`, enlaces simbólicos fuera de la raíz, archivos mayores a 16 MiB y cualquier uso de `eval`/`exec`.
- **Serialización JSON estricta**: Convierte `NaN`, `Inf`, arreglos NumPy, DataFrames de Pandas y dataclasses con `allow_nan=False`.

## Inicio rápido

Verifica la instalación e imprime los esquemas de las 22 herramientas disponibles:

```bash
python -m puremacro.mcp_server --list-tools
```

Inicia el servidor `stdio` restringiendo la lectura de archivos a un directorio de datos:

```bash
python -m puremacro.mcp_server --allowed-root /path/to/workspace/data
```

También puedes definir `PUREMACRO_MCP_ALLOWED_ROOT=/path/to/workspace/data` como variable de entorno. Si no se define ninguna raíz permitida, las herramientas aceptan únicamente datos inline en JSON y rechazan rutas locales.

---

## Configuración en clientes MCP

Sustituye `/path/to/puremacro/.venv/bin/python` (o `python`) y `/path/to/data` por las rutas reales de tu entorno.

### Claude Code

Regístralo desde la CLI o añade `.mcp.json` en la raíz de tu proyecto:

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

Agrega la entrada bajo `mcpServers` en tu archivo de configuración MCP de Antigravity (`mcp_config.json`):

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

Agrega `.cursor/mcp.json` en tu espacio de trabajo (o en la configuración global de MCP de Cursor):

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

## Referencia de herramientas (22 herramientas)

| Herramienta | API de PureMacro | Propósito | Parámetros principales |
|---|---|---|---|
| `preflight_panel` | `puremacro.data.preflight_panel` | Audita esquema de panel/series, duplicados, huecos, valores faltantes, estacionariedad y estacionalidad | `rows` / `columns` / `data_path`, `unit_col`, `time_col`, `variables`, `freq`, `min_obs`, `include_markdown` |
| `lp_hac` | `puremacro.lp.lp_hac` | Proyecciones locales de Jordà (2005) con errores estándar HAC Newey–West Bartlett (`h + 1` rezagos) | `rows` / `columns` / `data_path`, `y`, `x`, `controls`, `time_col`, `horizons` / `horizon`, `n_lags` / `lags`, `ci` / `alpha` |
| `lp_sensitivity_grid` | `puremacro.lp.sensitivity.lp_sensitivity_grid` | Rejilla acotada de sensibilidad LP entre rezagos, horizontes, niveles IC o estimadores permitidos (`lp_hac`, `lp_iv`, `la_lp`, `smooth_lp`, `panel_lp`, `panel_lp_dk`, `lp_did`) | `rows` / `columns` / `data_path`, `y`, `x`, `grid` (máx. 64 especificaciones), `estimator`, `baseline_spec`, `base_kwargs`, `unit_col`, `time_col`, `on_error` |
| `compare_irfs` | `puremacro.reports.compare_irfs` | Compara IRF entre especificaciones (estimaciones puntuales, bandas, picos, acumulados, RMSE y concordancia de signo) | `results` / `data_path`, `baseline`, `horizon_align`, `ci`, `cumulative`, `include_markdown` |
| `score_irf_against_targets` | `puremacro.dsge.validation_scorecard.score_irf_against_targets` | Evalúa IRF del modelo frente a momentos empíricos con $\chi^2$ de Wald (`covariance`/`diagonal`), RMSE, MAE, concordancia de signo y cobertura | `model_irf` / `model_irf_path`, `targets` / `targets_path`, `shock`, `variables`, `horizons`, `weight_mode`, `hank_unit_mode`, `include_markdown` |
| `tariff_scenario_batch` | `puremacro.trade.scenarios.CompositeTariffScenario` | Compone aranceles simples o compuestos, audita solapamientos (`on_conflict`), resuelve equilibrio general y calcula EV/CV hicksiano | `scenarios` (máx. 16), `model_source` (`oecd_icio` / `synthetic` / `file`), `data_path`, `sigma`, `method`, `resolve_only`, `include_markdown` |
| `connector_freshness_report` | `puremacro.fetch.freshness.connector_freshness_report` | Audita procedencia, identidades de dominio, revisiones y frescura de conectores (`openWorldHint: true` en modo `live`) | `mode` (`cache` / `recorded` / `live`), `sources`, `as_of`, `db_path`, `max_requests` (1–5), `min_interval_seconds`, `timeout_seconds`, `lang`, `include_markdown` |
| `validation_scorecard` | `puremacro.validation.scorecard` | Lista o ejecuta casos matemáticos autocontenidos de la galería de validación por subsistema o identificador | `subsystem`, `case_ids`, `list_only` |
| `hank_fiscal_closures` | `puremacro.models.hank_fiscal.compare_fiscal_closures` | Compara transiciones fiscales HANK no lineales en espacio de secuencias bajo presupuesto equilibrado y regla de deuda (`proportional` vs `lump_sum`) | `horizon` (1–120), `n_a` (20–150), `a_max`, `phi_B`, `phi_G`, `g_ss`, `tol`, `include_unfinanced`, `shock_seq`, `include_markdown` |
| `cce_mg_panel_lp` | `puremacro.lp.cce.cce_panel_lp` | Estima proyecciones locales de panel con Efectos Correlacionados Comunes (CCE Mean Group o Pooled) controlando factores no observados | `rows` / `columns` / `data_path`, `y`, `x`, `unit_col`, `time_col`, `controls`, `estimator` (`mean_group` / `pooled`), `horizons` / `horizon`, `n_lags` / `lags`, `min_obs`, `ci` / `alpha`, `include_markdown` |
| `identification_robust_set` | `puremacro.structural.robust` | Evalúa pruebas puntuales de restricción de momentos, inversión exacta 1D para curvas cuadráticas o mallas muestreadas de momentos | `targets` (`values`, `covariance`, `labels`, `units`), `model_moments`, `covariance`, `curve`, `domain`, `grid`, `grid_moments`, `alpha`, `calibration`, `include_markdown` |
| `run_workbench_dossier` | `puremacro.workbench.run_empirical_structural_workbench` | Ejecuta el flujo unificado de preflight, LP/sensibilidad, comparación IRF, scorecard e inferencia robusta devolviendo el expediente | `rows` / `columns` / `data_path`, `y`, `x`, `unit_col`, `time_col`, `controls`, `horizons`, `lags`, `ci`, `estimator`, `model_irf`, `targets`, `moment_test_targets`, `model_moments`, `moment_curve`, `moment_domain`, `moment_grid`, `lang`, `include_markdown` |
| `var_conditional_forecast` | `puremacro.var.scenario.conditional_forecast` | Calcula pronósticos condicionales VAR de Waggoner–Zha (1999) y escenarios estructurales APR (2021) con diagnósticos de modestia | `rows` / `columns` / `data_path`, `time_col`, `variables` (máx. 16), `lags` (1–24), `horizon` (1–120), `conditions`, `linear_conditions` (200 en total), `free_shocks`, `non_driving`, `bands`, `include_markdown` |
| `proxy_svar_ar_set` | `puremacro.var.identify.proxy_robust.proxy_svar_ar_set` | Calcula conjuntos de confianza de Anderson–Rubin de Montiel Olea–Stock–Watson (2021) robustos a instrumentos débiles y $F$ de primera etapa para Proxy-SVAR | `rows` / `columns` / `data_path`, `time_col`, `variables` (máx. 16), `instrument`, `lags` (1–24), `horizon` (0–120), `target_vars`, `normalize_var`, `level`, `hac`, `bandwidth`, `include_markdown` |
| `dsge_inspect_mod` | `puremacro.dsge` | Inspección previa de solo lectura de sintaxis, macros, comandos y requisitos de datos para archivos `.mod` / `.pm` | `mod_text` / `mod_path`, `defines`, `ordered`, `entry_point`, `rows` / `columns` / `data_path` |
| `dsge_solve_and_audit` | `puremacro.dsge.model.read_mod` | Resuelve modelos nativos Dynare `.mod` en Python puro (perturbación órdenes 1–3, OccBin, PAC) con auditoría numérica | `mod_text` / `mod_path`, `defines`, `params`, `order` (`1`/`2`/`3`), `irf_periods`, `audit` |
| `dp_solve_mod` | `puremacro.dp.modfile.solve_mod` | Inspecciona, explica, resuelve y simula especificaciones declarativas `.mod` de Programación Dinámica | `mod_text` / `mod_path`, `params`, `explain_only`, `simulate_periods` (0–500), `seed` |
| `hank_distributional_bridge` | `puremacro.models.hank_distributional_bridge.bridge_hank_distributional` | Resuelve transiciones de hogares HANK de un activo (`< 1e-10` en conservación) y evalúa IRF por grupos frente a LP distribucionales | `empirical_targets` o (`rows` / `columns` / `data_path`, `shock`, `bin_cols`), `groups`, `closure`, `tax_type`, `horizon`, `n_a`, `response_type`, `lang`, `include_markdown` |
| `structural_minimum_distance` | `puremacro.structural.bridge.fit_structural` | Estima parámetros estructurales por distancia mínima óptima y matriz de sensibilidad de Andrews–Gentzkow–Shapiro (2017) | `targets` o `lp_targets`, `parametric_model` / `moment_grid` / `dsge_model`, `max_nfev`, `assume_correct_specification`, `include_markdown` |
| `realtime_nowcast_news` | `puremacro.nowcast.realtime_nowcast` | Ejecuta *nowcasting* en tiempo real con DFM de Kalman o MF-VAR y descomposición analítica exacta de noticias de Bańbura–Modugno (2014) | `country`, `target_variable`, `method` (`dfm`/`mfvar`), `rows` / `columns` / `data_path` / `cartridge_path`, `as_of`, `previous_vintage`, `decompose_news`, `lang`, `include_markdown` |
| `registry_discover_sources` | `puremacro.fetch.registry.sources` | Consulta el registro declarativo de conectores externos, catálogos *vintage* en tiempo real y conjuntos de datos offline por tipo, país, autenticación o licencia | `kind`, `provider`, `country`, `auth`, `redistributable`, `query`, `include_vintages`, `include_datasets`, `limit`, `include_markdown` |
| `study_run_and_compare` | `puremacro.study.run_study` | Ejecuta flujos declarativos `StudySpec` en los 14 métodos permitidos, verifica archivos `.pmstudy` v3 y compara estimandos compatibles | `specs`, `study_paths`, `rows` / `columns` / `data_path`, `time_col`, `compare`, `comparison_note`, `lang`, `include_markdown` |

Use `linear_conditions` en `var_conditional_forecast` para imponer restricciones lineales exactas entre horizontes futuros (los horizontes comienzan en 1):

```json
{"linear_conditions": [{"target": 2.0, "terms": [
  {"variable": "rate", "h": 1, "weight": 0.5},
  {"variable": "rate", "h": 2, "weight": 0.5}
]}]}
```

### Recursos y plantillas MCP

`puremacro-mcp` expone 4 **Recursos** de solo lectura (`resources/list`, `resources/read`):

- `puremacro://dsge/references` — Catálogo de programas `.mod` y `.pm` de referencia Dynare incluidos en Python puro.
- `puremacro://registry/sources` — Registro declarativo de conectores externos (`series`, `panel`, `vintage`, `micro`, `text`).
- `puremacro://datasets/catalog` — Conjuntos de datos offline macroeconómicos, de choques narrativos, comercio ICIO y DSGE.
- `puremacro://docs/signal_contract` — Especificación de `RiskIndex`, `SignalQualityReport` y propagación de incertidumbre documental.

Y 5 **Plantillas guiadas** (`prompts/list`, `prompts/get`):

- `dynare_migration_audit` (`mod_text`) — Audita y migra una especificación `.mod` de Dynare a Python 100% puro.
- `empirical_to_structural_bridge` (`shock`, `target_vars`) — Flujo completo desde LP/SVAR hasta evaluación de momentos DSGE.
- `empirical_to_hank_validation` (`shock`, `bin_cols`, `closure`) — LP distribucional con suma cero conectada a incidencia por grupos en HANK.
- `proxy_svar_weak_iv_audit` (`variables`, `instrument`, `normalize_var`) — Auditoría robusta a instrumentos débiles mediante Anderson–Rubin cuadrático y $F_{\text{eff}}$ de Olea–Pflueger.
- `latam_realtime_nowcast_brief` (`country`, `as_of`, `lang`) — Informe de *nowcasting* DFM en tiempo real y atribución de noticias de Bańbura–Modugno.

### Límites operativos

Para garantizar respuestas rápidas y acotadas en sesiones interactivas:

- **Tablas de entrada**: máximo 50,000 filas × 200 columnas; lectura de archivos limitada a 16 MiB; código `.mod` limitado a 512 KiB.
- **Proyecciones locales, CCE y estudios**: horizontes en `[0, 120]`, rezagos en `[0, 40]`, hasta 64 combinaciones por rejilla de sensibilidad y hasta 16 ejecuciones `StudySpec` por llamada.
- **Escenarios VAR y Proxy-SVAR**: hasta 16 variables, rezagos en `[1, 24]`, horizontes acotados a `120` y hasta 200 condiciones duras de escenario.
- **Puentes fiscales y distribucionales HANK**: horizonte acotado a `120` (`[1, 120]`), tamaño de malla de activos `n_a` acotado a `150` (`[20, 150]`) y hasta 20 grupos de hogares.
- **Distancia mínima y momentos robustos**: dimensión máxima del vector de momentos igual a `64`, hasta 16 parámetros estructurales (`max_nfev <= 200`) y mallas muestreadas limitadas a `250` nodos.
- **Lotes arancelarios**: hasta 16 escenarios por llamada (profundidad máxima de composición igual a 5).
- **Sondeos `live` de conectores**: máximo 5 solicitudes por llamada (`max_requests` en `[1, 5]`); usa `mode="recorded"` o `mode="cache"` para auditorías sin red.

## Subcomandos unificados en la CLI

`puremacro.cli` (comando de consola `puremacro`) ofrece subcomandos unificados con soporte bilingüe `--lang {en,es}` y formatos `--format {markdown,json,html}`:

```bash
puremacro study run --data macro.csv --spec lp_spec.json --save-archive baseline.pmstudy --lang en --format markdown
puremacro study inspect baseline.pmstudy --lang es --format html -o report_es.html
puremacro study compare baseline.pmstudy la_lp.pmstudy --lang en --format json
puremacro study verify baseline.pmstudy --format json
puremacro monitor --mode recorded --lang es --format markdown
puremacro nowcast --country MEX --input mex_vintages.csv --lang es --format html -o mex_nowcast.html
```

## API en Python

El registro y despachador también pueden usarse directamente desde Python:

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
