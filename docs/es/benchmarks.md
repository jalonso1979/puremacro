> 🇬🇧 [English](../benchmarks.md) · 🇪🇸 Español

# Pruebas comparativas de rendimiento y regresión determinista

`puremacro` combina núcleos numéricos vectorizados en NumPy/SciPy con compuertas deterministas en CI independientes del hardware sobre memoria pico `tracemalloc`, conteos de iteraciones/productos matriz-vector de Krylov, residuos de precisión numérica y límites de importación en frío PEP 562.

---

## Compuerta determinista de 10 cargas canónicas (`--profile smoke`)

Los ejecutores compartidos de CI presentan variabilidad en reloj de pared, por lo que `benchmarks/baselines.json` verifica invariantes deterministas: memoria dinámica trazada pico (techo `<= +15%`), unidades exactas de trabajo del solucionador y precisión numérica independiente:

| Carga de trabajo (`familia`) | Tiempo medio | Pico `tracemalloc` (Techo) | Unidades de trabajo | Compuerta de precisión |
| :--- | ---: | ---: | :--- | ---: |
| `pf_krylov_T16` (`pf`) | 52.52 ms | 76.4 KiB (`<= 87.8`) | `jvp_evaluations=26` | `<= 1.0e-08` |
| `dsge_rbc_order2` (`dsge`) | 33.92 ms | 1349.1 KiB (`<= 1551.5`) | `perturbation_variables=4` | `<= 1.0e-10` |
| `hank_T12` (`hank`) | 166.47 ms | 122.4 KiB (`<= 140.7`) | `sequence_horizon=12` | `<= 1.0e-08` |
| `hank_2asset_T8` (`hank2`) | 1121.77 ms | 976.0 KiB (`<= 1122.5`) | `portfolio_grid_states=200` | `<= 1.0e-10` |
| `var_bootstrap_B16` (`var`) | 4.16 ms | 148.9 KiB (`<= 171.2`) | `bootstrap_draws=16` | `<= 1.0e-10` |
| `sovereign_monotone_nb25` (`sovereign`) | 77.58 ms | 178.3 KiB (`<= 205.1`) | `bellman_iterations=106` | `<= 1.0e-07` |
| `trade_ces_newton_3x2` (`trade`) | 3.15 ms | 69.7 KiB (`<= 80.1`) | `newton_iterations=3` | `<= 1.0e-10` |
| `mrio_S8` (`mrio`) | 0.52 ms | 13.2 KiB (`<= 36.8`) | `aggregated_csr_nnz=34` | `<= 1.0e-10` |
| `hjb_achdou_Na60` (`hjb`) | 36.36 ms | 174.2 KiB (`<= 200.3`) | `ge_bisection_iterations=6` | `<= 1.5e-04` |
| `cold_import_budgets` (`cold_import`) | 6437.90 ms | 96.7 KiB (`<= 111.2`) | `max_puremacro_modules_loaded=13` | `<= 0.0e+00` |

---

## Presupuestos PEP 562 de importación en frío por subpaquete

Cada subpaquete de dominio impone un presupuesto en subproceso limpio de `<= 25` módulos `puremacro.*` sin cargar `matplotlib` de forma ansiosa para un arranque rápido en WebAssembly/Pyodide:

| Subpaquete | Módulos `puremacro.*` cargados | Techo CI | ¿Carga `matplotlib`? |
| :--- | ---: | ---: | :--- |
| `puremacro.dsge` | `5` | `<= 25` | `False` |
| `puremacro.dp` | `13` | `<= 25` | `False` |
| `puremacro.var` | `4` | `<= 25` | `False` |
| `puremacro.lp` | `6` | `<= 25` | `False` |
| `puremacro.timeseries` | `8` | `<= 25` | `False` |
| `puremacro.panels` | `6` | `<= 25` | `False` |

---

## Reproducir y verificar las pruebas localmente

Ejecute la verificación determinista de 10 cargas o el barrido de escalamiento:

```bash
python benchmarks/benchmark_scaling.py --profile smoke --repetitions 1 --check
python benchmarks/benchmark_scaling.py --profile smoke --repetitions 3 --output scaling.json
```
