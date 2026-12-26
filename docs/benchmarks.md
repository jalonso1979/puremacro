> 🇬🇧 English · 🇪🇸 [Español](es/benchmarks.md)

# Computational Performance & Deterministic Regression Benchmarks

`puremacro` combines vectorized NumPy/SciPy numerical kernels with hardware-independent CI regression gates on peak `tracemalloc` heap allocations, solver iteration/Krylov matvec counts, numerical accuracy residuals, and PEP 562 cold-import module ceilings.

---

## Canonical 10-Workload Deterministic Gate (`--profile smoke`)

Shared CI runners exhibit noisy wall-clock timings, so `benchmarks/baselines.json` gates deterministic invariants—peak traced heap memory (`<= +15%` ceiling), exact iteration/matvec work units, and independent residual accuracy:

| Workload (`family`) | Mean Runtime | Peak `tracemalloc` (Ceiling) | Deterministic Work Units | Accuracy Gate |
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

## PEP 562 Subpackage Cold-Import Budgets

Every domain subpackage enforces a clean-subprocess cold-import budget of `<= 25` `puremacro.*` modules with zero eager `matplotlib` imports for fast WebAssembly/Pyodide startup:

| Subpackage | Loaded `puremacro.*` Modules | CI Ceiling | `matplotlib` Loaded? |
| :--- | ---: | ---: | :--- |
| `puremacro.dsge` | `5` | `<= 25` | `False` |
| `puremacro.dp` | `13` | `<= 25` | `False` |
| `puremacro.var` | `4` | `<= 25` | `False` |
| `puremacro.lp` | `6` | `<= 25` | `False` |
| `puremacro.timeseries` | `8` | `<= 25` | `False` |
| `puremacro.panels` | `6` | `<= 25` | `False` |

---

## Reproducing & Verifying Benchmarks Locally

Run the 10-workload deterministic regression check or the multi-size scaling sweep:

```bash
python benchmarks/benchmark_scaling.py --profile smoke --repetitions 1 --check
python benchmarks/benchmark_scaling.py --profile smoke --repetitions 3 --output scaling.json
```
