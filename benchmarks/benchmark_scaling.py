"""Reproducible offline scaling & deterministic CI regression benchmarks (Q8).

Usage:
  # Multi-size scaling sweep (pf, hank, var, mrio):
  python benchmarks/benchmark_scaling.py --profile smoke --repetitions 2 --output report.json

  # 10-workload canonical deterministic CI gate (tracemalloc KiB <= +15%,
  # solver iteration/matvec counts, residual accuracy, cold-import <= 25 modules):
  python benchmarks/benchmark_scaling.py --profile smoke --repetitions 1 --check

Runtime and traced-allocation measurements reuse benchmark_continuous_vfi's engine.
Every workload also has an explicit numerical check. Exit 1 means a failed check,
baseline violation, or workload error; exit 2 is invalid usage.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
from importlib.resources import files as resource_files
import io
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import warnings
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from scipy import sparse

from benchmarks.benchmark_continuous_vfi import measure_memory_kib, measure_runtime_ms
from puremacro import __version__

DEFAULT_BASELINES_PATH = ROOT / "benchmarks" / "baselines.json"
SCALING_FAMILIES: tuple[str, ...] = ("pf", "hank", "var", "mrio")
CANONICAL_FAMILIES: tuple[str, ...] = (
    "pf",
    "dsge",
    "hank",
    "hank2",
    "var",
    "sovereign",
    "trade",
    "mrio",
    "hjb",
    "cold_import",
)
_SF_DATALESS: int = getattr(stat, "SF_DATALESS", 0x40000000)

_COLD_IMPORT_TARGETS: tuple[tuple[str, str], ...] = (
    ("dsge", "from puremacro.dsge import klein_solve"),
    ("dp", "from puremacro.dp import DPSolution, AR1"),
    ("var", "from puremacro.var import fit_var"),
    ("lp", "from puremacro.lp import LPResult, SmoothLPResult"),
    ("timeseries", "from puremacro.timeseries import hamilton_filter, welch_psd"),
    ("panels", "from puremacro.panels import build_climate_panel, build_financial_panel"),
)


@dataclass
class Workload:
    family: str
    name: str
    dimensions: dict[str, int]
    solve: Callable[[], Any]
    check: Callable[[Any], dict[str, Any]]
    scope: str
    extract_work: Callable[[Any], dict[str, Any]] | None = field(default=None)


def _accuracy(error: float, tolerance: float, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "passed": bool(np.isfinite(error) and error <= tolerance),
        "metric": kind,
        "error": float(error) if np.isfinite(error) else None,
        "tolerance": tolerance,
        **extra,
    }


def _pf(T: int, backend: str) -> Workload:
    from puremacro.dsge import solve_perfect_foresight

    n = 3
    t = np.arange(1, T + 1)[:, None]
    expected = 1 + 0.08 * np.sin(np.pi * t / (T + 1)) * np.array([[1, 0.8, 0.6]])
    padded = np.vstack([np.ones(n), expected, np.ones(n)])

    def equation(lead: np.ndarray, current: np.ndarray, lag: np.ndarray, shock: Any) -> np.ndarray:
        return current**2 - 0.2 * lead - 0.3 * lag - 0.05 * np.roll(current, 1) - 0.45 - shock

    shocks = np.array([equation(padded[j + 2], padded[j + 1], padded[j], 0) for j in range(T)])

    def solve() -> Any:
        return solve_perfect_foresight(
            equation,
            y_init=np.ones(n),
            y_ss=np.ones(n),
            periods=T,
            shocks=shocks,
            linear_solver=backend,
            method="complex",
            tol=1e-10,
        )

    def check(result: Any) -> dict[str, Any]:
        actual = result.path.to_numpy()
        full = np.vstack([np.ones(n), actual, np.ones(n)])
        residual = max(
            float(np.max(np.abs(equation(full[j + 2], full[j + 1], full[j], shocks[j]))))
            for j in range(T)
        )
        error = max(float(np.max(np.abs(actual - expected))), residual)
        report = _accuracy(
            error,
            1e-8,
            "manufactured_solution_and_equation_max_abs",
            residual_norm=residual,
            converged=bool(result.converged),
        )
        report["passed"] &= bool(result.converged)
        return report

    def extract_work(result: Any) -> dict[str, Any]:
        diag = getattr(result, "solver_diagnostics", None)
        if isinstance(diag, dict) and "jvp_evaluations" in diag:
            return {
                "metric": "jvp_evaluations",
                "count": int(diag["jvp_evaluations"]),
                "newton_iterations": int(result.iterations),
            }
        return {"metric": "newton_iterations", "count": int(result.iterations)}

    return Workload(
        "pf",
        f"pf_{backend}_T{T}",
        {"horizon": T, "variables": n},
        solve,
        check,
        "Complete nonlinear solve with a manufactured exact path; same equations for both backends.",
        extract_work,
    )


def _dsge(order: int = 2) -> Workload:
    from puremacro.dsge import load_mod
    from puremacro.dsge._moments import first_order_moments

    rbc_text = (
        resource_files("puremacro.dsge") / "_references" / "dynare_live" / "rbc.mod"
    ).read_text(encoding="utf-8")

    def solve() -> Any:
        sol = load_mod(rbc_text, order=order)
        moments = sol.theoretical_moments(lags=2, pruning=True)
        return sol, moments

    def check(pair: Any) -> dict[str, Any]:
        sol, th = pair
        order_idx = sol._var_order()
        m_x = np.vstack([sol.G, sol.F])
        m_u = np.vstack([sol.N, sol.L])
        _, gamma_0, _ = first_order_moments(sol.G, sol.N, m_x, m_u, sol.shock_cov, 1)
        default_th = sol.theoretical_moments(lags=1, pruning=False)
        cov_err = float(
            np.max(np.abs(default_th.covariance.to_numpy() - gamma_0[np.ix_(order_idx, order_idx)]))
        )
        finite_ok = bool(
            np.all(np.isfinite(th.moments["Mean"].to_numpy()))
            and np.all(np.isfinite(th.covariance.to_numpy()))
        )
        report = _accuracy(
            cov_err,
            1e-10,
            "lyapunov_first_order_covariance_and_pruned_moments",
            finite_moments=finite_ok,
        )
        report["passed"] &= finite_ok
        return report

    def extract_work(pair: Any) -> dict[str, Any]:
        sol, _ = pair
        return {"metric": "perturbation_variables", "count": len(sol.variable_names)}

    return Workload(
        "dsge",
        f"dsge_rbc_order{order}",
        {"variables": 4, "states": 2, "order": order},
        solve,
        check,
        "Symbolic .mod parse, complex-step Jacobians/Hessians, order-2 perturbation & pruned moments.",
        extract_work,
    )


def _hank(T: int) -> Workload:
    from puremacro.models.hank_sequence_space import solve_hank_sequence_space

    def solve() -> Any:
        return solve_hank_sequence_space(T=T, n_a=30)

    def check(r: Any) -> dict[str, Any]:
        y, c, pi, rate = r.irf_output, r.irf_consumption, r.irf_inflation, r.irf_rate
        lead_pi = np.r_[pi[1:], 0.0]
        monetary = 0.0025 * 0.7 ** np.arange(T)
        errors = [
            np.max(np.abs(c - r.jacobian_c_r @ rate - r.jacobian_c_y @ y)),
            np.max(np.abs(y - c)),
            np.max(np.abs(pi - 0.985 * lead_pi - 0.1 * y)),
            np.max(np.abs(rate - 1.5 * pi + lead_pi - monetary)),
            abs(float(r.distribution.sum()) - 1),
        ]
        report = _accuracy(
            float(max(errors)),
            1e-8,
            "linear_GE_equations_and_distribution_mass",
            household_converged=bool(r.ss_converged),
        )
        report["passed"] &= bool(r.ss_converged)
        return report

    def extract_work(r: Any) -> dict[str, Any]:
        return {"metric": "sequence_horizon", "count": int(len(r.irf_output))}

    return Workload(
        "hank",
        f"hank_T{T}",
        {"horizon": T, "asset_nodes": 30},
        solve,
        check,
        "Built-in one-asset stationary household, Jacobians and linear GE. No grid-accuracy claim.",
        extract_work,
    )


def _hank2(T: int = 8, n_a: int = 10, n_b: int = 10) -> Workload:
    from puremacro.models.hank_sequence_space import solve_two_asset_hank_sequence_space

    def solve() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return solve_two_asset_hank_sequence_space(
                T=T, n_a=n_a, n_b=n_b, a_max=60.0, backend="numpy"
            )

    def check(r: Any) -> dict[str, Any]:
        mass_err = abs(float(np.sum(r.distribution)) - 1.0)
        joint_err = abs(float(np.sum(r.joint_distribution)) - 1.0)
        finite_irfs = bool(
            np.all(np.isfinite(r.irf_output))
            and np.all(np.isfinite(r.irf_consumption))
            and np.all(np.isfinite(r.irf_rate_b))
        )
        err = max(mass_err, joint_err)
        report = _accuracy(
            err,
            1e-10,
            "two_asset_distribution_mass_and_finite_GE_irfs",
            converged=bool(r.converged),
            finite_irfs=finite_irfs,
        )
        report["passed"] &= bool(r.converged) and finite_irfs
        return report

    def extract_work(r: Any) -> dict[str, Any]:
        return {"metric": "portfolio_grid_states", "count": int(r.distribution.size)}

    return Workload(
        "hank2",
        f"hank_2asset_T{T}",
        {"horizon": T, "illiquid_nodes": n_a, "liquid_nodes": n_b},
        solve,
        check,
        "Two-asset liquid/illiquid household EGM, Fake-News Jacobians, and sequence-space GE.",
        extract_work,
    )


def _var(draws: int, seed: int) -> Workload:
    from puremacro.var.bootstrap import bootstrap_bands
    from puremacro.var.estimate import estimate_var

    rng = np.random.default_rng(seed)
    data = np.zeros((160, 2))
    for t in range(1, len(data)):
        data[t] = np.array([[0.5, 0.1], [-0.05, 0.4]]) @ data[t - 1] + rng.normal(size=2)

    def identify(A: Any, covariance: np.ndarray) -> np.ndarray:
        return np.linalg.cholesky(covariance)

    def solve() -> Any:
        return bootstrap_bands(
            data,
            2,
            identify,
            horizon=8,
            n_boot=draws,
            rng=np.random.default_rng(seed),
            n_jobs=1,
        )

    A, intercept, _, residuals, _ = estimate_var(data, 2)
    indices = np.random.default_rng(seed).integers(0, len(residuals), size=(draws, len(residuals)))
    sample = data.copy()
    for t in range(2, len(data)):
        sample[t] = (
            intercept
            + sum(A[j] @ sample[t - j - 1] for j in range(2))
            + residuals[indices[0, t - 2]]
        )
    A_ref, _, covariance, _, _ = estimate_var(sample, 2)
    reference = np.zeros((9, 2, 2))
    reference[0] = np.linalg.cholesky(covariance)
    for h in range(1, 9):
        reference[h] = sum(A_ref[j] @ reference[h - j - 1] for j in range(min(h, 2)))

    def check(result: Any) -> dict[str, Any]:
        finite = all(np.isfinite(result[key]).all() for key in ("draws", "point", "lower", "upper"))
        ordered = bool(
            np.all(result["lower"] <= result["point"]) and np.all(result["point"] <= result["upper"])
        )
        report = _accuracy(
            float(np.max(np.abs(result["draws"][0] - reference))),
            1e-10,
            "first_seeded_draw_vs_scalar_recursion",
            finite=finite,
            bands_ordered=ordered,
        )
        report["passed"] &= finite and ordered
        return report

    def extract_work(result: Any) -> dict[str, Any]:
        return {"metric": "bootstrap_draws", "count": int(result["draws"].shape[0])}

    return Workload(
        "var",
        f"var_bootstrap_B{draws}",
        {"draws": draws, "observations": 160, "variables": 2},
        solve,
        check,
        "Residual bootstrap with fixed seed; scalar first-draw oracle, not statistical coverage.",
        extract_work,
    )


def _sovereign(n_b: int = 25, n_y: int = 7) -> Workload:
    from puremacro.sovereign import solve_sovereign_default

    def solve() -> Any:
        return solve_sovereign_default(
            n_b=n_b,
            n_y=n_y,
            policy_search="monotone",
            tol=1e-7,
            backend="numpy",
        )

    def check(res: Any) -> dict[str, Any]:
        q_max = 1.0 / (1.0 + 0.01) + 1e-10
        bounds_ok = bool(
            np.all((res.q_bond >= -1e-12) & (res.q_bond <= q_max))
            and np.all((res.default_prob >= -1e-12) & (res.default_prob <= 1.0 + 1e-12))
        )
        bellman_err = float(res.bellman_residual)
        report = _accuracy(
            bellman_err,
            1e-7,
            "bellman_contraction_residual_and_bond_price_bounds",
            converged=bool(res.converged),
            bounds_ok=bounds_ok,
        )
        report["passed"] &= bool(res.converged) and bounds_ok
        return report

    def extract_work(res: Any) -> dict[str, Any]:
        return {"metric": "bellman_iterations", "count": int(res.iterations)}

    return Workload(
        "sovereign",
        f"sovereign_monotone_nb{n_b}",
        {"debt_nodes": n_b, "income_states": n_y},
        solve,
        check,
        "Arellano sovereign default equilibrium with monotone divide-and-conquer policy search.",
        extract_work,
    )


def _trade_ces(nc: int = 3, ns: int = 2) -> Workload:
    from puremacro.trade import calibrate_trade_model
    from puremacro.trade.ces_newton import NestedCESTechnology, solve_ces_block_newton

    rng = np.random.default_rng(7)
    nfd = 3
    n = nc * ns
    Z = rng.integers(2, 12, size=(n, n)).astype(float)
    for c in range(nc):
        Z[c * ns : (c + 1) * ns, c * ns : (c + 1) * ns] *= 3
    F = rng.integers(5, 30, size=(n, nfd * nc)).astype(float)
    F[:, 1::nfd] *= 0.5
    F[:, 2::nfd] *= 0.2
    y = Z.sum(1) + F.sum(1)
    tax = 0.03 * y
    va = y - Z.sum(0) - tax
    final_tax = 0.05 * F.sum(0)
    tbl = np.vstack(
        [
            np.hstack([Z, F]),
            np.r_[tax, final_tax],
            np.r_[2 * va / 3, np.zeros(nfd * nc)],
            np.r_[va / 3, np.zeros(nfd * nc)],
        ]
    )
    calib = calibrate_trade_model(tbl, ns=ns, nc=nc)
    ta = np.ones((n, ns, nc))
    tf = np.ones((n, nfd, nc))
    ta[ns : 2 * ns, :, 0] = 1.25
    ta[0:ns, :, 1] = 1.40
    tf[ns : 2 * ns, :, 0] = [[1.10, 1.30, 1.05]]
    tech = NestedCESTechnology(0.5, 1.0, 4.0, 0.7)

    def solve() -> Any:
        return solve_ces_block_newton(calib, tau=ta, tau_fd=tf, technology=tech)

    def check(res: Any) -> dict[str, Any]:
        err = float(res.residual_max)
        report = _accuracy(
            err,
            1e-10,
            "nested_ces_block_newton_residual_and_flow_certificate",
            converged=bool(res.converged),
        )
        report["passed"] &= bool(res.converged)
        return report

    def extract_work(res: Any) -> dict[str, Any]:
        return {
            "metric": "newton_iterations",
            "count": int(res.iterations),
            "residual_calls": int(res.calls),
        }

    return Workload(
        "trade",
        f"trade_ces_newton_{nc}x{ns}",
        {"countries": nc, "sectors": ns, "cells": n},
        solve,
        check,
        "Exact Nested-CES Block Newton tariff counterfactual with 10-block raw-flow certificate.",
        extract_work,
    )


def _mrio(sectors: int) -> Workload:
    from puremacro.trade.mrio import MRIOTable, aggregate_mrio

    countries, cells = 3, 3 * sectors
    Z = sparse.diags(
        [np.full(cells - 1, 0.1), np.full(cells, 0.2), np.full(cells - 1, 0.1)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    F = np.full((cells, countries, 1), 1 / countries)
    table = MRIOTable.from_arrays(
        Z,
        F,
        np.ones(cells),
        np.zeros(cells),
        np.zeros((countries, 1)),
        country_codes=[f"C{i}" for i in range(countries)],
        sector_codes=[f"S{i}" for i in range(sectors)],
        fd_codes=["C"],
        metadata={"dataset": "synthetic_balanced_scaling_fixture"},
    )
    mapping = {f"S{i}": f"G{i // 2}" for i in range(sectors)}
    expected = (
        Z.toarray()
        .reshape(countries, sectors // 2, 2, countries, sectors // 2, 2)
        .sum(axis=(2, 5))
        .reshape(cells // 2, cells // 2)
    )

    def solve() -> Any:
        return aggregate_mrio(table, mapping)

    def check(result: Any) -> dict[str, Any]:
        actual = result.Z.toarray() if sparse.issparse(result.Z) else result.Z
        error = max(
            float(np.max(np.abs(actual - expected))),
            abs(float(result.F.sum() - F.sum())),
            abs(float(result.VA.sum() - table.VA.sum())),
            float(np.max(np.abs(result.output - np.asarray(result.Z.sum(0)).ravel() - result.VA))),
        )
        return _accuracy(error, 1e-10, "aggregation_vs_dense_sum_and_accounting")

    def extract_work(result: Any) -> dict[str, Any]:
        nnz = int(result.Z.nnz) if sparse.issparse(result.Z) else int(np.count_nonzero(result.Z))
        return {"metric": "aggregated_csr_nnz", "count": nnz}

    return Workload(
        "mrio",
        f"mrio_S{sectors}",
        {"countries": countries, "sectors": sectors, "cells": cells},
        solve,
        check,
        "Synthetic balanced CSR MRIO aggregation only; no native archive or GE solve.",
        extract_work,
    )


def _hjb(Na: int = 60) -> Workload:
    from puremacro.vfi.hjb_achdou import solve_aiyagari_continuous_hjb

    def solve() -> Any:
        return solve_aiyagari_continuous_hjb(Na=Na, tol_ge=1e-4)

    def check(res: Any) -> dict[str, Any]:
        a_grid = res.hjb_solution.a_grid
        da = float(a_grid[1] - a_grid[0])
        mass_err = abs(float(np.sum(res.g_dist) * da) - 1.0)
        ge_err = abs(float(res.excess_capital))
        err = max(ge_err, mass_err)
        report = _accuracy(
            err,
            1.5e-4,
            "continuous_aiyagari_capital_clearing_and_kfe_density_mass",
            converged=bool(res.converged),
            kfe_mass_error=mass_err,
            excess_capital=ge_err,
        )
        report["passed"] &= bool(res.converged) and (mass_err <= 1e-10)
        return report

    def extract_work(res: Any) -> dict[str, Any]:
        return {"metric": "ge_bisection_iterations", "count": int(res.n_iter_ge)}

    return Workload(
        "hjb",
        f"hjb_achdou_Na{Na}",
        {"asset_nodes": Na, "income_states": 2},
        solve,
        check,
        "Continuous-time implicit upwind HJB M-matrix + adjoint KFE Aiyagari stationary GE.",
        extract_work,
    )


def _cold_import_budgets() -> Workload:
    probe_script = (
        "import importlib, json, sys\n"
        "stmt = sys.argv[1]\n"
        "exec(stmt, {})\n"
        "mods = sorted(m for m in sys.modules if m == 'puremacro' or m.startswith('puremacro.'))\n"
        "print(json.dumps({'count': len(mods), 'mpl': 'matplotlib' in sys.modules}))\n"
    )
    pypath = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    env = {**os.environ, "PYTHONPATH": pypath}

    def solve() -> dict[str, dict[str, Any]]:
        counts: dict[str, dict[str, Any]] = {}
        for subpkg, stmt in _COLD_IMPORT_TARGETS:
            proc = subprocess.run(
                [sys.executable, "-c", probe_script, stmt],
                # Each child prints one short JSON line. Avoid two 128 KiB
                # pipe buffers on Python 3.14 in the traced parent process.
                bufsize=0,
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"cold import failed for {subpkg}: {proc.stderr[-400:]}")
            counts[subpkg] = json.loads(proc.stdout.strip().splitlines()[-1])
        return counts

    def check(counts: dict[str, dict[str, Any]]) -> dict[str, Any]:
        max_mods = max(int(v["count"]) for v in counts.values())
        any_mpl = any(bool(v["mpl"]) for v in counts.values())
        excess = float(max(0, max_mods - 25) + (100 if any_mpl else 0))
        return _accuracy(
            excess,
            0.0,
            "cold_import_module_ceiling_le_25_and_no_matplotlib",
            max_modules_loaded=max_mods,
            matplotlib_loaded=any_mpl,
            per_subpackage={k: int(v["count"]) for k, v in counts.items()},
        )

    def extract_work(counts: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            "metric": "max_puremacro_modules_loaded",
            "count": max(int(v["count"]) for v in counts.values()),
        }

    return Workload(
        "cold_import",
        "cold_import_budgets",
        {"subpackages_audited": len(_COLD_IMPORT_TARGETS), "module_ceiling": 25},
        solve,
        check,
        "Clean-subprocess PEP 562 lazy cold-import module counts (<= 25) across 6 domain subpackages.",
        extract_work,
    )


def _git_packs_hydrated() -> bool:
    pack_dir = ROOT / ".git" / "objects" / "pack"
    if not pack_dir.is_dir():
        return True
    for entry in pack_dir.iterdir():
        try:
            st = os.lstat(entry)
        except OSError:
            return False
        if (getattr(st, "st_flags", 0) & _SF_DATALESS) or (
            stat.S_ISREG(st.st_mode) and st.st_size > 0 and getattr(st, "st_blocks", 1) == 0
        ):
            return False
    return True


def environment() -> dict[str, Any]:
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    revision, dirty = None, None
    if _git_packs_hydrated():
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=3
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True, timeout=3
                )
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "puremacro": __version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "revision": revision,
        "working_tree_dirty": dirty,
        "numpy_build": config.getvalue(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    }


def _evaluate_workload(workload: Workload, repetitions: int) -> dict[str, Any]:
    low, mean, std = measure_runtime_ms(workload.solve, n_runs=repetitions)
    memory = measure_memory_kib(workload.solve)
    solved = workload.solve()
    accuracy = workload.check(solved)
    row: dict[str, Any] = {
        "family": workload.family,
        "name": workload.name,
        "dimensions": workload.dimensions,
        "scope": workload.scope,
        "runtime_ms": {"min": low, "mean": mean, "std": std},
        "peak_traced_kib": memory,
        "accuracy": accuracy,
        "status": "passed" if accuracy["passed"] else "failed",
    }
    if workload.extract_work is not None:
        row["work_units"] = workload.extract_work(solved)
    return row


def canonical_workloads(profile: str = "smoke", seed: int = 2026) -> list[Workload]:
    """Build the 10 canonical deterministic Q8 workloads across all core domains."""
    if profile == "smoke":
        return [
            _pf(16, "krylov"),
            _dsge(2),
            _hank(12),
            _hank2(8, 10, 10),
            _var(16, seed),
            _sovereign(25, 7),
            _trade_ces(3, 2),
            _mrio(8),
            _hjb(60),
            _cold_import_budgets(),
        ]
    if profile == "standard":
        return [
            _pf(200, "krylov"),
            _dsge(2),
            _hank(100),
            _hank2(24, 16, 16),
            _var(200, seed),
            _sovereign(40, 11),
            _trade_ces(4, 3),
            _mrio(64),
            _hjb(120),
            _cold_import_budgets(),
        ]
    raise ValueError("profile must be smoke/standard")


def run_canonical(
    profile: str = "smoke",
    repetitions: int = 1,
    seed: int = 2026,
    families: tuple[str, ...] = CANONICAL_FAMILIES,
) -> dict[str, Any]:
    """Execute the 10 canonical deterministic Q8 workloads."""
    if profile not in ("smoke", "standard") or repetitions < 1:
        raise ValueError("profile must be smoke/standard and repetitions >= 1")
    if not families or set(families) - set(CANONICAL_FAMILIES):
        raise ValueError(f"families must be a subset of {CANONICAL_FAMILIES}")
    selected = set(families)
    report: dict[str, Any] = {
        "schema_version": 1,
        "suite": "canonical",
        "environment": environment(),
        "seed": seed,
        "profile": profile,
        "measurement": {
            "engine": "benchmark_continuous_vfi",
            "runtime_repetitions": repetitions,
            "runtime_warmups": 1,
            "memory_warmups": 1,
            "memory_repetitions": 1,
            "accuracy_evaluations": 1,
            "runtime_clock": "time.perf_counter",
            "memory_metric": "tracemalloc peak allocated KiB; not process RSS or total native memory",
            "setup_timed": False,
        },
        "records": [],
        "passed": True,
    }
    for workload in canonical_workloads(profile=profile, seed=seed):
        if workload.family not in selected:
            continue
        try:
            row = _evaluate_workload(workload, repetitions)
        except Exception as exc:
            row = {
                "family": workload.family,
                "name": workload.name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        report["records"].append(row)
        report["passed"] &= row["status"] == "passed"
    return report


def run(
    profile: str = "smoke",
    repetitions: int = 3,
    seed: int = 2026,
    families: tuple[str, ...] = SCALING_FAMILIES,
) -> dict[str, Any]:
    """Execute the multi-size scaling benchmark (preserving exact v7.x schema & record count)."""
    if profile not in ("smoke", "standard") or repetitions < 1:
        raise ValueError("profile must be smoke/standard and repetitions >= 1")
    if set(families) - set(CANONICAL_FAMILIES) or not families:
        raise ValueError(f"families must select from {CANONICAL_FAMILIES}")
    if set(families) - set(SCALING_FAMILIES):
        return run_canonical(profile=profile, repetitions=repetitions, seed=seed, families=families)

    sizes = {
        "smoke": {"pf": [8, 16], "hank": [6, 12], "var": [8, 16], "mrio": [4, 8]},
        "standard": {
            "pf": [50, 200, 800],
            "hank": [40, 100, 200],
            "var": [100, 500, 1000],
            "mrio": [32, 128, 512],
        },
    }[profile]
    report: dict[str, Any] = {
        "schema_version": 1,
        "environment": environment(),
        "seed": seed,
        "profile": profile,
        "measurement": {
            "engine": "benchmark_continuous_vfi",
            "runtime_repetitions": repetitions,
            "runtime_warmups": 1,
            "memory_warmups": 1,
            "memory_repetitions": 1,
            "accuracy_evaluations": 1,
            "runtime_clock": "time.perf_counter",
            "memory_metric": "tracemalloc peak allocated KiB; not process RSS or total native memory",
            "setup_timed": False,
        },
        "records": [],
        "passed": True,
    }
    for family in families:
        for size in sizes[family]:
            constructors = (
                [lambda size=size, backend=backend: _pf(size, backend) for backend in ("direct", "krylov")]
                if family == "pf"
                else [
                    lambda family=family, size=size: (
                        _hank(size)
                        if family == "hank"
                        else _var(size, seed)
                        if family == "var"
                        else _mrio(size)
                    )
                ]
            )
            for construct in constructors:
                try:
                    workload = construct()
                    row = _evaluate_workload(workload, repetitions)
                except Exception as exc:
                    row = {
                        "family": family,
                        "size": size,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                report["records"].append(row)
                report["passed"] &= row["status"] == "passed"
    return report


def build_baselines_payload(report: Mapping[str, Any], *, memory_slack_ratio: float = 1.15) -> dict[str, Any]:
    """Freeze hardware-independent deterministic baselines from a passing canonical report."""
    workloads_map: dict[str, Any] = {}
    for row in report.get("records", ()):
        name = str(row["name"])
        peak_kib = round(float(row["peak_traced_kib"]), 2)
        # Ensure small orchestrator workloads (e.g., subprocess cold-import JSON) have >= 32 KiB floor
        baseline_kib = max(peak_kib, 32.0)
        wu = row.get("work_units") or {"metric": "evaluations", "count": 1}
        acc = row.get("accuracy") or {}
        entry: dict[str, Any] = {
            "family": row["family"],
            "dimensions": row["dimensions"],
            "baseline_peak_traced_kib": baseline_kib,
            "max_peak_traced_kib": round(baseline_kib * memory_slack_ratio, 2),
            "work_metric": str(wu["metric"]),
            "baseline_work_count": int(wu["count"]),
            "max_work_count": (25 if row["family"] == "cold_import" else int(wu["count"])),
            "accuracy_metric": str(acc.get("metric", "")),
            "accuracy_tolerance": float(acc.get("tolerance", 0.0)),
        }
        if "per_subpackage" in acc:
            entry["cold_import_module_ceiling"] = 25
            entry["baseline_cold_imports"] = dict(acc["per_subpackage"])
        workloads_map[name] = entry

    return {
        "schema_version": 1,
        "profile": str(report.get("profile", "smoke")),
        "max_memory_growth_ratio": memory_slack_ratio,
        "description": (
            "Hardware-independent deterministic CI regression gates (Q8): "
            "peak tracemalloc KiB (<= +15% ceiling), solver iteration/matvec counts, "
            "numerical accuracy tolerances, and PEP 562 cold-import module ceilings (<= 25)."
        ),
        "workloads": workloads_map,
    }


def check_against_baselines(
    report: Mapping[str, Any],
    baselines: Mapping[str, Any],
    *,
    max_memory_growth_ratio: float | None = None,
) -> dict[str, Any]:
    """Verify a canonical benchmark report against frozen deterministic ceilings."""
    ratio = (
        float(max_memory_growth_ratio)
        if max_memory_growth_ratio is not None
        else float(baselines.get("max_memory_growth_ratio", 1.15))
    )
    expected_workloads = baselines.get("workloads", {})
    if not isinstance(expected_workloads, dict) or not expected_workloads:
        raise ValueError("baselines JSON contains no workloads mapping")

    records_by_name = {str(r.get("name")): r for r in report.get("records", ()) if "name" in r}
    violations: list[str] = []

    for wname, spec in expected_workloads.items():
        if wname not in records_by_name:
            violations.append(f"{wname}: missing from benchmark report")
            continue
        row = records_by_name[wname]
        if row.get("status") != "passed" or not row.get("accuracy", {}).get("passed", False):
            violations.append(f"{wname}: accuracy/execution check failed ({row.get('status')})")
            continue

        obs_kib = float(row["peak_traced_kib"])
        base_kib = float(spec["baseline_peak_traced_kib"])
        ceil_kib = max(base_kib * ratio, float(spec.get("max_peak_traced_kib", base_kib * ratio)))
        if obs_kib > ceil_kib:
            violations.append(
                f"{wname}: peak_traced_kib {obs_kib:.2f} KiB exceeds +{(ratio - 1.0) * 100:.0f}% "
                f"ceiling {ceil_kib:.2f} KiB (baseline {base_kib:.2f} KiB)"
            )

        wu = row.get("work_units") or {}
        obs_work = int(wu.get("count", 0))
        max_work = int(spec["max_work_count"])
        if obs_work > max_work:
            violations.append(
                f"{wname}: {spec['work_metric']}={obs_work} exceeds baseline ceiling {max_work}"
            )

        acc = row.get("accuracy") or {}
        obs_err = acc.get("error")
        tol = float(spec["accuracy_tolerance"])
        if obs_err is None or not np.isfinite(obs_err) or float(obs_err) > tol:
            violations.append(f"{wname}: accuracy error {obs_err} exceeds tolerance {tol:g}")

        if "cold_import_module_ceiling" in spec:
            ceiling = int(spec["cold_import_module_ceiling"])
            per_sub = acc.get("per_subpackage") or {}
            for subpkg, mod_cnt in per_sub.items():
                if int(mod_cnt) > ceiling:
                    violations.append(
                        f"{wname}: puremacro.{subpkg} loaded {mod_cnt} modules (ceiling <= {ceiling})"
                    )
            if acc.get("matplotlib_loaded"):
                violations.append(f"{wname}: matplotlib eagerly loaded during cold import")

    return {
        "passed": len(violations) == 0,
        "max_memory_growth_ratio": ratio,
        "checked_workloads": len(expected_workloads),
        "violations": violations,
    }


def render_bilingual_benchmarks_markdown(
    report: Mapping[str, Any],
    baselines: Mapping[str, Any],
) -> tuple[str, str]:
    """Render bijective EN and ES docs/{,es/}benchmarks.md with identical heading & code-fence counts."""
    records = list(report.get("records", ()))
    workloads_base = baselines.get("workloads", {})

    en_rows: list[str] = []
    es_rows: list[str] = []
    for row in records:
        name = str(row["name"])
        fam = str(row["family"])
        rt = float(row["runtime_ms"]["mean"])
        kib = float(row["peak_traced_kib"])
        wu = row.get("work_units") or {"metric": "steps", "count": 1}
        acc = row.get("accuracy") or {}
        spec = workloads_base.get(name, {})
        ceil_kib = float(spec.get("max_peak_traced_kib", kib * 1.15))
        tol = float(acc.get("tolerance", 0.0))
        line = (
            f"| `{name}` (`{fam}`) | {rt:.2f} ms | {kib:.1f} KiB (`<= {ceil_kib:.1f}`) | "
            f"`{wu['metric']}={wu['count']}` | `<= {tol:.1e}` |"
        )
        en_rows.append(line)
        es_rows.append(line)

    cold_row = next((r for r in records if r.get("family") == "cold_import"), None)
    cold_map = (cold_row or {}).get("accuracy", {}).get("per_subpackage", {})
    cold_lines = [
        f"| `puremacro.{pkg}` | `{cnt}` | `<= 25` | `False` |"
        for pkg, cnt in cold_map.items()
    ]

    en_md = "\n".join([
        "> 🇬🇧 English · 🇪🇸 [Español](es/benchmarks.md)",
        "",
        "# Computational Performance & Deterministic Regression Benchmarks",
        "",
        "`puremacro` combines vectorized NumPy/SciPy numerical kernels with hardware-independent CI regression gates on peak `tracemalloc` heap allocations, solver iteration/Krylov matvec counts, numerical accuracy residuals, and PEP 562 cold-import module ceilings.",
        "",
        "---",
        "",
        "## Canonical 10-Workload Deterministic Gate (`--profile smoke`)",
        "",
        "Shared CI runners exhibit noisy wall-clock timings, so `benchmarks/baselines.json` gates deterministic invariants—peak traced heap memory (`<= +15%` ceiling), exact iteration/matvec work units, and independent residual accuracy:",
        "",
        "| Workload (`family`) | Mean Runtime | Peak `tracemalloc` (Ceiling) | Deterministic Work Units | Accuracy Gate |",
        "| :--- | ---: | ---: | :--- | ---: |",
        *en_rows,
        "",
        "---",
        "",
        "## PEP 562 Subpackage Cold-Import Budgets",
        "",
        "Every domain subpackage enforces a clean-subprocess cold-import budget of `<= 25` `puremacro.*` modules with zero eager `matplotlib` imports for fast WebAssembly/Pyodide startup:",
        "",
        "| Subpackage | Loaded `puremacro.*` Modules | CI Ceiling | `matplotlib` Loaded? |",
        "| :--- | ---: | ---: | :--- |",
        *cold_lines,
        "",
        "---",
        "",
        "## Reproducing & Verifying Benchmarks Locally",
        "",
        "Run the 10-workload deterministic regression check or the multi-size scaling sweep:",
        "",
        "```bash",
        "python benchmarks/benchmark_scaling.py --profile smoke --repetitions 1 --check",
        "python benchmarks/benchmark_scaling.py --profile smoke --repetitions 3 --output scaling.json",
        "```",
        "",
    ])

    es_md = "\n".join([
        "> 🇬🇧 [English](../benchmarks.md) · 🇪🇸 Español",
        "",
        "# Pruebas comparativas de rendimiento y regresión determinista",
        "",
        "`puremacro` combina núcleos numéricos vectorizados en NumPy/SciPy con compuertas deterministas en CI independientes del hardware sobre memoria pico `tracemalloc`, conteos de iteraciones/productos matriz-vector de Krylov, residuos de precisión numérica y límites de importación en frío PEP 562.",
        "",
        "---",
        "",
        "## Compuerta determinista de 10 cargas canónicas (`--profile smoke`)",
        "",
        "Los ejecutores compartidos de CI presentan variabilidad en reloj de pared, por lo que `benchmarks/baselines.json` verifica invariantes deterministas: memoria dinámica trazada pico (techo `<= +15%`), unidades exactas de trabajo del solucionador y precisión numérica independiente:",
        "",
        "| Carga de trabajo (`familia`) | Tiempo medio | Pico `tracemalloc` (Techo) | Unidades de trabajo | Compuerta de precisión |",
        "| :--- | ---: | ---: | :--- | ---: |",
        *es_rows,
        "",
        "---",
        "",
        "## Presupuestos PEP 562 de importación en frío por subpaquete",
        "",
        "Cada subpaquete de dominio impone un presupuesto en subproceso limpio de `<= 25` módulos `puremacro.*` sin cargar `matplotlib` de forma ansiosa para un arranque rápido en WebAssembly/Pyodide:",
        "",
        "| Subpaquete | Módulos `puremacro.*` cargados | Techo CI | ¿Carga `matplotlib`? |",
        "| :--- | ---: | ---: | :--- |",
        *cold_lines,
        "",
        "---",
        "",
        "## Reproducir y verificar las pruebas localmente",
        "",
        "Ejecute la verificación determinista de 10 cargas o el barrido de escalamiento:",
        "",
        "```bash",
        "python benchmarks/benchmark_scaling.py --profile smoke --repetitions 1 --check",
        "python benchmarks/benchmark_scaling.py --profile smoke --repetitions 3 --output scaling.json",
        "```",
        "",
    ])
    return en_md, es_md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "standard"], default="smoke")
    parser.add_argument(
        "--suite",
        choices=["scaling", "canonical"],
        default=None,
        help="Select 'scaling' (4-family multi-size) or 'canonical' (10-workload deterministic gate).",
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=list(CANONICAL_FAMILIES),
        default=None,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Gate canonical 10-workload run against benchmarks/baselines.json.",
    )
    parser.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_BASELINES_PATH,
        help="Path to deterministic baselines JSON (default: benchmarks/baselines.json).",
    )
    parser.add_argument(
        "--update-baselines",
        action="store_true",
        help="Write fresh deterministic baselines to --baselines.",
    )
    parser.add_argument(
        "--render-docs",
        action="store_true",
        help="Render bilingual docs/benchmarks.md and docs/es/benchmarks.md from canonical run.",
    )
    args = parser.parse_args(argv)
    if args.repetitions < 1:
        parser.error("--repetitions must be >= 1")

    use_canonical = (
        args.suite == "canonical"
        or (
            args.suite is None
            and (args.check or args.update_baselines or args.render_docs)
            and args.families is None
        )
    )

    if use_canonical:
        fams = tuple(args.families) if args.families is not None else CANONICAL_FAMILIES
        report = run_canonical(args.profile, args.repetitions, args.seed, fams)
    else:
        fams = tuple(args.families) if args.families is not None else SCALING_FAMILIES
        report = run(args.profile, args.repetitions, args.seed, fams)

    if args.update_baselines:
        if not report["passed"]:
            print("Cannot update baselines from a failing benchmark run.", file=sys.stderr)
            return 1
        baselines_payload = build_baselines_payload(report)
        args.baselines.parent.mkdir(parents=True, exist_ok=True)
        args.baselines.write_text(
            json.dumps(baselines_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if args.check:
        if not args.baselines.is_file():
            print(f"Baselines file not found: {args.baselines}", file=sys.stderr)
            return 1
        baselines_data = json.loads(args.baselines.read_text(encoding="utf-8"))
        gate = check_against_baselines(report, baselines_data)
        report["baseline_check"] = gate
        report["passed"] = bool(report["passed"] and gate["passed"])

    if args.render_docs:
        baselines_for_docs = (
            json.loads(args.baselines.read_text(encoding="utf-8"))
            if args.baselines.is_file()
            else build_baselines_payload(report)
        )
        en_md, es_md = render_bilingual_benchmarks_markdown(report, baselines_for_docs)
        (ROOT / "docs" / "benchmarks.md").write_text(en_md, encoding="utf-8")
        (ROOT / "docs" / "es" / "benchmarks.md").write_text(es_md, encoding="utf-8")

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
