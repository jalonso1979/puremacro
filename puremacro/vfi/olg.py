"""Overlapping-generations (OLG) stationary general equilibrium, multi-price vector GE,
inherited-cohort sequence-space Newton-Krylov transitions, and cohort CEV welfare.

Composes finite-horizon household problems (``FiniteHorizonProblem``, continuous
EGM / smooth EV1 DC-EGM ``dp.Model``, ``dp.LifeCycleModel``, or custom cohort
solvers) with demographic weighting, multi-instrument fiscal/factor closures
``(r, w, payroll_tax | benefit, bequest_transfer)``, Laffer-curve branch
multiplicity diagnostics, and inherited-cohort transition dynamics.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, newton_krylov, root

from puremacro.core.results import _TabularResultMixin
from puremacro.solvers.diagnostics import (
    SolverDiagnosticRecord,
    make_solver_diagnostic_record,
)
from puremacro.vfi.aggregate import evaluate_on_grid
from puremacro.vfi.distribution import lottery_push, push_distribution
from puremacro.vfi.finite_horizon import (
    FiniteHorizonProblem,
    FiniteHorizonSolution,
    life_cycle_distribution,
)


def stationary_age_weights(horizon: int, *, survival: Any = None, pop_growth: float = 0.0) -> np.ndarray:
    """Stationary population mass by age, length ``horizon``, summing to 1.

    ``ell_0 = 1``; ``ell_j = ell_{j-1} * s_{j-1} / (1 + pop_growth)`` where the
    conditional survival ``s`` (default all ones) is the same length-``horizon``
    vector ``FiniteHorizonProblem`` takes, with finite entries in [0, 1].
    Zero survival after age j gives zero weight to every older cohort. The
    last survival probability applies beyond the ages included here. With
    full survival and zero population growth, each age has weight ``1/J``.
    """
    J = int(horizon)
    if J < 1:
        raise ValueError(f"horizon must be >= 1; got {horizon}")
    s = np.ones(J) if survival is None else np.asarray(survival, dtype=float)
    if s.shape != (J,):
        raise ValueError(f"survival must have shape ({J},); got {s.shape}")
    if not np.all(np.isfinite(s)) or np.any(s < 0.0) or np.any(s > 1.0):
        raise ValueError("survival probabilities must lie in [0, 1]")
    g = 1.0 + float(pop_growth)
    if g <= 0.0:
        raise ValueError(f"pop_growth must be > -1; got {pop_growth}")
    ell = np.empty(J)
    ell[0] = 1.0
    for j in range(1, J):
        ell[j] = ell[j - 1] * s[j - 1] / g
    return ell / ell.sum()


def olg_aggregate(
    fn: Callable[..., Any],
    life_cycle_dist: np.ndarray,
    age_weights: np.ndarray,
    solution: Any,
    a_grid: Any,
    z_grid: Any,
    *,
    d_grid: Any = None,
    params: Mapping[str, Any] | None = None,
) -> float:
    """Per-age, demographically weighted integral ``sum_j ell_j * E_{cohort j}[fn]``.

    ``fn`` follows the finite-horizon eval convention -- ``fn([d,] a'_1.., a_1..,
    z, age, *params, xp=np)`` -- and is evaluated at each age ``j`` over cohort
    ``j``'s measure ``life_cycle_dist[j]`` using age ``j``'s policy
    (``solution.policy_aprime[j]`` and, if present, ``solution.policy_d[j]``).
    Correctly aggregates age- and policy-dependent quantities (labor, consumption)
    as well as pure state quantities (assets). Returns a float.
    """
    lcd = np.asarray(life_cycle_dist, dtype=float)
    w = np.asarray(age_weights, dtype=float)
    J = lcd.shape[0]
    if w.shape != (J,):
        raise ValueError(f"age_weights must have shape ({J},); got {w.shape}")
    extra = dict(params or {})

    # Continuous / EV1 EGM life-cycle solutions (aprime / choice_prob)
    if hasattr(solution, "aprime") and not hasattr(solution, "policy_aprime"):
        a_arr = np.asarray(a_grid, dtype=float)
        z_arr = np.asarray(z_grid, dtype=float)
        probs = getattr(solution, "choice_prob", None)
        ap_all = getattr(solution, "aprime_by_choice", None)
        pol_d = getattr(solution, "policy_d", None)
        total_c = 0.0
        for j in range(J):
            if probs is not None and ap_all is not None and d_grid is not None:
                d_vals = np.asarray(d_grid, dtype=float)
                val_j = np.zeros_like(lcd[j], dtype=float)
                for k, dv in enumerate(d_vals):
                    fk = fn(
                        dv,
                        ap_all[j, k],
                        a_arr[:, None],
                        z_arr[None, :],
                        j,
                        *extra.values(),
                        xp=np,
                    )
                    val_j += probs[j, k] * np.broadcast_to(np.asarray(fk, dtype=float), lcd[j].shape)
            elif pol_d is not None and d_grid is not None:
                d_vals = np.asarray(d_grid, dtype=float)
                dv_arr = d_vals[pol_d[j]]
                val_j = np.broadcast_to(
                    np.asarray(
                        fn(dv_arr, solution.aprime[j], a_arr[:, None], z_arr[None, :], j, *extra.values(), xp=np),
                        dtype=float,
                    ),
                    lcd[j].shape,
                )
            else:
                val_j = np.broadcast_to(
                    np.asarray(
                        fn(solution.aprime[j], a_arr[:, None], z_arr[None, :], j, *extra.values(), xp=np),
                        dtype=float,
                    ),
                    lcd[j].shape,
                )
            total_c += float(w[j]) * float(np.sum(lcd[j] * val_j))
        return total_c

    pol_a = np.asarray(solution.policy_aprime)
    pol_d = None if solution.policy_d is None else np.asarray(solution.policy_d)
    total = 0.0
    for j in range(J):
        pdj = None if pol_d is None else pol_d[j]
        vals = evaluate_on_grid(
            fn,
            pol_a[j],
            a_grid,
            z_grid,
            params={"age": j, **extra},
            policy_d=pdj,
            d_grid=d_grid,
        )
        total += float(w[j]) * float(np.sum(lcd[j] * vals))
    return total


@dataclass(frozen=True)
class OLGEquilibrium(_TabularResultMixin):
    """A solved stationary scalar-price OLG general equilibrium."""

    price: float
    residual: float
    solution: object  # FiniteHorizonSolution at the equilibrium price
    life_cycle_dist: np.ndarray
    age_weights: np.ndarray
    problem: object  # FiniteHorizonProblem at the equilibrium price
    n_evals: int


def olg_stationary_equilibrium(
    build_problem: Callable[[float], Any],
    market_residual: Callable[[float, Any, np.ndarray, np.ndarray, Any], float],
    price_bracket: tuple[float, float],
    *,
    age_weights: np.ndarray | Sequence[float],
    backend: str = "numpy",
    xtol: float = 1e-6,
    max_evals: int = 100,
) -> OLGEquilibrium:
    """Market-clearing price for a stationary OLG economy (scalar brentq).

    ``build_problem(price) -> FiniteHorizonProblem`` builds the life-cycle
    household at ``price``; ``market_residual(price, solution, life_cycle_dist,
    age_weights, problem) -> float`` (= 0 at equilibrium) aggregates the cleared
    market(s) -- typically capital and (endogenous) labor via ``olg_aggregate``.
    ``age_weights`` is the demographic mass by age (e.g. ``stationary_age_weights``).
    Returns an ``OLGEquilibrium``.
    """
    w = np.asarray(age_weights, dtype=float)
    counter = {"n": 0}

    def _resid(price: float) -> float:
        counter["n"] += 1
        prob = build_problem(price)
        sol = prob.solve(backend)
        lcd = life_cycle_distribution(sol, np.asarray(prob.P_z, dtype=float))
        return float(market_residual(price, sol, lcd, w, prob))

    lo, hi = price_bracket
    p_star = brentq(_resid, lo, hi, xtol=xtol, maxiter=max_evals)

    prob = build_problem(float(p_star))
    sol = prob.solve(backend)
    lcd = life_cycle_distribution(sol, np.asarray(prob.P_z, dtype=float))
    resid = float(market_residual(float(p_star), sol, lcd, w, prob))
    return OLGEquilibrium(
        price=float(p_star),
        residual=resid,
        solution=sol,
        life_cycle_dist=lcd,
        age_weights=w,
        problem=prob,
        n_evals=counter["n"],
    )


# ---------------------------------------------------------------------------
# Generalized Vector-Price OLG Equilibrium, Inherited-Cohort Transitions & CEV
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OLGMultiPriceEquilibrium(_TabularResultMixin):
    """Solved vector-price stationary OLG general equilibrium with Laffer diagnostics."""

    prices: dict[str, float]
    residuals: dict[str, float]
    max_residual: float
    aggregates: dict[str, float]
    solution: Any
    life_cycle_dist: np.ndarray
    age_weights: np.ndarray
    problem: Any
    converged: bool
    n_evals: int
    laffer_multiplicity: dict[str, Any] = field(default_factory=dict)
    solver_diagnostics: SolverDiagnosticRecord | None = None

    def _as_summary_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for k, v in self.prices.items():
            rows.append({"category": "price", "name": k, "value": float(v)})
        for k, v in self.residuals.items():
            rows.append({"category": "residual", "name": k, "value": float(v)})
        for k, v in self.aggregates.items():
            rows.append({"category": "aggregate", "name": k, "value": float(v)})
        rows.append({"category": "solver", "name": "max_residual", "value": float(self.max_residual)})
        rows.append({"category": "solver", "name": "converged", "value": bool(self.converged)})
        rows.append({"category": "solver", "name": "n_evals", "value": int(self.n_evals)})
        n_roots = int(self.laffer_multiplicity.get("n_distinct_roots", 1))
        rows.append({"category": "audit", "name": "laffer_distinct_roots", "value": n_roots})
        return pd.DataFrame(rows, columns=["category", "name", "value"])


@dataclass(frozen=True)
class OLGTransitionResult(_TabularResultMixin):
    """Solved multi-price OLG transition path with inherited cohorts and cohort CEV."""

    price_paths: pd.DataFrame
    residual_paths: pd.DataFrame
    aggregate_paths: pd.DataFrame
    initial_equilibrium: Any
    terminal_equilibrium: Any
    distributions: np.ndarray
    cohort_welfare: pd.DataFrame
    max_residual: float
    terminal_tail_error: float
    converged: bool
    iterations: int
    policies: dict[str, Any] = field(default_factory=dict)
    solver_diagnostics: SolverDiagnosticRecord | None = None

    def _as_summary_frame(self) -> pd.DataFrame:
        return self.price_paths.join(
            self.residual_paths.add_prefix("resid_"),
            how="left",
        )


def _solve_built_cohort(
    built: Any,
    *,
    backend: str = "numpy",
    dp_method: str | None = None,
    newborns: np.ndarray | None = None,
) -> tuple[Any, np.ndarray, Any]:
    """Unify cohort solves across ``FiniteHorizonProblem``, ``dp.Model``, ``LifeCycleModel``, and custom tuples."""
    if isinstance(built, tuple) and len(built) == 3:
        sol, lcd, prob = built
        return sol, np.asarray(lcd, dtype=float), prob

    if isinstance(built, FiniteHorizonProblem):
        sol_fh = built.solve(backend)
        lcd = life_cycle_distribution(sol_fh, np.asarray(built.P_z, dtype=float), newborns)
        return sol_fh, np.asarray(lcd, dtype=float), built

    cls_name = type(built).__name__
    if cls_name == "Model" and hasattr(built, "horizon") and hasattr(built, "_states"):
        dp_sol = built.solve(method=dp_method, backend=backend)
        raw = dp_sol.raw
        lcd_raw = dp_sol.distribution
        if lcd_raw is None:
            raise ValueError("dp.Model cohort solve returned distribution=None")
        return dp_sol, np.asarray(lcd_raw, dtype=float), built

    if cls_name == "LifeCycleModel" and hasattr(built, "solve"):
        lc_sol = built.solve(strict=False)
        return lc_sol, np.asarray(lc_sol.distribution, dtype=float), built

    if hasattr(built, "solve") and callable(built.solve):
        out = built.solve()
        if hasattr(out, "distribution") and out.distribution is not None:
            return out, np.asarray(out.distribution, dtype=float), built
        if hasattr(built, "P_z"):
            lcd_gen = life_cycle_distribution(out, np.asarray(built.P_z, dtype=float), newborns)
            return out, np.asarray(lcd_gen, dtype=float), built

    raise TypeError(
        "build_problem must return FiniteHorizonProblem, dp.Model, dp.LifeCycleModel, "
        f"or a (solution, life_cycle_dist, problem) tuple; got {type(built).__name__}"
    )


def _normalize_residual_output(
    raw_res: Any,
    expected_dim: int,
    default_names: Sequence[str],
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Coerce market_residual return into ``(resid_vec, resid_dict, extra_aggs)``.

    Supports:
    - ``Mapping[str, float]`` of length ``expected_dim`` (or ``{"residuals": {...}, "aggregates": {...}}``)
    - ``(residuals, aggregates)`` 2-tuple when ``expected_dim != 2`` or first element is a mapping/array
    - 1D sequence / ndarray of length ``expected_dim``
    """
    extra_aggs: dict[str, float] = {}
    if (
        isinstance(raw_res, tuple)
        and len(raw_res) == 2
        and isinstance(raw_res[1], Mapping)
        and (isinstance(raw_res[0], (Mapping, np.ndarray, list, tuple)))
        and not isinstance(raw_res[0], (int, float, np.floating))
    ):
        raw_part, agg_part = raw_res
        extra_aggs = {str(k): float(v) for k, v in agg_part.items()}
        raw_res = raw_part

    if isinstance(raw_res, Mapping):
        if "residuals" in raw_res and isinstance(raw_res["residuals"], Mapping):
            if "aggregates" in raw_res and isinstance(raw_res["aggregates"], Mapping):
                extra_aggs.update({str(k): float(v) for k, v in raw_res["aggregates"].items()})
            raw_res = raw_res["residuals"]
        res_dict = {str(k): float(v) for k, v in raw_res.items()}
        vec = np.array(list(res_dict.values()), dtype=float)
    else:
        vec = np.asarray(raw_res, dtype=float).ravel()
        names = [f"eq_{i}" if i >= len(default_names) else f"clear_{default_names[i]}" for i in range(len(vec))]
        res_dict = {nm: float(val) for nm, val in zip(names, vec)}

    if vec.shape != (expected_dim,):
        raise ValueError(
            f"market_residual returned {vec.size} equations, expected {expected_dim} matching declared prices"
        )
    return vec, res_dict, extra_aggs


def _box_to_unconstrained(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = hi - lo
    p = np.clip((x - lo) / span, 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def _unconstrained_to_box(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    u_clip = np.clip(u, -36.0, 36.0)
    sig = 1.0 / (1.0 + np.exp(-u_clip))
    return lo + (hi - lo) * sig


_FISCAL_NAME_TOKENS = ("tax", "tau", "payroll", "fiscal")


def olg_multi_price_equilibrium(
    build_problem: Callable[[dict[str, float]], Any],
    market_residual: Callable[[dict[str, float], Any, np.ndarray, np.ndarray, Any], Any],
    price_brackets: Mapping[str, tuple[float, float]],
    *,
    age_weights: np.ndarray | Sequence[float],
    initial_guess: Mapping[str, float] | Sequence[float] | None = None,
    newborns: np.ndarray | None = None,
    aggregate_fn: Callable[[dict[str, float], Any, np.ndarray, np.ndarray, Any], Mapping[str, float]] | None = None,
    backend: str = "numpy",
    dp_method: str | None = None,
    tol: float = 1e-10,
    max_evals: int = 200,
    method: str = "hybr",
    audit_laffer: bool = True,
    laffer_grid_points: int = 5,
    fail_on_multiplicity: bool = False,
) -> OLGMultiPriceEquilibrium:
    """Solve a vector-price stationary OLG general equilibrium with Laffer-branch diagnostics.

    Supports arbitrary multi-dimensional factor and fiscal closures such as
    ``(r, w, payroll_tax, bequest_transfer)`` or ``(r, benefit, bequest_transfer)``.
    """
    if not price_brackets:
        raise ValueError("price_brackets must declare at least one equilibrium price/instrument")
    price_names = tuple(str(k) for k in price_brackets.keys())
    k_dim = len(price_names)
    lo = np.empty(k_dim, dtype=float)
    hi = np.empty(k_dim, dtype=float)
    for idx, nm in enumerate(price_names):
        br = price_brackets[nm]
        if len(br) != 2:
            raise ValueError(f"price_brackets[{nm!r}] must be a (lo, hi) pair")
        b_lo, b_hi = float(br[0]), float(br[1])
        if not (math.isfinite(b_lo) and math.isfinite(b_hi) and b_lo < b_hi):
            raise ValueError(f"price_brackets[{nm!r}] requires finite lo < hi; got {br}")
        lo[idx], hi[idx] = b_lo, b_hi

    w_age = np.asarray(age_weights, dtype=float)
    if w_age.ndim != 1 or w_age.size < 1 or not np.all(np.isfinite(w_age)) or np.any(w_age < 0):
        raise ValueError("age_weights must be a finite 1-D non-negative vector")
    if float(w_age.sum()) <= 0.0:
        raise ValueError("age_weights must have positive total mass")
    w_age = w_age / float(w_age.sum())

    if initial_guess is None:
        x0 = 0.5 * (lo + hi)
    elif isinstance(initial_guess, Mapping):
        x0 = np.array(
            [float(initial_guess.get(nm, 0.5 * (lo[i] + hi[i]))) for i, nm in enumerate(price_names)],
            dtype=float,
        )
    else:
        x0 = np.asarray(initial_guess, dtype=float).ravel()
        if x0.shape != (k_dim,):
            raise ValueError(f"initial_guess must have length {k_dim}; got {x0.shape}")
    x0 = np.clip(x0, lo + 1e-8 * (hi - lo), hi - 1e-8 * (hi - lo))

    counter = {"n": 0}
    best_record: dict[str, Any] = {"norm": float("inf")}

    def _eval_at_x(x_vec: np.ndarray, *, count_eval: bool = True) -> tuple[np.ndarray, dict[str, float], dict[str, float], Any, np.ndarray, Any]:
        if count_eval:
            counter["n"] += 1
        p_dict = {nm: float(x_vec[i]) for i, nm in enumerate(price_names)}
        built = build_problem(p_dict)
        sol, lcd, prob = _solve_built_cohort(built, backend=backend, dp_method=dp_method, newborns=newborns)
        raw_res = market_residual(p_dict, sol, lcd, w_age, prob)
        res_vec, res_dict, extra_aggs = _normalize_residual_output(raw_res, k_dim, price_names)
        inf_norm = float(np.max(np.abs(res_vec))) if np.all(np.isfinite(res_vec)) else float("inf")
        if inf_norm < best_record["norm"]:
            best_record.update(
                norm=inf_norm,
                x=x_vec.copy(),
                prices=p_dict,
                res_vec=res_vec.copy(),
                res_dict=res_dict,
                extra_aggs=extra_aggs,
                sol=sol,
                lcd=lcd,
                prob=prob,
            )
        return res_vec, res_dict, extra_aggs, sol, lcd, prob

    def _solve_from_start(x_start: np.ndarray, max_fev: int) -> tuple[np.ndarray, float, bool]:
        # 1D scalar bracketed solve if k_dim == 1 and endpoints bracket a root
        if k_dim == 1:
            f_lo = float(_eval_at_x(np.array([lo[0]]))[0][0])
            if abs(f_lo) <= tol:
                return np.array([lo[0]]), abs(f_lo), True
            f_hi = float(_eval_at_x(np.array([hi[0]]))[0][0])
            if abs(f_hi) <= tol:
                return np.array([hi[0]]), abs(f_hi), True
            if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi < 0.0:
                r_star = float(
                    brentq(
                        lambda val: float(_eval_at_x(np.array([float(val)]))[0][0]),
                        float(lo[0]),
                        float(hi[0]),
                        xtol=max(1e-14, 0.1 * tol),
                        maxiter=max_fev,
                    )
                )
                rv = _eval_at_x(np.array([r_star]))[0]
                err = float(np.max(np.abs(rv)))
                return np.array([r_star]), err, bool(err <= tol)

        # Box-transformed root search via smooth logit map
        u_init = _box_to_unconstrained(x_start, lo, hi)

        def _obj_u(u_vec: np.ndarray) -> np.ndarray:
            if counter["n"] >= max_evals:
                return np.asarray(best_record.get("res_vec", np.ones(k_dim)), dtype=float)
            x_cand = _unconstrained_to_box(u_vec, lo, hi)
            rv = _eval_at_x(x_cand)[0]
            if not np.all(np.isfinite(rv)):
                return np.full(k_dim, 1e6, dtype=float)
            return rv

        sol_method = method if method in ("hybr", "lm", "broyden1", "krylov", "df-sane") else "hybr"
        opts: dict[str, Any] = {}
        if sol_method == "hybr":
            opts = {"eps": 1e-8, "xtol": 1e-13, "maxfev": max(20, max_fev)}
        elif sol_method == "lm":
            opts = {"xtol": 1e-13, "ftol": 1e-13, "maxiter": max(20, max_fev)}
        else:
            opts = {"fatol": 0.1 * tol, "maxiter": max(15, max_fev // max(1, k_dim))}

        res_opt = root(_obj_u, u_init, method=sol_method, options=opts)
        x_cand = _unconstrained_to_box(np.asarray(res_opt.x, dtype=float), lo, hi)
        rv = _eval_at_x(x_cand)[0]
        err = float(np.max(np.abs(rv)))

        # Polish directly in x-coordinates if already close and strictly interior
        if err > tol and err < 1e-2 and counter["n"] < max_evals:
            margin = 1e-6 * (hi - lo)
            if np.all(x_cand > lo + margin) and np.all(x_cand < hi - margin):
                def _obj_x(xv: np.ndarray) -> np.ndarray:
                    xc = np.clip(xv, lo, hi)
                    penalty = xv - xc
                    rv_in = _eval_at_x(xc)[0]
                    return rv_in + 1e3 * penalty

                rem = max(15, max_evals - counter["n"])
                pol = root(_obj_x, x_cand, method="hybr", options={"xtol": 1e-14, "maxfev": rem})
                x_pol = np.clip(np.asarray(pol.x, dtype=float), lo, hi)
                rv_pol = _eval_at_x(x_pol)[0]
                err_pol = float(np.max(np.abs(rv_pol)))
                if err_pol < err:
                    x_cand, err = x_pol, err_pol

        return x_cand, err, bool(err <= tol)

    per_run_budget = max(30, max_evals // 2 if audit_laffer else max_evals)
    x_primary, err_primary, conv_primary = _solve_from_start(x0, per_run_budget)

    # Multi-start fallback if primary start did not reach tol
    if not conv_primary and counter["n"] < max_evals:
        for frac in (0.25, 0.75, 0.35, 0.65):
            if counter["n"] >= max_evals:
                break
            x_try = lo + frac * (hi - lo)
            rem_b = max(20, max_evals - counter["n"])
            x_c, err_c, ok_c = _solve_from_start(x_try, rem_b)
            if err_c < err_primary:
                x_primary, err_primary, conv_primary = x_c, err_c, ok_c
            if conv_primary:
                break

    # Final evaluation at best point found
    x_star = np.asarray(best_record.get("x", x_primary), dtype=float)
    res_vec, res_dict, extra_aggs, sol_star, lcd_star, prob_star = _eval_at_x(x_star, count_eval=False)
    max_res = float(np.max(np.abs(res_vec)))
    converged = bool(max_res <= tol and np.all(np.isfinite(res_vec)))

    # Laffer-curve branch-multiplicity & fiscal-slope audit
    fiscal_indices = [
        i for i, nm in enumerate(price_names)
        if any(tok in nm.lower() for tok in _FISCAL_NAME_TOKENS)
    ]
    candidate_roots: list[dict[str, float]] = []
    if converged:
        candidate_roots.append({nm: float(x_star[i]) for i, nm in enumerate(price_names)})

    fiscal_slope_signs: dict[str, float] = {}
    laffer_sign_changes = 0

    if audit_laffer and laffer_grid_points >= 3:
        probe_axes = fiscal_indices if fiscal_indices else ([0] if k_dim == 1 else [])
        for ax in probe_axes:
            nm_ax = price_names[ax]
            grid_vals = np.linspace(
                lo[ax] + 0.03 * (hi[ax] - lo[ax]),
                hi[ax] - 0.03 * (hi[ax] - lo[ax]),
                int(laffer_grid_points),
            )
            # Probe 1D cross-section along fiscal instrument holding other prices at x_star
            prof_vals: list[float] = []
            for gv in grid_vals:
                x_probe = x_star.copy()
                x_probe[ax] = float(gv)
                rv_p = _eval_at_x(x_probe, count_eval=False)[0]
                prof_vals.append(float(rv_p[ax]))

            prof_arr = np.asarray(prof_vals, dtype=float)
            finite_mask = np.isfinite(prof_arr)
            if np.sum(finite_mask) >= 2:
                pf = prof_arr[finite_mask]
                gf = grid_vals[finite_mask]
                for idx_s in range(len(pf) - 1):
                    if pf[idx_s] == 0.0 or pf[idx_s] * pf[idx_s + 1] < 0.0:
                        laffer_sign_changes += 1
                        # Attempt to converge alternate branch if far from x_star
                        mid_g = 0.5 * (gf[idx_s] + gf[idx_s + 1])
                        if abs(mid_g - x_star[ax]) > 0.05 * (hi[ax] - lo[ax]):
                            x_alt0 = x_star.copy()
                            x_alt0[ax] = float(mid_g)
                            if k_dim == 1:
                                try:
                                    r_alt = float(
                                        brentq(
                                            lambda v: float(_eval_at_x(np.array([float(v)]), count_eval=False)[0][0]),
                                            float(gf[idx_s]),
                                            float(gf[idx_s + 1]),
                                            xtol=max(1e-13, 0.1 * tol),
                                            maxiter=50,
                                        )
                                    )
                                    rv_alt = _eval_at_x(np.array([r_alt]), count_eval=False)[0]
                                    if float(np.max(np.abs(rv_alt))) <= max(tol * 10.0, 1e-8):
                                        cand = {price_names[0]: r_alt}
                                        if all(
                                            max(abs(cand[k] - r0[k]) for k in price_names) > 1e-3
                                            for r0 in candidate_roots
                                        ):
                                            candidate_roots.append(cand)
                                except ValueError:
                                    pass
                            else:
                                u_alt = _box_to_unconstrained(x_alt0, lo, hi)
                                opt_alt = root(
                                    lambda uv: _eval_at_x(_unconstrained_to_box(uv, lo, hi), count_eval=False)[0],
                                    u_alt,
                                    method="hybr",
                                    options={"xtol": 1e-12, "maxfev": 40 * k_dim},
                                )
                                x_alt = _unconstrained_to_box(np.asarray(opt_alt.x, dtype=float), lo, hi)
                                rv_alt = _eval_at_x(x_alt, count_eval=False)[0]
                                if float(np.max(np.abs(rv_alt))) <= max(tol * 10.0, 1e-8):
                                    cand = {nm: float(x_alt[i]) for i, nm in enumerate(price_names)}
                                    if all(
                                        max(abs(cand[k] - r0[k]) for k in price_names) > 1e-3
                                        for r0 in candidate_roots
                                    ):
                                        candidate_roots.append(cand)

            # Local fiscal derivative sign at x_star
            h_step = max(1e-5 * (hi[ax] - lo[ax]), 1e-7)
            xp_hi = np.clip(x_star[ax] + h_step, lo[ax], hi[ax])
            xp_lo = np.clip(x_star[ax] - h_step, lo[ax], hi[ax])
            if xp_hi > xp_lo:
                xh_vec, xl_vec = x_star.copy(), x_star.copy()
                xh_vec[ax], xl_vec[ax] = xp_hi, xp_lo
                fh = float(_eval_at_x(xh_vec, count_eval=False)[0][ax])
                fl = float(_eval_at_x(xl_vec, count_eval=False)[0][ax])
                fiscal_slope_signs[nm_ax] = float((fh - fl) / (xp_hi - xp_lo))

    n_distinct = max(1 if converged else 0, len(candidate_roots))
    laffer_info: dict[str, Any] = {
        "audited": bool(audit_laffer),
        "n_distinct_roots": int(n_distinct),
        "candidate_roots": candidate_roots,
        "is_unique_in_box": bool(n_distinct == 1),
        "laffer_sign_changes": int(laffer_sign_changes),
        "fiscal_local_slopes": fiscal_slope_signs,
    }

    aggs: dict[str, float] = dict(extra_aggs)
    if aggregate_fn is not None:
        user_aggs = aggregate_fn(
            {nm: float(x_star[i]) for i, nm in enumerate(price_names)},
            sol_star,
            lcd_star,
            w_age,
            prob_star,
        )
        aggs.update({str(k): float(v) for k, v in user_aggs.items()})

    # Boundary & Laffer support check
    at_boundary = bool(
        np.any(np.abs(x_star - lo) <= 1e-9 * (hi - lo))
        or np.any(np.abs(hi - x_star) <= 1e-9 * (hi - lo))
    )
    warnings_list: list[str] = []
    if n_distinct > 1:
        warnings_list.append(
            f"Laffer branch multiplicity detected: {n_distinct} distinct equilibrium roots inside price_brackets."
        )
    if at_boundary:
        warnings_list.append("Equilibrium solution lies on the boundary of price_brackets.")

    is_supported = not at_boundary and (not fail_on_multiplicity or n_distinct <= 1)
    if at_boundary:
        regime = "bracket_boundary_saturation"
    elif n_distinct > 1 and fail_on_multiplicity:
        regime = "laffer_branch_multiplicity"
    elif n_distinct > 1:
        regime = "interior_multi_branch"
    else:
        regime = "interior"

    diag = make_solver_diagnostic_record(
        converged=converged,
        iterations=int(counter["n"]),
        stopping_reason="tolerance_met" if converged else "max_evaluations_or_stalled",
        solver_method=f"olg_multi_price_{method}",
        tolerance=float(tol),
        is_accurate=bool(max_res <= tol),
        max_residual=max_res,
        residual_norm=float(np.linalg.norm(res_vec)),
        residual_type="market_and_fiscal_clearing",
        accuracy_tolerance=float(tol),
        residuals=res_dict,
        is_supported=is_supported,
        regime=regime,
        warnings=tuple(warnings_list),
        boundary_metrics={
            "n_distinct_roots": float(n_distinct),
            "min_bracket_distance": float(np.min(np.minimum(x_star - lo, hi - x_star) / (hi - lo))),
        },
        evidence={"laffer_multiplicity": laffer_info, "prices": {nm: float(x_star[i]) for i, nm in enumerate(price_names)}},
    )

    return OLGMultiPriceEquilibrium(
        prices={nm: float(x_star[i]) for i, nm in enumerate(price_names)},
        residuals=res_dict,
        max_residual=max_res,
        aggregates=aggs,
        solution=sol_star,
        life_cycle_dist=lcd_star,
        age_weights=w_age,
        problem=prob_star,
        converged=converged,
        n_evals=int(counter["n"]),
        laffer_multiplicity=laffer_info,
        solver_diagnostics=diag,
    )


def cohort_welfare_cev(
    baseline_value_or_consumption: np.ndarray,
    reform_value_or_consumption: np.ndarray,
    *,
    gamma: float = 2.0,
    beta: float = 0.96,
    survival: np.ndarray | Sequence[float] | None = None,
    initial_dist: np.ndarray | None = None,
    transition_distributions: np.ndarray | None = None,
    baseline_non_consumption_utility: np.ndarray | None = None,
    reform_non_consumption_utility: np.ndarray | None = None,
    mode: str = "value",
    first_age_label: int = 0,
) -> pd.DataFrame:
    """Compute remaining-lifetime Consumption-Equivalent Variation (CEV) across all OLG cohorts.

    Supports two exact modes:
    1. ``mode="value"``:
       ``baseline_value_or_consumption`` has shape ``(J, ...)`` (stationary value function
       at each age ``j``) and ``reform_value_or_consumption`` has shape ``(T, J, ...)``
       (value function along the transition at date ``t`` and age ``j``, or ``(J + T - 1,)``
       pre-integrated expected cohort utilities). Converts discounted utility differences into
       exact homothetic CRRA consumption equivalents:
       - For ``gamma == 1`` (log utility): ``CEV = exp((W_reform - W_base) / D_rem) - 1``,
         where ``D_rem = sum_{s=j0}^{J-1} beta^{s - j0} prod_{m=j0}^{s-1} survival[m]``.
       - For ``gamma != 1`` with unshifted CRRA ``c^(1 - gamma) / (1 - gamma)`` (plus optional
         non-consumption disutility ``baseline_non_consumption_utility`` / ``reform_non_consumption_utility``):
         ``CEV = ((W_reform - U_noncons_reform) / (W_base - U_noncons_base))^(1 / (1 - gamma)) - 1``.
    2. ``mode="consumption"``:
       Integrates discounted consumption powers ``c^(1 - gamma)`` (or ``log(c)`` at ``gamma == 1``)
       and optional non-consumption flow utility ``u_noncons`` along each cohort diagonal
       ``(t = entry + j, age = j)`` weighted by ``transition_distributions[t, j]`` vs
       ``initial_dist[j]``.

    Returns a ``pd.DataFrame`` indexed by ``entry`` in ``[-(J - 1), ..., T - 1]`` with columns
    ``["age_at_reform", "remaining_horizon", "cev", "cev_percent"]``.
    """
    g = float(gamma)
    b = float(beta)

    if mode == "consumption":
        c_base_arr = np.asarray(baseline_value_or_consumption, dtype=float)
        c_ref_arr = np.asarray(reform_value_or_consumption, dtype=float)
        if c_base_arr.ndim < 2 or c_ref_arr.ndim < 3:
            raise ValueError("mode='consumption' requires baseline (J, ...) and reform (T, J, ...) arrays")
        J = c_base_arr.shape[0]
        T = c_ref_arr.shape[0]
        if initial_dist is None or transition_distributions is None:
            raise ValueError("mode='consumption' requires initial_dist and transition_distributions")
        d0 = np.asarray(initial_dist, dtype=float)
        dt = np.asarray(transition_distributions, dtype=float)
        surv = np.ones(J, dtype=float) if survival is None else np.asarray(survival, dtype=float)

        nc_base = np.zeros_like(c_base_arr) if baseline_non_consumption_utility is None else np.asarray(baseline_non_consumption_utility, dtype=float)
        nc_ref = np.zeros_like(c_ref_arr) if reform_non_consumption_utility is None else np.asarray(reform_non_consumption_utility, dtype=float)

        # Precompute baseline remaining discounted moments from age j0..J-1
        is_log = abs(g - 1.0) < 1e-8
        base_c_term = np.zeros(J + 1, dtype=float)
        base_nc_term = np.zeros(J + 1, dtype=float)
        disc_denom = np.zeros(J + 1, dtype=float)
        for j in range(J - 1, -1, -1):
            c_safe = np.maximum(c_base_arr[j], 1e-300)
            flow_c = float(np.sum(d0[j] * (np.log(c_safe) if is_log else (c_safe ** (1.0 - g)) / (1.0 - g))))
            flow_nc = float(np.sum(d0[j] * nc_base[j]))
            eff_b = b * float(surv[j])
            base_c_term[j] = flow_c + eff_b * base_c_term[j + 1]
            base_nc_term[j] = flow_nc + eff_b * base_nc_term[j + 1]
            disc_denom[j] = 1.0 + eff_b * disc_denom[j + 1]

        # Terminal (date T-1) consumption & non-consumption used as stationary continuation for t >= T
        c_tail = c_ref_arr[-1]
        nc_tail = nc_ref[-1]
        d_tail = dt[min(T, dt.shape[0] - 1)]

        rows: list[dict[str, Any]] = []
        for entry in range(1 - J, T):
            j_start = max(0, -entry)
            w_disc = 1.0
            ref_c_val = 0.0
            ref_nc_val = 0.0
            for j in range(j_start, J):
                t_cal = entry + j
                if t_cal < T:
                    mass = dt[t_cal, j]
                    c_now = np.maximum(c_ref_arr[t_cal, j], 1e-300)
                    nc_now = nc_ref[t_cal, j]
                else:
                    mass = d_tail[j]
                    c_now = np.maximum(c_tail[j], 1e-300)
                    nc_now = nc_tail[j]
                fc = float(np.sum(mass * (np.log(c_now) if is_log else (c_now ** (1.0 - g)) / (1.0 - g))))
                fnc = float(np.sum(mass * nc_now))
                ref_c_val += w_disc * fc
                ref_nc_val += w_disc * fnc
                w_disc *= b * float(surv[j])

            if is_log:
                delta_u = (ref_c_val + ref_nc_val) - (base_c_term[j_start] + base_nc_term[j_start])
                cev_val = float(np.expm1(delta_u / max(disc_denom[j_start], 1e-15)))
            else:
                # Target consumption utility holding baseline non-consumption fixed:
                # (1 + lambda)^(1 - gamma) * base_c_term + base_nc_term = ref_c_val + ref_nc_val
                target_c_u = ref_c_val + (ref_nc_val - base_nc_term[j_start])
                ratio = target_c_u / base_c_term[j_start]
                if ratio <= 0.0:
                    cev_val = float("nan")
                else:
                    cev_val = float(np.expm1(np.log(ratio) / (1.0 - g)))

            rows.append(
                {
                    "entry": int(entry),
                    "age_at_reform": int(first_age_label + j_start),
                    "remaining_horizon": int(J - j_start),
                    "cev": cev_val,
                    "cev_percent": 100.0 * cev_val,
                }
            )
        return pd.DataFrame(rows).set_index("entry")

    # mode == "value"
    v_base = np.asarray(baseline_value_or_consumption, dtype=float)
    v_ref = np.asarray(reform_value_or_consumption, dtype=float)
    if v_base.ndim < 1 or v_ref.ndim < 2:
        raise ValueError("mode='value' requires baseline (J, ...) and reform (T, J, ...) value arrays")
    J = v_base.shape[0]
    T = v_ref.shape[0]
    surv = np.ones(J, dtype=float) if survival is None else np.asarray(survival, dtype=float)

    disc_denom = np.zeros(J + 1, dtype=float)
    for j in range(J - 1, -1, -1):
        disc_denom[j] = 1.0 + b * float(surv[j]) * disc_denom[j + 1]

    if initial_dist is not None:
        d0 = np.asarray(initial_dist, dtype=float)
    else:
        state_shape = v_base.shape[1:]
        n_cells = max(1, int(np.prod(state_shape)))
        d0 = np.full(v_base.shape, 1.0 / n_cells, dtype=float)

    dt = d0[None, ...] if transition_distributions is None else np.asarray(transition_distributions, dtype=float)
    nc_b = np.zeros(J, dtype=float) if baseline_non_consumption_utility is None else np.asarray(baseline_non_consumption_utility, dtype=float)
    nc_r = np.zeros(J + T - 1, dtype=float) if reform_non_consumption_utility is None else np.asarray(reform_non_consumption_utility, dtype=float)

    is_log = abs(g - 1.0) < 1e-8
    rows_v: list[dict[str, Any]] = []
    for idx_c, entry in enumerate(range(1 - J, T)):
        j_start = max(0, -entry)
        t_start = max(0, entry)
        w_base = float(np.sum(d0[j_start] * v_base[j_start]))
        mass_start = d0[j_start] if entry <= 0 else dt[min(t_start, dt.shape[0] - 1), 0]
        w_ref = float(np.sum(mass_start * v_ref[t_start, j_start]))

        if is_log:
            cev_val = float(np.expm1((w_ref - w_base) / max(disc_denom[j_start], 1e-15)))
        else:
            denom_u = w_base - float(nc_b[j_start])
            numer_u = w_ref - float(nc_r[idx_c])
            ratio = numer_u / denom_u if denom_u != 0.0 else float("nan")
            if not math.isfinite(ratio) or ratio <= 0.0:
                # Shifted CRRA (c^(1-g) - 1)/(1-g) fallback: add D_rem / (1 - g)
                shift = disc_denom[j_start] / (1.0 - g)
                denom_s = denom_u + shift
                numer_s = numer_u + shift
                ratio = numer_s / denom_s if denom_s != 0.0 else float("nan")
            cev_val = float(np.expm1(np.log(ratio) / (1.0 - g))) if (math.isfinite(ratio) and ratio > 0.0) else float("nan")

        rows_v.append(
            {
                "entry": int(entry),
                "age_at_reform": int(first_age_label + j_start),
                "remaining_horizon": int(J - j_start),
                "cev": cev_val,
                "cev_percent": 100.0 * cev_val,
            }
        )
    return pd.DataFrame(rows_v).set_index("entry")


def _push_cohort_step(
    dist_j: np.ndarray,
    sol_cohort: Any,
    age: int,
    prob_cohort: Any,
) -> np.ndarray:
    """Propagate cohort distribution from ``age`` to ``age + 1`` across discrete, EGM, EV1 DC-EGM, or LifeCycle solutions."""
    # 1. dp.DPSolution wrapping EGMPlan / VFI
    raw = getattr(sol_cohort, "raw", sol_cohort)
    P_z = getattr(sol_cohort, "P", getattr(prob_cohort, "P_z", None))

    if hasattr(raw, "choice_prob") and raw.choice_prob is not None and hasattr(raw, "aprime_by_choice") and raw.aprime_by_choice is not None:
        a_grid = np.asarray(
            sol_cohort._c.state_grids[0] if hasattr(sol_cohort, "_c") else prob_cohort.a_grid,
            dtype=float,
        )
        P_mat = np.asarray(P_z, dtype=float)
        probs_j = raw.choice_prob[age]
        aps_j = raw.aprime_by_choice[age]
        out = np.zeros_like(dist_j, dtype=float)
        for k in range(probs_j.shape[0]):
            out += lottery_push(dist_j * probs_j[k], aps_j[k], a_grid, P_mat)
        return out

    if hasattr(raw, "aprime"):
        a_grid = np.asarray(
            sol_cohort._c.state_grids[0] if hasattr(sol_cohort, "_c") else prob_cohort.a_grid,
            dtype=float,
        )
        P_mat = np.asarray(P_z, dtype=float)
        return lottery_push(dist_j, raw.aprime[age], a_grid, P_mat)

    if isinstance(raw, FiniteHorizonSolution) or hasattr(raw, "policy_aprime"):
        P_mat = np.asarray(P_z, dtype=float)
        return push_distribution(dist_j, raw.policy_aprime[age], P_mat)

    if hasattr(raw, "policy_index") and hasattr(raw, "retired") and hasattr(raw, "model"):
        from puremacro.dp.lifecycle import _forward

        return _forward(raw.model, age, dist_j, raw.policy_index[age], raw.retired[age], raw.policy_weight[age])

    raise TypeError(f"Unsupported cohort solution type {type(sol_cohort).__name__} for forward propagation")


def _extract_age_slice(sol_cohort: Any, age: int) -> dict[str, Any]:
    """Extract age-j policy & value slice from a solved cohort problem."""
    raw = getattr(sol_cohort, "raw", sol_cohort)
    out: dict[str, Any] = {"solution": sol_cohort, "raw": raw, "age": age}
    if hasattr(raw, "V"):
        out["V"] = raw.V[age]
    elif hasattr(raw, "value"):
        out["V"] = raw.value[age]
    if hasattr(raw, "c"):
        out["c"] = raw.c[age]
    elif hasattr(raw, "consumption"):
        out["c"] = raw.consumption[age]
    if hasattr(raw, "aprime"):
        out["aprime"] = raw.aprime[age]
    elif hasattr(raw, "saving"):
        out["aprime"] = raw.saving[age]
    if hasattr(raw, "policy_aprime"):
        out["policy_aprime"] = raw.policy_aprime[age]
    if hasattr(raw, "policy_d") and raw.policy_d is not None:
        out["policy_d"] = raw.policy_d[age]
    if hasattr(raw, "choice_prob") and raw.choice_prob is not None:
        out["choice_prob"] = raw.choice_prob[age]
    if hasattr(raw, "aprime_by_choice") and raw.aprime_by_choice is not None:
        out["aprime_by_choice"] = raw.aprime_by_choice[age]
    if hasattr(raw, "c_by_choice") and raw.c_by_choice is not None:
        out["c_by_choice"] = raw.c_by_choice[age]
    if hasattr(raw, "hours"):
        out["hours"] = raw.hours[age]
    if hasattr(raw, "retired"):
        out["retired"] = raw.retired[age]
    return out


def olg_transition_path(
    build_cohort_problem: Callable[[dict[str, np.ndarray], int], Any],
    period_market_residual: Callable[[dict[str, float], int, list[dict[str, Any]], np.ndarray, np.ndarray], Any],
    initial_equilibrium: Any,
    terminal_equilibrium: Any,
    *,
    T: int,
    age_weights: np.ndarray | Sequence[float] | None = None,
    price_brackets: Mapping[str, tuple[float, float]] | None = None,
    initial_path_guess: Mapping[str, Sequence[float]] | np.ndarray | None = None,
    newborns: np.ndarray | Callable[[int], np.ndarray] | None = None,
    gamma: float = 2.0,
    beta: float = 0.96,
    survival: np.ndarray | Sequence[float] | None = None,
    first_age_label: int = 0,
    backend: str = "numpy",
    dp_method: str | None = None,
    solver: str = "newton_krylov",
    damping: float = 0.6,
    tol: float = 1e-10,
    tail_tol: float = 1e-4,
    max_iter: int = 80,
) -> OLGTransitionResult:
    """Solve a sequence-space vector-price OLG transition path with inherited date-0 cohorts.

    Parameters
    ----------
    build_cohort_problem : callable ``(price_schedule_dict, entry) -> cohort_problem``
        Given ``price_schedule_dict = {price_name: array_of_length_J}`` (the exact
        factor/fiscal schedule faced by cohort ``entry`` across ages ``0..J-1``,
        clamped to ``initial_equilibrium.prices`` for ``t < 0`` and
        ``terminal_equilibrium.prices`` for ``t >= T``) and ``entry in [-(J-1), ..., T-1]``,
        returns a ``FiniteHorizonProblem``, ``dp.Model``, ``LifeCycleModel``, or
        ``(solution, dist, problem)`` tuple.
    period_market_residual : callable ``(prices_t, t, age_slices_t, dist_t, age_weights_t) -> residuals``
        Evaluates the ``K`` market/fiscal clearing residuals (and optional ``(residuals, aggregates)``
        pair) at calendar date ``t in [0, ..., T-1]`` given cross-sectional policies ``age_slices_t``
        (list of length ``J``) and cohort distributions ``dist_t`` (shape ``(J, ...)``).
    initial_equilibrium, terminal_equilibrium : OLGMultiPriceEquilibrium or custom object
        Must expose ``.prices`` (dict) or ``.price`` (float), ``.life_cycle_dist`` (ndarray ``(J, ...)``),
        and ``.solution``.
    T : int
        Transition horizon length (number of dates ``0..T-1`` before terminal regime applies at ``t >= T``).
    solver : {'newton_krylov', 'hybr', 'broyden1'}, default 'newton_krylov'
        Sequence-space nonlinear solver over the ``(T, K)`` price/fiscal trajectory.
    """
    T_int = int(T)
    if T_int < 2:
        raise ValueError(f"Transition horizon T must be >= 2; got {T}")

    init_prices = (
        dict(initial_equilibrium.prices)
        if hasattr(initial_equilibrium, "prices")
        else {"price": float(initial_equilibrium.price)}
    )
    term_prices = (
        dict(terminal_equilibrium.prices)
        if hasattr(terminal_equilibrium, "prices")
        else {"price": float(terminal_equilibrium.price)}
    )
    price_names = tuple(init_prices.keys())
    if set(term_prices.keys()) != set(price_names):
        raise ValueError("initial_equilibrium and terminal_equilibrium must share the same price keys")
    K = len(price_names)

    init_dist = np.asarray(initial_equilibrium.life_cycle_dist, dtype=float)
    term_dist = np.asarray(terminal_equilibrium.life_cycle_dist, dtype=float)
    J = init_dist.shape[0]

    if age_weights is not None:
        w_base = np.asarray(age_weights, dtype=float)
    elif hasattr(initial_equilibrium, "age_weights"):
        w_base = np.asarray(initial_equilibrium.age_weights, dtype=float)
    else:
        w_base = stationary_age_weights(J, survival=survival)
    if w_base.ndim == 1:
        w_path = np.broadcast_to(w_base[None, :] / float(w_base.sum()), (T_int, J))
    elif w_base.shape == (T_int, J):
        w_path = w_base / w_base.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"age_weights must have shape ({J},) or ({T_int}, {J}); got {w_base.shape}")

    p_init_vec = np.array([float(init_prices[nm]) for nm in price_names], dtype=float)
    p_term_vec = np.array([float(term_prices[nm]) for nm in price_names], dtype=float)

    if initial_path_guess is None:
        # Smooth exponential blend from initial towards terminal prices
        decay = np.exp(-np.arange(T_int, dtype=float) / max(float(J), 4.0))[:, None]
        x_guess = p_term_vec[None, :] + decay * (p_init_vec[None, :] - p_term_vec[None, :])
    elif isinstance(initial_path_guess, Mapping):
        x_guess = np.column_stack([np.asarray(initial_path_guess[nm], dtype=float) for nm in price_names])
    else:
        x_guess = np.asarray(initial_path_guess, dtype=float).reshape(T_int, K)

    lo_vec: np.ndarray | None = None
    hi_vec: np.ndarray | None = None
    if price_brackets is not None:
        lo_vec = np.array([float(price_brackets[nm][0]) for nm in price_names], dtype=float)
        hi_vec = np.array([float(price_brackets[nm][1]) for nm in price_names], dtype=float)
        x_guess = np.clip(x_guess, lo_vec[None, :] + 1e-8 * (hi_vec - lo_vec)[None, :], hi_vec[None, :] - 1e-8 * (hi_vec - lo_vec)[None, :])

    def _newborn_at(t_idx: int) -> np.ndarray:
        if newborns is None:
            return init_dist[0].copy()
        if callable(newborns):
            nb = np.asarray(newborns(t_idx), dtype=float)
        else:
            nb = np.asarray(newborns, dtype=float)
        return nb / float(nb.sum())

    eval_counter = {"n": 0}
    last_eval: dict[str, Any] = {}

    def _evaluate_path(x_mat: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, float]], np.ndarray, np.ndarray, np.ndarray | None]:
        eval_counter["n"] += 1
        if lo_vec is not None and hi_vec is not None:
            x_eff = np.clip(x_mat, lo_vec[None, :], hi_vec[None, :])
            box_pen = x_mat - x_eff
        else:
            x_eff = x_mat
            box_pen = np.zeros_like(x_mat)

        # Solve each cohort diagonal entry in [-(J-1), ..., T-1]
        # Notice cohorts entering at entry >= T - 1 that face identical terminal schedules can reuse cache!
        schedule_cache: dict[bytes, tuple[Any, Any]] = {}
        age_slices_by_t: list[list[dict[str, Any]]] = [[{} for _ in range(J)] for _ in range(T_int)]
        cohort_sols: dict[int, tuple[Any, Any]] = {}

        state_shape = init_dist.shape[1:]
        v_grid = np.zeros((T_int, J, *state_shape), dtype=float)
        c_grid: np.ndarray | None = None

        for entry in range(1 - J, T_int):
            ages = np.arange(J)
            cal_dates = entry + ages
            sched: dict[str, np.ndarray] = {}
            for k_idx, nm in enumerate(price_names):
                arr_p = np.empty(J, dtype=float)
                pre = cal_dates < 0
                mid = (cal_dates >= 0) & (cal_dates < T_int)
                post = cal_dates >= T_int
                arr_p[pre] = p_init_vec[k_idx]
                arr_p[mid] = x_eff[cal_dates[mid], k_idx]
                arr_p[post] = p_term_vec[k_idx]
                sched[nm] = arr_p

            # Cache cohorts with identical price schedules (only when entry-independent;
            # pass entry=0 key only if post-reform stationary tail)
            sched_key = b"".join(sched[nm].tobytes() for nm in price_names)
            if entry > 0 and sched_key in schedule_cache:
                sol_c, prob_c = schedule_cache[sched_key]
            else:
                built_c = build_cohort_problem(sched, entry)
                sol_c, _, prob_c = _solve_built_cohort(built_c, backend=backend, dp_method=dp_method)
                if entry > 0:
                    schedule_cache[sched_key] = (sol_c, prob_c)

            cohort_sols[entry] = (sol_c, prob_c)
            j_lo = max(0, -entry)
            j_hi = min(J, T_int - entry)
            for j in range(j_lo, j_hi):
                t_cal = entry + j
                sl = _extract_age_slice(sol_c, j)
                age_slices_by_t[t_cal][j] = sl
                if "V" in sl and sl["V"].shape == state_shape:
                    v_grid[t_cal, j] = sl["V"]
                if "c" in sl and sl["c"].shape == state_shape:
                    if c_grid is None:
                        c_grid = np.zeros((T_int, J, *state_shape), dtype=float)
                    c_grid[t_cal, j] = sl["c"]

        # Propagate cross-sectional cohort distributions forward from inherited dist[0] = init_dist
        dists = np.zeros((T_int + 1, J, *state_shape), dtype=float)
        dists[0] = init_dist.copy()
        for t_cal in range(1, T_int + 1):
            dists[t_cal, 0] = _newborn_at(t_cal)

        for t_cal in range(T_int):
            for j in range(J - 1):
                entry = t_cal - j
                sol_c, prob_c = cohort_sols[entry]
                dists[t_cal + 1, j + 1] = _push_cohort_step(dists[t_cal, j], sol_c, j, prob_c)

        # Evaluate date-by-date market & fiscal clearing residuals
        res_mat = np.empty((T_int, K), dtype=float)
        res_dicts: list[dict[str, float]] = []
        agg_dicts: list[dict[str, float]] = []
        for t_cal in range(T_int):
            p_t = {nm: float(x_eff[t_cal, i]) for i, nm in enumerate(price_names)}
            raw_r = period_market_residual(p_t, t_cal, age_slices_by_t[t_cal], dists[t_cal], w_path[t_cal])
            rv_t, rd_t, ag_t = _normalize_residual_output(raw_r, K, price_names)
            res_mat[t_cal] = rv_t + 1e3 * box_pen[t_cal]
            res_dicts.append(rd_t)
            agg_dicts.append(ag_t)

        last_eval.update(
            x=x_eff.copy(),
            res_mat=res_mat.copy(),
            res_dicts=res_dicts,
            agg_dicts=agg_dicts,
            dists=dists,
            v_grid=v_grid,
            c_grid=c_grid,
        )
        return res_mat, res_dicts, agg_dicts, dists, v_grid, c_grid

    # Solve sequence-space nonlinear system F(X) = 0
    r0_mat = _evaluate_path(x_guess)[0]
    best_x = x_guess.copy()
    best_err = float(np.max(np.abs(r0_mat)))

    if best_err > tol:
        def _flat_F(x_flat: np.ndarray) -> np.ndarray:
            rm = _evaluate_path(x_flat.reshape(T_int, K))[0]
            err = float(np.max(np.abs(rm)))
            nonlocal best_x, best_err
            if math.isfinite(err) and err < best_err:
                best_err = err
                best_x = x_flat.reshape(T_int, K).copy()
            return rm.ravel()

        if solver == "newton_krylov":
            try:
                sol_flat = newton_krylov(
                    _flat_F,
                    best_x.ravel(),
                    method="lgmres",
                    inner_maxiter=25,
                    maxiter=int(max_iter),
                    f_tol=0.2 * float(tol),
                    rdiff=1e-6,
                )
                _flat_F(np.asarray(sol_flat, dtype=float))
            except Exception:
                pass

        if best_err > tol:
            fallback_method = "hybr" if (T_int * K <= 240 or solver == "hybr") else "df-sane"
            opts_fb: dict[str, Any] = (
                {"xtol": 1e-13, "maxfev": max(60, int(max_iter) * max(4, T_int * K))}
                if fallback_method == "hybr"
                else {"fatol": 0.2 * float(tol), "maxfev": max(80, int(max_iter) * 10)}
            )
            res_fb = root(_flat_F, best_x.ravel(), method=fallback_method, options=opts_fb)
            _flat_F(np.asarray(res_fb.x, dtype=float))

    res_mat, res_dicts, agg_dicts, dists, v_grid, c_grid = _evaluate_path(best_x)
    x_final = last_eval["x"]
    max_res = float(np.max(np.abs(res_mat)))
    converged = bool(max_res <= tol and np.all(np.isfinite(res_mat)))

    # Terminal horizon tail audit: total-variation distance between dists[T] and terminal stationary dist
    axes_state = tuple(range(1, term_dist.ndim))
    tv_by_age = 0.5 * np.sum(np.abs(dists[T_int] - term_dist), axis=axes_state)
    price_tail_gap = float(np.max(np.abs(x_final[-1] - p_term_vec)))
    tail_err = float(max(float(np.max(tv_by_age)), price_tail_gap))

    # Cohort CEV welfare calculation
    init_sol = initial_equilibrium.solution
    init_raw = getattr(init_sol, "raw", init_sol)
    v_base_raw = getattr(init_raw, "V", getattr(init_raw, "value", None))
    c_base_raw = getattr(init_raw, "c", getattr(init_raw, "consumption", None))
    if c_grid is not None and c_base_raw is not None and np.asarray(c_base_raw).shape == init_dist.shape:
        welfare_df = cohort_welfare_cev(
            np.asarray(c_base_raw, dtype=float),
            c_grid,
            gamma=gamma,
            beta=beta,
            survival=survival,
            initial_dist=init_dist,
            transition_distributions=dists,
            mode="consumption",
            first_age_label=first_age_label,
        )
    elif v_base_raw is not None and np.asarray(v_base_raw).shape == init_dist.shape:
        welfare_df = cohort_welfare_cev(
            np.asarray(v_base_raw, dtype=float),
            v_grid,
            gamma=gamma,
            beta=beta,
            survival=survival,
            initial_dist=init_dist,
            transition_distributions=dists,
            mode="value",
            first_age_label=first_age_label,
        )
    else:
        welfare_df = pd.DataFrame(
            [
                {
                    "entry": int(e),
                    "age_at_reform": int(first_age_label + max(0, -e)),
                    "remaining_horizon": int(J - max(0, -e)),
                    "cev": 0.0,
                    "cev_percent": 0.0,
                }
                for e in range(1 - J, T_int)
            ]
        ).set_index("entry")

    period_idx = pd.RangeIndex(T_int, name="period")
    price_df = pd.DataFrame(x_final, index=period_idx, columns=list(price_names))
    resid_df = pd.DataFrame(res_dicts, index=period_idx)
    agg_df = pd.DataFrame(agg_dicts, index=period_idx) if any(agg_dicts) else pd.DataFrame(index=period_idx)

    tail_ok = bool(tail_err <= tail_tol)
    warnings_tr: list[str] = []
    if not tail_ok:
        warnings_tr.append(
            f"Terminal horizon tail error {tail_err:.3e} exceeds tail_tol={tail_tol:.1e}; increase T."
        )
    is_acc = bool(max_res <= tol and tail_ok)
    diag = make_solver_diagnostic_record(
        converged=converged,
        iterations=int(eval_counter["n"]),
        stopping_reason="tolerance_met" if converged else "max_iterations",
        solver_method=f"olg_transition_{solver}",
        tolerance=float(tol),
        is_accurate=is_acc,
        max_residual=max_res,
        residual_norm=float(np.linalg.norm(res_mat)),
        residual_type="sequence_market_clearing_and_tail",
        accuracy_tolerance=float(tol),
        residuals={
            "max_market_residual": max_res,
            "terminal_tail_error": tail_err,
        },
        is_supported=True,
        regime="interior" if tail_ok else "terminal_horizon_truncated",
        warnings=tuple(warnings_tr),
        boundary_metrics={"terminal_tail_error": tail_err, "tail_tol": float(tail_tol)},
        evidence={"T": T_int, "J": J, "price_names": list(price_names)},
    )

    policies_out: dict[str, Any] = {"V": v_grid}
    if c_grid is not None:
        policies_out["c"] = c_grid

    return OLGTransitionResult(
        price_paths=price_df,
        residual_paths=resid_df,
        aggregate_paths=agg_df,
        initial_equilibrium=initial_equilibrium,
        terminal_equilibrium=terminal_equilibrium,
        distributions=dists,
        cohort_welfare=welfare_df,
        max_residual=max_res,
        terminal_tail_error=tail_err,
        converged=converged,
        iterations=int(eval_counter["n"]),
        policies=policies_out,
        solver_diagnostics=diag,
    )


__all__ = [
    "stationary_age_weights",
    "olg_aggregate",
    "olg_stationary_equilibrium",
    "OLGEquilibrium",
    "OLGMultiPriceEquilibrium",
    "OLGTransitionResult",
    "olg_multi_price_equilibrium",
    "olg_transition_path",
    "cohort_welfare_cev",
]
