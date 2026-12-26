"""Consumption moments of the one-asset HANK monetary experiment."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from puremacro.solvers.diagnostics import SolverDiagnosticRecord
from puremacro.vfi.discretize import rouwenhorst
from .one_asset_hank import OneAssetHANKResult, OneAssetHANKSteadyState, _backward, _forward

__all__ = ["hank_consumption_moments"]


def _finite(values: Mapping[str, Any], fields: str) -> None:
    for key in fields.split():
        x = values.get(key) if isinstance(values, Mapping) else None
        if (not isinstance(x, (float, int, np.floating, np.integer))
                or isinstance(x, bool) or not np.isfinite(x)):
            raise ValueError(f"missing or nonfinite HANK field {key}")


def _same(x: Any, y: Any, label: str, tol: float = 1e-11) -> None:
    if not np.allclose(x, y, atol=tol, rtol=1e-12):
        raise ValueError(f"inconsistent HANK {label}")


def _steady_checks(ss: OneAssetHANKSteadyState) -> dict[str, float]:
    if not isinstance(ss, OneAssetHANKSteadyState) or ss.converged is not True:
        raise ValueError("a converged one-asset HANK steady state is required")
    p, agg, audit = ss.calibration, ss.aggregates, ss.diagnostics
    _finite(p, "r rstar B eis frisch rho_e sigma_e mu kappa phi Y Z w beta vphi")
    _finite(agg, "A C NE Div Tax Y pi")
    _finite(audit, "egm_iterations policy_fixed_point_error distribution_error "
                   "market_residual_max_abs upper_grid_mass calibration_evaluations")
    if not (p["r"] > -1 and 0 < p["beta"] < 1/(1+p["r"]) and p["vphi"] > 0
            and p["eis"] > 0 and p["frisch"] > 0 and abs(p["rho_e"]) < 1
            and p["sigma_e"] > 0 and p["mu"] > 1 and p["kappa"] > 0 and p["phi"] > 1):
        raise ValueError("invalid HANK calibration")
    _same([p["rstar"], p["w"], p["Y"], p["Z"], agg["Y"], agg["pi"], agg["Div"], agg["Tax"]],
          [p["r"], 1/p["mu"], 1., 1., 1., 0., 1-p["w"], p["r"]*p["B"]], "calibration")
    if not (audit["egm_iterations"] >= 1 and audit["calibration_evaluations"] >= 1
            and 0 <= audit["policy_fixed_point_error"] < 1e-12
            and 0 <= audit["distribution_error"] <= 1e-11
            and 0 <= audit["market_residual_max_abs"] <= 1e-8
            and 0 <= audit["upper_grid_mass"] <= 1e-8):
        raise ValueError("HANK steady-state diagnostics outside the supported tolerances")

    a, e, transition, d = ss.asset_grid, ss.e_grid, ss.transition, ss.distribution
    saving, c, hours, v = ss.policy_a, ss.policy_c, ss.policy_n, ss.marginal_value
    if not all(isinstance(x, np.ndarray) and x.dtype.kind == "f" and np.isfinite(x).all()
               for x in (a, e, transition, d, saving, c, hours, v)):
        raise ValueError("expected finite, real HANK grids, distribution and policies")
    if not (a.ndim == e.ndim == 1 and len(a) >= 10 and len(e) >= 2
            and a[0] == 0 and a[-1] > p["B"] > 0 and np.all(np.diff(a) > 0)
            and np.all(e > 0) and np.all(np.diff(e) > 0)
            and transition.shape == (len(e), len(e)) and np.all(transition >= 0)
            and all(x.shape == (len(a), len(e)) for x in (d, saving, c, hours, v))):
        raise ValueError("invalid HANK grid, transition or policy dimensions")
    if (d.min() < 0 or abs(d.sum()-1) > 1e-12 or d[-1].sum() > 1e-8
            or c.min() <= 0 or hours.min() <= 0 or v.min() <= 0 or saving.min() < 0):
        raise ValueError("infeasible stationary HANK distribution or household policies")
    if saving.max() > a[-1]:
        raise ValueError(f"stationary saving {saving.max():.12g} exceeds asset cap {a[-1]:.12g}")
    log_e, expected = rouwenhorst(len(e), p["rho_e"], p["sigma_e"]*np.sqrt(1-p["rho_e"]**2))
    _same(transition, expected, "skill transition")
    _same(np.diff(np.log(e)), np.diff(log_e), "skill grid")
    _same((d*e).sum(), 1., "mean skill", 1e-9)
    _same(d[-1].sum(), audit["upper_grid_mass"], "upper grid mass")
    error = float(np.max(np.abs(_forward(d, saving, a, transition) - d)))
    if not error <= 1e-11:
        raise ValueError("HANK distribution is not stationary")

    totals = np.array([(d*saving).sum(), (d*c).sum(), (d*hours*e).sum()])
    _same(totals, [agg["A"], agg["C"], agg["NE"]], "household aggregates")
    markets = float(np.max(np.abs(totals - [p["B"], 1., 1.])))
    _same(markets, audit["market_residual_max_abs"], "steady-state market residual")
    if markets > 1e-8:
        raise ValueError("HANK steady-state markets do not clear")
    transfer = agg["Div"] - agg["Tax"]
    budget = c + saving - (1+p["r"])*a[:, None] - (p["w"]*hours + transfer)*e
    violation = float(np.max(np.abs(budget)))
    if not violation < 1e-9:
        raise ValueError("HANK household budget does not balance")
    # Check a single EGM update against the stored decisions. This also
    # checks labor supply without assuming that interpolation preserves FOCs.
    update = _backward(v, a, e, transition, p, p["r"], p["w"], transfer)
    for actual, predicted in zip((v, saving, c, hours), update):
        _same(actual, predicted, "steady-state household policy", 1e-9)
    # Interpolation is linear, so average marginal utility over next
    # skill first, then interpolate once per current skill. This measures
    # the same relative Euler residual as the solver by a different route.
    uc = c ** (-1 / p["eis"])
    expected_uc = uc @ transition.T
    continuation = np.column_stack([
        np.interp(saving[:, j], a, expected_uc[:, j]) for j in range(len(e))
    ])
    gradient = p["beta"] * (1 + p["r"]) * continuation / uc - 1
    kkt = np.where(saving <= a[0] + 1e-6, np.maximum(gradient, 0.), gradient)
    euler = float(np.max(np.abs(kkt)))
    if not euler <= .01:
        raise ValueError("stationary HANK Euler KKT error above 0.01")
    return {"stationarity_error": error, "steady_budget_error": violation,
            "steady_market_residual": markets, "steady_upper_grid_mass": float(d[-1].sum()),
            "steady_max_saving": float(saving.max()), "measured_euler_kkt_max": euler}


def _path_checks(result: OneAssetHANKResult) -> None:
    path, info, record = result.paths, result.diagnostics, result.solver_diagnostics
    p, agg = result.steady_state.calibration, result.steady_state.aggregates
    nonlinear = result.nonlinear
    equations = ["nkpc_res", "asset_mkt", "labor_mkt", "goods_mkt"]
    required = "pi w Y C A NE r Div Tax".split() + equations
    if (not isinstance(path, pd.DataFrame) or len(path) < 2 or not path.columns.is_unique
            or not pd.api.types.is_integer_dtype(path.index.dtype)
            or not path.index.equals(pd.RangeIndex(len(path)))
            or any(k not in path or path[k].dtype.kind != "f" for k in required)
            or not np.isfinite(path[required].to_numpy(dtype=float)).all()):
        raise ValueError("expected complete finite HANK paths indexed by periods 0 through T-1")
    _finite(info, "iterations tolerance euler_kkt_max market_residual_max_abs")
    if not (info.get("residual_kind") == ("nonlinear" if nonlinear else "linearized")
            and 0 < info["tolerance"] <= 1e-6 and info["iterations"] >= 0
            and float(info["iterations"]).is_integer() and (nonlinear or info["iterations"] == 0)
            and 0 <= info["euler_kkt_max"] <= .01):
        raise ValueError("invalid path diagnostics or Euler KKT error above 0.01")
    if nonlinear:
        _finite(info, "minimum_mass mass_error upper_grid_mass household_budget_error "
                      "minimum_consumption minimum_saving")
        if not (-1e-12 <= info["minimum_mass"] <= 0 and 0 <= info["mass_error"] < 1e-10
                and result.steady_state.diagnostics["upper_grid_mass"] <= info["upper_grid_mass"] <= 1e-8
                and 0 <= info["household_budget_error"] < 1e-9
                and info["minimum_consumption"] > 0 and info["minimum_saving"] >= 0):
            raise ValueError("infeasible nonlinear HANK household or distribution diagnostics")

    # Rebuild the native audit record from the checked diagnostics to
    # detect stale support, tolerance, residual or convergence evidence.
    expected = replace(result, diagnostics=dict(info), solver_diagnostics=None)
    if (not isinstance(record, SolverDiagnosticRecord) or not record.is_pass
            or record != expected.solver_diagnostics):
        raise ValueError("missing, failed or inconsistent HANK solver diagnostics")
    residual = float(np.max(np.abs(path[equations].to_numpy())))
    if residual > max(1e-8, info["tolerance"]) or residual != info["market_residual_max_abs"]:
        raise ValueError("HANK path market residual fails the declared convergence check")

    pi, dw, dy, dc, da, dn, dr = (path[k].to_numpy() for k in ("pi", "w", "Y", "C", "A", "NE", "r"))
    y, w, r = 1 + dy, p["w"] + dw, p["r"] + dr
    if (pi.min() <= -1 or w.min() <= 0 or y.min() <= 0 or r.min() <= -1
            or (agg["C"] + dc).min() <= 0 or (agg["NE"] + dn).min() <= 0):
        raise ValueError("infeasible HANK aggregate levels")
    if nonlinear and (info["minimum_consumption"] > agg["C"] + dc.min() + 1e-9
                      or info["minimum_saving"] > agg["A"] + da.min() + 1e-9):
        raise ValueError("HANK household minima exceed the corresponding aggregates")
    _same(path["Tax"], p["B"]*dr, "tax path")
    _same(path["labor_mkt"], dn - dy + (agg["NE"]-1 if nonlinear else 0), "labor market")
    _same(path["asset_mkt"], da + (agg["A"]-p["B"] if nonlinear else 0), "asset market")
    if nonlinear:
        adjustment = p["mu"] / (p["mu"]-1) / (2*p["kappa"]) * np.log1p(pi)**2 * y
        goods = y - (agg["C"]+dc) - adjustment
        dividends = (1-w)*y - adjustment - agg["Div"]
        nkpc = (p["kappa"]*dw + np.r_[y[1:], 1.] / y * np.log1p(np.r_[pi[1:], 0.])
                / (1 + np.r_[r[1:], p["r"]]) - np.log1p(pi))
    else:
        goods = dy - dc
        dividends = (1-p["w"])*dy - dw
        nkpc = p["kappa"]*dw + np.r_[pi[1:], 0.] / (1+p["r"]) - pi
    _same(path["goods_mkt"], goods, "consumption and goods market")
    _same(path["Div"], dividends, "dividends")
    _same(path["nkpc_res"], nkpc, "Phillips curve")
    # The solver stores prices but omits the original shock arguments.
    # Check the implied AR(1) intercept, including the initial revaluation.
    shock = dr + (1 + (r if nonlinear else p["r"]))*pi - p["phi"]*np.r_[0., pi[:-1]]
    _same(shock[0], 0., "initial real rate")
    if len(shock) >= 3:
        decay = np.clip(shock[2]/shock[1], -1., 1.) if shock[1] else 0.
        _same(shock[2:], decay*shock[1:-1], "monetary shock path")


def _replay_households(result: OneAssetHANKResult) -> dict[str, float]:
    """Check nonnegative lottery weights at every nonlinear decision.

    Reconstruct the household choices conditional on stored prices, without
    solving for a new equilibrium. A signed lottery can leave total mass
    unchanged, and even an invalid cell can carry negligible population.
    """
    ss, path = result.steady_state, result.paths
    a, e, p, agg = ss.asset_grid, ss.e_grid, ss.calibration, ss.aggregates
    r = p["r"] + path["r"].to_numpy()
    w = p["w"] + path["w"].to_numpy()
    transfers = (agg["Div"] + path["Div"].to_numpy()) - (agg["Tax"] + path["Tax"].to_numpy())
    choices = []
    value = ss.marginal_value
    budget_error = 0.
    for t in reversed(range(len(path))):
        value, saving, c, hours = _backward(
            value, a, e, ss.transition, p, r[t], w[t], transfers[t]
        )
        if not (saving.min() >= a[0] and saving.max() <= a[-1]):
            raise ValueError(f"period {t} saving [{saving.min():.12g}, {saving.max():.12g}] "
                             f"outside asset grid [{a[0]:.12g}, {a[-1]:.12g}]")
        if not (c.min() > 0 and hours.min() > 0 and np.isfinite(c).all() and np.isfinite(hours).all()):
            raise ValueError(f"infeasible household choices at period {t}")
        budget = c + saving - (1+r[t])*a[:, None] - w[t]*e*hours - transfers[t]*e
        budget_error = max(budget_error, float(np.max(np.abs(budget))))
        choices.append((saving, c, hours))

    d = ss.distribution
    top_mass = float(d[-1].sum())
    mass_error = minimum_mass = 0.
    outcomes = np.empty((len(path), 3))
    for t, (saving, c, hours) in enumerate(reversed(choices)):
        outcomes[t] = (np.sum(d*saving), np.sum(d*c), np.sum(d*hours*e))
        d = _forward(d, saving, a, ss.transition)
        if not np.isfinite(d).all():
            raise ValueError(f"nonfinite distribution after period {t}")
        top_mass = max(top_mass, float(d[-1].sum()))
        mass_error = max(mass_error, abs(float(d.sum())-1))
        minimum_mass = min(minimum_mass, float(d.min()))
    if top_mass > 1e-8 or mass_error >= 1e-10 or minimum_mass < -1e-12 or budget_error >= 1e-9:
        raise ValueError("nonlinear HANK household replay failed feasibility checks")
    names = ["A", "C", "NE"]
    _same(outcomes, path[names].to_numpy() + [agg[k] for k in names], "replayed aggregates", 1e-9)
    diagnostics = dict(upper_grid_mass=top_mass, minimum_mass=minimum_mass, mass_error=mass_error,
                       household_budget_error=budget_error,
                       minimum_consumption=min(float(c.min()) for _, c, _ in choices),
                       minimum_saving=min(float(s.min()) for s, _, _ in choices))
    for key, measurement in diagnostics.items():
        _same(measurement, result.diagnostics[key], f"replayed {key}")
    return {"path_max_saving": max(float(s.max()) for s, _, _ in choices)}


def hank_consumption_moments(
    result: OneAssetHANKResult,
    *,
    periods: Sequence[int] = (0, 1, 4, 8),
    include_dispersion: bool = True,
) -> pd.Series:
    """Extract aggregate consumption responses and baseline log dispersion.

    Each C_t is a native level deviation in period t, with steady-state
    consumption normalized to one. sd_log_c is the population standard
    deviation of natural log consumption across stationary asset/skill
    cells, weighted by their invariant probabilities. It is independent of
    the shock path for a given baseline.

    Require a converged, supported one-asset HANK solution with the solver's
    Euler KKT screen (0.01), market and feasibility checks, and at most
    1e-8 mass at the upper asset node per the HANK reference comparison.
    Saving must lie on the asset grid even in zero-mass cells. Nonlinear
    paths replay the household block backward and the distribution forward
    at the supplied prices. The diagnostics attribute reports steady_max_saving
    and, for nonlinear paths, path_max_saving. These checks do not establish
    convergence across grids or horizons.
    """
    if not isinstance(result, OneAssetHANKResult) or not isinstance(result.steady_state, OneAssetHANKSteadyState):
        raise TypeError("expected a one-asset HANK result from solve_one_asset_hank")
    ss = result.steady_state
    if not (result.converged is True and ss.converged is True and isinstance(result.nonlinear, bool)):
        raise ValueError("a converged HANK steady state and equilibrium path are required")
    if not isinstance(include_dispersion, bool):
        raise TypeError("include_dispersion must be boolean")
    if isinstance(periods, (str, bytes, set, Mapping)) or not isinstance(periods, (Sequence, np.ndarray)):
        raise TypeError("periods must be an ordered sequence of integers")
    if isinstance(periods, np.ndarray) and periods.ndim != 1:
        raise ValueError("periods must be one-dimensional")
    requested = tuple(periods)
    if not requested or any(isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in requested):
        raise ValueError("periods must contain one or more integer dates")
    if len(set(requested)) != len(requested):
        raise ValueError("periods must be unique")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        measured = _steady_checks(ss)
        _path_checks(result)
        _same(result.diagnostics["euler_kkt_max"], measured["measured_euler_kkt_max"],
              "Euler KKT diagnostic", 1e-13)
        if min(requested) < 0 or max(requested) >= len(result.paths):
            raise ValueError("periods must be within the solved horizon")
        if result.nonlinear:
            measured.update(_replay_households(result))
        data = {f"C_{t}": float(result.paths.loc[t, "C"]) for t in requested}
        units = dict.fromkeys(data, "level deviation from steady state")
        if include_dispersion:
            log_c = np.log(ss.policy_c)
            mean = np.sum(ss.distribution * log_c)
            data["sd_log_c"] = float(np.sqrt(np.sum(ss.distribution * (log_c - mean)**2)))
            units["sd_log_c"] = "stationary population SD of natural log consumption"
    out = pd.Series(data, name="consumption", dtype=float)
    out.attrs.update(
        model="one_asset_hank", nonlinear=result.nonlinear, horizon=len(result.paths),
        periods=tuple(map(int, requested)), units=units,
        calibration={k: float(v) for k, v in ss.calibration.items()},
        grid={"n_a": len(ss.asset_grid), "n_e": len(ss.e_grid), "a_max": float(ss.asset_grid[-1])},
        diagnostics={**result.diagnostics, **measured},
    )
    return out
