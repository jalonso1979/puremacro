"""Independent off-grid Euler checks and local refinement for two-asset EGM."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from ._egm_two_asset import TwoAssetEGMPlan, TwoAssetHouseholdSolution
from ._expr import ModelSpecError
from ._results import DPSolution
from .modfile import load_mod
from .model import Model


def _plan(solution):
    if not isinstance(solution.raw, TwoAssetHouseholdSolution) or not solution.raw.converged:
        raise ModelSpecError("a converged two-asset EGM solution is required")
    # Preserve the solution's grids, compiled equations, shock law and calibration.
    # The user may have edited the original Model for a subsequent scenario.
    # A plan installs policy hooks on its compiler, so give it a private copy.
    compiled = copy(solution._c)
    compiled.model = copy(compiled.model)
    compiled.model._params = {k: solution.params[f"p_{k}"] for k in compiled.param_names}
    return TwoAssetEGMPlan(compiled)


def _check(points, plan):
    if isinstance(points, pd.DataFrame) and tuple(points.columns) != (
        plan.illiquid_name,
        plan.liquid_name,
    ):
        raise ValueError("test columns must be illiquid then liquid")
    pairs = np.asarray(points, dtype=float)
    if pairs.ndim != 2 or not len(pairs) or pairs.shape[1] != 2 or not np.isfinite(pairs).all():
        raise ValueError("supply finite asset pairs, one per row")
    for i, g in enumerate((plan.a_grid, plan.b_grid)):
        if np.any((pairs[:, i] < g[0]) | (pairs[:, i] > g[-1])):
            raise ValueError("test assets outside declared domain")
    return pairs


def audit_portfolio(solution: DPSolution, points: Any) -> pd.DataFrame:
    """Reconstruct budgets at both dates and test the household optimality conditions.

    Rows are pairs (illiquid, liquid), repeated across all current income states.
    Only the two asset policies are interpolated. Compute consumption from
    resources and the adjustment cost, then recompute tomorrow's marginal
    values using the envelope theorem. Report marginal costs minus discounted
    benefits in current-consumption units. At a lower bound the gap may be
    positive. Upper grid truncation is flagged, not treated as an economic cap.
    """
    plan = _plan(solution)
    pairs = _check(points, plan)
    p = plan._extract_params(solution.params)
    a, b = plan.a_grid, plan.b_grid
    z = plan.s_grid
    ra, rb = 1 + p["r_a"], 1 + p["r_b"]
    interp = RegularGridInterpolator(
        (a, b), np.stack([solution.raw.aprime, solution.raw.bprime], axis=-1)
    )

    def budgets(q):
        ap, bp = np.moveaxis(interp(q), -1, 0)
        # Both today's and tomorrow's policies must be feasible before they
        # enter consumption or the envelope. Allow only roundoff at endpoints.
        for x, g in [(ap, a), (bp, b)]:
            eps = 32 * np.finfo(float).eps * max(1.0, abs(g[0]), abs(g[-1]))
            if not np.isfinite(x).all() or np.any((x < g[0] - eps) | (x > g[-1] + eps)):
                raise RuntimeError("asset policy exits the domain")
            np.clip(x, g[0], g[-1], out=x)
        current_a, current_b = q[:, 0, None], q[:, 1, None]
        deposit = ap - ra * current_a
        ratio = np.abs(deposit) / (current_a + p["a_bar"])
        slope = p["chi_0"] * np.sign(deposit) * ratio ** p["chi_1"]
        cost = deposit * slope / (1 + p["chi_1"])
        c = ra * current_a + rb * current_b + p["w"] * z - ap - bp - cost
        if not np.isfinite(c).all() or (c <= 0).any():
            raise RuntimeError("invalid off-grid two-asset consumption")
        envelope_a = ra * (1 + slope) + p["chi_1"] * cost / (current_a + p["a_bar"])
        return ap, bp, c, slope, envelope_a

    ap, bp, c, slope, _ = budgets(pairs)

    def kkt(x, grid, gap):
        near = x <= grid[0] + 32 * np.finfo(float).eps * max(1.0, abs(grid[0]))
        return np.where(near, np.maximum(0.0, -gap), np.abs(gap))

    frames = []
    for j, shock in enumerate(z):
        next_pair = np.column_stack([ap[:, j], bp[:, j]])
        _, _, tomorrow, _, envelope = budgets(next_pair)
        sdf = p["beta"] * (c[:, j, None] / tomorrow) ** p["gamma"]
        gap_a = 1 + slope[:, j] - (sdf * envelope) @ plan.pi_s[j]
        gap_b = 1 - rb * (sdf @ plan.pi_s[j])
        violation = np.maximum(kkt(ap[:, j], a, gap_a), kkt(bp[:, j], b, gap_b))
        if not np.isfinite(violation).all():
            raise RuntimeError("nonfinite portfolio Euler residual")
        frames.append(
            pd.DataFrame(
                dict(
                    illiquid=pairs[:, 0],
                    liquid=pairs[:, 1],
                    productivity=shock,
                    consumption=c[:, j],
                    next_illiquid=ap[:, j],
                    next_liquid=bp[:, j],
                    gap_illiquid=gap_a,
                    gap_liquid=gap_b,
                    violation=violation,
                    upper_grid=(ap[:, j] >= a[-1] - 1e-12) | (bp[:, j] >= b[-1] - 1e-12),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class PortfolioRefinement:
    """Refined policy and Euler checks at cell centers and caller-supplied pairs."""

    solution: DPSolution
    history: pd.DataFrame
    audit: pd.DataFrame
    accepted: bool


def refine_portfolio(
    source: str | Path | Model,
    points: Any,
    *,
    params: Mapping[str, Any] | None = None,
    max_rounds: int = 4,
    batch_size: int = 2,
    max_cells: int = 5000,
    audit_tol: float = 0.01,
    tol: float = 1e-8,
    max_iter: int = 2000,
    strict: bool = False,
) -> PortfolioRefinement:
    """Refine intervals with high off-grid Euler violations, then test caller-supplied pairs.

    Supports the stationary two-asset EGM family. Midpoints are added to
    both axes, respecting a budget that counts every productivity state.
    Asset limits are unchanged. Expand them separately if top truncation
    matters. The supplied pairs play no role in selecting the next grid.
    In the returned audit, on_grid and tested_midpoint flag exact matches
    with final nodes and with any round's cell centers. Such pairs contribute
    to the tolerance check but are not independent off-grid observations.
    """
    for name, x in (("max_rounds", max_rounds), ("batch_size", batch_size), ("max_cells", max_cells)):
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(audit_tol, bool) or not np.isfinite(audit_tol) or audit_tol <= 0:
        raise ValueError("audit_tol must be finite and positive")
    if isinstance(source, Model) and params is not None:
        raise ValueError("use params with a .mod source, or calibrate the Model directly")
    m = copy(source) if isinstance(source, Model) else load_mod(source, params=params)
    plan = TwoAssetEGMPlan(m.check())
    holdout = _check(points, plan).copy()
    a, b = plan.a_grid, plan.b_grid
    n = plan.n_s
    if len(a) * len(b) * n > max_cells:
        raise ValueError("initial portfolio grid exceeds max_cells")
    records = []
    centers: set[tuple[float, float]] = set()
    for level in range(max_rounds):
        grids = {plan.illiquid_name: a, plan.liquid_name: b}
        m._states = [(name, grids[name]) for name, _ in m._states]
        sol = m.solve(method="egm", tol=tol, max_iter=max_iter, distribution=True)
        u, v = 0.5 * (a[1:] + a[:-1]), 0.5 * (b[1:] + b[:-1])
        mids = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
        centers.update((x, y) for x, y in mids)
        check = audit_portfolio(sol, mids)
        score = check.violation.to_numpy().reshape(n, len(u), len(v)).max(axis=0)
        top_mass = float(sol.distribution[-1].sum() + sol.distribution[:-1, -1].sum())
        records.append(
            dict(
                round=level + 1,
                na=len(a),
                nb=len(b),
                cells=len(a) * len(b) * n,
                worst=float(score.max()),
                p95=float(np.quantile(score, 0.95)),
                top_mass=top_mass,
                iterations=sol.raw.n_iter,
            )
        )
        if score.max() <= audit_tol or level + 1 == max_rounds:
            break
        indices = np.argsort(-score.ravel(), kind="stable")
        more_a: set[int] = set()
        more_b: set[int] = set()
        for idx in indices:
            if score.ravel()[idx] <= audit_tol:
                break
            i, j = map(int, np.unravel_index(idx, score.shape))
            add_a = more_a | {i}
            add_b = more_b | {j}
            if (
                len(add_a) <= batch_size
                and len(add_b) <= batch_size
                and (len(a) + len(add_a)) * (len(b) + len(add_b)) * n <= max_cells
            ):
                more_a, more_b = add_a, add_b
            if len(more_a) == len(more_b) == batch_size:
                break
        if not more_a and not more_b:
            break
        a = np.sort(np.r_[a, u[sorted(more_a)]])
        b = np.sort(np.r_[b, v[sorted(more_b)]])
    audit = audit_portfolio(sol, holdout)
    audit["on_grid"] = audit.illiquid.isin(a) & audit.liquid.isin(b)
    audit["tested_midpoint"] = [pair in centers for pair in zip(audit.illiquid, audit.liquid)]
    accepted = bool(score.max() <= audit_tol and audit.violation.max() <= audit_tol)
    if strict and not accepted:
        raise RuntimeError("portfolio policy failed the midpoint or caller-supplied Euler check")
    return PortfolioRefinement(sol, pd.DataFrame(records), audit, accepted)
