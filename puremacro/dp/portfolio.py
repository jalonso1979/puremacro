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


def _probe_axis(grid, adaptive):
    """Midpoints come first, so the same subset can be reported across methods."""
    mids = (grid[1:] + grid[:-1]) / 2
    if not adaptive:
        return mids
    # Sample both sides of a potential kink, including the endpoints.
    interior = [grid[:-1] + t * np.diff(grid) for t in (0.01, 0.25, 0.75, 0.99)]
    return np.concatenate([mids, *interior, grid])


def _priorities(grid, current, future, gap, violation):
    """Rank both today's interval and the one used in tomorrow's interpolation."""
    # Cap each component by the actual joint KKT violation. A valid multiplier
    # alone cannot cause a split. When one choice violates optimality the other
    # asset's binding constraint can also locate the kink in the policy.
    error = np.minimum(np.abs(gap), violation)
    scores = np.zeros(len(grid) - 1)
    i = np.clip(np.searchsorted(grid, current) - 1, 0, len(scores) - 1)
    np.maximum.at(scores, i, error)
    j = np.clip(np.searchsorted(grid, future) - 1, 0, len(scores) - 1)
    # The linear interpolation remainder is proportional to t*(1-t).
    # Normalize to unit mean. This is a ranking heuristic, never a change
    # to the unweighted Euler errors used to accept or reject the solution.
    t = (future - grid[j]) / (grid[j + 1] - grid[j])
    np.maximum.at(scores, j, error * 6 * t * (1 - t))
    return scores


def _adaptive_splits(check, a, b, batch_size, limit, audit_tol):
    scores = [
        _priorities(
            grid,
            check[col].to_numpy(),
            check["next_" + col].to_numpy(),
            check["gap_" + col].to_numpy(),
            check.violation.to_numpy(),
        )
        for grid, col in ((a, "illiquid"), (b, "liquid"))
    ]
    candidates = sorted(
        (-score[i], axis, int(i))
        for axis, score in enumerate(scores)
        for i in np.flatnonzero(score > audit_tol)
    )
    selected: list[set[int]] = [set(), set()]
    size = [len(a), len(b)]
    for _, axis, i in candidates:
        if len(selected[axis]) >= batch_size or (size[axis] + 1) * size[1 - axis] > limit:
            continue
        selected[axis].add(i)
        size[axis] += 1
    return selected


def _midpoint_splits(score, batch_size, limit, audit_tol):
    """Reproduce the original paired, current-cell bisection experiment."""
    na, nb = np.array(score.shape) + 1
    more_a: set[int] = set()
    more_b: set[int] = set()
    for idx in np.argsort(-score.ravel(), kind="stable"):
        if score.ravel()[idx] <= audit_tol:
            break
        i, j = map(int, np.unravel_index(idx, score.shape))
        add_a = more_a | {i}
        add_b = more_b | {j}
        if (
            len(add_a) <= batch_size
            and len(add_b) <= batch_size
            and (na + len(add_a)) * (nb + len(add_b)) <= limit
        ):
            more_a, more_b = add_a, add_b
        if len(more_a) == len(more_b) == batch_size:
            break
    return more_a, more_b


def refine_portfolio(
    source: str | Path | Model,
    points: Any,
    *,
    params: Mapping[str, Any] | None = None,
    strategy: str = "adaptive",
    guard_nodes: int = 0,
    max_rounds: int = 12,
    batch_size: int = 2,
    max_cells: int = 5000,
    audit_tol: float = 0.01,
    tol: float = 1e-8,
    max_iter: int = 2000,
    strict: bool = False,
) -> PortfolioRefinement:
    """Refine a stationary two-asset EGM policy, then test caller-supplied pairs.

    The adaptive strategy checks nodes, cell centers and additional interior
    and edge points. It ranks intervals containing current and next holdings,
    then bisects up to batch_size intervals on each axis. To reproduce the
    earlier paired midpoint strategy set strategy="midpoint", max_rounds=4.

    Asset limits stay fixed unless guard_nodes is positive. This explicitly
    extends each upper grid by that many copies of its final interval before
    solving. Every added state counts against max_cells, including each
    productivity state. All extended cells are also tested. Supply points
    inside the original declared rectangle regardless of any extension.

    Acceptance requires the maximum KKT violation on both the final internal
    probes and the caller's pairs to be at most audit_tol. Check top_mass and
    upper_grid separately for truncation. Caller pairs never select intervals.
    The returned on_grid, tested_midpoint and tested_probe columns identify
    exact matches with final nodes, any round's centers or any internal probes.
    """
    for name, x in (("max_rounds", max_rounds), ("batch_size", batch_size), ("max_cells", max_cells)):
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(guard_nodes, bool)
        or not isinstance(guard_nodes, (int, np.integer))
        or guard_nodes < 0
    ):
        raise ValueError("guard_nodes must be a nonnegative integer")
    if strategy not in ("midpoint", "adaptive"):
        raise ValueError('strategy must be "adaptive" or "midpoint"')
    if isinstance(audit_tol, bool) or not np.isfinite(audit_tol) or audit_tol <= 0:
        raise ValueError("audit_tol must be finite and positive")
    if isinstance(source, Model) and params is not None:
        raise ValueError("use params with a .mod source, or calibrate the Model directly")
    m = copy(source) if isinstance(source, Model) else load_mod(source, params=params)
    plan = TwoAssetEGMPlan(m.check())
    holdout = _check(points, plan).copy()
    a, b = plan.a_grid, plan.b_grid
    n = plan.n_s
    limit = int(max_cells) // n
    count = int(guard_nodes)
    if (len(a) + count) * (len(b) + count) > limit:
        raise ValueError("initial portfolio grid including guard nodes exceeds max_cells")
    if count:
        steps = np.arange(1, count + 1)
        a = np.r_[a, a[-1] + (a[-1] - a[-2]) * steps]
        b = np.r_[b, b[-1] + (b[-1] - b[-2]) * steps]
    adaptive = strategy == "adaptive"
    records = []
    centers, probes = [], []
    for level in range(max_rounds):
        grids = {plan.illiquid_name: a, plan.liquid_name: b}
        m._states = [(name, grids[name]) for name, _ in m._states]
        sol = m.solve(method="egm", tol=tol, max_iter=max_iter, distribution=True)
        u, v = _probe_axis(a, adaptive), _probe_axis(b, adaptive)
        mids_a, mids_b = u[: len(a) - 1], v[: len(b) - 1]
        centers.append((set(mids_a), set(mids_b)))
        probes.append((set(u), set(v)))
        test = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
        check = audit_portfolio(sol, test)
        score = check.violation.to_numpy().reshape(n, len(u), len(v)).max(axis=0)
        top_mass = float(sol.distribution[-1].sum() + sol.distribution[:-1, -1].sum())
        records.append(
            dict(
                round=level + 1,
                na=len(a),
                nb=len(b),
                cells=len(a) * len(b) * n,
                probes=len(check),
                worst=float(score.max()),
                midpoint_worst=float(score[: len(mids_a), : len(mids_b)].max()),
                p95=float(np.quantile(score, 0.95)),
                top_mass=top_mass,
                iterations=sol.raw.n_iter,
            )
        )
        if score.max() <= audit_tol or level + 1 == max_rounds:
            break
        if adaptive:
            more_a, more_b = _adaptive_splits(check, a, b, batch_size, limit, audit_tol)
        else:
            more_a, more_b = _midpoint_splits(score, batch_size, limit, audit_tol)
        if not more_a and not more_b:
            break
        a = np.sort(np.r_[a, mids_a[sorted(more_a)]])
        b = np.sort(np.r_[b, mids_b[sorted(more_b)]])
    audit = audit_portfolio(sol, holdout)
    audit["on_grid"] = audit.illiquid.isin(a) & audit.liquid.isin(b)
    for name, rounds in (("tested_midpoint", centers), ("tested_probe", probes)):
        audit[name] = [
            any(x in xs and y in ys for xs, ys in rounds) for x, y in zip(audit.illiquid, audit.liquid)
        ]
    accepted = bool(score.max() <= audit_tol and audit.violation.max() <= audit_tol)
    if strict and not accepted:
        raise RuntimeError("portfolio policy failed the internal or caller-supplied Euler check")
    return PortfolioRefinement(sol, pd.DataFrame(records), audit, accepted)
