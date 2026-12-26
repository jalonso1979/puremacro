"""Family-specific measurements used by SolutionQuality. All errors are absolute maxima."""

from __future__ import annotations

import numpy as np


def _mass(audit, mass, *, by_date=False):
    if mass is None:
        audit.add("mass", "unavailable", "No distribution was requested or computed")
        return
    p = np.asarray(mass)
    audit.flag(
        "nonnegative",
        np.isfinite(p).all() and np.all(p >= -1e-12),
        "Finite probabilities, allowing 1e-12 roundoff",
    )
    total = p.reshape(len(p), -1).sum(axis=1) if by_date else p.sum()
    audit.error("mass", total - 1, 1e-10, "Probability mass minus one")


def _positive(audit, c):
    audit.flag(
        "consumption",
        np.isfinite(c).all() and (c > 0).all(),
        "Finite, positive consumption",
    )


def _grid_label(c, idx):
    out = []
    i, j = divmod(idx, len(c.P))
    for names, grids, index in [
        (c.state_names, c.state_grids, i),
        (c.shock_names, c.z_grids, j),
    ]:
        if grids:
            coords = np.unravel_index(index, tuple(map(len, grids)))
            out.extend(f"{n}={g[k]:.8g}" for n, g, k in zip(names, grids, coords))
    return ", ".join(out)


def _bellman(s, audit, tol):
    """Rebuild the objective at every action when a bounded grid search is possible."""
    from .vfi.returnfn import build_return_tensor

    c, raw = s._c, s.raw
    n = s.V.shape[0]
    actions = 1 if c.d_grid is None else len(c.d_grid)
    for name, indices, stop in (
        ("state", raw.policy_aprime, n),
        ("choice", raw.policy_d, actions),
    ):
        if indices is None and name == "choice" and c.d_grid is None:
            continue
        idx = np.asarray(indices)
        if (
            idx.shape != s.V.shape
            or idx.dtype.kind not in "iu"
            or np.any(idx < 0)
            or np.any(idx >= stop)
        ):
            audit.flag(
                "optimality",
                False,
                f"Invalid {name} policy indices, expected integers in [0, {stop})",
            )
            return
    if n * s.V.size * actions > 2_000_000:
        audit.add(
            "optimality",
            "unavailable",
            "Recomputing all actions would exceed 2 million cells",
        )
        return
    r = build_return_tensor(c.household, c.a_arg, c.z_arg, s.params, c.d_grid)
    obj = r + c.beta * (s.V @ c.P.T)[None, :, None, :]
    i, j = np.indices(s.V.shape)
    d = 0 if raw.policy_d is None else raw.policy_d
    chosen = obj[d, raw.policy_aprime, i, j]
    audit.error(
        "optimality",
        np.maximum(abs(s.V - chosen), abs(obj.max(axis=(0, 1)) - chosen)),
        tol,
        "Recomputed value and best-action gaps on this grid",
        labels=lambda k: _grid_label(c, k),
    )


def _native(s, audit, *, household=False):
    """Bring existing recomputed audit evidence into the concise view."""
    from .validation import audit_result

    checks = (
        ("solver", "equations", "distribution")
        if household
        else ("solver", "equations")
    )
    aliases = {
        "mass_error": "mass",
        "budget_residual": "budget",
        "stationarity_residual": "stationarity",
        "steady_state_residual": "steady_state",
    }
    options = {
        k: audit.limits.pop(k)
        for k in ("mass", "stationarity", "boundary_mass")
        if household and k in audit.limits and s.distribution is not None
    }
    if household and "euler" in audit.limits:
        options["euler"] = audit.limits["euler"]
    for row in audit_result(s, checks=checks, tolerances=options).records:
        if row.status not in ("passed", "failed") or "_weighted_" in row.check:
            continue
        code = aliases.get(row.check, row.check)
        if row.check == "euler_kkt_a" and not hasattr(
            getattr(s, "raw", None), "bprime"
        ):
            code = "euler"
        detail = row.evidence_source.replace("_", " ") + " (" + row.units + ")"
        loc = row.details.get("worst_coordinates", row.location)
        if (
            code in audit.limits
            and row.tolerance is not None
            and code != "minimum_probability"
        ):
            audit.error(code, row.value, row.tolerance, detail, labels=lambda _: loc)
        else:
            value = row.value if row.tolerance is not None else None
            audit.add(
                code,
                "pass" if row.status == "passed" else "fail",
                detail,
                value,
                row.tolerance,
                None if loc is None else str(loc),
            )


def _egm(s, audit):
    _native(s, audit, household=True)
    a, ap = s._c.state_grids[0], s.raw.aprime
    audit.flag(
        "domain",
        np.isfinite(ap).all() and (ap >= a[0] - 1e-12).all() and (ap < a[-1]).all(),
        "Saving must respect the borrowing limit and stay below the top grid point",
    )
    constrained = ap <= a[0] + 1e-12
    audit.add(
        "binding",
        "info",
        f"Borrowing limit binds in {int(constrained.sum())} of {ap.size} cells",
    )


def _portfolio(s, audit):
    from .dp.portfolio import audit_portfolio

    grids = s._c.state_grids
    axes = []
    for g in grids:
        idx = np.unique(np.linspace(0, len(g) - 2, min(len(g) - 1, 32), dtype=int))
        axes.append((g[idx] + g[idx + 1]) / 2)
    try:
        d = audit_portfolio(s, np.array(np.meshgrid(*axes)).reshape(2, -1).T)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        audit.add("euler", "fail", str(exc))
        return
    audit.error(
        "euler",
        d.violation,
        0.01,
        f"Two-asset KKT violation on {len(d)} midpoint rows",
        labels=lambda k: str(d.iloc[k, :3].to_dict()),
    )
    audit.flag(
        "domain",
        not d.upper_grid.any(),
        "Checked saving policies avoid upper truncation",
    )


def _household(s, audit):
    raw, c = s.raw, s._c
    audit.metadata.update(
        method=s.method,
        prices=s.prices,
        iterations=getattr(raw, "n_iter", None),
        grids={k: len(v) for k, v in s.grids.items()},
    )
    audit.metadata.setdefault("calibration", c.model._params)
    if c.model._mod_source:
        audit.metadata.setdefault(
            "source_hashes", {"model": c.model._mod_source["sha256"]}
        )
    audit.flag("value", np.isfinite(s.V).all(), "Finite value function")
    if getattr(raw, "policy_d", None) is not None:
        choices = np.asarray(raw.policy_d)
        audit.flag(
            "choice_indices",
            choices.shape == s.V.shape
            and choices.dtype.kind in "iu"
            and (choices >= 0).all()
            and (choices < len(c.d_grid)).all(),
            "Discrete actions index the declared choices",
        )
    if hasattr(raw, "c") and hasattr(raw, "aprime"):
        _positive(audit, raw.c)
        audit.flag("savings", np.isfinite(raw.aprime).all(), "Finite next assets")
    if s.method == "hjb":
        _positive(audit, raw.c_policy)
    tol = audit.settings.get("tol", 1e-8)
    if hasattr(raw, "converged"):
        audit.flag("convergence", raw.converged, "Solver convergence flag")
    if hasattr(s.equilibrium, "converged"):
        audit.flag(
            "equilibrium", s.equilibrium.converged, "Outer equilibrium convergence"
        )
    if hasattr(s.equilibrium, "residual"):
        audit.error("market", s.equilibrium.residual, 1e-6, "Market-clearing residual")
    if getattr(raw, "sup_norm", None) is not None:
        audit.add(
            "iteration", "info", "Last reported iteration norm", float(raw.sup_norm)
        )
    residual = getattr(raw, "bellman_residual", None)
    if residual is not None:
        audit.error("bellman", residual, tol, "Solver's discrete Bellman residual")
    if (
        s.method in ("vfi", "policy_iteration")
        and not c.finite
        and hasattr(raw, "policy_aprime")
    ):
        _bellman(s, audit, tol)
    elif s.method == "egm" and hasattr(raw, "bprime"):
        _native(s, audit, household=True)
        _portfolio(s, audit)
    elif s.method == "egm" and getattr(raw, "egm", None) is not None:
        _egm(s, audit)
    else:
        audit.add(
            "optimality", "unavailable", "No independent policy test for this engine"
        )
    if not any(c.code == "mass" for c in audit.checks):
        _mass(audit, s.distribution, by_date=c.finite)
    if s.distribution is not None and len(c.state_names) == 1 and not c.finite:
        audit.add(
            "upper_mass",
            "info",
            "Mass at the highest endogenous grid point",
            float(s.distribution[-1].sum()),
        )


def refinement(s, other, policy, audit):
    """Compare one continuous state on a common domain and identical shock grid."""
    from .dp._results import DPSolution

    if not isinstance(s, DPSolution) or not isinstance(other, DPSolution) or not policy:
        raise ValueError("provide two DP solutions and a policy expression")
    a, b = s._c, other._c
    if (
        a.finite
        or b.finite
        or len(a.state_names) != 1
        or a.state_names != b.state_names
        or a.shock_names != b.shock_names
        or not np.array_equal(a.P, b.P)
        or any(not np.array_equal(x, y) for x, y in zip(a.z_grids, b.z_grids))
    ):
        raise ValueError(
            "refinement requires a stationary single state and identical shock process"
        )
    x, y = a.state_grids[0], b.state_grids[0]
    if len(y) <= len(x) or y[0] > x[0] or y[-1] < x[-1]:
        raise ValueError(
            "refined grid must have more nodes and cover the original domain"
        )
    for model in (a.model, b.model):
        if not model._mod_source:
            raise ValueError("refinement requires two solutions of the same model file")
    if a.model._mod_source["sha256"] != b.model._mod_source["sha256"]:
        raise ValueError("refinement requires identical source declarations")
    for key, val in a.model._params.items():
        second = b.model._params[key]
        if np.array_equal(val, second):
            continue
        if not (np.array_equal(val, len(x)) and np.array_equal(second, len(y))):
            raise ValueError(f"refinement changes calibration parameter {key}")
    if not getattr(other.raw, "converged", True):
        raise ValueError("refined household did not converge")
    left, right = s.policy(policy), other.policy(policy)
    interp = np.column_stack([np.interp(x, y, col) for col in right.T])
    audit.metadata["comparison"] = dict(
        policy=policy,
        nodes=len(y),
        calibration=b.model._params,
        source=getattr(other, "_provenance", {}),
    )
    audit.error(
        "refinement",
        left - interp,
        0.01,
        f"Change in {policy} at original nodes, in policy units",
        labels=lambda k: _grid_label(a, k),
    )


def _labor(s, table, audit):
    """Recompute labor conditions even when stored diagnostics still pass."""
    evidence = getattr(s, "_labor_audit", None)
    hours = np.asarray(s.hours)
    valid = (
        evidence is not None
        and hours.dtype.kind in "iuf"
        and hours.shape == evidence.shape == s.consumption.shape == s.savings.shape
        and np.isfinite(hours).all()
        and np.all((hours > 0) & (hours <= 1))
    )
    audit.flag(
        "hours", valid,
        "Expected hours in (0, 1] and policies aligned with the solved labor grid",
    )
    if valid:
        with np.errstate(invalid="ignore", over="ignore"):
            budget, foc = evidence.errors(
                s.consumption, s.savings, hours, table.get("r", np.nan)
            )
    else:
        budget = foc = np.nan
    for code, column, residual, limit, detail in (
        ("hours_foc", "hours_error", foc, 1e-8, "Relative labor condition allowing the unit cap"),
        ("budget", "budget_error", budget, 1e-9, "Household budget across all asset and efficiency states"),
    ):
        # Require both the solve-time report and the current arrays to pass.
        reported = np.asarray(table.get(column, np.nan), dtype=float)
        audit.error(
            code, np.maximum(np.abs(reported), residual), limit,
            f"{detail} (maximum of reported and recomputed errors)",
        )
    audit.metadata["welfare_convention"] = "Scale baseline consumption at baseline hours"


def _markets(s, audit):
    from .dp.olg import OLGSteadyState, OLGTransition

    opts = audit.settings
    tol = opts.get("tol", 1e-7)
    if isinstance(s, OLGSteadyState):
        _mass(audit, s.age_weights)
        _positive(audit, s.consumption)
        audit.error(
            "capital",
            s.age_weights @ s.assets - s.capital,
            tol,
            "Age-weighted assets minus capital",
        )
        return
    path = hasattr(s, "path")
    table = s.path if path else getattr(s, "levels", s)
    if path:
        audit.metadata.update(periods=len(table), iterations=s.iterations)
        audit.flag("path", np.isfinite(table.to_numpy()).all(), "Finite path entries")
    if isinstance(s, OLGTransition):
        audit.error("market", s.residual, tol, "Equilibrium price iteration")
        audit.error("tail", s.tail_error, tol, "Continuation cohort errors")
        _positive(audit, table.consumption)
    else:
        _positive(audit, s.consumption)
        audit.flag("saving", np.isfinite(s.savings).all(), "Finite saving policy")
        if getattr(s, "_labor_audit", None) is not None or getattr(s, "hours", None) is not None:
            _labor(s, table, audit)
        mass = s.distributions if path else s.distribution
        _mass(audit, mass, by_date=path)
        upper = mass[..., -1, :].sum(axis=-1)
        types = getattr(s, "type_welfare" if path else "type_levels", None)
        if types is not None and not types.empty:
            upper = upper.sum(axis=-1)
            weights = types.share.to_numpy()
            names = list(types.index)

            def type_location(i):
                date, kind = divmod(i, len(names))
                label = f"type {names[kind]}"
                return f"date {date}, {label}" if path else label

            audit.error(
                "type_mass",
                mass.sum(axis=(-2, -1)) / weights - 1,
                1e-10,
                "Relative deviation from a permanent population share",
                labels=type_location,
            )
            audit.metadata["household_types"] = types.to_dict(orient="index")
            if path:
                audit.flag(
                    "type_welfare",
                    np.isfinite(types.welfare_percent).all(),
                    "Finite consumption equivalents by household type",
                )
                audit.metadata["welfare_weights"] = "population share times (1-beta)"
        upper = np.max(upper)
        audit.add(
            "upper_mass",
            "info",
            "Largest probability at the top asset point",
            float(upper),
        )
        if not path:
            audit.error(
                "stationarity",
                s.stationarity_error,
                1e-10,
                "Invariant distribution error",
            )
        else:
            tail = getattr(s, "tail_error", None)
            if tail is None:
                tail = [s.terminal_total_variation, s.terminal_asset_gap]
                if types is not None and not types.empty:
                    tail.extend(types.terminal_total_variation)
                    tail.extend(types.terminal_asset_gap)
            audit.error(
                "tail", tail, opts.get("tail_tol", 0.001), "Terminal discrepancy"
            )
        if hasattr(s, "markets"):
            for key, data in [("market", s.markets), ("accounting", s.checks)]:
                if path:

                    def coordinate(i):
                        row, col = divmod(i, len(data.columns))
                        return f"date {data.index[row]}, {data.columns[col]}"
                else:

                    def coordinate(i):
                        return str(data.index[i])

                audit.error(
                    key, data, tol, "Signed equation residuals", labels=coordinate
                )
            if path:
                audit.flag(
                    "welfare",
                    np.isfinite(s.welfare_percent) and np.isfinite(s.cev_percent).all(),
                    "Finite ex-ante and household consumption equivalents",
                )
                audit.metadata.update(
                    welfare_shares=s.welfare_shares(),
                    welfare_threshold_percent=s.welfare_threshold_percent,
                )
        else:
            audit.error(
                "market",
                table.market_residual if path else s.residual,
                tol,
                "Market clearing",
            )
        audit.error(
            "euler",
            table.euler_max,
            opts.get("euler_tol", 0.01),
            "Relative Euler violation",
        )
        audit.add(
            "binding",
            "info",
            "Maximum household mass at the borrowing limit",
            float(np.max(table.constrained_share)),
        )
    for name in ("resource_residual", "budget_residual"):
        if hasattr(table, name):
            audit.error(
                name, getattr(table, name), max(1e-9, tol), "Signed accounting residual"
            )


def _local(s, audit):
    from .dsge.build import LinearModel

    first = s if isinstance(s, LinearModel) else getattr(s, "first_order", None)
    if first is not None:
        audit.flag("determinacy", first.is_determinate, "Unique stable local solution")
        if s is not first:
            audit.flag(
                "linear_terms",
                all(
                    np.array_equal(getattr(s, n), getattr(first.solution, n))
                    for n in ("G", "F", "N", "L")
                ),
                "Pruned first-order terms match the local solve",
            )
        _native(first, audit)
    matrices = [v for v in vars(s).values() if isinstance(v, np.ndarray)]
    if first is not None:
        matrices.extend(getattr(first.solution, n) for n in ("G", "F", "N", "L"))
    audit.flag(
        "coefficients",
        bool(matrices) and all(np.isfinite(v).all() for v in matrices),
        "Finite solution matrices",
    )
    audit.add(
        "off_grid",
        "unavailable",
        "Use compare() with a recursive companion to test policy accuracy",
    )


def _global(s, audit):
    if hasattr(s, "global_audit"):
        g = s.global_audit
        audit.flag(
            "convergence", s.global_solution.converged, "Global policy iteration"
        )
        audit.flag(
            "global",
            s.passed,
            "Global solve and independent audit including domain closure",
        )
        audit.error(
            "kkt",
            np.max(np.abs(g.kkt_residuals.to_numpy()), axis=1),
            g.tolerance,
            "Global scaled KKT residual",
            labels=lambda i: str(g.points.iloc[i].to_dict()),
        )
        for name, row in s.comparison.iterrows():
            if name != "global":
                audit.add(
                    name,
                    "pass" if row.passed else "warning",
                    f"Local approximation, {row.failed_points} failed audit points",
                    float(row.max_kkt_residual),
                )
    else:
        audit.flag("global", s.passed, "Source acceptance and both global paths")
        d = s.diagnostics.xs("global", level="method")
        kkt = s.kkt_residuals.xs("global", level="method")
        audit.flag(
            "path",
            all(
                np.isfinite(x.xs("global", level="method").to_numpy()).all()
                for x in (s.levels, s.baseline, s.states)
            ),
            "Finite global states and levels in both paths",
        )
        audit.error(
            "kkt",
            np.max(np.abs(kkt.to_numpy()), axis=1),
            s.audit_tol,
            "Global scaled KKT residual",
            labels=lambda i: str(d.index[i]),
        )
        audit.add(
            "binding",
            "info",
            f"{int(d.binding.sum())} global dates at a bound across both paths",
        )
        for (scenario, method), row in s.summary_frame.iterrows():
            if method != "global" and not row.passed:
                audit.add(
                    f"{scenario}.{method}",
                    "warning",
                    f"Local policy failed at {row.failed_dates} dates",
                )
        audit.metadata.update(
            innovations=s.innovations.to_dict("split"),
            baseline=s.baseline_innovations.to_dict("split"),
            initial_lags=s.initial_lags.to_dict(),
        )


def collect(s, audit):
    """Dispatch on native results only at validation time."""
    from .dp._results import DPSolution
    from .dp.equilibria import EquilibriumSet
    from .dp.estimation import DPEstimate
    from .dsge.build import LinearModel
    from .dsge.local_global import LocalGlobalResult
    from .dsge.paths import LocalGlobalPaths
    from .dsge.pruning import Order3PrunedSolution, PrunedDSGESolution

    from .dp.two_asset_economy import TwoAssetEquilibrium

    from .dp.lifecycle import LifeCycleSolution
    from .dp.lifecycle_fiscal import PensionBalance
    from .dp.pension_ge import PensionEquilibrium
    from .dp.pension_transition import PensionTransition
    from .dp.ha_estimation import HAEstimate
    from .dp.ha_risk import RiskEquilibrium
    from .dp.two_asset_transition import TwoAssetTransition

    if isinstance(s, (TwoAssetEquilibrium, TwoAssetTransition, LifeCycleSolution, PensionBalance,
                      PensionEquilibrium, PensionTransition, HAEstimate, RiskEquilibrium)):
        s._collect(audit)
    elif isinstance(s, DPSolution):
        _household(s, audit)
    elif isinstance(s, EquilibriumSet):
        audit.flag(
            "equilibria",
            bool(s.equilibria),
            f"{len(s.equilibria)} equilibria in the bracket",
        )
        audit.error(
            "market",
            [e.clearing_residual for e in s.equilibria],
            1e-7,
            "Market clearing",
        )
        audit.error(
            "bellman",
            [e.bellman_residual for e in s.equilibria],
            1e-8,
            "Bellman residuals",
        )
    elif isinstance(s, DPEstimate):
        audit.flag(
            "identification",
            s.rank == len(s.params),
            f"Moment Jacobian rank {s.rank}/{len(s.params)}",
        )
        audit.add(
            "objective", "info", "Weighted sum of squared discrepancies", s.objective
        )
        audit.metadata.update(
            method=s.method,
            estimates=s.params.to_dict(),
            moments=s.moments.to_dict("split"),
        )
        if s._simulation is not None:
            audit.metadata["simulation"] = vars(s._simulation)
        for note in s.diagnostics:
            audit.add("estimation", "warning", note)
    elif isinstance(s, (LocalGlobalResult, LocalGlobalPaths)):
        _global(s, audit)
    elif isinstance(s, (LinearModel, PrunedDSGESolution, Order3PrunedSolution)):
        _local(s, audit)
    else:
        _markets(s, audit)
