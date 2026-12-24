"""Checks on a loaded Dynare specification before computing a policy rule."""

from __future__ import annotations

import numpy as np

from .build import _jacobian
from .recursive_mod import _compile
from .steady import _steady_violation


def _rank(spec, levels, shocks, add):
    # Differentiate the static system with STEADY_STATE(...) references held
    # fixed, as in perturbation. Equilibrate rows, and columns when the
    # variables are in very different units, to reduce dependence on units.
    # The column scales come from the separate dates: a unit root cancels in
    # the static derivative.
    from .dynare import _equilibration

    def equations(x):
        return spec.residuals(x, x, x, shocks, steady_state=levels)

    n = len(levels)
    dated = [
        _jacobian(lambda x, at=at: spec.residuals(
            *[x if date == at else levels for date in range(3)], shocks, steady_state=levels,
        ), levels, n, "central")
        for at in range(3)
    ]
    jac = _jacobian(equations, levels, n, "central")
    if not np.isfinite(jac).all():
        raise ValueError("The static Jacobian has nonfinite entries.")
    _, columns_scale = _equilibration(*dated)
    if columns_scale is not None:
        jac = jac * columns_scale
    scales = np.max(np.abs(jac), axis=1)
    jac /= np.where(scales > 0, scales, 1)[:, None]
    u, singular, vh = np.linalg.svd(jac, full_matrices=False)
    tol = np.sqrt(np.finfo(float).eps) * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    detail = f"Row-scaled static Jacobian rank {rank}/{n} (central differences, threshold {tol:.2g})."
    if rank == n:
        add("static_rank", "pass", detail)
        return

    def dominant(names, vector):
        order = np.argsort(-np.abs(vector))
        return ", ".join(names[i] for i in order[:4] if abs(vector[i]) >= .1 * abs(vector[order[0]]))

    rows = dominant(spec.equation_names, u[:, -1])
    columns = dominant(spec.variables, vh[-1])
    add("static_rank", "fail", f"{detail} Weakest direction involves equations {rows} "
        f"and variables {columns}. Check redundant equations, unit roots and missing normalizations.")


def _recursive(model, steady, add):
    if model.companion is None:
        add("recursive_companion", "info", "Local model only. Add a .pm companion for global comparison.")
        return
    try:
        problem = _compile(model._recursive, model.spec, 3, model.source_hashes["companion"])
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        add("recursive_companion", "fail", f"Check equation roles, timing and innovations. {exc}")
        return
    observed = ", ".join(problem.state_names)
    controls = ", ".join(problem.control_names)
    add("recursive_companion", "pass", f"Equation roles compiled. Observe {observed} and choose {controls}.")
    if steady is None:
        add("recursive_domain", "info", "Domain check needs a verified steady state.")
        return
    state = np.array([steady[name.removesuffix("(-1)")] for name in problem.state_names])
    control = np.array([steady[name] for name in problem.control_names])
    if not problem.contains(state)[0]:
        outside = [f"{name}={x:.5g}" for name, x, (lo, hi) in zip(problem.state_names, state, problem.domain)
                   if x < lo or x > hi]
        add("recursive_domain", "warning", "The steady state lies outside the domain at "
            + ", ".join(outside) + ". Review state bounds before comparing policies.")
        return
    lo, hi = problem.bounds(state)
    if (np.any((control < lo) | (control > hi))
            or (problem.admissible is not None and not problem.admissible(state, control))):
        add("recursive_domain", "warning", "The local steady state violates a recursive bound or feasibility "
            "restriction. Check whether the constraint should bind in the baseline.")
        return
    nodes, weights = problem.integration(state)
    if len(nodes) > 128:
        add("recursive_domain", "info", f"Steady state feasible. Skipped the {len(nodes)}-node transition scan.")
        return
    following = np.array([problem.transition(state, control, shock) for shock in nodes])
    exits = ~problem.contains(following)
    if np.any(exits):
        add("recursive_domain", "warning", f"From the steady state, {weights[exits].sum():.3%} of order-3 "
            "quadrature weight leaves the grid in one step. Widen the state domain.")
    else:
        add("recursive_domain", "pass", "Steady state feasible. All order-3 quadrature transitions "
            "from that point remain inside the domain.")


def diagnose_dynare(model, add):
    """Evaluate static equations, timing and recursive feasibility without dynamic iteration."""
    spec = model.spec
    names = spec.variables
    lags = [f"{v}(-1)" for v in names if -1 in spec.timing[v]]
    leads = [f"{v}(+1)" for v in names if 1 in spec.timing[v]]
    absent = [v for v in names if 0 not in spec.timing[v]]
    timing = f"Lags {', '.join(lags) or 'none'}. Leads {', '.join(leads) or 'none'}."
    if absent:
        timing += f" Check timing for variables absent at the current date ({', '.join(absent)})."
    add("timing", "warning" if absent else "info", timing)

    steady = None
    shocks = np.zeros(len(spec.shocks))
    try:
        declared = spec.steady_state is not None
        candidate = spec.steady_state if declared else spec.steady()
        levels = np.array([candidate[name] for name in names], dtype=float)
        residual = np.abs(spec.residuals(levels, levels, levels, shocks, steady_state=levels))
        if not np.isfinite(levels).all() or not np.isfinite(residual).all():
            raise ValueError("Nonfinite levels or residuals.")
        worst = int(np.argmax(residual))
        detail = (f"{'Declared' if declared else 'Computed'} steady state. Maximum absolute residual "
                  f"{residual[worst]:.3g} in {spec.equation_names[worst]}.")
        violation = _steady_violation(
            lambda x: spec.residuals(x, x, x, shocks, steady_state=levels), levels, residual, 1e-8)
        if np.max(violation) > 1.e-8:
            off = int(np.argmax(violation))
            if residual[off] <= 1.e-8:
                detail += (f" In {spec.equation_names[off]}, whose terms are tiny, it is "
                           f"{violation[off]:.3g} of their size.")
            add("steady_state", "fail", detail + " Recheck the calibration and steady-state equations.")
        else:
            steady = candidate
            add("steady_state", "pass", detail)
    except (ValueError, ArithmeticError, KeyError, TypeError, RuntimeError) as exc:
        add("steady_state", "fail", f"Check model domains, initial values and steady-state declarations. {exc}")
    if steady is None:
        add("static_rank", "info", "Rank check needs a verified steady state.")
    elif len(names) > 512:
        add("static_rank", "info", "Dense rank check skipped above 512 variables.")
    else:
        try:
            _rank(spec, levels, shocks, add)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            add("static_rank", "warning", f"Could not differentiate near the steady state. {exc}")
    try:
        _recursive(model, steady, add)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        add("recursive_domain", "fail", f"Could not evaluate the steady-state transition. {exc}")
