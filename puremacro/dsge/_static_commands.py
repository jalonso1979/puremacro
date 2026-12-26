"""Source-ordered DSGE diagnostics at the active point, without a policy solve."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from ._ast import Call, Const, Node, Var
from ._parser import _substitute_node
from ._piecewise import _children, prepare_equation, validate_expansion
from ._symbolic import CompiledDerivatives
from .build import ModelError, SteadyStateError, _jacobian
from .diagnostics import _check_pencil, _diagnostic_findings
from .model import NonlinearModel

_TOL = 1e-8


def _linearization(
    spec: NonlinearModel, y: np.ndarray, e: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold STEADY_STATE references fixed and evaluate at the active exogenous levels."""
    compiled = spec._compiled or getattr(spec.compile_equations(), "_compiled", None)
    if isinstance(compiled, CompiledDerivatives):
        params = spec.parameter_values
        if compiled._piecewise_equations and np.any(e):
            # The perturbation guard examines zero innovations. Recenter its
            # expressions so it checks the actual point, retaining shock slopes.
            levels = dict(zip(spec.shocks, e))

            def recenter(node: Node) -> Node | None:
                if isinstance(node, Var) and node.name in levels:
                    return node + Const(float(levels[node.name]))
                return None

            pieces = {i: prepare_equation(_substitute_node(eq, recenter))
                      for i, (eq, _) in compiled._piecewise_equations.items()}
            validate_expansion(pieces, compiled.model_dag, y, params, 1)
        else:
            compiled._validate_perturbation(y, params, 1)
        lead, current, lag, _ = compiled.eval_first_order(y, y, y, e, params)
    else:
        # A NonlinearModel from a Python callback has no symbolic derivatives.
        def f(yp: np.ndarray, yt: np.ndarray, ym: np.ndarray) -> np.ndarray:
            return spec.residuals(yp, yt, ym, e, steady_state=y)

        lead = _jacobian(lambda v: f(v, y, y), y, y.size, "central")
        current = _jacobian(lambda v: f(y, v, y), y, y.size, "central")
        lag = _jacobian(lambda v: f(y, y, v), y, y.size, "central")
    if not np.isfinite([lead, current, lag]).all():
        raise ModelError("Nonfinite first derivatives at the active point")
    return lead, current, lag


def _reduced_pencil(
    lead: np.ndarray, current: np.ndarray, lag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Build A E_t z(t+1) = B z(t), z(t) = [y_L(t-1), y_H(t)].

    L and H are all nonzero lag and lead columns across the system. Project
    out static variables using a left nullspace of their current columns.
    A mixed variable belongs to both sets, so add an identity tying its
    advanced lag coordinate to its current forward coordinate.
    """
    n = len(current)
    has_lag = np.any(lag != 0, axis=0)
    has_lead = np.any(lead != 0, axis=0)
    L, H = np.flatnonzero(has_lag), np.flatnonzero(has_lead)
    mixed = np.flatnonzero(has_lag & has_lead)
    static = np.flatnonzero(~(has_lag | has_lead))
    size = L.size + H.size
    A = np.zeros((size, size))
    B = np.zeros_like(A)

    # Normalize equations so the result is insensitive to units of account.
    scale = np.max(np.abs([lead, current, lag]), axis=(0, 2))[:, None]
    scale[scale == 0] = 1
    lead, current, lag = lead / scale, current / scale, lag / scale
    if static.size:
        columns = current[:, static]
        sizes = np.max(np.abs(columns), axis=0)
        if np.any(sizes == 0):
            return A, B, L, H, True
        Q, R, _ = scipy.linalg.qr(columns / sizes, pivoting=True)
        eps = n * np.finfo(float).eps
        if np.any(np.abs(np.diag(R)) <= eps):
            return A, B, L, H, True
        proj = Q[:, static.size:].T

        def project(block: np.ndarray) -> np.ndarray:
            # Exact cancellations after QR can leave roundoff in *both*
            # pencil matrices. Their ratio could look like a valid root.
            out = proj @ block
            out[np.abs(out) <= eps * (np.abs(proj) @ np.abs(block))] = 0
            return out

        lead, current, lag = project(lead), project(current), project(lag)

    d = n - static.size
    A[:d, :L.size] = current[:, L] * ~has_lead[L]
    A[:d, L.size:] = lead[:, H]
    B[:d, :L.size] = -lag[:, L]
    B[:d, L.size:] = -current[:, H]
    rows = np.arange(d, size)
    A[rows, np.searchsorted(L, mixed)] = 1
    B[rows, L.size + np.searchsorted(H, mixed)] = 1
    return A, B, L, H, False


def _static_structure(
    spec: NonlinearModel, y: np.ndarray, e: np.ndarray,
    lead: np.ndarray, current: np.ndarray, lag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Static derivative and incidence, including endogenous reference levels."""
    if spec._dag is None:
        jac = _jacobian(lambda v: spec.residuals(v, v, v, e, steady_state=v), y, y.size, "central")
        return jac, np.any(np.abs([lead, current, lag, jac]) > _TOL, axis=0)

    jac = lead + current + lag
    incidence = np.zeros_like(jac, dtype=bool)
    columns = {name: i for i, name in enumerate(spec.variables)}
    values: dict[tuple[str, int] | str, float] = {
        v: float(level) for v, level in zip(spec.variables + spec.shocks, np.r_[y, e])
    }

    def has_reference(node: Node) -> bool:
        return ((isinstance(node, Call) and node.func.lower() == "steady_state")
                or any(has_reference(child) for child in _children(node)))

    def static(node: Node) -> Node | None:
        if isinstance(node, Var):
            return Var(node.name)
        if isinstance(node, Call) and node.func.lower() == "steady_state":
            return _substitute_node(node.args[0], static)
        return None

    rows = spec._dag.static_equations
    for i, eq in enumerate(rows if rows is not None else spec._dag.equations):
        names = {v for v, _ in eq.variables() if v in columns}
        for name in names:
            incidence[i, columns[name]] = True
        # The dynamic derivative treats a steady-state reference as constant,
        # whereas the static equations must move it with the proposed point.
        if (rows is not None and eq is not spec._dag.equations[i]) or has_reference(eq):
            jac[i, :] = 0.
            expression = _substitute_node(eq, static)
            for name in names:
                jac[i, columns[name]] = expression.diff(name, 0).simplify().eval(
                    values, spec.parameter_values)
    return jac, incidence


def transform_loglinear_model(
    model: Any, *, requested_variables: Sequence[str] = ()
) -> Any:
    """Apply Dynare's first-order Jacobian log-linearization to a solved ``LinearModel``.

    Scales decision-rule state columns and endogenous rows by steady-state ratios:
        ghx_log[i, j] = ghx[i, j] * (y_ss[state_j] / y_ss[i])
        ghu_log[i, e] = ghu[i, e] / y_ss[i]
    and converts steady-state levels ``ys`` to ``log(y_ss)``. Raises ``ValueError``
    if any transformed endogenous steady-state value is nonpositive or nonfinite.
    """
    dag = getattr(model, "_dag", None)
    aux_info = dict(getattr(dag, "auxiliary_variables", None) or {})
    exo_aux = {
        k
        for k, info in aux_info.items()
        if info.get("kind") in ("exo_lag", "exo_lead")
    }
    ss = model.steady_state
    required = set(requested_variables) if requested_variables else (set(model.variables) - exo_aux)
    must_be_positive = required - exo_aux
    for name in model.variables:
        if name in must_be_positive:
            val = float(ss[name])
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(
                    f"stoch_simul(loglinear) requires strictly positive steady-state values, "
                    f"got {name}={val:g}"
                )

    def is_log_transformed(name: str) -> bool:
        if name in exo_aux:
            return False
        val = float(ss[name])
        return bool(np.isfinite(val) and val > 0.0)

    def scale_for(name: str) -> float:
        return float(ss[name]) if is_log_transformed(name) else 1.0

    s_scale = np.array([scale_for(v) for v in model.states], dtype=float)
    c_scale = np.array([scale_for(v) for v in model.controls], dtype=float)
    inv_s = 1.0 / s_scale
    inv_c = 1.0 / c_scale

    sol = model.solution
    G_log = (inv_s[:, None] * sol.G) * s_scale[None, :]
    N_log = inv_s[:, None] * sol.N
    F_log = (inv_c[:, None] * sol.F) * s_scale[None, :]
    L_log = inv_c[:, None] * sol.L
    log_sol = replace(sol, G=G_log, F=F_log, N=N_log, L=L_log)

    new_ss = pd.Series(
        [
            float(np.log(float(ss[v]))) if is_log_transformed(v) else float(ss[v])
            for v in ss.index
        ],
        index=ss.index,
        name=ss.name,
        dtype=float,
    )
    new_units = {k: ("log" if is_log_transformed(k) else "level") for k in model.units}
    transformed = replace(model, solution=log_sol, steady_state=new_ss, units=new_units)
    for attr in ("_dag", "_compiled", "_varobs", "_shock_cov_overridden"):
        if hasattr(model, attr):
            object.__setattr__(transformed, attr, getattr(model, attr))
    return transformed


def evaluate_diagnostic(
    name: str, spec: NonlinearModel, values: dict[str, float], options: dict[str, Any],
) -> Any:
    """Run resid, check or model_diagnostics on one immutable calibration snapshot."""
    if name not in {"resid", "check", "model_diagnostics"}:
        raise ValueError(f"Unknown diagnostic command {name!r}")
    allowed = {"qz_criterium", "noprint", "qz_zero_threshold"} if name == "check" else set()
    unsupported = set(options) - allowed
    if unsupported:
        raise ValueError(f"Unsupported {name} options {sorted(unsupported)}")
    cutoff = options.get("qz_criterium", 1.0 + 1e-6)
    if (isinstance(cutoff, bool) or not isinstance(cutoff, (float, int))
            or not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("qz_criterium must be finite and positive")

    y = np.array([values[v] for v in spec.variables], dtype=float)
    e = np.array([values[s] for s in spec.shocks], dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(e).all():
        raise ValueError(f"{name} requires finite endogenous and exogenous levels")
    raw = spec.static_residuals(y, e)
    if name != "resid" and getattr(spec._dag, "static_equations", None) is not None:
        # A replacement may define a perfectly regular static system whose
        # root is inconsistent with the law of motion in the source.
        if np.isfinite(raw).all() and np.max(np.abs(raw)) <= _TOL:
            raw = spec.residuals(y, y, y, e, steady_state=y)
    # Dynare prints the dynamic equation labels even for static residuals.
    residuals = pd.Series(raw, index=spec.equation_names, name="residual")
    if name == "resid":
        return residuals
    if name == "check" and (not np.isfinite(raw).all() or np.max(np.abs(raw)) > _TOL):
        worst = int(np.argmax(np.abs(raw)))
        raise SteadyStateError(
            f"check requires an equilibrium. Equation {spec.equation_names[worst]!r} "
            f"has residual {raw[worst]:.6g} (tolerance {_TOL:g}). Run steady first."
        )

    lead, current, lag = _linearization(spec, y, e)
    A, B, L, H, singular = _reduced_pencil(lead, current, lag)
    if name == "check":
        def loadings(mu: complex) -> dict[str, float]:
            # Project the mode onto the actual coordinates of the reduced
            # pencil, retaining both coordinates of mixed variables.
            matrix = B - mu * A if np.isfinite(mu) else A
            weights = np.abs(np.linalg.svd(matrix)[2][-1])
            by_variable = np.zeros(len(y))
            np.maximum.at(by_variable, np.concatenate((L, H)), weights / weights.max())
            return {spec.variables[i]: float(by_variable[i])
                    for i in np.argsort(-by_variable) if by_variable[i] > 0}

        return _check_pencil(A, B, L.size, spec.variables, loadings, float(cutoff),
                             reduced=True, singular_static=singular)

    static, incidence = _static_structure(spec, y, e, lead, current, lag)
    return _diagnostic_findings(
        variables=spec.variables, equation_names=spec.equation_names, res_series=residuals,
        J_static=static, incidence_union=incidence, n_eval_points=1,
        p_A=A, p_B=B, n_shocks=len(spec.shocks), varobs=getattr(spec._dag, "varobs", None),
        est_params=getattr(spec._dag, "estimated_params", None), sol_eigs=None,
        tol=_TOL, singular_static=singular,
    )
