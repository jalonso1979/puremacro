"""Stationary part of a perturbation solution whose transition has unit roots.

With a unit root the levels of some variables have no unconditional distribution, while
growth rates, spreads and other stationary combinations do. The first-order state splits
into

    x_t = R_s s_t + R_u q_t,        s_t = Lam_s s_{t-1} + ...,   q_t = Lam_u q_{t-1} + ...,

with the eigenvalues of ``Lam_s`` inside the unit circle and those of ``Lam_u`` on or
outside it. A variable is stationary when no term of its decision rule, at any order kept,
loads on ``q``: neither directly, nor through a higher-order part of ``s`` that is itself
driven by ``q``. For those variables ``q`` can be dropped from the system, and the
formulas for stationary models apply to the reduced system in ``s``. As in Dynare, only the
loading matters: a variable that loads on a unit root is not stationary even if no shock
ever moves that root, because its level is then whatever the root started from.

Computed loadings are never exactly zero, so each one is compared with the variation of the
variable and with the numerical error of its decision rule. The second comparison matters for
a variable that is constant, such as the labour share with Cobb-Douglas technology: its rule
is the difference of equal terms and holds nothing but rounding error.

:func:`stationary_part` performs the split. It returns the reduced coefficients and tells,
for every variable, whether its unconditional moments exist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import scipy.linalg

from ._moments import (
    _carried, _covariance_root, _early_sizes, _LinearSystem, _model_system, _natural_size, _rule_error,
    _rule_gap, _state_covariance,
)
from ._qz import UNIT_ROOT_TOL
from ._sylvester import _balance_transition, _powers_of_two

LOADING_TOL = 1e-9
"""Loadings on a unit root below this share of a variable's total variation are rounding error."""


@dataclass(frozen=True)
class _StationaryPart:
    """Reduced system without the unit roots.

    Attributes
    ----------
    coef : dict[str, np.ndarray]
        Decision-rule coefficients in the state ``s``. The first ``n_states`` rows are the
        laws of motion of ``s``; the original rows follow in their original order.
    n_states : int
        Dimension of ``s``.
    first_order : np.ndarray of bool
        Whether each original row is stationary in the first-order solution.
    pruned : np.ndarray of bool
        Whether it is stationary in the pruned solution of the requested order.
    unit_moduli : np.ndarray
        Moduli of the roots that were split off.
    error : np.ndarray
        Numerical error of each original row, with movements of typical size.
    """

    coef: dict[str, np.ndarray]
    n_states: int
    first_order: np.ndarray
    pruned: np.ndarray
    unit_moduli: np.ndarray
    error: np.ndarray


def _contract(tensor: np.ndarray, factors: Sequence[np.ndarray]) -> np.ndarray:
    """``tensor @ kron(factors)`` without forming the Kronecker product, as ``(rows, m1, m2, ...)``."""
    out = tensor.reshape((tensor.shape[0], *(f.shape[0] for f in factors)))
    for axis, factor in enumerate(factors, start=1):
        out = np.moveaxis(np.tensordot(out, factor, axes=(axis, 0)), -1, axis)
    return out


def _largest(tensor: np.ndarray) -> np.ndarray:
    """Largest absolute entry in each row of a coefficient tensor."""
    flat = np.abs(tensor).reshape(tensor.shape[0], int(np.prod(tensor.shape[1:])))
    return flat.max(axis=1) if flat.shape[1] else np.zeros(tensor.shape[0])


def _reachable(transition: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the smallest invariant subspace of ``transition`` containing ``inputs``."""
    n = transition.shape[0]
    basis = np.zeros((n, 0))
    new = inputs
    while new.shape[1] and basis.shape[1] < n:
        new = new - basis @ (basis.T @ new)
        u, sv, _ = np.linalg.svd(new, full_matrices=False)
        new = u[:, sv > LOADING_TOL]
        if new.shape[1] == 0:
            break
        basis = np.linalg.qr(np.hstack([basis, new]))[0]
        new = transition @ new
        size = np.linalg.norm(new, axis=0)
        new = new[:, size > LOADING_TOL] / size[size > LOADING_TOL]
    return basis


def _state_units(
    g: dict[str, np.ndarray], n_x: int, sigma_u: np.ndarray, system: _LinearSystem | None,
    levels: np.ndarray,
) -> np.ndarray:
    """Units in which the first-order movements of the states are comparable.

    They are the standard deviations 32 periods after a known start. A unit root that only
    terms of higher order move, or a constant, has none beyond rounding error; its unit is
    then such that its largest effect on the variables that do move is about one.
    """
    hx, hu = g["gx"][:n_x], g["gu"][:n_x]
    moved = _early_sizes(hx, (hu @ _covariance_root(sigma_u)).T, g["gx"])
    sizes = np.hypot(moved, np.sqrt(np.abs(np.diag(g["gu"] @ sigma_u @ g["gu"].T))))
    if system is None or not np.isfinite(sizes).all():
        return _balance_transition(hx)
    sd_u = np.sqrt(np.maximum(np.diag(sigma_u), 0.0))
    error = _rule_error(g["gx"], g["gu"], sizes[:n_x], sd_u, sizes, system, levels=levels)
    gap = _rule_gap(g["gx"], g["gu"], sizes[:n_x], sd_u, system)[1]
    known = sizes > 100.0 * np.maximum(error, _carried(g["gx"], gap))
    units = np.where(known, sizes, 1.0)
    still = np.flatnonzero(~known[:n_x])
    if still.size and known.any():
        # The variables that move act as one state in known units. Their effect on the others
        # is rounding error.
        joint = np.zeros((still.size + 1, still.size + 1))
        joint[:-1, :-1] = hx[np.ix_(still, still)]
        joint[-1, :-1] = np.max(np.abs(g["gx"][np.ix_(known, still)]) / sizes[known, None], axis=0)
        joint[-1, -1] = 1.0
        found = _balance_transition(joint)
        units[still] = found[:-1] / found[-1]
    elif still.size:
        units[:n_x] = _balance_transition(hx)
    return _powers_of_two(units[:n_x])


def stationary_part(
    coef: dict[str, np.ndarray], n_x: int, sigma_u: np.ndarray, order: int,
    system: _LinearSystem | None = None, levels: np.ndarray | None = None,
) -> _StationaryPart | None:
    """Split the unit roots off a solution; ``None`` when the transition is stable.

    Parameters
    ----------
    coef : dict
        Dynare-convention coefficients as in
        :func:`puremacro.dsge._pruned_moments.pruned_state_space_order3`, with the risk terms
        scaled to ``sigma_u``. Only those up to ``order`` are read.
    n_x : int
        Number of predetermined states, the first rows of every coefficient.
    sigma_u : np.ndarray
        Covariance of the innovations.
    order : int
        Approximation order (1, 2 or 3) for which stationarity is judged.
    system : _LinearSystem, optional
        Linearised equations behind the first-order rules, with the variables in the order
        of the rows of ``coef``. They give the rounding error of rules made of terms that
        cancel. Without them only cancellation inside the rules is taken into account.
    levels : np.ndarray, optional
        Steady state of the variable in each row (default zero). Movements are compared with
        it to tell what is rounding error.
    """
    g = {k: np.asarray(v, dtype=float) for k, v in coef.items()}
    hx = g["gx"][:n_x]
    moduli = np.abs(scipy.linalg.eigvals(hx)) if n_x else np.zeros(0)
    if not np.any(moduli >= 1.0 - UNIT_ROOT_TOL):
        return None

    # -- x = R_s s + R_u q, from an ordered real Schur form of the balanced transition
    steady = np.zeros(g["gx"].shape[0]) if levels is None else levels
    d = _state_units(g, n_x, sigma_u, system, steady)
    t, z, k = scipy.linalg.schur(
        hx * d / d[:, None], output="real",
        sort=lambda re, im=0.0: abs(re + 1j * im) < 1.0 - UNIT_ROOT_TOL,
    )
    decouple = (
        scipy.linalg.solve_sylvester(t[:k, :k], -t[k:, k:], -t[:k, k:]) if k else np.zeros((0, n_x))
    )
    r_s = d[:, None] * z[:, :k]
    r_u = d[:, None] * (z[:, :k] @ decouple + z[:, k:])
    l_s = (z[:, :k].T - decouple @ z[:, k:].T) / d
    l_u = z[:, k:].T / d
    lam_s = t[:k, :k]

    eye_u = np.eye(sigma_u.shape[0])
    names = ["gx", "gu"]
    if order >= 2:
        names += ["gxx", "gxu", "guu", "gss"]
    if order == 3:
        names += ["gxxx", "gxxu", "gxuu", "guuu", "gxss", "guss"]
    slots = {
        "gx": "x", "gu": "u", "gxx": "xx", "gxu": "xu", "guu": "uu", "gss": "",
        "gxxx": "xxx", "gxxu": "xxu", "gxuu": "xuu", "guuu": "uuu", "gxss": "x", "guss": "u",
    }
    n_rows = g["gx"].shape[0]
    rows = np.vstack([np.hstack([l_s, np.zeros((k, n_rows - n_x))]), np.eye(n_rows)])
    reduced = {
        name: (rows @ _contract(g[name], [r_s if c == "x" else eye_u for c in slots[name]])
               .reshape(n_rows, -1))
        for name in names
    }
    if order >= 2:
        reduced["gss"] = reduced["gss"].ravel()
    reduced["gx"][:k] = lam_s

    # -- which rows load on q? Every term is measured by its contribution to the row, with
    #    s, q and u at typical magnitudes, so that units and rounding noise do not matter.
    sd_u = np.sqrt(np.maximum(np.diag(sigma_u), 0.0))
    shocks = np.diag(sd_u)
    impact = g["gu"][:n_x]
    sd_s = np.sqrt(np.maximum(np.diag(
        _state_covariance(lam_s, l_s @ impact, sigma_u)), 0.0))
    n_q = n_x - k
    steps = 2 * n_q + 1
    cov_q = np.zeros((n_q, n_q))
    for _ in range(steps):
        cov_q = t[k:, k:] @ cov_q @ t[k:, k:].T + l_u @ impact @ sigma_u @ impact.T @ l_u.T
    sd_q = np.sqrt(np.maximum(np.diag(cov_q), 0.0))

    all_rows = np.vstack([rows[:k], np.hstack([l_u, np.zeros((n_q, n_rows - n_x))]), np.eye(n_rows)])
    q_rows = slice(k, k + n_q)
    weight = {"gxx": 0.5, "guu": 0.5, "gss": 0.5, "gxxx": 1 / 6, "gxxu": 0.5, "gxuu": 0.5,
              "guuu": 1 / 6, "gxss": 0.5, "guss": 0.5}

    def term(name: str, *factors: np.ndarray) -> np.ndarray:
        """Contribution of one term of the rule to s, q and every row."""
        value = _contract(g[name], factors).reshape(n_rows, -1)
        return weight.get(name, 1.0) * (all_rows @ value)

    def second_order_part(size: np.ndarray) -> np.ndarray:
        """The second-order part of x, with s and q in the magnitudes of ``size``."""
        return np.hstack([r_s * size[:k], r_u * size[q_rows]])

    def sizes(first: np.ndarray, start: np.ndarray, upto: int) -> np.ndarray:
        """Largest term of order two (or two and three) in s, q and every row, at least ``start``."""
        size = start
        for piece in (term("gxx", first, first), term("gxu", first, shocks),
                      term("guu", shocks, shocks), term("gss")):
            size = np.maximum(size, _largest(piece))
        if upto == 3:
            part_2 = second_order_part(size)
            for piece in (
                2.0 * term("gxx", first, part_2), term("gxu", part_2, shocks),
                term("gxxx", first, first, first), term("gxxu", first, first, shocks),
                term("gxuu", first, shocks, shocks), term("guuu", shocks, shocks, shocks),
                term("gxss", first), term("guss", shocks),
            ):
                size = np.maximum(size, _largest(piece))
        return size

    # A unit root may be moved by second- or third-order terms only, or by nothing at all.
    # Its size is the largest movement at any order, accumulated over a few periods as above.
    # A unit root wanders without bound, so it is never taken to be smaller than the states.
    if order >= 2:
        moved_q = np.hstack([r_s * sd_s, r_u * sd_q])
        forcing_q = sizes(moved_q, np.zeros(all_rows.shape[0]), order)[q_rows]
        drift = np.zeros(n_q)
        for _ in range(steps):
            drift = np.abs(t[k:, k:]) @ drift + forcing_q
        sd_q = np.maximum(sd_q, drift)
    typical = float(max(np.max(sd_s, initial=0.0), np.max(sd_q, initial=0.0))) or 1.0
    sd_q = np.maximum(sd_q, typical)

    first = np.hstack([r_s * sd_s, r_u * sd_q])        # x at first order, in typical magnitudes
    unit = first[:, k:]
    size_1 = np.maximum(_largest(term("gx", first)), _largest(term("gu", shocks)))

    # The rule of a variable that depends on a state which nothing moves is only as exact as if
    # that state moved by one unit. Without the equations no unit is known for such a state.
    least = 0.0 if system is None else d

    # Largest first-order movement of a variable or a shock, relative to its level.
    excursion = float(max(
        np.max(size_1[n_x:] / _natural_size(steady), initial=0.0), np.max(sd_u, initial=0.0)))

    def error(size: np.ndarray, upto: int) -> np.ndarray:
        """Numerical error of s, q and every row, up to an order, with movements of a given size."""
        y = size[n_x:]
        x = np.maximum(_largest(first), least)
        moves = {"x": x, "u": sd_u, "2": np.maximum(x, y[:n_x])}   # "2": the second-order part of x
        products = {2: (("gxx", "xx"), ("gxu", "xu")),
                    3: (("gxx", "x2"), ("gxu", "2u"), ("gxxx", "xxx"), ("gxxu", "xxu"),
                        ("gxuu", "xuu"), ("gxss", "x"))}
        higher = np.zeros(n_rows)
        for h in range(2, upto + 1):
            for name, slot in products[h]:
                value = _contract(np.abs(g[name]), [moves[c][:, None] for c in slot])
                higher += value.reshape(n_rows)
        return np.abs(all_rows) @ _rule_error(
            g["gx"], g["gu"], moves["2"], sd_u, y, system,
            levels=steady, higher=higher, order=upto, excursion=excursion,
        )

    def contaminated(pieces: list[np.ndarray], magnitude: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Directions of a higher-order part of s that q drives, in the units of x."""
        scale = np.where(magnitude[:k] > 0.0, magnitude[:k], 1.0)
        forcing = np.hstack([p[:k] for p in pieces])
        counts = np.abs(forcing) > (LOADING_TOL * magnitude + noise)[:k, None]
        forcing = np.where(counts, forcing, 0.0) / scale[:, None]
        return r_s @ (scale[:, None] * _reachable(lam_s * scale / scale[:, None], forcing))

    # Loadings on q and their numerical error, order by order.
    size, noise = size_1, error(size_1, 1)
    checks = [(_largest(term("gx", unit)), noise)]
    if order >= 2:
        size = sizes(first, size_1, 2)
        noise = error(size, 2)
        drivers = [term("gxx", unit, first), term("gxx", first, unit), term("gxu", unit, shocks)]
        second = contaminated(drivers, size, noise)
        checks.append(
            (np.maximum.reduce([*map(_largest, drivers), _largest(term("gx", second))]), noise))
    if order == 3:
        # The second-order part of x: s in its own magnitude, q likewise, and what q drives.
        part_2 = second_order_part(size)
        moved = np.hstack([r_u * size[q_rows], second])
        third = [
            2.0 * term("gxx", unit, part_2), 2.0 * term("gxx", first, moved),
            term("gxu", moved, shocks),
            term("gxxx", unit, first, first), term("gxxx", first, unit, first),
            term("gxxx", first, first, unit),
            term("gxxu", unit, first, shocks), term("gxxu", first, unit, shocks),
            term("gxuu", unit, shocks, shocks), term("gxss", unit),
        ]
        size = sizes(first, size_1, 3)
        noise = error(size, 3)
        driven = _largest(term("gx", contaminated(third, size, noise)))
        checks.append((np.maximum.reduce([*map(_largest, third), driven]), noise))
    clean = [loads <= LOADING_TOL * size + noise for loads, noise in checks]
    return _StationaryPart(
        coef=reduced,
        n_states=k,
        first_order=clean[0][n_x:],
        pruned=np.logical_and.reduce(clean)[n_x:],
        unit_moduli=np.sort(moduli[moduli >= 1.0 - UNIT_ROOT_TOL]),
        error=noise[n_x:],
    )


def first_order_split(
    model: Any, sigma_u: np.ndarray,
) -> tuple[_StationaryPart | None, np.ndarray]:
    """:func:`stationary_part` of a solved first-order model, and where its variables are.

    The second value holds the row of ``coef`` with the rule of each variable, in the order of
    ``model.variables``. Without the ``n_states`` rows of ``s`` it indexes ``first_order``.
    """
    solution = model.solution
    rows = [*model.states, *model.controls]
    coef = {"gx": np.vstack([solution.G, solution.F]), "gu": np.vstack([solution.N, solution.L])}
    levels = np.array([1.0 if model.units.get(v) == "log" else float(model.steady_state[v]) for v in rows])
    part = stationary_part(coef, len(model.states), sigma_u, 1, _model_system(model, rows), levels)
    offset = 0 if part is None else part.n_states
    return part, offset + np.array([rows.index(v) for v in model.variables], dtype=int)
