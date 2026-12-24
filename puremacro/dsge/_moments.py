"""Shared first-order moment and variance-decomposition kernels.

Every solved model in :mod:`puremacro.dsge` reduces, to first order, to

    x_{t+1} = G x_t + N u_t,        v_t = M_x x_t + M_u u_t,

where ``x_t`` is the predetermined vector at the *start* of period ``t``
(known before ``u_t`` is drawn), ``u_t`` the innovations with covariance
``Sigma_u`` and ``v_t`` the vector the caller wants moments for. Because
``x_t`` is independent of ``u_t`` there is no cross term between them:

    Var(v)   = M_x Sigma_x M_x' + M_u Sigma_u M_u'
    Gamma_k  = cov(v_t, v_{t-k}) = M_x G^{k-1} (G Sigma_x M_x' + N Sigma_u M_u')

with ``Sigma_x`` the solution of the discrete Lyapunov equation
``Sigma_x = G Sigma_x G' + N Sigma_u N'``.

Two loadings cover both timing conventions used in the package:

* Dynare timing (``build_dynare`` / ``load_mod``): ``x_t`` is the lagged
  state ``s_{t-1}``, ``v_t = [s_t; c_t]`` so ``M_x = [G; F] = ghx`` and
  ``M_u = [N; L] = ghu`` — exactly Dynare's ``oo_.dr``.
* Klein timing (``build``): ``x_t`` is the state itself, ``v_t = [x_t; y_t]``
  so ``M_x = [I; F]`` and ``M_u = [0; L]``.

The forecast-error variance decomposition follows Dynare's conditional
variance decomposition: conditioning on ``x_t`` and ``u_t``, the forecast
error of ``v_{t+h}`` made at ``t`` is ``sum_{j=0}^{h-1} Psi_j u_{t+h-j}`` with
``Psi_0 = M_u`` and ``Psi_j = M_x G^{j-1} N``. :func:`conditional_fevd` takes
that companion form as ``(A, B, C, D) = (G, N, M_x, M_u)``, so the loadings
must be the ones the caller *reports*: ``(ghx, ghu)`` under Dynare timing and
``([I; F], [0; L])`` under Klein timing. Handing it the Dynare loadings for a
Klein-timed model dates the state rows one period later than the control rows
and than :func:`first_order_moments` above.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph

from ._qz import UNIT_ROOT_TOL
from .klein import _twice_product, _two_sum
from ._sylvester import _equilibrate, _powers_of_two

__all__ = [
    "first_order_moments",
    "conditional_fevd",
    "ZeroVarianceWarning",
    "spectral_moments",
    "one_sided_hp_filter",
    "compute_autocorr_matrices",
]


class ZeroVarianceWarning(UserWarning):
    """A variable has no forecast-error variance at some horizon, so its
    variance shares are undefined (reported as NaN)."""


def _lyapunov_error(
    a: np.ndarray, q: np.ndarray, x: np.ndarray, moved: np.ndarray, largest: np.ndarray,
) -> float:
    """Largest residual of ``x = a x a' + q`` relative to the terms of its own equation.

    ``moved`` holds, per state, the size of the terms that add up to its innovation; ``q`` can be
    much smaller if they cancel. The entry for two states is compared with the terms in the
    variance equations of both, so the measure does not depend on the units of the states.
    Equal terms can cancel in a state and leave rounding error, which then is all that moves
    the states that depend on it. ``largest`` holds the largest absolute value of each entry of
    the powers of ``a`` and tells how far it reaches. ``inf`` for a nonfinite ``x``.

    A state that no shock reaches can have 1e-60 in its rule where the exact coefficient is
    zero. Products of such states are denormal numbers, which have few digits or none, and
    their squares are zero. No state is therefore taken to be smaller than
    ``_SMALLEST_SIZE``; next to the states that move, anything that small is such a constant.
    """
    if not np.isfinite(x).all():
        return float("inf")
    abs_a = np.abs(a)
    residual = np.abs(q - x + a @ x @ a.T)
    size = np.sqrt(moved**2 + np.abs(np.diag(x)) + np.einsum("ij,ij->i", abs_a @ np.abs(x), abs_a))
    size = np.maximum(size, _SMALLEST_SIZE)
    reach = np.outer(largest @ size, size)
    outer = size[:, None] * size + 1e-6 * (reach + reach.T)
    return float(np.max(residual / outer))


# Standard deviation whose square is the smallest number that still has sixteen digits: 1e-146.
_SMALLEST_SIZE = float(np.sqrt(np.finfo(float).tiny / np.finfo(float).eps))


_Pair = tuple[np.ndarray, np.ndarray]


def _pair_product(x: _Pair, y: _Pair) -> _Pair:
    """Product in twice the working precision, as is each factor: a matrix and what it rounds off."""
    high, low = _twice_product(x[0], y[0])
    return _two_sum(high, low + x[0] @ y[1] + x[1] @ y[0])


def _offset_rounding(largest: np.ndarray, size: np.ndarray, times: int) -> np.ndarray:
    """Relative rounding error of each state after ``times`` products with the transition.

    ``largest`` bounds the entries of the powers of the transition and ``size`` holds the
    standard deviations of the states. A state feels what is left after the coefficients
    offset each other; its rounding error is multiplied by the coefficients.
    """
    terms = size
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(times):
            terms = largest @ terms
        return np.finfo(float).eps * terms / np.where(size > 0.0, size, np.inf)


# Rounding error of plain squares above which they are computed in twice the working precision.
_SQUARE_ROUNDING = 1e-12


def _early_sizes(a: np.ndarray, impact: np.ndarray, seen: np.ndarray | None = None) -> np.ndarray:
    """Standard deviations of the states, or of ``seen @ x``, 32 periods after a known start.

    ``impact`` holds the first response to each shock in a row. The sizes exist with a unit root
    too. The responses are followed period by period, so large coefficients that offset each
    other do not enlarge their rounding error.
    """
    total = np.zeros(a.shape[0] if seen is None else seen.shape[0])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for _ in range(32):
            total = total + np.sum((impact if seen is None else impact @ seen.T) ** 2, axis=0)
            impact = impact @ a.T
        return np.sqrt(total)


def _comparable_units(a: np.ndarray, impact: np.ndarray) -> np.ndarray:
    """Units of the states, as powers of two, in which their movements are comparable.

    They are the :func:`_early_sizes`. The entries of ``a`` alone cannot give them: those that
    are rounding error look like an effect of a state in very large units. A state that is only
    rounding error itself, like the gap between two equal states, gets the size of its terms:
    in its own size the coefficients on those terms would be of 1e16. One that nothing moves
    gets the smallest unit.
    """
    sizes = _early_sizes(a, impact)
    sizes = np.where(np.isfinite(sizes), sizes, 0.0)
    for _ in sizes:
        terms = np.abs(a) @ sizes
        sizes = np.where(sizes < 1e-10 * terms, terms, sizes)
    if not np.any(sizes > 0.0):
        return np.ones(sizes.size)
    return _powers_of_two(np.where(sizes > 0.0, sizes, np.min(sizes[sizes > 0.0])))


def _lyapunov_series(a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``sum_j a^j q a'^j`` for any symmetric ``q``, nonfinite if it does not settle.

    Each step doubles the number of periods (Smith 1968). It only adds and multiplies, so
    changing the units of a state changes the result by that factor and nothing else. If large
    coefficients in ``a`` offset each other, the products on both sides multiply the rounding
    error of each step by them, so the sum is repeated in twice the working precision.
    """
    x, power, largest = q.copy(), a, np.abs(a)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for _ in range(64):
            step = power @ x @ power.T
            x = x + 0.5 * (step + step.T)
            size = np.sqrt(np.abs(np.diag(x)))
            if not np.isfinite(size).all() or np.all(np.abs(step) <= 1e-17 * size[:, None] * size):
                break
            power = power @ power
            largest = np.maximum(largest, np.abs(power))
        if np.all(_offset_rounding(largest, size, 3) <= _SQUARE_ROUNDING):
            return x
        unit = np.sqrt(np.abs(np.diag(q)))
        unit = np.where(unit > 0.0, unit, 1.0)
        roots, vectors = np.linalg.eigh(q / unit[:, None] / unit)
        d = _comparable_units(a, (unit[:, None] * vectors * np.sqrt(np.abs(roots))).T)
        none = np.zeros_like(a)
        total, multiple = (q / d[:, None] / d, none), (a * d / d[:, None], none)
        for _ in range(64):
            step, rest = _pair_product(_pair_product(multiple, total), (multiple[0].T, multiple[1].T))
            x, lost = _two_sum(total[0], step)
            total = x, total[1] + lost + rest
            size = np.sqrt(np.abs(np.diag(x)))
            if not np.isfinite(size).all() or np.all(np.abs(step) <= 1e-17 * size[:, None] * size):
                break
            multiple = _pair_product(multiple, multiple)
    return 0.5 * (x + x.T) * d[:, None] * d


def _covariance_root(sigma: np.ndarray) -> np.ndarray:
    """``r`` with ``r r' = sigma`` for a covariance that may be singular, in any units."""
    size = np.sqrt(np.maximum(np.diag(sigma), 0.0))
    unit = np.where(size > 0.0, size, 1.0)
    roots, vectors = np.linalg.eigh(sigma / unit[:, None] / unit)
    return size[:, None] * vectors * np.sqrt(np.maximum(roots, 0.0))


def _state_covariance(a: np.ndarray, b: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Covariance of ``x_t = a x_{t-1} + b e_t`` with a stable ``a`` and ``Var(e) = sigma``."""
    root = _state_root(a, b, sigma)
    return root.T @ root


def _state_root(a: np.ndarray, b: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``R`` with ``R' R`` the covariance ``X`` of ``x_t = a x_{t-1} + b e_t``.

    ``X`` solves ``X = a X a' + b sigma b'``. States that move together, such as a price times
    a stock and the stock, can have transition coefficients in the thousands that offset
    each other. A linear solve then loses every digit, because its matrix holds the squares
    of those coefficients. The rows of ``R`` are the responses of the states to past shocks,
    so nothing is squared before the end, variances cannot be negative, and changing the
    units of a state only multiplies its column (:func:`_past_responses`).

    ``LinAlgError`` is raised if the responses do not die out, if the result does not solve the
    equation (:func:`_lyapunov_error`), or if the coefficients are so large that their rounding
    changes the first digit of a variance. From the fourth digit on, a warning says so.
    """
    n = a.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    q = b @ sigma @ b.T
    q = 0.5 * (q + q.T)
    if not np.isfinite(a).all() or not np.isfinite(q).all():
        raise ValueError("the transition and the shock covariance must be finite")
    impact = (b @ _covariance_root(sigma)).T
    root, largest = _past_responses(a, impact)
    size = np.linalg.norm(root, axis=0)
    rounding = 0.0
    if not np.all(_offset_rounding(largest, size, 3) <= _SQUARE_ROUNDING):
        d = _comparable_units(a, impact)
        root, largest = _past_responses(a * d / d[:, None], impact / d, exact=True)
        size = np.linalg.norm(root, axis=0)
        # A constant that is the difference of equal terms is rounding error itself. States
        # that offset each other move the others by many times what these move in the end.
        unit = np.where(size > 0.0, size, np.inf)
        offset = np.max(largest * size / unit[:, None], axis=0) > 1e3
        offset &= size > 1e-12 * (largest @ size)
        rounding = float(np.max(_offset_rounding(largest, size, 2), where=offset, initial=0.0))
        root, largest = root * d, largest * d[:, None] / d
    moved = np.abs(b) @ np.sqrt(np.abs(np.diag(sigma)))
    error = _lyapunov_error(a, q, root.T @ root, moved, largest)
    if not error <= 1e-8 or not rounding <= 0.1:
        raise np.linalg.LinAlgError(
            "the covariance equation of the states has no accurate solution (relative error "
            f"{np.fmax(error, rounding):.1e}); "
            "the transition may have a root too close to one, or two states that always move together "
            "with large coefficients that offset each other; in that case write the model with one of them"
        )
    if rounding > 1e-4:
        warnings.warn(
            f"the variances carry a relative rounding error of about {rounding:.0e}, because two states "
            "that always move together have very large coefficients that offset each other. Write the "
            "model with only one of them.",
            RuntimeWarning, stacklevel=3,
        )
    return root


def _past_responses(
    a: np.ndarray, impact: np.ndarray, *, exact: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Responses of the states to all past shocks, as at most ``n`` rows with the same squares.

    ``impact`` holds the first response to each shock in a row. Each step doubles the number
    of periods and a QR decomposition brings the matrix back to ``n`` rows. The result is NaN
    if the responses do not die out. The second matrix holds the largest absolute value of
    each entry of the powers of ``a``.

    With large coefficients that offset each other, the rounding of a square does not: later
    products multiply it by the coefficients on both sides. ``exact`` squares in twice the
    working precision, which leaves the rounding of the coefficients themselves.
    """
    n = a.shape[0]
    responses, power, largest = impact, a, np.abs(a)
    rest = np.zeros_like(a)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for _ in range(64):
            later = responses @ power.T
            responses = np.vstack([responses, later])
            size = np.linalg.norm(responses, axis=0)
            if not np.isfinite(size).all():
                break
            settled = bool(np.all(np.linalg.norm(later, axis=0) <= 3e-9 * size))     # 1e-17 of X
            if len(responses) > n:
                responses = np.asarray(np.linalg.qr(responses, mode="r"))
            if settled:
                return responses, largest
            if exact:
                power, rest = _pair_product((power, rest), (power, rest))
            else:
                power = power @ power
            largest = np.maximum(largest, np.abs(power))
    return np.full((1, n), np.nan), largest


def _long_run(g: np.ndarray, forcing: np.ndarray) -> np.ndarray:
    """``(I - g)^{-1} forcing``, solved in units of what the forcing adds up to in 32 periods."""
    first = np.abs(forcing).reshape(g.shape[0], -1).max(axis=1, initial=0.0)
    size, abs_g = first, np.abs(g)
    for _ in range(31):
        size = first + abs_g @ size
    out = np.zeros_like(forcing)
    moves = size != 0.0                         # Nothing reaches the other states.
    if moves.any():
        d = _powers_of_two(size[moves])
        lhs = np.eye(d.size) - g[np.ix_(moves, moves)] * d / d[:, None]
        out[moves] = (scipy.linalg.solve(lhs, (forcing[moves].T / d).T).T * d).T
    return out


# Relative error of the first, second and third derivatives of the equations. With symbolic
# derivatives the margin at first order covers higher orders too. A complex step is exact at
# first order. solve_dynare_2nd_order and solve_dynare_3rd_order take one or two central
# differences of it (steps 1e-5 and 1e-4), which add rounding noise of 5e-12 and 3e-9 and a
# truncation error of a few squared steps for variables with a steady state near one.
# method="central" differences the residuals too (step 1e-6), which costs four more digits.
_SYMBOLIC_ACCURACY = (1e-13, 0.0, 0.0)
_NUMERICAL_ACCURACY = {"complex": (1e-13, 5e-10, 1e-7), "central": (1e-8, 5e-6, 1e-4)}


@dataclass(frozen=True)
class _LinearSystem:
    """Linearised model ``A E_t z_{t+1} = B z_t + C u_t`` with ``z_t = (x_t, y_t)``.

    ``x`` holds the predetermined variables, as many as the rule has columns, and ``y`` the
    variables that the rule ``y_t = rule_x x_t + rule_u u_t`` determines, in its row order.
    ``accuracy`` bounds the relative error of the first, second and third derivatives of the
    equations.

    ``products`` holds the terms of second and of third order of the equations, where they are
    known: the equation of each term, its factors as positions among ``y`` followed by the
    shocks, and its size when every factor is one.
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    accuracy: tuple[float, float, float] = _SYMBOLIC_ACCURACY
    products: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] = ()


def _model_system(model: Any, rows: Sequence[str]) -> _LinearSystem | None:
    """System behind the rule of ``rows`` = [states; controls] on the predetermined vector.

    ``None`` when the model does not carry equations in one of the two standard layouts.
    """
    n_x, n = len(model.states), len(rows)
    a, b, c = (np.asarray(m, dtype=float) for m in (model.A, model.B, model.C))
    symbolic = any(getattr(source, "_compiled", None) is not None
                   for source in (model, getattr(model, "_dynare_equations", None)))
    accuracy = _SYMBOLIC_ACCURACY if symbolic else _NUMERICAL_ACCURACY.get(model.method, _SYMBOLIC_ACCURACY)
    if list(rows[:n_x]) != list(model.states) or sorted(rows) != sorted(model.variables):
        return None
    if model.timing == "dynare" and a.shape == b.shape == (n + n_x, n + n_x):
        where = {name: n_x + i for i, name in enumerate(model.variables)}
        columns = [*range(n_x), *(where[name] for name in rows)]
        return _LinearSystem(a[:, columns], b[:, columns], c, accuracy)
    if model.timing == "klein" and a.shape == b.shape == (n, n) and tuple(rows) == (
        *model.states, *model.controls
    ):
        # A_1 x_{t+1} + A_2 c_{t+1} = B_1 x_t + B_2 c_t + C u_t. The rule determines (x_{t+1}, c_t).
        lead, now = np.zeros((n + n_x, n + n_x)), np.zeros((n + n_x, n + n_x))
        lead[:n, 2 * n_x:] = a[:, n_x:]
        now[:n, :n_x], now[:n, n_x:2 * n_x], now[:n, 2 * n_x:] = b[:, :n_x], -a[:, :n_x], b[:, n_x:]
        lead[n:, :n_x] = now[n:, n_x:2 * n_x] = np.eye(n_x)
        return _LinearSystem(lead, now, np.vstack([c, np.zeros((n_x, c.shape[1]))]), accuracy)
    return None


def _natural_size(levels: np.ndarray) -> np.ndarray:
    """Scale of the variation of variables with a given steady state: one if it is zero or tiny."""
    size = np.abs(levels)
    return np.where(size > 1e-3, size, 1.0)


def _rule_gap(
    rule_x: np.ndarray, rule_u: np.ndarray, size_x: np.ndarray, size_u: np.ndarray, system: _LinearSystem,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the equations solved for the rule, and the residual of the rule in each variable.

    A coefficient that is rounding error of the solver, where the exact one is zero, shows up
    here at its full size, times the size of its state. There is one column per state and shock.
    """
    n_x = size_x.size
    a_1, a_2 = system.A[:, :n_x], system.A[:, n_x:]
    lhs = np.hstack([a_1 + a_2 @ rule_x, -system.B[:, n_x:]])
    r, c = _equilibrate(lhs)
    scaled = r[:, None] * lhs * c
    try:
        inverse = np.linalg.inv(scaled)
    except np.linalg.LinAlgError:                  # redundant equations
        inverse = np.linalg.pinv(scaled)
    inverse = c[:, None] * inverse * r
    gap_x = inverse @ (lhs @ np.vstack([rule_x[:n_x], rule_x]) - system.B[:, :n_x])
    gap_u = inverse @ (lhs @ np.vstack([rule_u[:n_x], rule_u]) - system.C)
    return inverse, np.hstack([gap_x * size_x, gap_u * size_u])[n_x:]


def _rule_error(
    rule_x: np.ndarray, rule_u: np.ndarray, size_x: np.ndarray, size_u: np.ndarray,
    size_y: np.ndarray, system: _LinearSystem | None, *, levels: np.ndarray | float = 0.0,
    higher: np.ndarray | float = 0.0, order: int = 1, excursion: float = 1.0,
) -> np.ndarray:
    """Numerical error in each variable of ``y = rule_x x + rule_u u + ...``.

    The sizes are typical magnitudes of the states, the shocks and the variables. The first
    ``size_x.size`` rows of the rule must be the laws of motion of the states.

    A variable can be the difference of large equal terms, like a constant ratio of two
    trending variables. Its rule is then rounding noise, small in absolute terms but not
    relative to itself. Such noise is measured by the terms: with
    ``M (x_{t+1}, y_t) = B_1 x_t + C u_t`` the equations solved for the rule, componentwise
    perturbation theory (Skeel 1979; Higham 2002, section 7.2) bounds the error by the relative
    error of the coefficients times ``|M^{-1}|`` times the absolute values of all terms. The
    bound does not depend on the units of variables or equations. The residual of the
    equations is added, for solutions that are less accurate than that.

    ``levels`` holds the steady state of each variable. Terms can also cancel inside one
    equation, where they leave no trace in the coefficients; they are then of the size of the
    level, so changes that are rounding error relative to it do not count either.

    ``higher`` is the sum of the absolute values of the terms of higher order in the rule.
    Terms of order ``h`` add the relative error of the ``h``-th derivatives times
    ``excursion ** (h - 1)``, with ``excursion`` the largest relative movement of a variable.
    """
    n_x = size_x.size
    accuracy = _SYMBOLIC_ACCURACY if system is None else system.accuracy
    level = sum(accuracy[h] * excursion**h for h in range(order))
    abs_x, abs_u = np.abs(rule_x), np.abs(rule_u)
    error = level * (abs_x @ size_x + abs_u @ size_u) + accuracy[0] * higher
    error = np.maximum(error, level * excursion * np.abs(levels))
    total = _carried(rule_x, np.diag(error))
    if system is not None:
        inverse, gap = _rule_gap(rule_x, rule_u, size_x, size_u, system)
        a_1, a_2 = system.A[:, :n_x], system.A[:, n_x:]
        b_1, b_2 = system.B[:, :n_x], system.B[:, n_x:]
        terms = (
            np.abs(a_1) @ (abs_x[:n_x] @ size_x + abs_u[:n_x] @ size_u)
            + np.abs(a_2) @ size_y + np.abs(b_1) @ size_x + np.abs(b_2) @ size_y
            + np.abs(system.C) @ size_u
        )
        change = (inverse * terms)[n_x:]
        # The solver refuses residuals above 1e-6. A larger one means that the rule was changed
        # after the solution, or that all terms of the equation are rounding error themselves.
        # Such an equation says nothing about its variable.
        fits = np.abs(gap).sum(axis=1) <= 1e-5 * np.abs(change).sum(axis=1)
        noise = np.where(fits[:, None], np.hstack([level * change, 10.0 * gap]), 0.0)
        total = np.maximum(total, _carried(rule_x, noise))
        # The noise of a variable also reaches whatever depends on its next value.
        ahead = inverse[n_x:] @ a_2
        for _ in range(min(rule_x.shape[0], 10)):
            noise = ahead @ noise
            if np.any(np.sum(np.abs(noise), axis=1) > total):
                total = np.maximum(total, _carried(rule_x, noise))
        # A variable whose equation holds only constants is constant.
        size_a, size_b = np.abs(a_1) + np.abs(b_1), np.abs(a_2) + np.abs(b_2)
        for _ in range(0 if fits.all() else min(rule_x.shape[0], 10)):
            still = np.abs(inverse[n_x:]) @ (size_a @ total[:n_x] + size_b @ total)
            total = np.maximum(total, _carried(rule_x, np.diag(np.where(fits, 0.0, still))))
    return total


def _carried(rule_x: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Noise in a state reaches whatever depends on its lag, possibly through longer chains.

    ``noise`` has a row per variable, the states first, and a column per source. Neither the
    rule nor the noise is replaced by absolute values before it moves on: a source that moves
    two states together would otherwise lose what offsets it, and grow in every period.
    """
    n_x = rule_x.shape[1]
    carried, ahead = np.sum(np.abs(noise), axis=1), noise[:n_x]
    for _ in range(min(n_x, 10)):
        moved = rule_x @ ahead
        carried = np.maximum(carried, np.sum(np.abs(moved), axis=1))
        ahead = moved[:n_x]
    return carried


def _noise_sd(
    rule_x: np.ndarray, rule_u: np.ndarray, sd: np.ndarray, sigma_u: np.ndarray,
    error: np.ndarray, higher: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Standard deviations up to which each variable is constant as far as can be computed.

    ``error`` is the numerical error of the rule (:func:`_rule_error`) and ``sd`` holds the
    computed standard deviations, those of the states first. A variance is a sum of squares and
    products, so terms that cancel leave the rounding unit times their squared size: a
    standard deviation below its square root, relative to the terms, is not significant.
    ``higher`` is the sum of the absolute values of the terms of higher order in each rule.
    """
    sd_u = np.sqrt(np.maximum(np.diag(sigma_u), 0.0))
    terms = np.abs(rule_x) @ sd[:rule_x.shape[1]] + np.abs(rule_u) @ sd_u + higher
    return np.maximum(error, 3e-8 * terms)


def _product_noise(
    rule_x: np.ndarray, rule_u: np.ndarray, first: np.ndarray, sd: np.ndarray, sd_u: np.ndarray,
    error: np.ndarray, noise: np.ndarray, system: _LinearSystem, order: int,
) -> np.ndarray:
    """Numerical error that the products in the equations add to each variable, up to ``order``.

    ``error`` is the numerical error of the rules (:func:`_rule_error`), ``noise`` holds the
    standard deviations up to which each variable is constant (:func:`_noise_sd`), ``first``
    the first-order standard deviations and ``sd`` those of ``order``, the states first in
    each. A product has the error of each factor times the size of the others, and all that a
    constant factor seems to move is error. The equation of the product does not show that if
    the product has no first-order term, like the square of the gap between a constant ratio
    and its value: the square of rounding error would pass for a variable that moves.

    The factors of a term of the rule are parts of lower order: at second order two first-order
    parts, at third order three of them, or a first-order part and one of second order, which
    is no larger than the variable itself. What the products of one order add to a constant
    enters the products of the next, in which that constant is a factor.
    """
    n_x = rule_x.shape[1]
    inverse = _rule_gap(rule_x, rule_u, sd[:n_x], sd_u, system)[0][n_x:]
    largest = np.maximum(first, sd)
    small, large = np.concatenate([first, sd_u]), np.concatenate([largest, sd_u])
    added = np.zeros(sd.size)
    for _ in range(order - 1):
        constant = largest <= np.maximum(noise, added)
        wrong = np.where(constant, np.maximum.reduce([error, added, largest]), error)
        wrong = np.concatenate([wrong, np.zeros(sd_u.size)])
        terms = np.zeros(inverse.shape[1])
        for equations, factors, weight in system.products[:order - 1]:
            size = small[factors]
            if factors.shape[1] == 2:
                size[:, 1] = large[factors[:, 1]]
            term = np.prod(size + wrong[factors], axis=1) - np.prod(size, axis=1)
            terms += np.bincount(equations, weights=weight * term, minlength=terms.size)
        added = np.maximum(added, _carried(rule_x, inverse * terms))
    return added


def first_order_moments(
    G: np.ndarray,
    N: np.ndarray,
    M_x: np.ndarray,
    M_u: np.ndarray,
    sigma_u: np.ndarray,
    lags: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Unconditional covariance and autocovariances of ``v_t = M_x x_t + M_u u_t``.

    Returns ``(Sigma_x, Gamma_0, [Gamma_1, ..., Gamma_lags])`` where
    ``Gamma_k = cov(v_t, v_{t-k})``.
    """
    G = np.asarray(G, dtype=float)
    N = np.asarray(N, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    # Sigma_x = root' root. Coefficients that offset each other multiply the root, never
    # Sigma_x: the product of both sides would square the digits that cancel.
    root = _state_root(G, N, sigma_u)
    root_v = root @ M_x.T
    gamma_0 = root_v.T @ root_v + M_u @ sigma_u @ M_u.T
    gamma_0 = 0.5 * (gamma_0 + gamma_0.T)
    # cov(x_{t+k}, v_t) = G^k Sigma_x M_x' + G^(k-1) N Sigma_u M_u'
    gammas: list[np.ndarray] = []
    later, impact = root @ G.T, N.T
    for _ in range(int(lags)):
        gammas.append((later @ M_x.T).T @ root_v + (impact @ M_x.T).T @ sigma_u @ M_u.T)
        later, impact = later @ G.T, impact @ G.T
    return root.T @ root, gamma_0, gammas


def _spectral_units(G: np.ndarray, impact: np.ndarray) -> np.ndarray:
    """Units of the states, as powers of two, in which the resolvent of ``G`` is well scaled."""
    return _comparable_units(G, impact.T)


def _spectral_poles(roots: np.ndarray, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Location and distance from the real axis of the poles of a spectrum in ``omega``.

    A root ``r exp(i theta)`` of the transition puts a pole of the resolvent
    ``(exp(i omega) I - G)^{-1}`` at ``theta - i log(r)``: a peak centred at the frequency
    ``theta`` whose width is about ``1 - r``. Mirror images about 0 and pi matter for the
    integral over [0, pi]. ``extra`` holds poles given directly in ``omega``.
    """
    moving = roots[np.abs(roots) > 0.0]
    centre = np.concatenate([np.abs(np.angle(moving)), np.abs(extra.real)])
    width = np.concatenate([np.abs(np.log(np.abs(moving))), np.abs(extra.imag)])
    return np.concatenate([centre, -centre, 2.0 * np.pi - centre]), np.tile(width, 3)


def _spectral_panels(
    a: float, b: float, centre: np.ndarray, width: np.ndarray, n_quad: int
) -> list[tuple[float, float]]:
    """Split ``[a, b]`` until ``n_quad`` Gauss-Legendre nodes resolve every panel.

    The Gauss error on a panel of half-length ``h`` falls like ``rho**(-2 n_quad)`` with
    ``rho = t + sqrt(1 + t**2)`` and ``t`` the distance from the panel to the nearest pole
    divided by ``h``. Panels are halved until ``t >= sinh(20 / n_quad)``, which puts that
    factor at rounding level (or until ``t >= 4`` for very small rules).
    """
    if centre.size == 0:
        return [(a, b)]
    needed = float(np.sinh(min(20.0 / n_quad, np.arcsinh(4.0))))
    pending, panels = [(a, b)], []
    while pending:
        left, right = pending.pop()
        gap = np.maximum(np.maximum(left - centre, centre - right), 0.0)
        half = 0.5 * (right - left)
        middle = left + half
        if needed * half <= float(np.min(np.hypot(gap, width))) or not left < middle < right:
            panels.append((left, right))
        else:
            pending += [(middle, right), (left, middle)]
    return panels


def _filter_nodes(
    roots: np.ndarray,
    filter_type: str | None,
    hp_lambda: float,
    bandpass: tuple[float, float] | None,
    n_quad: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Frequencies and weights that integrate a filtered spectrum over ``[0, pi]``.

    ``roots`` are the eigenvalues of the state transition. Each entry is one panel:
    its Gauss-Legendre nodes ``omega`` and weights that already carry the squared gain of
    the filter, the factor 2 from ``omega -> -omega`` and the ``1 / 2 pi`` of the spectrum.

    Raises
    ------
    ValueError
        For invalid filter settings, an explosive root, or a unit root at a frequency
        that the filter lets through.
    """
    modulus = np.abs(roots)
    if np.any(modulus > 1.0 + UNIT_ROOT_TOL):
        bad = modulus[modulus > 1.0 + UNIT_ROOT_TOL]
        raise ValueError(
            f"State transition matrix G has explosive eigenvalues (|λ| > 1.0: {bad}); "
            "filtered moments do not exist."
        )

    # Integration interval [a, b] and the poles of the squared gain.
    a, b = 0.0, np.pi
    gain_poles = np.zeros(0, dtype=complex)
    if filter_type == "bandpass":
        if bandpass is None:
            raise ValueError("bandpass parameter required for bandpass filter")
        low, high = float(bandpass[0]), float(bandpass[1])
        if low <= 0 or high <= low:
            raise ValueError(f"bandpass requires 0 < low < high, got low={low}, high={high}")
        if high <= 2.0:
            raise ValueError(
                f"bandpass keeps cycles of {low} to {high} periods, but the shortest cycle in "
                "data observed once per period lasts 2 periods; high must exceed 2"
            )
        a, b = 2.0 * np.pi / high, min(2.0 * np.pi / low, np.pi)
    else:
        if not np.isfinite(hp_lambda) or hp_lambda <= 0:
            raise ValueError(f"hp_lambda must be positive and finite, got {hp_lambda}")
        gain_poles = np.arccos(1.0 + 0.5j * np.array([1.0, -1.0]) / np.sqrt(float(hp_lambda)))

    # A pole on the unit circle has no finite integral unless the filter removes it: the
    # squared HP gain has a zero of order eight at frequency zero.
    removed = (
        np.abs(roots - 1.0) <= 1e-6 if filter_type == "hp" else np.zeros(roots.shape, dtype=bool)
    )
    frequency = np.abs(np.angle(roots))
    passed = (modulus >= 1.0 - UNIT_ROOT_TOL) & ~removed & (frequency >= a) & (frequency <= b)
    if np.any(passed):
        raise ValueError(
            "State transition matrix G has a unit root at a frequency that the filter lets "
            f"through (|λ| = {modulus[passed]}, frequency = {frequency[passed]} radians); the "
            "variance of the filtered variables is infinite."
        )

    x_nodes, w_weights = np.polynomial.legendre.leggauss(n_quad)
    centre, width = _spectral_poles(roots[~removed], gain_poles)
    out = []
    for left, right in _spectral_panels(a, b, centre, width, n_quad):
        half = 0.5 * (right - left)
        omega = left + half * (x_nodes + 1.0)
        weights = half * w_weights / np.pi
        if filter_type == "hp":
            # 4 lambda (1 - cos w)^2, written without cancellation near w = 0. The ratio
            # below is the HP cycle's real transfer function; the spectrum of the
            # filtered series carries its square.
            term = 16.0 * float(hp_lambda) * np.sin(0.5 * omega) ** 4
            weights = weights * (term / (1.0 + term)) ** 2
        out.append((omega, weights))
    return out


def filtered_variance_contributions(
    G: np.ndarray,
    N: np.ndarray,
    M_x: np.ndarray,
    M_u: np.ndarray,
    impulses: np.ndarray,
    *,
    filter_type: str,
    hp_lambda: float = 1600.0,
    bandpass: tuple[float, float] | None = None,
    n_quad: int = 128,
) -> np.ndarray:
    """Variance of each filtered variable due to each orthogonal shock.

    Entry ``(i, j)`` is ``2 * int |H(w)|^2 |h_i(w) q_j|^2 / (2 pi) dw`` over
    ``[0, pi]``, with ``h(w) = M_x (e^{iw} I - G)^{-1} N + M_u`` and ``q_j`` the
    ``j``-th column of ``impulses`` (standard deviations, or the lower Cholesky
    factor of a correlated covariance). The row sums are the diagonal of
    :func:`spectral_moments`' ``Gamma_0``, integrated on the same panels. This is the
    variance decomposition Dynare reports for filtered theoretical moments.
    """
    G = np.asarray(G, dtype=float)
    loadings = np.asarray(M_u, dtype=float) @ impulses
    n_x = G.shape[0]
    roots = scipy.linalg.eigvals(G) if n_x > 0 else np.zeros(0, dtype=complex)
    nodes = _filter_nodes(roots, filter_type, hp_lambda, bandpass, int(n_quad))
    if n_x == 0:
        return float(sum(np.sum(weights) for _, weights in nodes)) * loadings ** 2
    driven = np.asarray(N, dtype=float) @ impulses
    d = _spectral_units(G, driven)
    G_b = G * d / d[:, None]
    driven = driven / d[:, None]
    M_b = np.asarray(M_x, dtype=float) * d
    identity = np.eye(n_x)
    out = np.zeros(loadings.shape)
    for omega, weights in nodes:
        z = np.exp(1j * omega)
        X = np.linalg.solve(
            z[:, None, None] * identity - G_b, np.broadcast_to(driven, (omega.size, *driven.shape)),
        )
        out += np.einsum("j,jab->ab", weights, np.abs(M_b @ X + loadings) ** 2)
    return out


def spectral_moments(
    G: np.ndarray,
    N: np.ndarray,
    M_x: np.ndarray,
    M_u: np.ndarray,
    sigma_u: np.ndarray,
    lags: int = 5,
    *,
    filter_type: str | None = None,
    hp_lambda: float = 1600.0,
    bandpass: tuple[float, float] | None = None,
    n_quad: int = 128,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Theoretical moments of HP- or bandpass-filtered variables, by spectral integration.

    Integrates the power spectral density matrix::

        S_y(omega) = (1 / 2*pi) H_y(omega) Sigma_u H_y(omega)^H

    over [0, pi] for the HP filter, or [omega_L, omega_H] for the ideal bandpass::

        Gamma_k = 2 * int |H(omega)|^2 Re[S_y(omega) e^{i omega k}] d omega

    A root of modulus r close to one produces a spectral peak of width about 1 - r at the
    root's frequency. The interval is split into panels that narrow towards every such
    peak, and each panel gets its own Gauss-Legendre rule, so the integral is accurate
    for persistent cycles too. Without a filter the moments come from the Lyapunov
    equation (:func:`first_order_moments`).

    Parameters
    ----------
    G : np.ndarray, shape (n_x, n_x)
        State transition companion matrix.
    N : np.ndarray, shape (n_x, n_u)
        Shock impact matrix on states.
    M_x : np.ndarray, shape (n_v, n_x)
        Observation loading on predetermined states.
    M_u : np.ndarray, shape (n_v, n_u)
        Observation loading on contemporaneous innovations.
    sigma_u : np.ndarray, shape (n_u, n_u)
        Innovation covariance matrix.
    lags : int, default 5
        Number of autocovariance lags to compute.
    filter_type : {"hp", "bandpass"} or None, optional
        Filter specification. If None (and ``bandpass`` is None), computes unfiltered moments.
    hp_lambda : float, default 1600.0
        Smoothing parameter lambda for HP filter.
    bandpass : tuple of (float, float), optional
        Periodicity bounds (low, high) for the ideal bandpass filter.
    n_quad : int, default 128
        Number of Gauss-Legendre nodes per panel. The number of panels adapts to it.

    Returns
    -------
    sigma_x : np.ndarray, shape (n_x, n_x)
        Filtered or unfiltered state covariance matrix.
    gamma_0 : np.ndarray, shape (n_v, n_v)
        Contemporaneous covariance matrix.
    gammas : list of np.ndarray, length `lags`
        Autocovariance matrices Gamma_k = cov(v_t, v_{t-k}) for k=1..lags.

    Raises
    ------
    ValueError
        When the requested moments do not exist: an explosive root, any unit root without
        a filter, or a unit root at a frequency the filter lets through. The two-sided HP
        filter removes unit roots at frequency zero, and a bandpass filter excludes roots
        outside its band.
    """
    G = np.asarray(G, dtype=float)
    N = np.asarray(N, dtype=float)
    M_x = np.asarray(M_x, dtype=float)
    M_u = np.asarray(M_u, dtype=float)
    sigma_u = np.asarray(sigma_u, dtype=float)
    lags = int(lags)
    n_quad = int(n_quad)
    if n_quad < 1:
        raise ValueError(f"n_quad must be a positive integer, got {n_quad}")
    if filter_type not in (None, "hp", "bandpass"):
        raise ValueError(f"filter_type must be None, 'hp' or 'bandpass', got {filter_type!r}")
    if filter_type is None and bandpass is not None:
        filter_type = "bandpass"

    n_x = G.shape[0]
    n_v = M_x.shape[0]
    roots = scipy.linalg.eigvals(G) if n_x > 0 else np.zeros(0, dtype=complex)
    g_eigs = np.abs(roots)
    if filter_type is None:
        if np.any(g_eigs >= 1.0 - UNIT_ROOT_TOL):
            bad = g_eigs[g_eigs >= 1.0 - UNIT_ROOT_TOL]
            raise ValueError(
                f"State transition matrix G has non-stationary eigenvalues (|λ| >= 1.0: {bad}); "
                "unconditional stationary moments do not exist."
            )
        return first_order_moments(G, N, M_x, M_u, sigma_u, lags)
    nodes = _filter_nodes(roots, filter_type, hp_lambda, bandpass, n_quad)

    d = _spectral_units(G, N @ np.diag(np.sqrt(np.maximum(np.diag(sigma_u), 0.0))))
    G_b = G * d / d[:, None]
    N_b = N / d[:, None]
    M_b = M_x * d
    root = _covariance_root(sigma_u)
    identity = np.eye(n_x)
    k_vals = np.arange(lags + 1)
    sigma_x = np.zeros((n_x, n_x))
    Gamma = np.zeros((lags + 1, n_v, n_v))
    for omega, weights in nodes:
        # Resolvent (e^{i omega} I - G) X = N at every node of the panel.
        z = np.exp(1j * omega)
        X = np.linalg.solve(z[:, None, None] * identity - G_b, np.broadcast_to(N_b, (n_quad, *N_b.shape)))
        # Products of one factor with itself: what cancels in a variable leaves no covariance
        # that its variance does not allow.
        H, X = (M_b @ X + M_u) @ root, X @ root
        sigma_x += np.einsum("j,jab->ab", weights, (X @ X.conj().transpose(0, 2, 1)).real)
        spectrum = H @ H.conj().transpose(0, 2, 1)
        phase = weights[:, None] * np.exp(1j * np.outer(omega, k_vals))
        Gamma += np.einsum("jk,jab->kab", phase, spectrum).real

    def nearest_psd(mat: np.ndarray) -> np.ndarray:
        """Symmetrise and remove the negative eigenvalues that rounding can leave.

        The eigenvalues are those of the correlation matrix, so a variable in large units
        cannot swamp the variance of one in small units.
        """
        mat = 0.5 * (mat + mat.T)
        if mat.size == 0:
            return mat
        sd = np.sqrt(np.maximum(np.diag(mat), 0.0))
        unit = np.where(sd > 0.0, sd, 1.0)
        w, v = np.linalg.eigh(mat / unit / unit[:, None])
        if np.any(w < 0):
            mat = (v * np.maximum(w, 0.0)) @ v.T * sd * sd[:, None]     # zero where nothing moves
            mat = 0.5 * (mat + mat.T)
        return mat

    sigma_x = nearest_psd(sigma_x) * d * d[:, None]
    gamma_0 = nearest_psd(Gamma[0])
    return sigma_x, gamma_0, [Gamma[k] for k in range(1, lags + 1)]


def one_sided_hp_filter(
    y: np.ndarray | pd.Series | pd.DataFrame,
    lamb: float = 1600.0,
) -> tuple[np.ndarray | pd.Series | pd.DataFrame, np.ndarray | pd.Series | pd.DataFrame]:
    """One-sided Hodrick-Prescott filter via recursive forward Kalman filter.

    Implements the causal state-space filter of Stock & Watson (1999, p. 301)
    and Hamilton (1994, Ch. 13), matching Dynare's one_sided_hp_filter:
        Delta^2 tau_t = eta_t,   y_t = tau_t + epsilon_t,   sigma_eps^2 / sigma_eta^2 = lambda

    Parameters
    ----------
    y : array-like, Series, or DataFrame
        Time series data of shape (T,) or (T, n). T must be >= 4.
    lamb : float, default 1600.0
        Smoothing parameter lambda (e.g. 1600 for quarterly data).

    Returns
    -------
    cycle, trend : tuple matching input container type
        Extracted cyclical component (y - trend) and trend component.
    """
    if lamb <= 0:
        raise ValueError(f"one_sided_hp_filter parameter lambda must be positive, got {lamb}")

    is_series = isinstance(y, pd.Series)
    is_df = isinstance(y, pd.DataFrame)
    orig = y

    arr = np.asarray(y, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    T, n_vars = arr.shape

    if T < 4:
        raise ValueError(f"one_sided_hp_filter requires at least 4 observations, got {T}")

    q = 1.0 / float(lamb)
    F = np.array([[2.0, -1.0], [1.0, 0.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[q, 0.0], [0.0, 0.0]])
    R = 1.0

    ytrend = np.empty((T, n_vars), dtype=float)

    for k in range(n_vars):
        yk = arr[:, k]
        # Backwards linear extrapolation initialization matching Dynare
        x = np.array([2.0 * yk[0] - yk[1], 3.0 * yk[0] - 2.0 * yk[1]])
        P = np.eye(2) * 1e5

        for j in range(T):
            obs = yk[j]
            S = (H @ P @ H.T)[0, 0] + R
            K = (F @ P @ H.T) / S
            v = obs - (H @ x)[0]
            x = F @ x + (K * v).flatten()
            Temp = F - K @ H
            P = Temp @ P @ Temp.T + Q + K * R @ K.T
            ytrend[j, k] = x[1]  # Second state element is tau_{t|t}

    ycycle = arr - ytrend

    if is_series:
        assert isinstance(orig, pd.Series)
        c_out = pd.Series(ycycle[:, 0], index=orig.index, name=orig.name)
        t_out = pd.Series(ytrend[:, 0], index=orig.index, name=orig.name)
        return c_out, t_out
    elif is_df:
        assert isinstance(orig, pd.DataFrame)
        c_out = pd.DataFrame(ycycle, index=orig.index, columns=orig.columns)
        t_out = pd.DataFrame(ytrend, index=orig.index, columns=orig.columns)
        return c_out, t_out
    else:
        if orig.ndim == 1:
            return ycycle[:, 0], ytrend[:, 0]
        return ycycle, ytrend


def filter_label(
    hp_filter: float | None = None,
    bandpass_filter: Sequence[float] | None = None,
    one_sided_hp_filter: bool | float | None = None,
) -> str | None:
    """Dynare's table subtitle for the requested filter, ``None`` without one."""
    if hp_filter is not None:
        return f"HP filter, lambda = {float(hp_filter):g}"
    if bandpass_filter is not None:
        low, high = bandpass_filter
        return f"Bandpass filter, ({float(low):g} {float(high):g})"
    if one_sided_hp_filter is not None and one_sided_hp_filter is not False:
        lamb = 1600.0 if one_sided_hp_filter is True else float(one_sided_hp_filter)
        return f"One-sided HP filter, lambda = {lamb:g}"
    return None


def check_moment_options(
    hp_filter: float | None,
    bandpass_filter: Sequence[float] | None,
    one_sided_hp_filter: bool | float | None,
    periods: int,
    simul_replic: int,
) -> bool:
    """Validate ``stoch_simul``'s filter and replication options.

    Returns True when a filter is requested. The rules are the same at every
    approximation order.
    """
    one_sided = one_sided_hp_filter is not None and one_sided_hp_filter is not False
    if periods == 0 and one_sided:
        raise ValueError(
            "disp_th_moments:: theoretical moments incompatible with one-sided HP filter. "
            "Use simulated moments instead."
        )
    if simul_replic < 0:
        raise ValueError(f"simul_replic must be non-negative, got {simul_replic}")
    if simul_replic > 0 and periods <= 0:
        raise ValueError(f"simul_replic > 0 requires periods > 0, got periods={periods}")
    if (hp_filter is not None) + (bandpass_filter is not None) + one_sided > 1:
        raise ValueError(
            "Only one filter can be specified among hp_filter, one_sided_hp_filter, and bandpass_filter."
        )
    if hp_filter is not None and hp_filter <= 0:
        raise ValueError(f"hp_filter parameter lambda must be positive, got {hp_filter}")
    if bandpass_filter is not None:
        bp = tuple(bandpass_filter)
        if len(bp) != 2 or bp[0] <= 0 or bp[1] <= bp[0]:
            raise ValueError(f"bandpass_filter requires 0 < low < high, got {bandpass_filter}")
    return hp_filter is not None or bandpass_filter is not None or one_sided


def _filter_sample(
    df: pd.DataFrame,
    hp_filter: float | None,
    bandpass_filter: Sequence[float] | None,
    one_sided: bool | float | None,
) -> pd.DataFrame:
    """Apply the requested trajectory filter to every column of a sample."""
    if one_sided is not None and one_sided is not False:
        cycle, _ = one_sided_hp_filter(df, lamb=1600.0 if one_sided is True else float(one_sided))
        assert isinstance(cycle, pd.DataFrame)
        return cycle
    if hp_filter is not None:
        from puremacro.data import hp_filter as two_sided_hp

        return pd.DataFrame(
            {col: two_sided_hp(df[col], lamb=float(hp_filter))[0].to_numpy() for col in df.columns},
            index=df.index,
        )
    if bandpass_filter is not None:
        from puremacro.cycles import baxter_king_filter

        low, high = bandpass_filter
        return pd.DataFrame(
            {col: baxter_king_filter(df[col], low=float(low), high=float(high)).cycle for col in df.columns},
            index=df.index,
        )
    return df


def simulated_moments(
    draw: Callable[[Any], pd.DataFrame],
    names: Sequence[str],
    levels: np.ndarray,
    *,
    seed: int,
    simul_replic: int = 0,
    hp_filter: float | None = None,
    bandpass_filter: Sequence[float] | None = None,
    one_sided_hp_filter: bool | float | None = None,
    noise: Callable[[np.ndarray], np.ndarray | None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample moments and correlations of simulated deviations, filtered if asked.

    ``draw(seed)`` returns one simulated sample in deviations from the steady
    state, one column per name. ``levels`` is added to the reported means,
    unless a filter is applied: the filtered series has mean zero. With
    ``simul_replic > 0`` the moments are averages over that many independent
    samples drawn from one generator, with Monte Carlo standard errors.

    ``noise`` returns, for the standard deviations of the sample, those up to which each
    variable is constant. Its correlations, skewness and kurtosis are then NaN.
    """
    names = list(names)
    label = filter_label(hp_filter, bandpass_filter, one_sided_hp_filter)
    shift = np.zeros(len(names)) if label else np.asarray(levels, dtype=float)

    def sample(source: Any) -> pd.DataFrame:
        return _filter_sample(draw(source)[names], hp_filter, bandpass_filter, one_sided_hp_filter)

    def finished(moments: pd.DataFrame, corr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        sd = moments["Std.Dev."].to_numpy()
        limit = None if noise is None else noise(sd)
        if limit is not None and np.any(sd <= limit):
            constant = sd <= limit
            moments.loc[constant, ["Skewness", "Kurtosis"]] = np.nan
            corr = corr.mask((constant[:, None] | constant) & ~np.eye(len(names), dtype=bool))
        return moments, corr

    if simul_replic == 0:
        sim_df = sample(seed)
        moments = pd.DataFrame(
            {
                "Mean": sim_df.mean(axis=0, skipna=True) + shift,
                "Std.Dev.": sim_df.std(axis=0, skipna=True),
                "Variance": sim_df.var(axis=0, skipna=True),
                "Skewness": sim_df.skew(axis=0, skipna=True),
                "Kurtosis": sim_df.kurtosis(axis=0, skipna=True),
            },
            index=names,
        )
        if label:
            moments.attrs["filter"] = label
        return finished(moments, sim_df.corr())

    from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew

    M = int(simul_replic)
    master_rng = np.random.default_rng(seed)
    reps: dict[str, list[np.ndarray]] = {
        k: [] for k in ("mean", "std", "var", "skew", "kurt", "corr")
    }
    for _ in range(M):
        rep_df = sample(master_rng)
        rep = rep_df.to_numpy()
        reps["mean"].append(np.nanmean(rep, axis=0) + shift)
        reps["std"].append(np.nanstd(rep, axis=0, ddof=1))
        reps["var"].append(np.nanvar(rep, axis=0, ddof=1))
        reps["skew"].append(np.asarray(sp_skew(rep, axis=0, nan_policy="omit"), dtype=float))
        reps["kurt"].append(np.asarray(sp_kurtosis(rep, axis=0, nan_policy="omit"), dtype=float))
        reps["corr"].append(rep_df.corr().to_numpy())

    def stderr(key: str) -> pd.Series:
        return pd.Series(np.std(np.array(reps[key]), axis=0, ddof=1) / np.sqrt(M), index=names)

    moments = pd.DataFrame(
        {
            "Mean": np.mean(reps["mean"], axis=0),
            "Std.Dev.": np.mean(reps["std"], axis=0),
            "Variance": np.mean(reps["var"], axis=0),
            "Skewness": np.mean(reps["skew"], axis=0),
            "Kurtosis": np.mean(reps["kurt"], axis=0),
            "MC Std.Err.": stderr("mean").to_numpy(),
        },
        index=names,
    )
    moments.attrs["simul_replic"] = M
    moments.attrs["mc_se_mean"] = stderr("mean")
    moments.attrs["mc_se_var"] = stderr("var")
    moments.attrs["mc_se_std"] = stderr("std")
    if label:
        moments.attrs["filter"] = label

    avg_corr = np.nanmean(np.stack(reps["corr"], axis=0), axis=0)
    np.fill_diagonal(avg_corr, 1.0)
    return finished(moments, pd.DataFrame(np.clip(avg_corr, -1.0, 1.0), index=names, columns=names))


def compute_autocorr_matrices(
    gamma_0: np.ndarray,
    gammas: Sequence[np.ndarray],
    variable_names: Sequence[str],
    noise_sd: np.ndarray | None = None,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Compute contemporaneous correlation matrix R(0) and autocorrelation matrices R(k).

    Parameters
    ----------
    gamma_0 : np.ndarray, shape (N, N)
        Contemporaneous covariance matrix.
    gammas : Sequence of np.ndarray, each shape (N, N)
        Autocovariance matrices for lags 1..n.
    variable_names : Sequence of str
        Endogenous variable names for DataFrame indexing.
    noise_sd : np.ndarray, optional
        For each variable, the standard deviation up to which it counts as constant. Its
        correlations are then NaN. By default two variables count as such when the product of
        their standard deviations is at most 1e-14, which depends on their units.

    Returns
    -------
    df_corr : pd.DataFrame, shape (N, N)
        Contemporaneous correlation matrix R(0) with 1.0 diagonal and bounds [-1, 1].
    autocorr_matrices : list of pd.DataFrame, each shape (N, N)
        Cross-variable autocorrelation matrices R(k) = D^{-1/2} Gamma_k D^{-1/2}.
    """
    vars_list = list(variable_names)
    variances = np.diag(gamma_0)
    stds = np.sqrt(np.maximum(variances, 0.0))
    std_outer = np.outer(stds, stds)

    with np.errstate(divide="ignore", invalid="ignore"):
        if noise_sd is None:
            defined = std_outer > 1e-14
        else:
            moves = stds > noise_sd
            defined = np.outer(moves, moves)
        inv_outer = np.where(defined, 1.0 / std_outer, np.nan)

    corr_mat = gamma_0 * inv_outer
    corr_mat = 0.5 * (corr_mat + corr_mat.T)
    np.fill_diagonal(corr_mat, np.where(np.isnan(variances), np.nan, 1.0))
    corr_mat = np.clip(corr_mat, -1.0, 1.0)
    df_corr = pd.DataFrame(corr_mat, index=vars_list, columns=vars_list)

    autocorr_mats: list[pd.DataFrame] = []
    for gamma_k in gammas:
        R_k = np.clip(gamma_k * inv_outer, -1.0, 1.0)
        autocorr_mats.append(pd.DataFrame(R_k, index=vars_list, columns=vars_list))

    return df_corr, autocorr_mats


def _is_asymptotic(h) -> bool:
    if h is None:
        return True
    if isinstance(h, str):
        return h.lower() in ("inf", "infinity", "none")
    return bool(isinstance(h, (float, np.floating)) and np.isinf(h))


def _validate_horizon(h) -> int:
    """Return ``h`` as a positive integer, or raise a named ``ValueError``.

    Only finite horizons reach here; ``None`` / ``inf`` / ``"Infinity"`` are
    filtered out by :func:`_is_asymptotic` first.
    """
    if isinstance(h, (bool, np.bool_)):
        raise ValueError(
            f"conditional_fevd: horizon must be a positive integer or None "
            f"(asymptotic), got {h!r}."
        )
    if isinstance(h, (int, np.integer)):
        h_int = int(h)
    elif isinstance(h, (float, np.floating)):
        if not float(h).is_integer():
            raise ValueError(
                f"conditional_fevd: horizon {h!r} is not an integer number of "
                "periods. Forecast horizons are whole periods; pass "
                f"{int(h)} or {int(h) + 1} explicitly rather than relying on "
                "truncation."
            )
        h_int = int(h)
    else:
        raise TypeError(
            f"conditional_fevd: horizon must be an int, a float with an "
            f"integral value, or None/inf for the asymptotic decomposition; "
            f"got {type(h).__name__} ({h!r})."
        )
    if h_int < 1:
        raise ValueError(
            f"conditional_fevd: horizon must be >= 1, got {h_int}. The "
            "h-step-ahead forecast error is only defined for h >= 1; there is "
            "no forecast error to decompose at h <= 0."
        )
    return h_int


def _shock_variances(sigmas: np.ndarray, shocks: Sequence[str]) -> np.ndarray:
    """Per-shock innovation variances from ``sigmas``.

    ``sigmas`` may be the vector of innovation standard deviations or the full
    ``(n_u, n_u)`` innovation covariance matrix. A covariance matrix with
    non-negligible off-diagonal entries is **refused**: an orthogonal variance
    decomposition of correlated innovations is not defined without an
    orthogonalisation convention, and silently dropping the correlation would
    decompose a total that differs from the model's own variance.
    """
    sig = np.asarray(sigmas, dtype=float)
    if sig.ndim == 1:
        return sig ** 2
    if sig.ndim != 2 or sig.shape[0] != sig.shape[1]:
        raise ValueError(
            "conditional_fevd: `sigmas` must be a vector of innovation "
            f"standard deviations or a square covariance matrix, got shape {sig.shape}."
        )
    diag = np.diag(sig)
    off = np.abs(sig - np.diag(diag))
    tol = 1e-12 * max(float(np.max(np.abs(diag))), 1.0)
    if float(np.max(off)) > tol:
        i, j = np.unravel_index(int(np.argmax(off)), off.shape)
        names = list(shocks)
        ni = names[i] if i < len(names) else str(i)
        nj = names[j] if j < len(names) else str(j)
        denom = np.sqrt(max(diag[i], 0.0) * max(diag[j], 0.0))
        rho = float(sig[i, j] / denom) if denom > 0.0 else float("nan")
        raise ValueError(
            "conditional_fevd: the declared innovation covariance is not "
            f"diagonal (corr({ni}, {nj}) = {rho:.6g}). A forecast-error "
            "variance decomposition attributes variance to one shock at a "
            "time, which is only defined for uncorrelated innovations; "
            "dropping the off-diagonal would decompose a total that differs "
            "from the model's own variance. Re-specify the shocks as "
            "orthogonal, pass orthogonalization='cholesky' to compute_fevd() or "
            "fevd_result() for the Cholesky shares in declaration order that "
            "model.fevd() reports, or pass explicit standard deviations via "
            "`sigma=` to decompose the diagonal part deliberately."
        )
    return np.clip(diag, 0.0, None)


def _ordered_impulses(cov: np.ndarray) -> np.ndarray:
    """Cholesky impacts in declaration order, including inactive shock columns."""
    from .build import ModelError

    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)
    variance = np.diag(cov)
    if np.any(variance < 0) or not np.isfinite(cov).all():
        raise ModelError("Shock covariance needs finite entries and nonnegative variances.")
    if np.array_equal(cov, np.diag(variance)):
        return np.diag(np.sqrt(variance))
    active = variance > 0
    if np.any(cov[~active]):
        raise ModelError("A zero-variance shock cannot have nonzero covariances.")
    ix = np.ix_(active, active)
    block = cov[ix]
    try:
        lower = np.linalg.cholesky(block)
    except np.linalg.LinAlgError:
        # Dynare retries on the active block for perfectly correlated shocks.
        try:
            lower = np.linalg.cholesky(block + 1e-14 * np.eye(len(block)))
        except np.linalg.LinAlgError as exc:
            raise ModelError("Shock covariance must be positive semidefinite.") from exc
        warnings.warn(
            "Singular shock covariance. Cholesky decomposition used a 1e-14 "
            "diagonal adjustment for active shocks.",
            RuntimeWarning, stacklevel=3,
        )
    impulses = np.zeros_like(cov)
    impulses[ix] = lower
    return impulses


def _dynamic_equations(model: Any) -> tuple[list[np.ndarray], np.ndarray] | None:
    """Coefficients of the variables, in the order of ``model.variables``, and of the shocks.

    The matrices of the variables are those of next, this and last period, or ``[A, B]`` of
    ``A z_{t+1} = B z_t`` for a model in Klein's timing. ``None`` for a solution that does not
    carry the equations it solves.
    """
    dynamic: list[Any] = [getattr(model, name, None) for name in ("_A_plus", "_A_0", "_A_minus")]
    impact = getattr(model, "_B_u", None)
    if impact is None or any(block is None for block in dynamic):
        if getattr(model, "timing", None) != "klein" or getattr(model, "C", None) is None:
            return None
        names = [*model.states, *model.controls]
        columns = [names.index(v) for v in model.variables]
        dynamic = [np.asarray(block)[:, columns] for block in (model.A, model.B)]
        impact = model.C
    return [np.asarray(block, dtype=float) for block in dynamic], np.asarray(impact, dtype=float)


def _dependence(size: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The equation matched to each variable, and the variables on which it depends.

    ``size`` holds the largest coefficient of each variable per equation. A variable depends on
    every variable in the equation matched to it, and on what those depend on. ``None`` if
    the variables cannot be matched to different equations.
    """
    used = size > 0.0
    equation_of = scipy.sparse.csgraph.maximum_bipartite_matching(
        scipy.sparse.csr_matrix(used), perm_type="row")
    if np.any(equation_of < 0):
        return None
    depends = used[equation_of]
    while True:
        further = (depends.astype(float) @ depends.astype(float)) > 0.0
        if np.array_equal(further, depends):
            return equation_of, depends
        depends = further


def _solved_alone(model: Any, dynamic: list[np.ndarray], rows: np.ndarray, inside: np.ndarray) -> bool:
    """Whether the equations ``rows`` have one stable solution for the variables ``inside``.

    These equations contain no other variable. If they leave their variables open, the stable
    solution of the model can still determine them, through an explosive root in another
    equation: inflation in the fiscal theory of the price level moves with taxes, although
    neither taxes nor debt enter the equations of inflation and the interest rate.
    """
    now = np.flatnonzero(inside)
    lagged = np.flatnonzero([model.variables[j] in model.states for j in now])
    if len(dynamic) == 2:
        lead, current = (block[np.ix_(rows, now)] for block in dynamic)
    else:
        n, k = now.size, lagged.size
        a_lead, a_now, a_lag = (block[np.ix_(rows, now)] for block in dynamic)
        lead, current = np.zeros((n + k, n + k)), np.zeros((n + k, n + k))
        lead[:n, k:], current[:n, k:], current[:n, :k] = a_lead, -a_now, -a_lag[:, lagged]
        lead[n:, :k] = np.eye(k)
        current[n:, k:] = np.eye(n)[lagged]
    r, c = _equilibrate(np.abs(lead) + np.abs(current))
    top, bottom = scipy.linalg.eigvals(
        r[:, None] * current * c, r[:, None] * lead * c, homogeneous_eigvals=True)
    limit = getattr(getattr(model, "solution", None), "div", 1.0 + 1e-8)
    return int(np.sum(np.abs(top) < limit * np.abs(bottom))) == lagged.size


def _moving(model: Any, cov: np.ndarray, curvature: Sequence[np.ndarray] = ()) -> np.ndarray:
    """Whether each variable of ``model`` can move when the shocks have the covariance ``cov``.

    A variable that no active shock reaches through the equations is constant. Its solved
    rule has rounding error in place of the zeros, and nothing in the numbers tells that error
    from a small response. The zeros of the equations are exact, so they are read instead,
    whatever the units of variables and shocks.

    ``curvature`` holds, for a rule of second or third order, the positions of the nonzero
    second and third derivatives: an equation in each row, followed by the arguments in the
    order (next, this and last period, shocks). A product moves only if all its factors do. Every
    variable counts as moving if the equations are not known.
    """
    active = np.diag(np.asarray(cov, dtype=float)) > 0.0
    everything = np.ones(len(model.variables), dtype=bool)
    equations = _dynamic_equations(model)
    if equations is None or active.size == 0:
        return everything
    dynamic, impact = equations
    links = _dependence(np.max(np.abs(dynamic), axis=0))
    if links is None:
        return everything
    equation_of, depends = links

    def reached(hit: np.ndarray) -> np.ndarray:
        """Variables moved by what enters the equations ``hit``."""
        moves = np.any(depends & hit[equation_of], axis=1)
        constant = np.zeros_like(moves)
        for group in (~moves, *np.unique(depends[~moves], axis=0)):
            if not constant[group].all() and _solved_alone(model, dynamic, equation_of[group], group):
                constant |= group
        return ~constant

    hit = np.any(impact[:, active] != 0.0, axis=1)
    moves = [reached(hit)]
    if curvature:
        def arguments(order: int) -> np.ndarray:
            return np.concatenate([np.tile(moves[order], 3), active])

        rows, one, other = curvature[0].T
        first = arguments(0)
        hit[rows[first[one] & first[other]]] = True
        moves.append(reached(hit))
        if len(curvature) == 2:
            second = arguments(1)
            hit[rows[(first[one] & second[other]) | (second[one] & first[other])]] = True
            rows, *arguments_3 = curvature[1].T
            hit[rows[np.all([first[argument] for argument in arguments_3], axis=0)]] = True
            moves.append(reached(hit))
    return moves[-1]


def _hold_still(moves: np.ndarray, gammas: Sequence[np.ndarray]) -> None:
    """Remove the rounding error from the covariances of variables that do not move, in place."""
    for gamma in gammas:
        gamma[~moves] *= 0.0                    # NaN stays: no unconditional distribution
        gamma[:, ~moves] *= 0.0


def _first_order_noise(
    model: Any, cov: np.ndarray, sd: np.ndarray, moves: np.ndarray,
) -> np.ndarray | None:
    """Standard deviations up to which the variables of a linear model are constant.

    ``sd`` holds the computed ones, of the unfiltered, filtered or simulated variables, and
    ``moves`` tells which variables a shock reaches (:func:`_moving`), both in the order of
    ``model.variables``. ``None`` for a model without a solution of its own equations.
    """
    solution = getattr(model, "solution", None)
    if solution is None:
        return None
    rows = [*model.states, *model.controls]
    order = [list(model.variables).index(v) for v in rows]
    rule = np.vstack([solution.G, solution.F]), np.vstack([solution.N, solution.L])
    size = np.where(moves, sd, 0.0)[order]
    levels = np.array([1.0 if model.units.get(v) == "log" else float(model.steady_state[v]) for v in rows])
    error = _rule_error(
        *rule, size[:len(model.states)], np.sqrt(np.maximum(np.diag(cov), 0.0)), size,
        _model_system(model, rows), levels=levels,
    )
    noise = np.empty(len(rows))
    noise[order] = _noise_sd(*rule, size, cov, error)
    return np.where(moves, noise, np.inf)


def roundoff_variance_floor(
    model: Any, names: Sequence[str], cov: np.ndarray, noise: np.ndarray | None = None,
) -> np.ndarray:
    """Variance per variable below which only roundoff is left.

    A variable that no active shock of ``cov`` can reach through the equations of ``model`` has
    no variance, but entries of its solved rule that are zero up to rounding give it one of
    order 1e-32; its floor is infinite (:func:`_moving`). A response can also cancel out, like
    that of a constant ratio: the floor of the other variables is the variance that the
    numerical error of their rules can produce (:func:`_first_order_noise`). ``noise`` holds
    those standard deviations in the order of ``model.variables``, if the caller has them from
    the moments that it reports next to the decomposition. The floor is zero when no shock is
    active and when ``model`` does not carry its equations.
    """
    cov = np.asarray(cov, dtype=float)
    if _dynamic_equations(model) is None or not np.any(np.diag(cov) > 0.0):
        return np.zeros(len(names))
    if noise is None:
        # A few periods give the scale of a variable, also if it has no unconditional variance.
        moves = _moving(model, cov)
        A, B, C, D = model._dynare_companion()
        root = _covariance_root(cov)
        sd = np.hypot(_early_sizes(A, (B @ root).T, C), np.linalg.norm(D @ root, axis=1))
        noise = _first_order_noise(model, cov, sd, moves)
        if noise is None:
            noise = np.where(moves, 0.0, np.inf)
    order = {v: i for i, v in enumerate(model.variables)}
    return noise[[order[v] for v in names]] ** 2


def conditional_fevd(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    sigmas: np.ndarray,
    horizons: Sequence[int | None],
    variables: Sequence[str],
    shocks: Sequence[str],
    *,
    warn: bool = True,
    asymptotic: np.ndarray | None = None,
    floor: np.ndarray | None = None,
) -> pd.DataFrame:
    """Dynare-style conditional variance decomposition (shares as fractions).

    ``(A, B, C, D)`` describes the reported vector in the timing the caller
    reports it: ``x_{t+1} = A x_t + B u_t`` and ``v_t = C x_t + D u_t``. For
    Dynare timing ``x_t`` is the lagged state ``s_{t-1}`` and ``(C, D)`` are
    ``(ghx, ghu)``; for Klein timing ``x_t`` is the state itself and
    ``(C, D) = ([I; F], [0; L])``. Passing the wrong pair dates the state rows
    one period away from the control rows.

    ``sigmas`` is either the vector of innovation standard deviations or the
    full innovation covariance matrix; a covariance with non-zero off-diagonal
    entries is refused (see :func:`_shock_variances`). ``None`` (or ``inf``, or
    ``"Infinity"``) in ``horizons`` requests the asymptotic (unconditional)
    shares; repeated entries are collapsed to a single row.

    Finite horizons must be integers ``>= 1``. Asymptotic shares require a
    stationary ``A``: a unit or explosive root raises ``ValueError`` rather
    than returning shares built from a divergent Lyapunov "solution".

    ``asymptotic`` replaces the unconditional contributions of the asymptotic
    row, ``(n_variables, n_shocks)``, for callers that decompose a filtered
    variance; the stationarity requirement is then the caller's.

    Rows whose forecast-error variance is zero have no defined shares and are
    reported as ``NaN`` (with a :class:`ZeroVarianceWarning`) rather than
    being padded with a uniform ``1/n_shocks``. The zero test is made per row
    against that row's own largest total across the requested horizons, so a
    well-scaled variable is never erased because some *other* variable in the
    model is large. A variable driven only by zero-variance shocks has no
    variance either, but roundoff in ``A`` and ``C`` leaves it one of order
    1e-32; ``floor`` (:func:`roundoff_variance_floor`, default zero) is the
    variance per row below which that is what is left.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)
    variables = list(variables)
    shocks = list(shocks)
    n_v, n_u = len(variables), len(shocks)
    var_u = _shock_variances(sigmas, shocks)
    if var_u.shape[0] != n_u:
        raise ValueError(
            f"conditional_fevd: got {var_u.shape[0]} innovation variances for "
            f"{n_u} shock names {shocks}."
        )

    # Normalise the requested horizons: validate, and collapse duplicates
    # (repeated asymptotic entries used to produce a non-unique table index).
    labels: list[str | int] = []
    seen: set[str | int] = set()
    for h in horizons:
        label: str | int = "Infinity" if _is_asymptotic(h) else _validate_horizon(h)
        if label in seen:
            continue
        seen.add(label)
        labels.append(label)

    finite: list[int] = [int(h) for h in labels if h != "Infinity"]
    max_h: int = max(finite, default=0)

    if "Infinity" in seen and asymptotic is None and A.shape[0] > 0:
        eigs = np.abs(scipy.linalg.eigvals(A))
        if np.any(eigs >= 1.0 - UNIT_ROOT_TOL):
            bad = eigs[eigs >= 1.0 - UNIT_ROOT_TOL]
            raise ValueError(
                "conditional_fevd: the asymptotic (unconditional) variance "
                "decomposition was requested but the state transition matrix "
                f"has non-stationary eigenvalues (|λ| >= 1.0: {bad}); the "
                "unconditional forecast-error variance is infinite, so "
                "asymptotic variance shares do not exist. Request finite "
                "horizons instead."
            )

    # Psi_0 = D, Psi_k = C A^(k-1) B
    psi: list[np.ndarray] = []
    if max_h > 0:
        psi.append(D)
        a_pow = np.eye(A.shape[0])
        for _ in range(1, max_h):
            psi.append(C @ a_pow @ B)
            a_pow = a_pow @ A

    # Pass 1: forecast-error variance contributions at every requested horizon.
    contributions: list[np.ndarray] = []
    for label in labels:
        v_shocks = np.zeros((n_v, n_u))
        if label == "Infinity" and asymptotic is not None:
            v_shocks = np.asarray(asymptotic, dtype=float)
        elif label == "Infinity":
            for j in range(n_u):
                b_j = B[:, [j]]
                d_j = D[:, [j]]
                var_j = var_u[j]
                if A.shape[0] > 0:
                    past = _state_root(A, b_j, np.array([[var_j]])) @ C.T
                    v_shocks[:, j] = var_j * d_j[:, 0] ** 2 + np.sum(past**2, axis=0)
                else:
                    v_shocks[:, j] = var_j * d_j[:, 0] ** 2
        else:
            for k in range(int(label)):
                v_shocks += (psi[k] ** 2) * var_u
        contributions.append(v_shocks)

    # Pass 2: the zero test is per variable, relative to that variable's own
    # largest forecast-error variance across the requested horizons.
    totals = np.column_stack([v.sum(axis=1) for v in contributions]) if contributions \
        else np.zeros((n_v, 0))
    row_ref = np.max(totals, axis=1) if totals.size else np.zeros(n_v)
    row_defined = row_ref > (0.0 if floor is None else np.asarray(floor, dtype=float))

    rows: list[dict] = []
    undefined: list[tuple[str, object]] = []
    for label, v_shocks in zip(labels, contributions):
        tot = v_shocks.sum(axis=1)
        defined = row_defined & (tot > 1e-14 * row_ref)
        shares = np.full((n_v, n_u), np.nan)
        shares[defined] = v_shocks[defined] / tot[defined, None]
        for i, var in enumerate(variables):
            if not defined[i]:
                undefined.append((var, label))
            row: dict = {"Variable": var, "Horizon": label}
            for j, s in enumerate(shocks):
                row[s] = float(shares[i, j])
            rows.append(row)

    if undefined and warn:
        shown = ", ".join(f"{v}@h={hh}" for v, hh in undefined[:6])
        more = "" if len(undefined) <= 6 else f" (+{len(undefined) - 6} more)"
        warnings.warn(
            f"forecast-error variance is zero for {shown}{more}; the variance "
            "shares of those rows are undefined and reported as NaN.",
            ZeroVarianceWarning,
            stacklevel=3,
        )

    return pd.DataFrame(rows).set_index(["Variable", "Horizon"])
