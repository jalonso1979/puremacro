"""Numerics that do not depend on the unit of account of a dynamic program.

Measuring income in dollars or in millions multiplies consumption and assets by
a constant and utility by a power of it. Two things then break if a solver
ignores the scale: a stopping tolerance fixed in absolute units, and utility
that carries an additive constant much larger than its own variation.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

# Within this distance of log utility the additive constant stays in place:
# c^(1-gamma) is then close to one for any plausible c, so nothing cancels,
# while 1/(1-gamma) alone would dwarf the variation of utility.
_NEAR_LOG = 0.1

# Changes below this multiple of a number's own rounding error are noise.
_ROUNDOFF = 16.0


def crra_net(c: Any, gamma: float, xp: Any = np) -> Any:
    """``(c^(1-gamma) - 1)/(1-gamma)`` net of :func:`crra_constant`, for c > 0.

    Away from log utility this is ``c^(1-gamma)/(1-gamma)``, which keeps the
    relative precision of consumption in any unit of account. Close to log
    utility the constant is part of the result.
    """
    h = 1.0 - float(gamma)
    if h == 0.0:
        return xp.log(c)
    if abs(h) <= _NEAR_LOG:
        return xp.expm1(h * xp.log(c)) / h       # exact in the limit of log utility
    return c**h / h


def crra_constant(gamma: float) -> float:
    """The additive constant that :func:`crra_net` leaves out."""
    g = float(gamma)
    return 0.0 if abs(1.0 - g) <= _NEAR_LOG else -1.0 / (1.0 - g)


def _unit(scale: float) -> float:
    """One while ``scale`` is between 1 and 100, proportional to it outside."""
    return scale if scale < 1.0 else max(1.0, scale / 100.0)


def value_unit(V: Any) -> float:
    """Unit in which to measure changes of a value function over the grid.

    The level of ``V`` is arbitrary, so its dispersion sets the size of the
    differences that rank choices. The interquartile range ignores the few
    states where consumption is near zero and utility explodes.
    """
    v = np.asarray(V, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return 1.0
    low, high = np.percentile(v, [25.0, 75.0])
    for scale in (high - low, np.ptp(v), np.max(np.abs(v))):
        if scale > 0.0:
            return _unit(float(scale))
    return 1.0


def quantity_unit(c: Any) -> float:
    """Unit in which to measure changes of a policy such as consumption."""
    x = np.abs(np.asarray(c, dtype=float))
    x = x[np.isfinite(x)]
    for scale in ((np.median(x), np.max(x)) if x.size else ()):
        if scale > 0.0:
            return _unit(float(scale))
    return 1.0


def settled(new: Any, old: Any, tol: float, unit: Callable[[Any], float], xp: Any = np) -> tuple[float, bool]:
    """Largest absolute change between two iterates, and whether iteration can stop.

    It can stop when every entry moved by at most ``tol * unit(new)``, or by no
    more than its own rounding error. ``tol`` is thus an absolute tolerance for
    a model whose values are of ordinary size (1 to 100), and a relative one for
    a model written in very small or very large units.
    """
    from puremacro import _backend as _bk

    gap = xp.abs(new - old)
    change = float(xp.max(gap))
    if not np.isfinite(change):
        return change, False
    host = _bk.to_numpy(new)
    bound = tol * unit(host)
    if change <= bound:
        return change, True
    eps = float(np.finfo(host.dtype).eps)
    return change, bool(xp.all((gap <= bound) | (gap <= _ROUNDOFF * eps * xp.abs(new))))
