"""Finite-domain inversion of moment tests using declared bounds on variation."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
import sys
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .bounds import _check_provenance, _check_radius, _statistic_bounds
from .bridge import MomentTargets
from .robust import QuadraticMomentCurve, _Reports, _finite_scalar, _model_vector, _settings, _whitener

__all__ = ["BoundedMomentSet", "invert_bounded_moments"]

_Interval = tuple[float, float]
_Parts = tuple[_Interval, ...]


class _Cell(NamedTuple):
    lower: float
    upper: float
    midpoint: float
    lipschitz: float
    radius: float
    statistic: float
    statistic_lower: float
    statistic_upper: float
    accepted: bool | None
    reason: str


def _merge(cells: Iterable[_Cell]) -> _Parts:
    """Only join neighbors that actually share an endpoint."""
    parts: list[_Interval] = []
    for cell in cells:
        if parts and parts[-1][1] == cell.lower:
            parts[-1] = (parts[-1][0], cell.upper)
        else:
            parts.append((cell.lower, cell.upper))
    return tuple(parts)


@dataclass(frozen=True)
class BoundedMomentSet(_Reports):
    """Inner and outer enclosures on a finite, closed parameter domain.

    Conditional on the supplied bounds, every point of inner passes the
    test and every point outside outer in the domain fails it. The outer
    set includes *all* undecided cells. Its components can each hide more
    than one accepted region. Adjacent closed cells share endpoints, where
    an inner inclusion takes precedence over an unresolved neighbor.
    """

    targets: MomentTargets
    domain: _Interval
    parameter_name: str
    alpha: float
    calibration: str
    critical_value: float
    kind: str
    source: str
    xtol: float
    max_evaluations: int
    n_evaluations: int
    _cells: tuple[_Cell, ...] = field(repr=False)
    inner: _Parts = field(init=False)
    outer: _Parts = field(init=False)
    unresolved: _Parts = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "inner", _merge(c for c in self._cells if c.accepted is True))
        object.__setattr__(self, "outer", _merge(c for c in self._cells if c.accepted is not False))
        object.__setattr__(self, "unresolved", _merge(c for c in self._cells if c.accepted is None))

    @property
    def budget_exhausted(self) -> bool:
        return any(c.reason == "budget" for c in self._cells)

    @property
    def resolved(self) -> bool:
        return not self.unresolved

    @property
    def status(self) -> str:
        if self.resolved:
            return "resolved"
        return "partial" if any(c.accepted is not None for c in self._cells) else "unresolved"

    def contains(self, theta: float) -> bool | None:
        """True inside inner, False outside outer, None if undecided."""
        x = _finite_scalar(theta, "theta")
        if not self.domain[0] <= x <= self.domain[1]:
            raise ValueError("theta outside the search domain")
        if any(a <= x <= b for a, b in self.inner):
            return True
        if any(a <= x <= b for a, b in self.outer):
            return None
        return False

    def to_frame(self) -> pd.DataFrame:
        """One row per terminal interval with the midpoint and stopping reason."""
        frame = pd.DataFrame(self._cells, columns=_Cell._fields)
        frame["accepted"] = pd.array(frame.accepted, dtype="boolean")
        return frame.assign(parameter=self.parameter_name, critical_value=self.critical_value,
                            alpha=self.alpha, calibration=self.calibration, kind=self.kind,
                            source=self.source, status=self.status)

    def summary(self) -> pd.DataFrame:
        """Show search effort and unresolved length separately from set geometry."""
        return pd.DataFrame([dict(
            parameter=self.parameter_name, status=self.status, inner=self.inner, outer=self.outer,
            unresolved_length=sum(b-a for a, b in self.unresolved), n_evaluations=self.n_evaluations,
            budget_exhausted=self.budget_exhausted, xtol=self.xtol, alpha=self.alpha,
            calibration=self.calibration, kind=self.kind, source=self.source,
        )])

    def _report_frame(self) -> pd.DataFrame:
        return self.summary()


def _slope(value: float) -> float:
    slope = _finite_scalar(value, "lipschitz")
    if slope < 0 or (slope == 0 and value != 0):
        raise ValueError("lipschitz must be nonnegative and representable")
    return slope


def _total_radius(a: float, b: float, mid: float, slope: float, radius: float) -> float:
    # The rounded midpoint need not be equidistant from both endpoints.
    # Round outward through each operation, even if a product underflows.
    if slope == 0 or a == b:
        return radius
    distance = math.nextafter(max(mid-a, b-mid), math.inf)
    spatial = math.nextafter(slope * distance, math.inf)
    return math.nextafter(spatial + radius, math.inf)


def invert_bounded_moments(
    targets: MomentTargets,
    model: Callable[[float], Any],
    domain: _Interval,
    *,
    lipschitz: float | Callable[[float, float], float],
    source: str,
    radius: float | Callable[[float], float] = 0.,
    kind: str = "sensitivity",
    xtol: float = 1e-6,
    max_evaluations: int = 20_000,
    alpha: float = .05,
    calibration: str = "asymptotic",
    parameter_name: str = "theta",
) -> BoundedMomentSet:
    """Enclose the scalar parameters passing the full moment-restriction test.

    Use one fixed moment-error covariance from targets. In its whitened
    Euclidean norm, the true model must vary by at most L times the parameter
    distance on each [a,b]. Supply L as a constant or lipschitz(a,b). The
    computed model at x may differ from the true one by at most radius or
    radius(x) in the same norm. Record both assumptions in source. Use
    kind="bound" for justified bounds and "sensitivity" for hypothetical ones.

    The search bounds the statistic throughout each cell from its midpoint
    using the triangle inequality. Only ambiguous cells are bisected, breadth
    first, two evaluations at a time. xtol is an absolute cell width, not a
    maximum width of a connected unresolved region. Invalid calculations and
    exhausted work remain in outer. Callback exceptions propagate. The bounds
    and model's floating-point evaluations are caller assumptions. The search
    makes no assertion beyond domain, nor about the number of exact roots.
    """
    if not isinstance(targets, MomentTargets) or not callable(model):
        raise ValueError("provide MomentTargets and a callable model")
    if isinstance(model, QuadraticMomentCurve) and (
            model.labels != targets.labels or model.units != targets.units):
        raise ValueError("curve labels and units must exactly match targets")
    if not isinstance(parameter_name, str) or not parameter_name.strip():
        raise ValueError("parameter_name must be a nonempty string")
    _check_provenance(source, kind)
    alpha = _settings(alpha, calibration)
    if not isinstance(domain, (tuple, list, np.ndarray)) or np.shape(domain) != (2,):
        raise ValueError("domain must be a finite lower/upper pair")
    left, right = (_finite_scalar(d, "domain") for d in domain)
    if left >= right:
        raise ValueError("domain must have strictly increasing endpoints")
    xtol = _finite_scalar(xtol, "xtol")
    if xtol <= 0:
        raise ValueError("xtol must be positive")
    if (isinstance(max_evaluations, bool) or not isinstance(max_evaluations, (int, np.integer))
            or max_evaluations < 1):
        raise ValueError("max_evaluations must be a positive integer")
    max_evaluations = int(max_evaluations)
    if not callable(lipschitz):
        lipschitz = _slope(lipschitz)
    if not callable(radius):
        radius = _check_radius(radius)

    cutoff = float(chi2.isf(alpha, len(targets.labels)))
    try:
        W = _whitener(targets.covariance)
    except np.linalg.LinAlgError:
        W = None

    pending: deque[_Cell] = deque()
    leaves: list[_Cell] = []

    def visit(a: float, b: float) -> None:
        mid = a + (b-a)/2 if math.isfinite(b-a) else a/2 + b/2
        L = _slope(lipschitz(a, b)) if callable(lipschitz) else lipschitz
        eps = _check_radius(radius(mid)) if callable(radius) else radius
        m = _model_vector(targets, model(mid))
        total = _total_radius(a, b, mid, L, eps)
        s = lo = hi = math.nan
        if W is None:
            reason = "unresolved_covariance"
        elif not np.isfinite(m).all():
            reason = "nonfinite_moments"
        else:
            reason = "unresolved_numeric_range"
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                error = targets.values - m
                z = W @ error
                s = float(z @ z)
            underflow = s < sys.float_info.min and (s != 0 or np.any(error != 0))
            if math.isfinite(s) and math.isfinite(total) and not underflow and 0 < cutoff < math.inf:
                lo, hi = _statistic_bounds(s, total)
        accepted = None
        if math.isfinite(hi):
            if hi <= cutoff or lo > cutoff:
                accepted = hi <= cutoff
                reason = "accepted" if accepted else "rejected"
            elif b-a <= xtol:
                reason = "xtol"
            elif not a < mid < b:
                reason = "precision"
            elif L == 0 and not callable(radius):
                reason = "error_floor"
            else:
                reason = "budget"  # replaced by both children if budget permits
        cell = _Cell(a, b, mid, L, eps, s, lo, hi, accepted, reason)
        (pending if reason == "budget" else leaves).append(cell)

    visit(left, right)
    evaluations = 1
    while pending and evaluations + 2 <= max_evaluations:
        parent = pending.popleft()
        visit(parent.lower, parent.midpoint)
        visit(parent.midpoint, parent.upper)
        evaluations += 2
    cells = tuple(sorted([*leaves, *pending], key=lambda c: c.lower))
    # Adjacent closed cells share their endpoint. Opposing definite decisions
    # there contradict the model bounds or the numerical calculations.
    for a, b in zip(cells, cells[1:]):
        if a.accepted is not None and b.accepted is not None and a.accepted != b.accepted:
            raise ValueError(f"inconsistent bounds at {a.upper}: check variation and error assumptions")
    return BoundedMomentSet(targets, (left, right), parameter_name, alpha, calibration, cutoff,
                            kind, source, xtol, max_evaluations, evaluations, cells)
