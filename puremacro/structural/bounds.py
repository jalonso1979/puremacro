"""Deterministic numerical error balls around point-null moment tests."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .robust import MomentTestResult, _finite_scalar, _Reports

__all__ = ["BoundedMomentTestResult", "bound_moment_test"]


def _check_provenance(source: str, kind: str) -> None:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must describe the origin of the radius")
    if not isinstance(kind, str) or kind not in ("bound", "sensitivity"):
        raise ValueError("kind must be 'bound' or 'sensitivity'")


def _check_radius(radius: float) -> float:
    value = _finite_scalar(radius, "radius")
    if value < 0 or (value == 0 and radius != 0):
        raise ValueError("radius must be nonnegative and representable")
    return value


def _statistic_bounds(statistic: float, radius: float) -> tuple[float, float]:
    """Enclose the squared distances attainable from a supplied statistic.

    Round the square root, sum or difference, and square outward separately.
    A small positive upper endpoint cannot round down to zero. An infinite
    upper endpoint signals that the enclosure exceeds the numerical range.
    At zero radius, return the supplied statistic without round trips.
    """
    s = _finite_scalar(statistic, "statistic")
    if s < 0:
        raise ValueError("statistic must be nonnegative")
    r = _check_radius(radius)
    if r == 0:
        return s, s
    norm = math.sqrt(s)
    lower = max(0., math.nextafter(math.nextafter(norm, 0.) - r, -math.inf))
    upper = math.nextafter(math.nextafter(norm, math.inf) + r, math.inf)
    return math.nextafter(lower * lower, 0.), math.nextafter(upper * upper, math.inf)


@dataclass(frozen=True)
class BoundedMomentTestResult(_Reports, _TabularResultMixin):
    """Original point test and its conditional numerical error envelope.

    A valid decision holds throughout the declared ball. True means no
    rejection, False means rejection. An unresolved decision retains finite
    bounds when the ball crosses the cutoff. Unusable input tests and range
    failures carry missing bounds. None of these checks verifies the source.
    """

    test: MomentTestResult
    radius: float
    source: str
    kind: str
    statistic_lower: float
    statistic_upper: float
    pvalue_lower: float
    pvalue_upper: float
    accepted: bool | None
    status: str

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    def to_frame(self) -> pd.DataFrame:
        """Report the raw test alongside the decision over the whole ball."""
        frame = self.test.to_frame().rename(columns={"accepted": "point_accepted",
                                                    "status": "point_status"})
        return frame.assign(
            radius=self.radius, source=self.source, kind=self.kind,
            statistic_lower=self.statistic_lower, statistic_upper=self.statistic_upper,
            pvalue_lower=self.pvalue_lower, pvalue_upper=self.pvalue_upper,
            accepted=pd.array([self.accepted], dtype="boolean"), status=self.status,
            valid=self.valid,
        )


def bound_moment_test(test: MomentTestResult, radius: float, *, source: str,
                      kind: str = "sensitivity") -> BoundedMomentTestResult:
    """Check whether a point-null decision survives numerical moment error.

    Let S be the reported statistic and V the fixed total covariance in
    ``test``. The caller supplies a radius r for the norm sqrt(e' V^-1 e)
    of a deterministic moment perturbation e. The sharp statistic extrema
    are max(0, sqrt(S) - r)^2 and (sqrt(S) + r)^2. Chi-square survival
    probabilities reverse their order. This keeps the original calibration
    and any simulation uncertainty already accounted for in V.

    Use kind="bound" only with an independently justified upper bound.
    The default is a sensitivity calculation. Describe the calculation in
    source. Neither mode estimates a radius or covers covariance changes.

    For positive radii the statistic endpoints round outwards, so a decision
    near the cutoff can remain unresolved. This protects the transformation
    of S alone. Include any solver or whitening error in the radius. If S is
    subnormal, or zero despite a nonzero residual, its norm may have lost
    precision and the calculation stays unresolved. P-values use numerical
    chi-square tails. Tails below the smallest normal float are bracketed
    by zero and that threshold. A zero radius preserves the original point
    result exactly.
    """
    if not isinstance(test, MomentTestResult):
        raise ValueError("test must be a MomentTestResult")
    r = _check_radius(radius)
    _check_provenance(source, kind)

    def unresolved(status: str = "unresolved_numeric_range") -> BoundedMomentTestResult:
        return BoundedMomentTestResult(test, r, source, kind, math.nan, math.nan,
                                       math.nan, math.nan, None, status)

    if not test.valid:
        return unresolved(test.status)
    s, cutoff, p, q = test.statistic, test.critical_value, test.pvalue, test.df
    if (not isinstance(q, (int, np.integer)) or isinstance(q, (bool, np.bool_))
            or q < 1 or q != len(test.labels) or test.error.shape != (q,)
            or test.covariance.shape != (q, q) or not np.isfinite(test.error).all()
            or not np.isfinite(test.covariance).all()
            or not 0 <= s < math.inf or not 0 < cutoff < math.inf
            or not 0 <= p <= 1 or not 0 < test.alpha < 1
            or test.accepted is None or test.accepted != (s <= cutoff)):
        return unresolved()
    if r == 0:
        return BoundedMomentTestResult(test, r, source, kind, s, s, p, p, test.accepted, test.status)
    if s < sys.float_info.min and (s != 0 or np.any(test.error != 0)):
        return unresolved()
    lo, hi = _statistic_bounds(s, r)
    if not math.isfinite(hi):
        return unresolved()
    p_lo, p_hi = map(float, chi2.sf([hi, lo], q))
    if not 0 <= p_lo <= p_hi <= 1:
        return unresolved()
    # Chi-square tails can underflow before reaching the last representable
    # subnormal probability. Never report [0, 0] for a finite positive ball.
    p_lo = 0. if p_lo < sys.float_info.min else min(p_lo, p)
    p_hi = max(p_hi, p, sys.float_info.min)
    accepted = True if hi <= cutoff else False if lo > cutoff else None
    status = "valid" if accepted is not None else "unresolved_decision"
    return BoundedMomentTestResult(test, r, source, kind, lo, hi, p_lo, p_hi, accepted, status)
