"""Invert fixed-covariance moment tests on a finite list of candidate models."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bounds import BoundedMomentTestResult, _check_provenance, _check_radius, bound_moment_test
from .bridge import MomentTargets
from .robust import _Reports, _settings, moment_restriction_test
from .simulation import _snapshot

__all__ = ["MomentCandidateResult", "test_moment_candidates"]


@dataclass(frozen=True)
class MomentCandidateResult(_Reports):
    """Pointwise decisions in the original candidate order.

    Each entry in tests retains the raw moment test and its numerical error
    envelope. The index subsets refer only to the supplied candidates. The
    inner set contains definite nonrejections. The outer set also contains
    every undecided candidate, including failed model evaluations.
    """

    targets: MomentTargets
    tests: tuple[BoundedMomentTestResult, ...]
    _index: pd.Index = field(repr=False)
    _values: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tests", tuple(self.tests))
        object.__setattr__(self, "_index", self._index.copy(deep=True))
        object.__setattr__(self, "_values", _snapshot(self._values))

    @property
    def predictions(self) -> pd.DataFrame:
        """Return a detached copy of the evaluated moments, including failures."""
        return pd.DataFrame(self._values.copy(), index=self._index.copy(deep=True),
                            columns=self.targets.labels)

    @property
    def continuous_complete(self) -> bool:
        """No inference is made between listed candidates."""
        return False

    @property
    def inner(self) -> pd.Index:
        return self._index[[t.accepted is True for t in self.tests]].copy(deep=True)

    @property
    def outer(self) -> pd.Index:
        return self._index[[t.accepted is not False for t in self.tests]].copy(deep=True)

    @property
    def unresolved(self) -> pd.Index:
        return self._index[[t.accepted is None for t in self.tests]].copy(deep=True)

    def to_frame(self) -> pd.DataFrame:
        """Point and whole-ball decisions indexed by candidate labels."""
        # Build the table once. Concatenating thousands of individual
        # one-row frames would dominate the moment tests themselves.
        points = [t.test for t in self.tests]
        frame = pd.DataFrame({
            "statistic": [t.statistic for t in points],
            "pvalue": [t.pvalue for t in points],
            "critical_value": [t.critical_value for t in points],
            "df": [t.df for t in points],
            "alpha": [t.alpha for t in points],
            "point_accepted": pd.array([t.accepted for t in points], dtype="boolean"),
            "point_status": [t.status for t in points],
            "calibration": [t.calibration for t in points],
            "radius": [t.radius for t in self.tests],
            "source": [t.source for t in self.tests],
            "kind": [t.kind for t in self.tests],
            "statistic_lower": [t.statistic_lower for t in self.tests],
            "statistic_upper": [t.statistic_upper for t in self.tests],
            "pvalue_lower": [t.pvalue_lower for t in self.tests],
            "pvalue_upper": [t.pvalue_upper for t in self.tests],
            "accepted": pd.array([t.accepted for t in self.tests], dtype="boolean"),
            "status": [t.status for t in self.tests],
            "valid": [t.valid for t in self.tests],
        }, index=self._index.copy(deep=True))
        frame.attrs.update(scope="listed candidates only", continuous_complete=False)
        return frame

    def summary(self) -> pd.DataFrame:
        """Counts of point hypotheses according to their whole-ball decisions."""
        first = self.tests[0]
        return pd.DataFrame([dict(
            n_candidates=len(self.tests), n_accepted=len(self.inner),
            n_rejected=len(self.tests) - len(self.outer), n_unresolved=len(self.unresolved),
            df=first.test.df, alpha=first.test.alpha, calibration=first.test.calibration,
            source=first.source, kind=first.kind, scope="listed candidates only",
        )])

    def _report_frame(self) -> pd.DataFrame:
        # The report writers omit the index. Keep even parameters whose
        # names coincide with diagnostic columns, e.g. a model's alpha.
        frame = self.to_frame()
        names: list[str] = []
        for i, name in enumerate(self._index.names):
            default = "candidate" if self._index.nlevels == 1 else f"candidate_{i}"
            label = str(name) if name is not None else default
            while label in frame.columns or label in names:
                label = "candidate_" + label
            names.append(label)
        return frame.reset_index(names=names)


def test_moment_candidates(
    targets: MomentTargets,
    predictions: pd.DataFrame,
    *,
    radius: float | pd.Series = 0.,
    source: str,
    kind: str = "sensitivity",
    alpha: float = .05,
    calibration: str = "asymptotic",
) -> MomentCandidateResult:
    """Test a finite list of fully specified predictions against common targets.

    Columns must match targets.labels in order. Use unique candidate labels
    or a MultiIndex of economic parameters. Each row uses the same total
    moment-error covariance from targets. Pass NaN for unavailable predictions
    to retain those rows as unresolved. Structural input errors still raise.

    Supply a nonnegative radius in covariance-whitened units, either constant
    or a Series indexed exactly like the predictions. Describe its origin in
    source. Use kind="bound" only for justified error bounds. The default
    treats the supplied radii as a numerical sensitivity exercise.

    Each point uses its own full-restriction test at the requested alpha,
    without a multiplicity correction. This inverts individual hypotheses
    to form a set on the supplied list. It does not test a selected winner
    or provide simultaneous guarantees for all rows. No interpolation or
    smoothness assumption links different candidates.
    """
    if not isinstance(targets, MomentTargets) or not isinstance(predictions, pd.DataFrame):
        raise ValueError("provide MomentTargets and a predictions DataFrame")
    if not predictions.columns.equals(pd.Index(targets.labels)):
        raise ValueError("prediction columns must match target labels in order")
    index = predictions.index
    if not len(index) or not index.is_unique:
        raise ValueError("provide a nonempty index of unique candidates")
    for level in range(index.nlevels):
        labels = index.get_level_values(level)
        if labels.hasnans or any(
            (isinstance(x, str) and not x.strip())
            or (isinstance(x, (float, np.floating)) and not np.isfinite(x))
            for x in labels
        ):
            raise ValueError("candidate labels must be nonmissing, nonblank and finite")
    alpha = _settings(alpha, calibration)
    _check_provenance(source, kind)
    if isinstance(radius, pd.Series):
        if (index.nlevels != radius.index.nlevels or not index.equals(radius.index)
                or any(a is not None and b is not None and a != b
                       for a, b in zip(index.names, radius.index.names))):
            raise ValueError("radius must have the same candidate index in the same order")
        radii = [_check_radius(x) for x in radius]
    else:
        radii = [_check_radius(radius)] * len(index)

    # Validate before conversion. In particular, pandas can otherwise turn
    # timestamps into integers and drop imaginary parts from complex data.
    numeric = {"integer", "floating", "mixed-integer-float", "empty"}
    if any(pd.api.types.infer_dtype(col, skipna=True) not in numeric
           for _, col in predictions.items()):
        raise ValueError("predictions must contain real numeric moments or missing values")
    values = np.column_stack([col.to_numpy(dtype=float, na_value=np.nan)
                              for _, col in predictions.items()])
    tests = []
    for label, row, r in zip(index, values, radii):
        point = moment_restriction_test(targets, row, alpha=alpha, calibration=calibration,
                                        metadata={"candidate": label})
        tests.append(bound_moment_test(point, r, source=source, kind=kind))
    return MomentCandidateResult(targets, tuple(tests), index, values)


# Direct imports in user test modules must not turn this public API into a test.
setattr(test_moment_candidates, "__test__", False)
