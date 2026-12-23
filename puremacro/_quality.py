"""Small, dependency-light validation reports for dynamic model results."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Check:
    """One named test or observation, with an optional absolute error and limit."""

    code: str
    status: str
    detail: str
    value: float | None = None
    limit: float | None = None
    location: str | None = None


@dataclass(frozen=True)
class QualityReport:
    """Only tests marked pass or fail determine acceptance. Inspect coverage too.

    A row marked ``not_checked`` names a test without which nothing is known
    about the accuracy of the solution. Such a report does not pass.
    """

    subject: str
    checks: tuple[Check, ...]
    metadata: dict[str, Any]

    @property
    def not_checked(self) -> tuple[str, ...]:
        """Essential tests that could not be run on this solution."""
        return tuple(c.code for c in self.checks if c.status == "not_checked")

    @property
    def passed(self) -> bool:
        """At least one test passed, none failed and no essential one is missing."""
        return any(c.status == "pass" for c in self.checks) and not any(
            c.status in ("fail", "not_checked") for c in self.checks
        )

    def require(self) -> QualityReport:
        """Raise on a failed report, including the individual reasons."""
        if not self.passed:
            raise ValueError(str(self))
        return self

    def __str__(self) -> str:
        verdict = "PASS (checks run)" if self.passed else "FAIL (checks run)"
        if self.not_checked and not any(c.status == "fail" for c in self.checks):
            verdict = f"NOT VERIFIED ({', '.join(self.not_checked)} not checked)"
        lines = [f"{self.subject} | {verdict}"]
        for c in self.checks:
            measure = "" if c.value is None else f" {c.value:.6g}"
            if c.limit is not None:
                measure += f" (limit {c.limit:.6g})"
            where = "" if c.location is None else " at " + c.location
            lines.append(f"[{c.status}] {c.code}{measure}{where} — {c.detail}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible record."""
        return dict(schema_version=1, passed=self.passed, **_plain(asdict(self)))

    def export(self, path: str | Path) -> Path:
        """Write this report to a new JSON file. Refuse to overwrite earlier evidence."""
        dest = Path(path)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        with dest.open("x", encoding="utf-8") as out:
            out.write(text + "\n")
        return dest


def _plain(x: Any) -> Any:
    """Avoid stringifying callbacks, file objects and other opaque inputs."""
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, bool, float, int)) or x is None:
        return x
    if hasattr(x, "tolist"):
        return _plain(x.tolist())
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return f"<{type(x).__name__} omitted>"


def _report(subject, checks, metadata):
    import numpy as np
    import scipy

    from . import __version__

    versions = dict(
        puremacro=__version__, numpy=np.__version__, scipy=scipy.__version__
    )
    return QualityReport(
        subject, tuple(checks), _plain(dict(versions=versions, **metadata))
    )


def _inputs(model):
    spec = model.spec
    if model.kind == "dynare":
        params = spec.parameter_values
    elif model.kind == "dp":
        params = spec._params
    elif model.kind == "economy":
        params = spec.parameters
    else:
        params = {k: v for k, v in vars(spec).items() if not k.startswith("_")}
    return dict(
        family=model.kind,
        source_hashes=model.source_hashes,
        calibration=params,
        overrides=model.params,
    )


def _settings(spec):
    return {
        k: getattr(spec, k)
        for k in ("tol", "egm_tol", "euler_tol", "max_iter", "tail_tol", "periods")
        if hasattr(spec, k)
    }


def solve_spec(spec, **options):
    """Preserve declared tolerances in direct HA, OLG and economy solves."""
    result = spec.solve(**options)
    data = dict(settings={**_settings(spec), **options})
    object.__setattr__(result, "_provenance", _plain(data))
    return result


def record(model, result, operation, **options):
    """Attach solve-time provenance without changing a result type or its equality."""
    if isinstance(result, SolutionQuality):
        settings = dict(getattr(result, "_provenance", {}).get("settings", {}))
        settings.update(_settings(model.spec))
        if model.kind == "dp":
            settings = {**model.spec._mod_options, **settings}
        settings.update(options)
        data = dict(**_inputs(model), operation=operation, settings=settings)
        object.__setattr__(result, "_provenance", _plain(data))
    return result


class _Audit:
    def __init__(self, metadata, tolerances):
        self.checks: list[Check] = []
        self.metadata = metadata
        self.settings = metadata.get("settings", {})
        self.refined = False
        self.limits = dict(tolerances or {})
        for key, val in self.limits.items():
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0
            ):
                raise ValueError(f"{key} needs a finite, nonnegative tolerance")

    def add(self, code, status, detail, value=None, limit=None, location=None):
        self.checks.append(Check(code, status, detail, value, limit, location))

    def flag(self, code, ok, detail):
        self.add(code, "pass" if ok else "fail", detail)

    def error(self, code, values, default, detail, *, labels=None):
        """Check every entry. Missing/invalid values must never look like a zero."""
        import numpy as np

        limit = self.limits.pop(code, default)
        v = np.abs(np.asarray(values, dtype=float))
        if not v.size:
            self.add(code, "unavailable", "No observations")
            return
        idx = int(np.argmax(np.where(np.isfinite(v), v, np.inf)))
        number = float(v.flat[idx])
        where = None
        if labels is not None:
            where = str(labels(idx))
        elif v.ndim:
            where = "index " + str(tuple(map(int, np.unravel_index(idx, v.shape))))
        if math.isfinite(number):
            self.add(
                code,
                "pass" if number <= limit else "fail",
                detail,
                number,
                limit,
                where,
            )
        else:
            self.add(code, "fail", f"Nonfinite value. {detail}", None, limit, where)


class SolutionQuality:
    """Uniform checks for solved dynamic models. The result's native API stays intact."""

    _provenance: dict[str, Any]

    def validate(
        self,
        *,
        tolerances: Mapping[str, float] | None = None,
        required: Sequence[str] = (),
        refined: Any = None,
        policy: str | None = None,
        strict: bool = False,
    ) -> QualityReport:
        """Check available evidence. Supply named absolute limits or require extra tests.

        For a one-state stationary DP, pass a finer solve and policy expression to
        compare policies on the original nodes. Set strict=True to raise on failure.
        The report does not pass when an engine offers no test of the policy: it
        then reads "NOT VERIFIED (optimality not checked)".
        """
        from ._solution_checks import collect, refinement

        audit = _Audit(dict(getattr(self, "_provenance", {})), tolerances)
        audit.refined = refined is not None
        collect(self, audit)
        if refined is not None or policy is not None:
            refinement(self, refined, policy, audit)
        if audit.limits:
            raise ValueError(
                f"unknown or unavailable tolerance keys: {sorted(audit.limits)}"
            )
        if isinstance(required, str):
            raise ValueError("required must be a sequence of check names")
        for name in required:
            if not any(c.code == name and c.status == "pass" for c in audit.checks):
                audit.add("required", "fail", f"No passing check for {name}")
        report = _report(type(self).__name__, audit.checks, audit.metadata)
        return report.require() if strict else report

    def report(self, **kwargs: Any) -> str:
        """Human-readable validation, including failed and unavailable checks."""
        return str(self.validate(**kwargs))

    def export(self, path: str | Path, **kwargs: Any) -> Path:
        """Save a validation report and its solve-time metadata to a new JSON file."""
        return self.validate(**kwargs).export(path)
