"""Solver capability, convergence, accuracy, and support-limit diagnostic records.

Implements Item 5 of REPORT.md:
"Users can distinguish a stable interface, solver convergence and economic accuracy...
A generic converged=True is not an audit PASS... examples demonstrate a converged but
insufficiently accurate result and an unsupported operation; neither receives an unqualified
success badge."
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from puremacro._quality import QualityReport
    from puremacro.validation._audit_report import AuditReport


@dataclass(frozen=True)
class ConvergenceStatus:
    """Numerical solver convergence indicators.

    Attributes
    ----------
    converged : bool
        Whether the numerical solver reached its stopping criterion.
    iterations : int
        Number of solver iterations or evaluations executed.
    stopping_reason : str
        Reason or flag reported by the algorithm termination (e.g. 'tolerance_met',
        'max_iterations', 'step_failure').
    solver_method : str
        Algorithm or optimizer method used (e.g. 'newton', 'closed_form_ols', 'value_function_iteration').
    tolerance : float
        Numerical convergence tolerance criterion used during the solve.
    """

    converged: bool
    iterations: int = 0
    stopping_reason: str = ""
    solver_method: str = ""
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.converged, bool):
            object.__setattr__(self, "converged", bool(self.converged))
        if not isinstance(self.iterations, int):
            object.__setattr__(self, "iterations", int(self.iterations))
        if not isinstance(self.tolerance, float):
            object.__setattr__(self, "tolerance", float(self.tolerance))


@dataclass(frozen=True)
class AccuracyStatus:
    """Economic equation accuracy and residual evaluation.

    Attributes
    ----------
    is_accurate : bool
        Whether economic residuals (e.g. Euler KKT violations, market clearing errors,
        Bellman residuals) satisfy the target accuracy threshold.
    max_residual : float
        Maximum absolute residual observed across all equations or states.
    residual_norm : float
        L1, L2, or Linf norm of equation residuals.
    residual_type : str
        Type of residual evaluated (e.g. 'euler_kkt', 'market_clearing', 'bellman', 'normal_equations').
    tolerance : float
        Accuracy tolerance threshold required for economic certification.
    residuals : dict[str, float]
        Dictionary of named individual residual components.
    """

    is_accurate: bool
    max_residual: float = 0.0
    residual_norm: float = 0.0
    residual_type: str = ""
    tolerance: float = 0.0
    residuals: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.is_accurate, bool):
            object.__setattr__(self, "is_accurate", bool(self.is_accurate))
        if not isinstance(self.max_residual, float):
            object.__setattr__(self, "max_residual", float(self.max_residual))
        if not isinstance(self.residual_norm, float):
            object.__setattr__(self, "residual_norm", float(self.residual_norm))
        if not isinstance(self.tolerance, float):
            object.__setattr__(self, "tolerance", float(self.tolerance))
        if self.residuals is None:
            object.__setattr__(self, "residuals", {})
        elif not isinstance(self.residuals, dict):
            object.__setattr__(self, "residuals", dict(self.residuals))


@dataclass(frozen=True)
class SupportStatus:
    """Operational support limits and boundary regime indicators.

    Attributes
    ----------
    is_supported : bool
        Whether the problem state resides strictly within the mathematically and
        economically supported domain (e.g. non-explosive roots, non-saturated debt grid,
        positive prices/endowments).
    regime : str
        Identified regime (e.g. 'interior', 'stationary', 'boundary_debt_saturation',
        'non_stationary_explosive', 'infeasible_prices').
    warnings : tuple[str, ...]
        Specific warnings or caveats regarding domain boundary limits.
    boundary_metrics : dict[str, Any]
        Metrics quantifying boundary proximity (e.g. spectral radius, boundary mass,
        minimum prices).
    """

    is_supported: bool
    regime: str = "interior"
    warnings: tuple[str, ...] = field(default_factory=tuple)
    boundary_metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.is_supported, bool):
            object.__setattr__(self, "is_supported", bool(self.is_supported))
        if not isinstance(self.warnings, tuple):
            object.__setattr__(self, "warnings", tuple(self.warnings))
        if self.boundary_metrics is None:
            object.__setattr__(self, "boundary_metrics", {})
        elif not isinstance(self.boundary_metrics, dict):
            object.__setattr__(self, "boundary_metrics", dict(self.boundary_metrics))


VALID_OVERALL_STATUSES = ("PASS", "CONVERGED_INACCURATE", "UNSUPPORTED_REGIME", "FAILED")


def determine_overall_status(
    convergence: ConvergenceStatus,
    accuracy: AccuracyStatus,
    support: SupportStatus,
) -> str:
    """Determine overall status distinguishing convergence from inaccuracy and support limits.

    Hierarchy:
    1. If solver failed to converge -> 'FAILED'
    2. Else if problem is in an unsupported regime -> 'UNSUPPORTED_REGIME'
    3. Else if solution is insufficiently accurate -> 'CONVERGED_INACCURATE'
    4. Else -> 'PASS'
    """
    if not convergence.converged:
        return "FAILED"
    if not support.is_supported:
        return "UNSUPPORTED_REGIME"
    if not accuracy.is_accurate:
        return "CONVERGED_INACCURATE"
    return "PASS"


@dataclass(frozen=True)
class SolverDiagnosticRecord:
    """Standardized multi-dimensional solver audit status record.

    Exposes convergence, economic accuracy, and support limits as separate dimensions,
    preventing inaccurate or out-of-support operations from receiving an unqualified
    success badge.

    Attributes
    ----------
    convergence : ConvergenceStatus
        Convergence indicators.
    accuracy : AccuracyStatus
        Economic accuracy and residual metrics.
    support : SupportStatus
        Support boundary and regime validation.
    overall_status : str
        Must be one of 'PASS', 'CONVERGED_INACCURATE', 'UNSUPPORTED_REGIME', or 'FAILED'.
    evidence : dict[str, Any]
        Additional provenance, timings, or diagnostic evidence.
    """

    convergence: ConvergenceStatus
    accuracy: AccuracyStatus
    support: SupportStatus
    overall_status: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.overall_status not in VALID_OVERALL_STATUSES:
            raise ValueError(
                f"Invalid overall_status {self.overall_status!r}; expected one of {VALID_OVERALL_STATUSES}"
            )
        if self.evidence is None:
            object.__setattr__(self, "evidence", {})
        elif not isinstance(self.evidence, dict):
            object.__setattr__(self, "evidence", dict(self.evidence))

    @property
    def is_pass(self) -> bool:
        """True only if overall_status is 'PASS'."""
        return self.overall_status == "PASS"

    def to_dict(self) -> dict[str, Any]:
        """Convert diagnostic record to a plain JSON-serializable dictionary."""
        return {
            "overall_status": self.overall_status,
            "convergence": {
                "converged": self.convergence.converged,
                "iterations": self.convergence.iterations,
                "stopping_reason": self.convergence.stopping_reason,
                "solver_method": self.convergence.solver_method,
                "tolerance": self.convergence.tolerance,
            },
            "accuracy": {
                "is_accurate": self.accuracy.is_accurate,
                "max_residual": self.accuracy.max_residual,
                "residual_norm": self.accuracy.residual_norm,
                "residual_type": self.accuracy.residual_type,
                "tolerance": self.accuracy.tolerance,
                "residuals": dict(self.accuracy.residuals),
            },
            "support": {
                "is_supported": self.support.is_supported,
                "regime": self.support.regime,
                "warnings": list(self.support.warnings),
                "boundary_metrics": dict(self.support.boundary_metrics),
            },
            "evidence": dict(self.evidence),
        }

    def summary(self) -> str:
        """One-line diagnostic summary."""
        parts = [
            f"status={self.overall_status}",
            f"converged={self.convergence.converged} ({self.convergence.iterations} iters)",
            f"accurate={self.accuracy.is_accurate} (max_res={self.accuracy.max_residual:.3e})",
            f"supported={self.support.is_supported} (regime={self.support.regime})",
        ]
        if self.support.warnings:
            parts.append(f"warnings={len(self.support.warnings)}")
        return "SolverDiagnosticRecord(" + ", ".join(parts) + ")"

    def diagnostics_record(self) -> SolverDiagnosticRecord:
        """Identity accessor for unified ``.diagnostics_record()`` polymorphism."""
        return self

    @classmethod
    def from_quality_report(cls, report: QualityReport) -> SolverDiagnosticRecord:
        """Losslessly convert a :class:`puremacro._quality.QualityReport` into a ``SolverDiagnosticRecord``."""
        checks = tuple(report.checks)
        support_tokens = (
            "domain",
            "boundary",
            "mass_at_",
            "upper_bound",
            "lower_bound",
            "support",
            "bk",
            "blanchard",
            "determinacy",
            "stability",
            "stationarity_support",
            "consumption",
            "nonnegative",
            "regime",
            "unsupported",
        )
        conv_tokens = ("converged", "solver_converged", "convergence")

        conv_checks = [
            c for c in checks
            if c.code.lower() in conv_tokens or "converg" in c.code.lower()
        ]
        supp_checks = [
            c for c in checks
            if c not in conv_checks and any(tok in c.code.lower() for tok in support_tokens)
        ]
        acc_checks = [
            c for c in checks
            if c not in conv_checks and c not in supp_checks
        ]

        has_pass_or_fail = any(c.status in ("pass", "fail") for c in checks)
        if any(c.status == "fail" for c in conv_checks):
            converged = False
            stop_reason = "check_failed"
        elif not has_pass_or_fail:
            # Only info/unavailable checks exist -> solver convergence not disproved, but regime unavailable
            converged = True
            stop_reason = "unavailable"
        else:
            converged = True
            stop_reason = "tolerance_met" if report.passed else "completed_with_findings"

        if not has_pass_or_fail:
            is_supported = False
            regime = "unavailable"
        elif any(c.status == "fail" for c in supp_checks):
            is_supported = False
            first_fail = next(c for c in supp_checks if c.status == "fail")
            regime = first_fail.code
        else:
            is_supported = True
            regime = "interior"

        residuals: dict[str, float] = {}
        limits: list[float] = []
        for c in acc_checks:
            if c.value is not None:
                fval = float(c.value)
                if math.isfinite(fval):
                    residuals[c.code] = abs(fval)
            if c.limit is not None:
                flim = float(c.limit)
                if math.isfinite(flim):
                    limits.append(flim)

        max_res = max(residuals.values(), default=0.0)
        acc_tol = max(limits, default=0.0)
        is_accurate = not any(c.status == "fail" for c in acc_checks)
        if not report.passed and converged and is_supported:
            is_accurate = False

        warnings_list = tuple(
            f"[{c.status}] {c.code}: {c.detail}"
            for c in checks
            if c.status in ("fail", "unavailable")
        )
        boundary_metrics = {
            c.code: float(c.value)
            for c in supp_checks
            if c.value is not None and math.isfinite(float(c.value))
        }
        settings = report.metadata.get("settings", {}) if isinstance(report.metadata, Mapping) else {}
        tol_setting = settings.get("tol", settings.get("egm_tol", 0.0)) if isinstance(settings, Mapping) else 0.0
        solver_tol = float(tol_setting) if isinstance(tol_setting, (int, float)) and math.isfinite(float(tol_setting)) else 0.0
        iters_raw = settings.get("iterations", 0) if isinstance(settings, Mapping) else 0
        iters = int(iters_raw) if isinstance(iters_raw, int) else 0

        evidence = {
            "source": "QualityReport",
            "subject": report.subject,
            "passed": report.passed,
            "checks": [asdict(c) for c in checks],
            "metadata": deepcopy(dict(report.metadata)),
        }
        return make_solver_diagnostic_record(
            converged=converged,
            iterations=iters,
            stopping_reason=stop_reason,
            solver_method=str(report.metadata.get("family", report.subject)),
            tolerance=solver_tol,
            is_accurate=is_accurate,
            max_residual=max_res,
            residual_norm=max_res,
            residual_type="quality_report",
            accuracy_tolerance=acc_tol,
            residuals=residuals,
            is_supported=is_supported,
            regime=regime,
            warnings=warnings_list,
            boundary_metrics=boundary_metrics,
            evidence=evidence,
        )

    def to_quality_report(self) -> QualityReport:
        """Reconstruct a :class:`puremacro._quality.QualityReport` losslessly when converted from one, or synthesize checks."""
        from puremacro._quality import Check, QualityReport

        if self.evidence.get("source") == "QualityReport" and "checks" in self.evidence:
            checks = tuple(Check(**dict(c)) for c in self.evidence["checks"])
            return QualityReport(
                subject=str(self.evidence.get("subject", "SolverDiagnosticRecord")),
                checks=checks,
                metadata=deepcopy(dict(self.evidence.get("metadata", {}))),
            )
        synth = [
            Check(
                "converged",
                "pass" if self.convergence.converged else "fail",
                self.convergence.stopping_reason or "solver convergence",
            ),
            Check(
                "support",
                "pass" if self.support.is_supported else "fail",
                f"regime={self.support.regime}",
            ),
            Check(
                "accuracy",
                "pass" if self.accuracy.is_accurate else "fail",
                self.accuracy.residual_type or "residual check",
                value=self.accuracy.max_residual,
                limit=self.accuracy.tolerance if self.accuracy.tolerance > 0 else None,
            ),
        ]
        return QualityReport(
            subject=str(self.evidence.get("subject", self.convergence.solver_method or "SolverDiagnosticRecord")),
            checks=tuple(synth),
            metadata=deepcopy(dict(self.evidence)),
        )

    @classmethod
    def from_audit_report(cls, report: AuditReport) -> SolverDiagnosticRecord:
        """Losslessly convert a :class:`puremacro.validation._audit_report.AuditReport` into a ``SolverDiagnosticRecord``."""
        records = tuple(report.records)
        solver_rows = [r for r in records if r.category == "solver"]
        dist_rows = [r for r in records if r.category == "distribution"]
        acc_rows = [r for r in records if r.category in ("equations", "derivatives", "refinement")]

        evaluated_rows = [r for r in records if r.status in ("passed", "failed")]
        unsupported_rows = [r for r in records if r.status == "unsupported"]

        sc = report.solver_converged
        if sc is False or any(r.check == "solver_converged" and r.status == "failed" for r in solver_rows):
            converged = False
            stop_reason = "solver_did_not_converge"
        else:
            converged = True
            stop_reason = "converged" if evaluated_rows else "unsupported"

        if not evaluated_rows and unsupported_rows:
            is_supported = False
            regime = "unsupported"
        elif any(r.status == "failed" for r in dist_rows):
            is_supported = False
            failed_dist = next(r for r in dist_rows if r.status == "failed")
            regime = str(failed_dist.details.get("regime", failed_dist.check))
        else:
            is_supported = True
            regime = "interior"
            for r in dist_rows:
                if "regime" in r.details:
                    regime = str(r.details["regime"])
                    break

        residuals: dict[str, float] = {}
        tols: list[float] = []
        for r in acc_rows:
            if isinstance(r.value, (int, float)) and not isinstance(r.value, bool):
                fval = float(r.value)
                if math.isfinite(fval):
                    residuals[r.check] = abs(fval)
            if isinstance(r.tolerance, (int, float)) and math.isfinite(float(r.tolerance)):
                tols.append(float(r.tolerance))

        max_res = max(residuals.values(), default=0.0)
        acc_tol = max(tols, default=0.0)
        is_accurate = not any(r.status == "failed" for r in acc_rows)
        # If solver_overall_status recorded CONVERGED_INACCURATE or FAILED explicitly, honor it
        recorded_overall: str | None = None
        for r in solver_rows:
            ov = r.details.get("overall_status")
            if isinstance(ov, str) and ov in VALID_OVERALL_STATUSES:
                recorded_overall = ov
                break
        if recorded_overall == "CONVERGED_INACCURATE":
            is_accurate = False
        elif recorded_overall == "UNSUPPORTED_REGIME":
            is_supported = False
        elif recorded_overall == "FAILED":
            converged = False

        warnings_out: list[str] = []
        boundary_metrics: dict[str, Any] = {}
        for r in dist_rows:
            for w in r.details.get("warnings", ()):
                warnings_out.append(str(w))
            if r.status == "failed":
                warnings_out.append(f"{r.check}: status=failed (value={r.value}, tol={r.tolerance})")
            if isinstance(r.value, (int, float)) and not isinstance(r.value, bool) and math.isfinite(float(r.value)):
                boundary_metrics[r.check] = float(r.value)

        evidence = {
            "source": "AuditReport",
            "schema_version": report.schema_version,
            "solver_converged": report.solver_converged,
            "records": [
                {
                    "category": r.category,
                    "check": r.check,
                    "value": (
                        str(r.value)
                        if isinstance(r.value, float) and not math.isfinite(r.value)
                        else r.value
                    ),
                    "tolerance": r.tolerance,
                    "units": r.units,
                    "status": r.status,
                    "evidence_source": r.evidence_source,
                    "location": list(r.location) if isinstance(r.location, tuple) else r.location,
                    "details": dict(r.details),
                }
                for r in records
            ],
            "metadata": deepcopy(dict(report.metadata)),
        }
        return make_solver_diagnostic_record(
            converged=converged,
            iterations=0,
            stopping_reason=stop_reason,
            solver_method=str(report.metadata.get("result_type", "audit_result")),
            tolerance=0.0,
            is_accurate=is_accurate,
            max_residual=max_res,
            residual_norm=max_res,
            residual_type="audit_report",
            accuracy_tolerance=acc_tol,
            residuals=residuals,
            is_supported=is_supported,
            regime=regime,
            warnings=tuple(warnings_out),
            boundary_metrics=boundary_metrics,
            overall_status=recorded_overall,
            evidence=evidence,
        )

    def to_audit_report(self) -> AuditReport:
        """Reconstruct an :class:`puremacro.validation._audit_report.AuditReport` losslessly when converted from one, or synthesize records."""
        from puremacro.validation._audit_report import AuditCheck, AuditReport

        if self.evidence.get("source") == "AuditReport" and "records" in self.evidence:
            rows = []
            for rec in self.evidence["records"]:
                d = dict(rec)
                val = d.get("value")
                if val == "NaN":
                    d["value"] = float("nan")
                elif val == "Infinity":
                    d["value"] = float("inf")
                elif val == "-Infinity":
                    d["value"] = float("-inf")
                loc = d.get("location")
                if isinstance(loc, list):
                    d["location"] = tuple(loc)
                rows.append(AuditCheck(**d))
            return AuditReport(
                records=tuple(rows),
                maps={},
                metadata=deepcopy(dict(self.evidence.get("metadata", {}))),
                schema_version=str(self.evidence.get("schema_version", "1.0")),
            )
        synth_rows = (
            AuditCheck(
                category="solver",
                check="solver_converged",
                value=self.convergence.converged,
                tolerance=None,
                units="dimensionless",
                status="passed" if self.convergence.converged else "failed",
                evidence_source="solver_diagnostic_record",
                details={"overall_status": self.overall_status},
            ),
            AuditCheck(
                category="equations",
                check=self.accuracy.residual_type or "max_residual",
                value=self.accuracy.max_residual,
                tolerance=self.accuracy.tolerance if self.accuracy.tolerance > 0 else None,
                units="equation units",
                status="passed" if self.accuracy.is_accurate else "failed",
                evidence_source="solver_diagnostic_record",
            ),
            AuditCheck(
                category="distribution",
                check="regime_support",
                value=self.support.is_supported,
                tolerance=None,
                units="dimensionless",
                status="passed" if self.support.is_supported else "failed",
                evidence_source="solver_diagnostic_record",
                details={"regime": self.support.regime, "warnings": list(self.support.warnings)},
            ),
        )
        return AuditReport(records=synth_rows, maps={}, metadata=deepcopy(dict(self.evidence)))


def make_solver_diagnostic_record(
    *,
    converged: bool,
    iterations: int = 0,
    stopping_reason: str = "",
    solver_method: str = "",
    tolerance: float = 0.0,
    is_accurate: bool = True,
    max_residual: float = 0.0,
    residual_norm: float = 0.0,
    residual_type: str = "",
    accuracy_tolerance: float = 0.0,
    residuals: dict[str, float] | None = None,
    is_supported: bool = True,
    regime: str = "interior",
    warnings: Sequence[str] = (),
    boundary_metrics: dict[str, Any] | None = None,
    overall_status: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> SolverDiagnosticRecord:
    """Build a SolverDiagnosticRecord cleanly with automatic overall status determination."""
    conv = ConvergenceStatus(
        converged=converged,
        iterations=iterations,
        stopping_reason=stopping_reason,
        solver_method=solver_method,
        tolerance=tolerance,
    )
    acc = AccuracyStatus(
        is_accurate=is_accurate,
        max_residual=max_residual,
        residual_norm=residual_norm,
        residual_type=residual_type,
        tolerance=accuracy_tolerance,
        residuals=residuals or {},
    )
    supp = SupportStatus(
        is_supported=is_supported,
        regime=regime,
        warnings=tuple(warnings),
        boundary_metrics=boundary_metrics or {},
    )
    if overall_status is None:
        overall_status = determine_overall_status(conv, acc, supp)

    return SolverDiagnosticRecord(
        convergence=conv,
        accuracy=acc,
        support=supp,
        overall_status=overall_status,
        evidence=evidence or {},
    )


__all__ = [
    "ConvergenceStatus",
    "AccuracyStatus",
    "SupportStatus",
    "SolverDiagnosticRecord",
    "VALID_OVERALL_STATUSES",
    "determine_overall_status",
    "make_solver_diagnostic_record",
]
