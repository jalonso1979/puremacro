"""Unified tabular result protocol, zero-boilerplate export mixin, and diagnostic envelope (Q5).

Strictly adheres to PureMacro's 4-package Pyodide numerical core (stdlib + numpy + pandas;
``puremacro.reports`` and solver diagnostic modules are imported lazily inside methods to
avoid cold-import cascades and circular dependencies).
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

import numpy as np
import pandas as pd

from puremacro._numeric_contracts import thaw

if TYPE_CHECKING:
    from puremacro.solvers.diagnostics import SolverDiagnosticRecord

T = TypeVar("T")

__all__ = [
    "TabularResultProtocol",
    "_TabularResultMixin",
    "DiagnosticEnvelope",
    "attach_tabular_methods",
    "dataclass_to_summary_frame",
    "extract_diagnostics_record",
]


@runtime_checkable
class TabularResultProtocol(Protocol):
    """Runtime-checkable Export Parity Quintet contract across PureMacro result containers."""

    def summary(self) -> Any:
        """Human-readable or tabular summary of the result."""
        ...

    def to_frame(self) -> pd.DataFrame:
        """Convert result into a structured pandas DataFrame."""
        ...

    def to_dataframe(self) -> pd.DataFrame:
        """Convert result into a structured pandas DataFrame (alias of ``to_frame``)."""
        ...

    def to_markdown(self, **kwargs: Any) -> str:
        """Render result table as GitHub-flavored Markdown."""
        ...

    def to_latex(self, **kwargs: Any) -> str:
        """Render result table as a LaTeX ``tabular`` environment."""
        ...

    def to_typst(self, **kwargs: Any) -> str:
        """Render result table as a Typst ``#table(...)`` block."""
        ...


_PRIMARY_DF_ATTRS = (
    "df",
    "table",
    "frame",
    "summary_df",
    "results_df",
    "summary_table",
    "paths",
)

_PRIMARY_VEC_ATTRS = (
    "params",
    "coef",
    "coefficients",
    "beta",
    "theta",
    "point",
    "estimates",
    "gradient",
)

_COMPANION_VEC_ATTRS = (
    ("se", ("se", "bse", "std", "std_err", "stderr")),
    ("t_stat", ("tvalues", "t_stat", "t_stats", "z_stat")),
    ("p_value", ("pvalues", "p_value", "p_values", "pval")),
    ("ci_lower", ("ci_lower", "lower", "lo", "conf_low")),
    ("ci_upper", ("ci_upper", "upper", "hi", "conf_high")),
)

_NAME_ATTRS = (
    "param_names",
    "exog_names",
    "var_names",
    "names",
    "variables",
    "feature_names",
    "labels",
)


def _format_field_scalar(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            item = val.item()
            return float(item) if isinstance(item, (float, np.floating)) else item
        if val.size == 1 and val.dtype.kind in "biuf":
            item = val.ravel()[0].item()
            return float(item) if isinstance(item, (float, np.floating)) else item
        if val.size > 0 and val.dtype.kind in "iuf":
            arr_f = np.asarray(val, dtype=float)
            finite = arr_f[np.isfinite(arr_f)]
            if finite.size > 0:
                return f"ndarray{tuple(val.shape)} (mean={float(np.mean(finite)):.4g})"
        return f"ndarray{tuple(val.shape)}"
    if isinstance(val, pd.DataFrame):
        return f"DataFrame{tuple(val.shape)}"
    if isinstance(val, pd.Series):
        return f"Series(len={len(val)})"
    if isinstance(val, Mapping):
        return f"dict(len={len(val)})"
    if isinstance(val, (list, tuple)):
        if len(val) <= 6 and all(isinstance(x, (str, int, float, bool)) for x in val):
            return ", ".join(str(x) for x in val)
        return f"{type(val).__name__}(len={len(val)})"
    return str(val)[:80]


def dataclass_to_summary_frame(obj: Any) -> pd.DataFrame:
    """Derive a clean, non-empty summary ``pd.DataFrame`` from any result dataclass."""
    # 1. Primary DataFrame field if present and non-empty
    for attr in _PRIMARY_DF_ATTRS:
        val = getattr(obj, attr, None)
        if isinstance(val, pd.DataFrame) and not val.empty:
            return val.copy()
        if isinstance(val, pd.Series) and not val.empty:
            return val.to_frame(name=val.name or attr)

    # 2. Aligned 1-D parameter / estimate vector + companion inference vectors
    for vec_attr in _PRIMARY_VEC_ATTRS:
        raw_vec = getattr(obj, vec_attr, None)
        if raw_vec is None:
            continue
        if isinstance(raw_vec, pd.Series) and len(raw_vec) > 0:
            cols: dict[str, Any] = {vec_attr: raw_vec.to_numpy()}
            n = len(raw_vec)
            idx = raw_vec.index
        elif isinstance(raw_vec, (np.ndarray, list, tuple)):
            try:
                arr = np.asarray(raw_vec)
            except Exception:
                continue
            if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in "iuf":
                continue
            n = int(arr.size)
            cols = {vec_attr: arr.astype(float, copy=True)}
            idx = None
            for nm_attr in _NAME_ATTRS:
                nm_val = getattr(obj, nm_attr, None)
                if isinstance(nm_val, (list, tuple, np.ndarray, pd.Index)) and len(nm_val) == n:
                    idx = pd.Index([str(x) for x in nm_val], name="parameter")
                    break
        else:
            continue

        for col_label, aliases in _COMPANION_VEC_ATTRS:
            for alias in aliases:
                if alias == vec_attr:
                    continue
                comp = getattr(obj, alias, None)
                if comp is None:
                    continue
                try:
                    c_arr = np.asarray(comp)
                except Exception:
                    continue
                if c_arr.ndim == 1 and c_arr.size == n and c_arr.dtype.kind in "iuf":
                    cols[col_label] = c_arr.astype(float, copy=True)
                    break
        return pd.DataFrame(cols, index=idx)

    # 3. Public dataclass fields (or object __dict__) as a structured metric/value table
    rows: list[dict[str, Any]] = []
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        field_items = [
            (f.name, getattr(obj, f.name, None))
            for f in dataclasses.fields(obj)
            if not f.name.startswith("_")
        ]
    else:
        field_items = [
            (k, v)
            for k, v in vars(obj).items()
            if not k.startswith("_")
        ]

    for name, val in field_items:
        if callable(val):
            continue
        if (
            isinstance(val, Mapping)
            and 0 < len(val) <= 12
            and all(isinstance(v, (int, float, bool, str, np.number, np.bool_)) for v in val.values())
        ):
            for sub_k, sub_v in val.items():
                rows.append({"field": f"{name}.{sub_k}", "value": _format_field_scalar(sub_v)})
        else:
            rows.append({"field": name, "value": _format_field_scalar(val)})

    if not rows:
        rows.append({"field": "result_type", "value": type(obj).__name__})

    return pd.DataFrame(rows, columns=["field", "value"])


def _json_normalize(value: Any) -> Any:
    """Recursively convert thawed Python/NumPy/Pandas containers to strict JSON-compatible objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (complex, np.complexfloating)):
        return {
            "real": _json_normalize(float(value.real)),
            "imag": _json_normalize(float(value.imag)),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_normalize(value.tolist())
    if isinstance(value, pd.DataFrame):
        return {
            "index": [_json_normalize(x) for x in value.index.tolist()],
            "columns": [str(c) for c in value.columns],
            "data": _json_normalize(value.to_numpy().tolist()),
        }
    if isinstance(value, pd.Series):
        return {str(k): _json_normalize(v) for k, v in value.items()}
    if isinstance(value, pd.Index):
        return [_json_normalize(x) for x in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_normalize(v) for v in value]
    to_dict_fn = getattr(value, "to_dict", None)
    if callable(to_dict_fn):
        try:
            return _json_normalize(to_dict_fn())
        except Exception:
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _json_normalize(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if not f.name.startswith("_") and not callable(getattr(value, f.name, None))
        }
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


class _TabularResultMixin:
    """Zero-boilerplate mixin supplying the Export Parity Quintet, ``.to_json_dict()``, and ``.diagnostics_record()``.

    Subclasses may implement ``_as_summary_frame(self) -> pd.DataFrame``, or keep their
    existing ``to_dataframe()`` / ``to_frame()`` / DataFrame-returning ``summary()``, or
    rely on automatic dataclass field introspection.
    """

    __slots__ = ()

    def _as_summary_frame(self) -> pd.DataFrame:
        cls = type(self)
        td = getattr(cls, "to_dataframe", None)
        if td is not None and td is not _TabularResultMixin.to_dataframe:
            out = self.to_dataframe()
            if isinstance(out, pd.DataFrame):
                return out
        tf = getattr(cls, "to_frame", None)
        if tf is not None and tf is not _TabularResultMixin.to_frame:
            out = self.to_frame()
            if isinstance(out, pd.DataFrame):
                return out
        sm = getattr(cls, "summary", None)
        if sm is not None and sm is not _TabularResultMixin.summary:
            try:
                out = self.summary()
                if isinstance(out, pd.DataFrame):
                    return out.copy()
            except TypeError:
                pass
        return dataclass_to_summary_frame(self)

    def to_frame(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Export primary result summary as a ``pandas.DataFrame``."""
        cls = type(self)
        td = getattr(cls, "to_dataframe", None)
        if td is not None and td is not _TabularResultMixin.to_dataframe:
            return self.to_dataframe(*args, **kwargs)
        return self._as_summary_frame()

    def to_dataframe(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Export primary result summary as a ``pandas.DataFrame``."""
        cls = type(self)
        tf = getattr(cls, "to_frame", None)
        if tf is not None and tf is not _TabularResultMixin.to_frame:
            return self.to_frame(*args, **kwargs)
        return self._as_summary_frame()

    if TYPE_CHECKING:
        to_markdown: Any
        to_latex: Any
        to_typst: Any
        summary: Any
    else:
        def to_markdown(
            self,
            *,
            index: bool | None = None,
            digits: int | None = None,
            **kwargs: Any,
        ) -> str:
            """Render primary result table as Markdown via :mod:`puremacro.reports`."""
            from puremacro.reports import _df_to_markdown

            df = self.to_dataframe(**kwargs) if kwargs else self.to_dataframe()
            return _df_to_markdown(df, index=index, digits=digits)

        def to_latex(
            self,
            *,
            index: bool | None = None,
            digits: int | None = None,
            **kwargs: Any,
        ) -> str:
            """Render primary result table as a LaTeX ``tabular`` via :mod:`puremacro.reports`."""
            from puremacro.reports import _df_to_latex

            df = self.to_dataframe(**kwargs) if kwargs else self.to_dataframe()
            return _df_to_latex(df, index=index, digits=digits)

        def to_typst(
            self,
            *,
            index: bool | None = None,
            digits: int | None = None,
            **kwargs: Any,
        ) -> str:
            """Render primary result table as a Typst ``#table`` via :mod:`puremacro.reports`."""
            from puremacro.reports import _df_to_typst

            df = self.to_dataframe(**kwargs) if kwargs else self.to_dataframe()
            return _df_to_typst(df, index=index, digits=digits)

        def summary(self) -> str:
            """Render a concise human-readable summary string."""
            return f"{type(self).__name__}\n" + self.to_markdown()

    def to_json_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable dictionary using ``_numeric_contracts.thaw()``."""
        if dataclasses.is_dataclass(self) and not isinstance(self, type):
            raw = {
                f.name: thaw(getattr(self, f.name))
                for f in dataclasses.fields(self)
                if not f.name.startswith("_") and not callable(getattr(self, f.name, None))
            }
        else:
            raw = {
                k: thaw(v)
                for k, v in vars(self).items()
                if not k.startswith("_") and not callable(v)
            }
        payload = _json_normalize(raw)
        return dict(payload) if isinstance(payload, Mapping) else {"value": payload}

    def diagnostics_record(self, **kwargs: Any) -> SolverDiagnosticRecord:
        """Return a canonical 4-state :class:`~puremacro.solvers.diagnostics.SolverDiagnosticRecord`."""
        return extract_diagnostics_record(self, **kwargs)


_MIXIN_METHODS = (
    "_as_summary_frame",
    "to_frame",
    "to_dataframe",
    "to_markdown",
    "to_latex",
    "to_typst",
    "summary",
    "to_json_dict",
    "diagnostics_record",
)


def attach_tabular_methods(cls: type[T]) -> type[T]:
    """Non-invasively attach missing ``_TabularResultMixin`` methods to an existing result class."""
    for name in _MIXIN_METHODS:
        if not hasattr(cls, name):
            setattr(cls, name, getattr(_TabularResultMixin, name))
    return cls


def extract_diagnostics_record(target: Any, **kwargs: Any) -> SolverDiagnosticRecord:
    """Convert any PureMacro diagnostic report, model, or solved result into ``SolverDiagnosticRecord``."""
    from puremacro._quality import QualityReport, SolutionQuality
    from puremacro.solvers.diagnostics import SolverDiagnosticRecord, make_solver_diagnostic_record
    from puremacro.validation._audit_report import AuditReport

    if isinstance(target, SolverDiagnosticRecord):
        return target
    if isinstance(target, DiagnosticEnvelope):
        return target.record
    if isinstance(target, QualityReport):
        return SolverDiagnosticRecord.from_quality_report(target)
    if isinstance(target, AuditReport):
        return SolverDiagnosticRecord.from_audit_report(target)

    existing = getattr(target, "solver_diagnostics", None)
    if isinstance(existing, SolverDiagnosticRecord):
        return existing

    # DynamicModel (pm.load) exposes .diagnose()
    diagnose_fn = getattr(target, "diagnose", None)
    if callable(diagnose_fn) and type(target).__name__ == "DynamicModel":
        return SolverDiagnosticRecord.from_quality_report(diagnose_fn(**kwargs))

    # SolutionQuality subclasses expose .validate()
    if isinstance(target, SolutionQuality):
        return SolverDiagnosticRecord.from_quality_report(target.validate(**kwargs))

    # Try post-hoc zero-network audit_result when supported
    from puremacro.validation.audit import audit_result

    try:
        ar = audit_result(target, **kwargs)
        if any(r.status in ("passed", "failed") for r in ar.records):
            return SolverDiagnosticRecord.from_audit_report(ar)
    except Exception:
        pass

    # Fallback attribute introspection for general solver/estimator result dataclasses
    conv_raw = getattr(target, "converged", True)
    converged = True if conv_raw is None else bool(conv_raw)
    iters = int(getattr(target, "iterations", getattr(target, "n_iter", 0)) or 0)
    res_candidates = [
        getattr(target, attr, None)
        for attr in ("max_residual", "bellman_residual", "sup_norm", "residual_norm", "residual")
    ]
    max_res = 0.0
    for cand in res_candidates:
        if isinstance(cand, (int, float, np.floating, np.integer)):
            f_cand = float(cand)
            if math.isfinite(f_cand):
                max_res = abs(f_cand)
                break
    tol_val = getattr(target, "tol", getattr(target, "tolerance", 0.0))
    tol = float(tol_val) if isinstance(tol_val, (int, float, np.floating)) else 0.0
    is_acc = True if tol <= 0.0 else (max_res <= max(tol, 1e-3))

    return make_solver_diagnostic_record(
        converged=converged,
        iterations=iters,
        stopping_reason="converged" if converged else "not_converged",
        solver_method=type(target).__name__,
        tolerance=tol,
        is_accurate=is_acc,
        max_residual=max_res,
        residual_norm=max_res,
        residual_type="result_attribute",
        accuracy_tolerance=tol,
        is_supported=True,
        regime="interior",
        evidence={"result_type": f"{type(target).__module__}.{type(target).__name__}"},
    )


@dataclasses.dataclass(frozen=True)
class DiagnosticEnvelope(_TabularResultMixin):
    """Unified diagnostic envelope bridging ``SolverDiagnosticRecord``, ``QualityReport``, and ``AuditReport``."""

    record: SolverDiagnosticRecord
    subject: str = ""
    source_kind: str = "solver_diagnostics"
    quality_report: Any = None
    audit_report: Any = None

    @classmethod
    def from_any(cls, target: Any, **kwargs: Any) -> DiagnosticEnvelope:
        """Wrap any diagnostic report, ``DynamicModel``, or solved result into a ``DiagnosticEnvelope``."""
        from puremacro._quality import QualityReport, SolutionQuality
        from puremacro.solvers.diagnostics import SolverDiagnosticRecord
        from puremacro.validation._audit_report import AuditReport

        if isinstance(target, cls):
            return target
        if isinstance(target, SolverDiagnosticRecord):
            subj = str(target.evidence.get("subject", "SolverDiagnosticRecord"))
            return cls(record=target, subject=subj, source_kind="solver_diagnostics")
        if isinstance(target, QualityReport):
            rec = SolverDiagnosticRecord.from_quality_report(target)
            return cls(
                record=rec,
                subject=target.subject,
                source_kind="quality_report",
                quality_report=target,
            )
        if isinstance(target, AuditReport):
            rec = SolverDiagnosticRecord.from_audit_report(target)
            subj = str(target.metadata.get("result_type", "AuditReport"))
            return cls(
                record=rec,
                subject=subj,
                source_kind="audit_report",
                audit_report=target,
            )
        if isinstance(target, SolutionQuality):
            qr = target.validate(**kwargs)
            rec = SolverDiagnosticRecord.from_quality_report(qr)
            return cls(
                record=rec,
                subject=qr.subject,
                source_kind="solution_quality",
                quality_report=qr,
            )
        rec = extract_diagnostics_record(target, **kwargs)
        return cls(
            record=rec,
            subject=type(target).__name__,
            source_kind="result",
        )

    @property
    def overall_status(self) -> str:
        """Canonical 4-state status: ``PASS``, ``CONVERGED_INACCURATE``, ``UNSUPPORTED_REGIME``, or ``FAILED``."""
        return self.record.overall_status

    @property
    def is_pass(self) -> bool:
        """True iff ``overall_status == 'PASS'``."""
        return self.record.is_pass

    def diagnostics_record(self, **kwargs: Any) -> SolverDiagnosticRecord:
        """Return the underlying :class:`~puremacro.solvers.diagnostics.SolverDiagnosticRecord`."""
        return self.record

    def _as_summary_frame(self) -> pd.DataFrame:
        rows = [
            {"dimension": "overall", "metric": "overall_status", "value": self.record.overall_status},
            {"dimension": "overall", "metric": "subject", "value": self.subject or "SolverDiagnosticRecord"},
            {"dimension": "overall", "metric": "source_kind", "value": self.source_kind},
            {"dimension": "convergence", "metric": "converged", "value": self.record.convergence.converged},
            {"dimension": "convergence", "metric": "iterations", "value": self.record.convergence.iterations},
            {"dimension": "accuracy", "metric": "is_accurate", "value": self.record.accuracy.is_accurate},
            {"dimension": "accuracy", "metric": "max_residual", "value": self.record.accuracy.max_residual},
            {"dimension": "support", "metric": "is_supported", "value": self.record.support.is_supported},
            {"dimension": "support", "metric": "regime", "value": self.record.support.regime},
        ]
        return pd.DataFrame(rows, columns=["dimension", "metric", "value"])

    def summary(self) -> str:
        """Concise human-readable diagnostic summary."""
        prefix = f"{self.subject}: " if self.subject else ""
        return prefix + self.record.summary()
