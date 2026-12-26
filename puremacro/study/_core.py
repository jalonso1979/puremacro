"""Study contracts and thin adapters over the 14 allowlisted LP and SVAR engines."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Literal
import warnings

import numpy as np
import pandas as pd
import scipy

from puremacro import __version__
from puremacro.reports import df_to_latex, df_to_markdown, df_to_typst
from puremacro.runtime import capabilities, store
from puremacro.structural.lp import _expected_grid
from .spec_io import (
    STUDY_METHODS,
    method_contract,
    spec_from_dict,
    spec_from_json,
    spec_to_dict,
    spec_to_json,
    thaw_options,
    validate_method_options,
)

if TYPE_CHECKING:
    from ._scenario import ScenarioResult


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _label(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an explicit nonempty string")


def _check_lang(lang: str) -> Literal["en", "es"]:
    if not isinstance(lang, str):
        raise ValueError(f"lang must be 'en' or 'es', got {type(lang).__name__}")
    norm = lang.strip().lower()
    if norm == "en":
        return "en"
    if norm == "es":
        return "es"
    raise ValueError(f"lang must be 'en' or 'es', got {lang!r}")


@dataclass(frozen=True)
class VariableSpec:
    """A column's transformation and final units; no units are inferred from its name.

    ``scale`` multiplies the transformed series. ``unit`` describes the series
    *after* transformation and scaling (for example percent log growth).
    """
    name: str
    unit: str
    transform: str = "identity"
    scale: float = 1.0

    def __post_init__(self) -> None:
        _label(self.name, "variable name")
        _label(self.unit, "variable unit")
        if self.transform not in {"identity", "log", "diff", "logdiff"}:
            raise ValueError("transform must be identity, log, diff or logdiff")
        if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)) or not math.isfinite(self.scale) or self.scale == 0:
            raise ValueError("scale must be finite and nonzero")


@dataclass(frozen=True)
class StudySpec:
    """Declarative fixed-lag study across 14 allowlisted LP and SVAR methods.

    Enforces explicit identification, estimand, and response conventions so
    incompatible estimands (e.g. conditional LP long-differences vs. recursive
    or proxy/sign SVAR level IRFs, or TWFE vs. DiD clean-control ATTs) can
    never be silently overlaid.
    """
    name: str
    method: str
    variables: tuple[VariableSpec, ...]
    responses: tuple[str, ...]
    shock: str
    frequency: str
    identification: str
    lags: int
    horizon: int
    shock_size: float
    controls: tuple[str, ...] = ()
    ordering: tuple[str, ...] = ()
    sample_start: str | None = None
    sample_end: str | None = None
    ci: float = 0.90
    seed: int = 0
    n_boot: int = 0
    instruments: tuple[str, ...] = ()
    entity_col: str | None = None
    time_col: str | None = None
    options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for name in ("name", "shock", "frequency", "identification"):
            _label(getattr(self, name), name)
        for name in ("variables", "responses", "controls", "ordering", "instruments"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise ValueError(f"{name} must be a sequence, not a string")
            object.__setattr__(self, name, tuple(value))
        if not self.variables or not all(isinstance(v, VariableSpec) for v in self.variables):
            raise ValueError("variables must contain VariableSpec instances")
        names = tuple(v.name for v in self.variables)
        if len(set(names)) != len(names):
            raise ValueError("variable names must be unique")
        for key in ("responses", "controls", "ordering", "instruments"):
            seq = getattr(self, key)
            if any(not isinstance(s, str) for s in seq) or len(set(seq)) != len(seq) or not set(seq) <= set(names):
                raise ValueError(f"{key} must contain unique declared variable names")
        if not self.responses or self.shock not in names:
            raise ValueError("responses and shock must be declared")

        contract = method_contract(self.method)
        _integer(self.lags, "lags", contract.min_lags)
        _integer(self.horizon, "horizon")
        _integer(self.seed, "seed")
        _integer(self.n_boot, "n_boot")
        if self.n_boot == 1:
            raise ValueError("bootstrap requires at least two draws, or zero for no intervals")

        frozen_opts = validate_method_options(
            self.method,
            self.options,
            declared_vars=names,
            horizon=self.horizon,
        )
        object.__setattr__(self, "options", frozen_opts)
        opts = thaw_options(frozen_opts)

        if self.identification not in contract.allowed_identifications:
            raise ValueError(
                f"method={self.method!r} requires identification in {contract.allowed_identifications}, "
                f"got {self.identification!r}"
            )
        if not contract.allows_ordering and self.ordering:
            raise ValueError(f"{self.method} does not accept a recursive ordering")
        if not contract.allows_controls and self.controls:
            raise ValueError(f"{self.method} does not accept separate exogenous controls")
        if not contract.allows_bootstrap and self.n_boot != 0:
            raise ValueError(f"{self.method} uses analytical/posterior intervals; n_boot must be zero")
        if contract.requires_instruments and not self.instruments:
            raise ValueError(f"{self.method} requires at least one declared instrument in 'instruments'")
        if not contract.requires_instruments and self.instruments:
            raise ValueError(f"{self.method} does not accept excluded instruments")

        if (self.entity_col is None) != (self.time_col is None):
            raise ValueError("entity_col and time_col must be provided together when declared")
        if self.entity_col is not None:
            _label(self.entity_col, "entity_col")
            _label(self.time_col, "time_col")
            if self.entity_col == self.time_col:
                raise ValueError("entity_col and time_col must be distinct")
            if self.entity_col in names or self.time_col in names:
                raise ValueError("entity_col and time_col identify panel coordinates and must not appear in variables")
        if contract.data_structure == "time_series" and self.entity_col is not None:
            raise ValueError(f"{self.method} is a time-series method and does not accept entity_col/time_col")

        # Role partitioning per family
        if self.method in ("lp", "la_lp", "bayesian_lp", "panel_lp", "panel_lp_dk", "cce_panel_lp", "lp_did", "distributional_lp"):
            if self.shock in self.responses or set(self.controls) & (set(self.responses) | {self.shock}):
                raise ValueError(f"{self.method} responses, shock and controls must be distinct")
            if set(names) != set(self.responses) | {self.shock} | set(self.controls):
                raise ValueError(f"every {self.method} variable must be a response, shock or control")
            if self.method == "distributional_lp":
                if len(self.responses) < 2:
                    raise ValueError("distributional_lp requires at least 2 cross-sectional bin/quantile responses")
                resp_units = {v.unit for v in self.variables if v.name in self.responses}
                if len(resp_units) != 1:
                    raise ValueError("distributional_lp responses must share a common cross-sectional unit")
                bw = opts.get("bin_widths")
                if bw is not None and len(bw) != len(self.responses):
                    raise ValueError("options.bin_widths length must match len(responses)")
                if opts.get("cov_type") == "driscoll_kraay" and self.identification == "observed_exogenous":
                    pass
            if self.method == "lp_did":
                shock_var = next(v for v in self.variables if v.name == self.shock)
                if shock_var.transform != "identity" or shock_var.scale != 1.0:
                    raise ValueError("lp_did binary treatment shock requires transform='identity' and scale=1.0")

        elif self.method in ("lp_iv", "panel_lp_iv"):
            roles = [set(self.responses), {self.shock}, set(self.controls), set(self.instruments)]
            if sum(len(r) for r in roles) != len(set().union(*roles)):
                raise ValueError(f"{self.method} responses, shock, controls and instruments must be pairwise disjoint")
            if set().union(*roles) != set(names):
                raise ValueError(f"every {self.method} variable must be a response, shock, control or instrument")

        elif self.method == "var_cholesky":
            if set(self.ordering) != set(names):
                raise ValueError("VAR requires ordering of every declared variable")

        elif self.method == "proxy_svar_ar":
            if len(self.instruments) != 1:
                raise ValueError("proxy_svar_ar requires exactly one external proxy in 'instruments'")
            proxy_col = self.instruments[0]
            if proxy_col == self.shock or proxy_col in self.responses:
                raise ValueError("proxy_svar_ar external instrument must be distinct from shock and responses")
            endo_set = set(names) - {proxy_col}
            if len(endo_set) < 2:
                raise ValueError("proxy_svar_ar requires at least 2 endogenous VAR variables")
            if self.ordering and set(self.ordering) != endo_set:
                raise ValueError("proxy_svar_ar ordering, when supplied, must list every endogenous variable")

        elif self.method in ("narrative_sign_svar", "sign_zero_arrw"):
            if len(names) < 2:
                raise ValueError(f"{self.method} requires at least 2 endogenous VAR variables")
            if self.ordering and set(self.ordering) != set(names):
                raise ValueError(f"{self.method} ordering, when supplied, must list every declared variable")
            shock_idx = int(opts.get("shock_index", 0))
            if shock_idx >= len(names):
                raise ValueError(f"options.shock_index={shock_idx} out of bounds for {len(names)} variables")

        if isinstance(self.shock_size, bool) or not isinstance(self.shock_size, (int, float)) or not math.isfinite(self.shock_size) or self.shock_size == 0:
            raise ValueError("shock_size must be finite and nonzero")
        if isinstance(self.ci, bool) or not isinstance(self.ci, (int, float)) or not 0 < self.ci < 1:
            raise ValueError("ci must be between zero and one")
        for bound in (self.sample_start, self.sample_end):
            if bound is not None:
                _label(bound, "sample bound")

    @property
    def response_convention(self) -> str:
        return method_contract(self.method).response_convention

    @property
    def estimand(self) -> str:
        return method_contract(self.method).estimand

    @property
    def options_dict(self) -> dict[str, Any]:
        return thaw_options(self.options)

    @property
    def is_panel(self) -> bool:
        contract = method_contract(self.method)
        if contract.data_structure == "panel":
            return True
        if contract.data_structure == "time_series_or_panel":
            opts = self.options_dict
            return self.entity_col is not None or opts.get("cov_type") == "driscoll_kraay" or self.identification == "panel_twfe_exogenous"
        return False

    @property
    def endogenous_variables(self) -> tuple[str, ...]:
        if self.ordering:
            return self.ordering
        inst = set(self.instruments)
        return tuple(v.name for v in self.variables if v.name not in inst)

    def to_dict(self) -> dict[str, Any]:
        """Return canonical JSON-safe dictionary representation of this ``StudySpec``."""
        return spec_to_dict(self)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize this ``StudySpec`` to strict RFC 8259 JSON."""
        return spec_to_json(self, indent=indent)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StudySpec:
        """Construct and validate a ``StudySpec`` from a dictionary."""
        return spec_from_dict(payload)

    @classmethod
    def from_json(cls, source: str | bytes | Path) -> StudySpec:
        """Construct and validate a ``StudySpec`` from a JSON string, bytes, or path."""
        return spec_from_json(source)


def _finite(frame: pd.DataFrame, name: str) -> None:
    """Never archive NaN/Inf numeric cells, complex values, or arbitrary objects."""
    for idx in range(frame.shape[1]):
        values = frame.iloc[:, idx]
        col_label = frame.columns[idx]
        if pd.api.types.is_numeric_dtype(values):
            if np.iscomplexobj(values.to_numpy()) or not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"{name}.{col_label} contains nonfinite or complex values")


def _encode(frame: pd.DataFrame, name: str) -> bytes:
    _finite(frame, name)
    payload = store.dumps_frame(frame)
    try:
        pd.testing.assert_frame_equal(frame, store.loads_frame(payload))
    except AssertionError as exc:
        raise ValueError(f"{name} cannot be recorded losslessly by the runtime frame codec: {exc}") from exc
    return payload


@dataclass(frozen=True)
class StudyResult:
    """Immutable snapshot. Frame and manifest accessors return independent copies.

    Numerical output is tidy: response, horizon, estimate, n_obs, unit,
    shock_unit, plus lower/upper/se when intervals were actually computed.
    ``audits`` are input/estimation diagnostics, not economic-validity tests.
    """
    spec: StudySpec
    _frames: tuple[tuple[str, bytes], ...]
    _manifest_json: str

    def __post_init__(self) -> None:
        if not isinstance(self.spec, StudySpec) or not isinstance(self._manifest_json, str):
            raise TypeError("study snapshots require a StudySpec and JSON manifest")
        frames = tuple(tuple(item) for item in self._frames)
        if any(len(item) != 2 or not isinstance(item[0], str) or not isinstance(item[1], bytes) for item in frames):
            raise TypeError("study frame snapshots must contain names and immutable bytes")
        object.__setattr__(self, "_frames", frames)

    def _frame(self, name: str) -> pd.DataFrame:
        return store.loads_frame(dict(self._frames)[name])

    @property
    def inputs(self) -> pd.DataFrame:
        """Selected raw input observations, before declared transformations."""
        return self._frame("inputs")

    @property
    def data(self) -> pd.DataFrame:
        return self._frame("data")

    @property
    def audits(self) -> pd.DataFrame:
        return self._frame("audits")

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self._manifest_json)

    def to_frame(self) -> pd.DataFrame:
        return self._frame("results")

    def to_markdown(self, *, lang: Literal["en", "es"] = "en") -> str:
        resolved_lang = _check_lang(lang)
        meta = self.manifest
        if resolved_lang == "es":
            assumptions = pd.DataFrame({
                "supuesto": list(meta["assumptions"]),
                "valor": list(meta["assumptions"].values()),
            })
            return (
                f"Estudio: {self.spec.name}\n\n"
                + df_to_markdown(assumptions, index=False)
                + "\n\n"
                + df_to_markdown(self.to_frame(), index=False)
                + "\n\nDiagnósticos (no certifican validez económica):\n\n"
                + df_to_markdown(self.audits, index=False)
                + f"\n\nSHA-256 del registro: {meta['record_sha256']}\n"
            )
        assumptions = pd.DataFrame({
            "assumption": list(meta["assumptions"]),
            "value": list(meta["assumptions"].values()),
        })
        return (
            f"Study: {self.spec.name}\n\n"
            + df_to_markdown(assumptions, index=False)
            + "\n\n"
            + df_to_markdown(self.to_frame(), index=False)
            + "\n\nDiagnostics (not economic validity):\n\n"
            + df_to_markdown(self.audits, index=False)
            + f"\n\nRecord SHA-256: {meta['record_sha256']}\n"
        )

    def to_latex(self) -> str:
        return df_to_latex(self.to_frame(), index=False)

    def to_typst(self) -> str:
        return df_to_typst(self.to_frame(), index=False)

    def to_json(self) -> str:
        """Manifest and tables; the portable archive additionally retains input frames."""
        return _json({"manifest": self.manifest, "results": self.to_frame().to_dict("records"),
                      "audits": self.audits.to_dict("records")})

    def write_report(self, directory: str | Path, *, lang: Literal["en", "es"] = "en") -> Path:
        """Create a new directory containing tables, assumptions and the full archive.

        The directory must not exist. Formatting reuses ``puremacro.reports``;
        the archive is the lossless record, whereas CSV is for presentation.
        """
        resolved_lang = _check_lang(lang)
        from ._archive import save_study
        archive = save_study(self)
        assert isinstance(archive, bytes)
        contents = {
            "report.md": self.to_markdown(lang=resolved_lang),
            "results.tex": self.to_latex(),
            "results.typ": self.to_typst(),
            "results.csv": self.to_frame().to_csv(index=False),
            "audits.csv": self.audits.to_csv(index=False),
            "manifest.json": self._manifest_json + "\n",
        }
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=False)
        for name, text in contents.items():
            (target / name).write_text(text, encoding="utf-8")
        (target / "study.pmstudy").write_bytes(archive)
        return target


@dataclass(frozen=True)
class StudyComparison:
    """Compatible studies; lag, method, and interval choices remain explicit per study."""
    studies: tuple[StudyResult | ScenarioResult, ...]
    comparison_note: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "studies", tuple(self.studies))
        _check_comparable(self.studies, self.comparison_note)

    def to_frame(self) -> pd.DataFrame:
        result = pd.concat(
            [
                s.to_frame().assign(
                    study=s.spec.name,
                    method=getattr(s.spec, "method", getattr(s.spec, "model", "scenario")),
                    lags=getattr(s.spec, "lags", None),
                    ci=getattr(s.spec, "ci", None),
                    n_boot=getattr(s.spec, "n_boot", None),
                )
                for s in self.studies
            ],
            ignore_index=True,
        )
        result.attrs = {
            "comparison_note": self.comparison_note,
            "scope": "Declared compatible quantities; economic equivalence is not certified.",
        }
        return result

    def to_markdown(self, *, lang: Literal["en", "es"] = "en") -> str:
        resolved_lang = _check_lang(lang)
        if resolved_lang == "es":
            note = f"Justificación de comparación: {self.comparison_note}\n\n" if self.comparison_note else ""
        else:
            note = f"Comparison rationale: {self.comparison_note}\n\n" if self.comparison_note else ""
        return note + "\n\n".join(s.to_markdown(lang=resolved_lang) for s in self.studies)

    def to_latex(self) -> str:
        return df_to_latex(self.to_frame(), index=False)

    def to_typst(self) -> str:
        return df_to_typst(self.to_frame(), index=False)


def _coerce_panel_time_index(values: pd.Series | pd.Index, frequency: str) -> pd.Index:
    if isinstance(values, pd.Series):
        raw_idx = pd.Index(values)
    else:
        raw_idx = values
    if isinstance(raw_idx, (pd.DatetimeIndex, pd.PeriodIndex)):
        return raw_idx
    if raw_idx.isna().any():
        raise ValueError("panel time values contain missing dates")
    # Try PeriodIndex first for period strings like '2020Q1' when frequency is a period code
    sample_first = str(raw_idx[0])
    if any(tok in sample_first.upper() for tok in ("Q",)) and "-" not in sample_first:
        try:
            return pd.PeriodIndex(raw_idx.astype(str), freq=frequency)
        except Exception:
            pass
    try:
        dt_idx = pd.DatetimeIndex(pd.to_datetime(raw_idx))
        if dt_idx.tz is not None:
            raise ValueError("panel timestamps must be timezone-naive")
        return dt_idx
    except Exception as exc:
        raise ValueError(f"panel time coordinate could not be parsed as dates/periods: {exc}") from exc


def _prepare_panel(data: pd.DataFrame, spec: StudySpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("data must be a nonempty DataFrame with unique columns")
    names = [v.name for v in spec.variables]
    work = data.copy(deep=True)
    if isinstance(work.index, pd.MultiIndex):
        if work.index.nlevels != 2:
            raise ValueError("panel MultiIndex must have exactly 2 levels (entity, time)")
        if set(work.columns) != set(names):
            raise ValueError("variables must declare every panel column exactly once")
        ent_name = spec.entity_col or (str(work.index.names[0]) if work.index.names[0] is not None else "entity")
        time_name = spec.time_col or (str(work.index.names[1]) if work.index.names[1] is not None else "date")
        if spec.entity_col is not None and work.index.names[0] is not None and str(work.index.names[0]) != spec.entity_col:
            raise ValueError(f"MultiIndex entity level {work.index.names[0]!r} does not match entity_col={spec.entity_col!r}")
        if spec.time_col is not None and work.index.names[1] is not None and str(work.index.names[1]) != spec.time_col:
            raise ValueError(f"MultiIndex time level {work.index.names[1]!r} does not match time_col={spec.time_col!r}")
        ent_vals = work.index.get_level_values(0)
        time_vals = _coerce_panel_time_index(work.index.get_level_values(1), spec.frequency)
        if ent_vals.isna().any() or time_vals.hasnans:
            raise ValueError("panel MultiIndex cannot contain missing entity or time coordinates")
        work.index = pd.MultiIndex.from_arrays([ent_vals, time_vals], names=[ent_name, time_name])
    else:
        if spec.entity_col is None or spec.time_col is None:
            raise ValueError(
                f"{spec.method} requires either a 2-level (entity, time) MultiIndex or explicit entity_col and time_col"
            )
        expected_cols = set(names) | {spec.entity_col, spec.time_col}
        if set(work.columns) != expected_cols:
            raise ValueError("variables plus entity_col/time_col must declare every input column exactly once")
        if work[spec.entity_col].isna().any() or work[spec.time_col].isna().any():
            raise ValueError("panel entity_col and time_col cannot contain missing values")
        ent_vals = pd.Index(work[spec.entity_col], name=spec.entity_col)
        time_vals = _coerce_panel_time_index(work[spec.time_col], spec.frequency).rename(spec.time_col)
        attrs_saved = copy_attrs = dict(work.attrs)
        work = work.loc[:, names].copy()
        work.index = pd.MultiIndex.from_arrays([ent_vals, time_vals], names=[spec.entity_col, spec.time_col])
        work.attrs = attrs_saved

    if work.index.has_duplicates:
        raise ValueError("panel (entity, time) coordinates must be unique")

    # Validate each entity's time grid before sorting across entities
    for ent, grp in work.groupby(level=0, sort=False):
        t_idx = grp.index.get_level_values(1)
        if not t_idx.is_unique or not t_idx.is_monotonic_increasing:
            raise ValueError(f"panel dates for entity {ent!r} must be unique and increasing")
        if not t_idx.equals(_expected_grid(t_idx, spec.frequency)):
            raise ValueError(f"panel entity {ent!r} must be consecutive at frequency {spec.frequency!r}")

    raw = work.loc[:, names].sort_index(level=[0, 1], sort_remaining=False).copy(deep=True)
    raw.attrs = dict(data.attrs)

    if spec.sample_start is not None or spec.sample_end is not None:
        t_all = raw.index.get_level_values(1)
        is_period = isinstance(t_all, pd.PeriodIndex)

        def _parse_bound(val: str | None, default_val: Any) -> Any:
            if val is None:
                return default_val
            parsed = pd.Period(val, freq=t_all.freq) if is_period else pd.Timestamp(val)
            if parsed not in t_all:
                raise ValueError(f"sample bound {val!r} is not an observation")
            return parsed

        start_b = _parse_bound(spec.sample_start, t_all.min())
        stop_b = _parse_bound(spec.sample_end, t_all.max())
        mask = (t_all >= start_b) & (t_all <= stop_b)
        raw_attrs = dict(raw.attrs)
        raw = raw.loc[mask].copy()
        raw.attrs = raw_attrs

    if raw.empty:
        raise ValueError("selected panel sample is empty")
    n_entities = raw.index.get_level_values(0).nunique()
    min_entities = 3 if (spec.method == "cce_panel_lp" and spec.options_dict.get("estimator") == "mean_group") else 2
    if n_entities < min_entities:
        raise ValueError(f"{spec.method} requires at least {min_entities} panel entities; got {n_entities}")
    if any(not pd.api.types.is_numeric_dtype(raw[c]) or pd.api.types.is_bool_dtype(raw[c]) for c in raw):
        raise ValueError("study inputs must be real numeric columns")

    _encode(raw, "inputs")

    if spec.method == "lp_did":
        d_vals = raw[spec.shock].to_numpy(dtype=float)
        if not set(np.unique(d_vals)) <= {0.0, 1.0}:
            raise ValueError(f"lp_did treatment column {spec.shock!r} must be binary 0/1")
        for ent, grp in raw.groupby(level=0, sort=False):
            d_ent = grp[spec.shock].to_numpy(dtype=float)
            if np.any((d_ent[:-1] == 1.0) & (d_ent[1:] == 0.0)):
                raise ValueError(f"lp_did requires absorbing treatment; 1->0 reversal in entity {ent!r}")

    transformed = raw.astype(float)
    has_diff = any(v.transform in {"diff", "logdiff"} for v in spec.variables)
    for v in spec.variables:
        series = transformed[v.name]
        if v.transform in {"log", "logdiff"}:
            if (series <= 0).any():
                raise ValueError(f"{v.name}: log transformation requires strictly positive values")
            series = pd.Series(np.log(series.to_numpy(dtype=float)), index=transformed.index, name=v.name)
        if v.transform in {"diff", "logdiff"}:
            series = series.groupby(level=0).diff()
        transformed[v.name] = series * v.scale

    if has_diff:
        keep_mask = transformed.groupby(level=0).cumcount() >= 1
        transformed = transformed.loc[keep_mask.to_numpy()].copy()
    if transformed.empty:
        raise ValueError("no panel observations remain after transformation")
    transformed.attrs = dict(raw.attrs)
    _finite(transformed, "transformed data")
    return raw, transformed


def _prepare(data: pd.DataFrame, spec: StudySpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    if spec.is_panel:
        return _prepare_panel(data, spec)
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("data must be a nonempty DataFrame with unique columns")
    names = [v.name for v in spec.variables]
    if set(data.columns) != set(names):
        raise ValueError("variables must declare every input column exactly once")
    if not isinstance(data.index, (pd.DatetimeIndex, pd.PeriodIndex)) or data.index.hasnans:
        raise ValueError("data require a DatetimeIndex or PeriodIndex without missing dates")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("data dates must be unique and increasing")
    if not data.index.equals(_expected_grid(data.index, spec.frequency)):
        raise ValueError("data must be consecutive at the declared frequency; missing periods cannot be compressed")
    raw = data.loc[:, names].copy(deep=True)
    if spec.sample_start is not None or spec.sample_end is not None:
        def bound(value: str | None, default: Any) -> Any:
            if value is None:
                return default
            parsed = pd.Period(value, freq=raw.index.freq) if isinstance(raw.index, pd.PeriodIndex) else pd.Timestamp(value)
            if parsed not in raw.index:
                raise ValueError(f"sample bound {value!r} is not an observation")
            return parsed
        start = bound(spec.sample_start, raw.index[0])
        stop = bound(spec.sample_end, raw.index[-1])
        raw = raw.loc[start:stop].copy()
    if raw.empty:
        raise ValueError("selected sample is empty")
    if any(not pd.api.types.is_numeric_dtype(raw[c]) or pd.api.types.is_bool_dtype(raw[c]) for c in raw):
        raise ValueError("study inputs must be real numeric columns")
    _encode(raw, "inputs")  # Validate metadata serialization before invoking any estimator.
    transformed = raw.astype(float)
    for v in spec.variables:
        series = transformed[v.name]
        if v.transform in {"log", "logdiff"}:
            if (series <= 0).any():
                raise ValueError(f"{v.name}: log transformation requires strictly positive values")
            series = np.log(series)
        if v.transform in {"diff", "logdiff"}:
            series = series.diff()
        transformed[v.name] = series * v.scale
    if any(v.transform in {"diff", "logdiff"} for v in spec.variables):
        transformed = transformed.iloc[1:].copy()
    if transformed.empty:
        raise ValueError("no observations remain after transformation")
    _finite(transformed, "transformed data")
    return raw, transformed


def _validate_design(data: pd.DataFrame, spec: StudySpec) -> None:
    """Check every design before any numerical fit, including every LP/VAR horizon."""
    opts = spec.options_dict
    if spec.is_panel:
        ent_counts = data.groupby(level=0).size()
        min_t = int(ent_counts.min())
        min_req = max(1, spec.lags) + spec.horizon + 2
        if min_t < min_req:
            raise ValueError(
                f"not enough within-entity observations ({min_t}) for lags={spec.lags} and horizon={spec.horizon}"
            )
        if float(np.std(data[spec.shock].to_numpy(dtype=float))) <= 0.0:
            raise ValueError(f"shock column {spec.shock!r} has zero variance")
        for z_col in spec.instruments:
            if float(np.std(data[z_col].to_numpy(dtype=float))) <= 0.0:
                raise ValueError(f"instrument column {z_col!r} has zero variance")
        return

    n = len(data)
    if spec.method in ("var_cholesky", "proxy_svar_ar", "narrative_sign_svar", "sign_zero_arrw"):
        endo_cols = list(spec.endogenous_variables)
        k = len(endo_cols)
        if n - spec.lags <= 1 + k * spec.lags:
            raise ValueError("not enough observations for VAR lags and covariance degrees of freedom")
        y = data.loc[:, endo_cols].to_numpy(dtype=float)
        design = np.column_stack(
            [np.ones(n - spec.lags)] + [y[spec.lags - lag:n - lag] for lag in range(1, spec.lags + 1)]
        )
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("VAR lag design is rank deficient")
        if spec.method == "proxy_svar_ar":
            z_eff = data[spec.instruments[0]].to_numpy(dtype=float)[spec.lags:]
            if len(z_eff) < 4 or float(np.std(z_eff)) <= 0.0:
                raise ValueError("proxy_svar_ar external instrument has insufficient effective observations or variance")
            bw = opts.get("bandwidth")
            if bw is not None and int(bw) >= len(z_eff):
                raise ValueError("proxy_svar_ar bandwidth must be less than effective proxy sample size")
        return

    extra = int(opts.get("extra_lags", 1)) if spec.method == "la_lp" else 0
    eff_lags = spec.lags + extra
    first = max(1, eff_lags)
    for response in spec.responses:
        for h in range(spec.horizon + 1):
            t = np.arange(first, n - h)
            if len(t) == 0:
                raise ValueError("not enough observations for every LP horizon/design")
            columns = [np.ones(len(t)), data[spec.shock].to_numpy(dtype=float)[t]]
            for lag in range(1, eff_lags + 1):
                lag_vars = (spec.shock, response, *spec.controls) if response != spec.shock else (spec.shock, *spec.controls)
                columns.extend(data[c].to_numpy(dtype=float)[t - lag] for c in lag_vars)
            columns.extend(data[c].to_numpy(dtype=float)[t] for c in spec.controls)
            design = np.column_stack(columns)
            need_hac = spec.method in ("lp", "lp_iv", "distributional_lp")
            if len(t) <= design.shape[1] or (need_hac and h + 1 >= len(t)):
                raise ValueError("not enough observations for every LP horizon/design/HAC bandwidth")
            if np.linalg.matrix_rank(design) < design.shape[1]:
                raise ValueError(f"LP design is rank deficient for {response}, horizon {h}")
            if spec.method == "lp_iv":
                fs_cols = [np.ones(len(t))]
                for lag in range(1, eff_lags + 1):
                    fs_cols.extend(data[c].to_numpy(dtype=float)[t - lag] for c in (spec.shock, response, *spec.controls))
                fs_cols.extend(data[c].to_numpy(dtype=float)[t] for c in (*spec.controls, *spec.instruments))
                fs_mat = np.column_stack(fs_cols)
                if len(t) <= fs_mat.shape[1] or np.linalg.matrix_rank(fs_mat) < fs_mat.shape[1]:
                    raise ValueError(f"LP-IV first-stage design is rank deficient for {response}, horizon {h}")


def _panel_effective_samples(frame: pd.DataFrame, *, offset: int, horizon: int, shrinks: bool = True) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    grp_counts = frame.groupby(level=0).size()
    t_by_ent = [grp.index.get_level_values(1) for _, grp in frame.groupby(level=0, sort=False)]
    for h in range(horizon + 1):
        drop_tail = h if shrinks else 0
        n_obs_h = int(sum(max(0, int(cnt) - offset - drop_tail) for cnt in grp_counts))
        starts = [t_idx[offset] for t_idx in t_by_ent if len(t_idx) > offset + drop_tail]
        ends = [t_idx[len(t_idx) - 1 - drop_tail] for t_idx in t_by_ent if len(t_idx) > offset + drop_tail]
        samples.append({
            "horizon": h,
            "start": str(min(starts)) if starts else str(frame.index.get_level_values(1).min()),
            "end": str(max(ends)) if ends else str(frame.index.get_level_values(1).max()),
            "n_obs": n_obs_h,
        })
    return samples


def run_study(data: pd.DataFrame, spec: StudySpec) -> StudyResult:
    """Run one explicit offline study across all 14 allowlisted methods.

    Never mutates inputs or global NumPy RNG state. Missing values, gapped
    dates, and rank-deficient designs fail closed before estimation.
    """
    if not isinstance(spec, StudySpec):
        raise TypeError("spec must be a StudySpec")
    raw, frame = _prepare(data, spec)
    _validate_design(frame, spec)
    opts = spec.options_dict
    units = {v.name: v.unit for v in spec.variables}
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, str]] = [
        {
            "check": "input_and_design",
            "status": "passed",
            "detail": "Regular dates, finite inputs, explicit transformations and full-rank designs checked.",
        },
        {
            "check": "identification",
            "status": "not_checked",
            "detail": "Identification is a declared economic assumption, not established by this workflow.",
        },
    ]
    samples: list[dict[str, Any]] = []
    numerical: dict[str, Any] = {}
    regressors_desc = ""
    inference = ""

    if spec.method == "lp":
        from puremacro.lp import lp_hac
        for response in spec.responses:
            lp_frame = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                lp_frame[key] = frame[name]
            fit = lp_hac(lp_frame, y="response", x="shock", horizons=range(spec.horizon + 1),
                         n_lags=spec.lags, controls=controls, alpha=1 - spec.ci)
            for h in range(spec.horizon + 1):
                entry = fit.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                rows.append(dict(response=response, horizon=h, estimate=float(entry["beta"]) * spec.shock_size,
                                 lower=lo, upper=hi, se=float(entry["se"]) * abs(spec.shock_size),
                                 n_obs=len(frame) - max(1, spec.lags) - h,
                                 unit=units[response], shock_unit=units[spec.shock]))
        for h in range(spec.horizon + 1):
            samples.append({"horizon": h, "start": str(frame.index[max(1, spec.lags)]),
                            "end": str(frame.index[len(frame) - h - 1]),
                            "n_obs": len(frame) - max(1, spec.lags) - h})
        regressors_desc = "constant, shock[t], lags of response/shock/controls, contemporaneous controls"
        inference = "Pointwise normal HAC intervals, Bartlett bandwidth h+1; no simultaneous coverage claim."

    elif spec.method == "la_lp":
        from puremacro.lp import la_lp
        extra_lags = int(opts.get("extra_lags", 1))
        p_aug = spec.lags + extra_lags
        offset = max(1, p_aug)
        for response in spec.responses:
            lp_frame = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                lp_frame[key] = frame[name]
            fit = la_lp(
                lp_frame, y="response", x="shock", horizons=range(spec.horizon + 1),
                n_lags=spec.lags, extra_lags=extra_lags, controls=controls or None, ci=spec.ci,
            )
            fit_indexed = fit.set_index("h") if "h" in fit.columns and fit.index.name != "h" else fit
            for h in range(spec.horizon + 1):
                entry = fit_indexed.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=len(frame) - offset - h,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        for h in range(spec.horizon + 1):
            samples.append({
                "horizon": h,
                "start": str(frame.index[offset]),
                "end": str(frame.index[len(frame) - h - 1]),
                "n_obs": len(frame) - offset - h,
            })
        numerical["extra_lags"] = extra_lags
        numerical["augmented_lags"] = p_aug
        regressors_desc = f"constant, shock[t], {p_aug} augmented lags of response/shock/controls, contemporaneous controls"
        inference = "Montiel Olea & Plagborg-Moller (2021) lag-augmented HC0 intervals; uniform over persistence."

    elif spec.method == "lp_iv":
        from puremacro.lp import lp_iv
        weak_robust = bool(opts.get("weak_iv_robust", True))
        offset = max(1, spec.lags)
        mop_f_vals: list[float] = []
        mop_cv10_val = 23.1086
        ar_types: dict[str, list[str]] = {}
        for response in spec.responses:
            lp_frame = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                lp_frame[key] = frame[name]
            inst_cols = [f"inst{i}" for i in range(len(spec.instruments))]
            for key, name in zip(inst_cols, spec.instruments):
                lp_frame[key] = frame[name]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                fit = lp_iv(
                    lp_frame, y="response", x="shock", z=inst_cols,
                    horizons=range(spec.horizon + 1), n_lags=spec.lags,
                    controls=controls, ci=spec.ci, weak_iv_robust=weak_robust,
                )
            fit_indexed = fit.set_index("h") if "h" in fit.columns and fit.index.name != "h" else fit
            ar_types[response] = []
            for h in range(spec.horizon + 1):
                entry = fit_indexed.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                if "mop_f" in entry and math.isfinite(float(entry["mop_f"])):
                    mop_f_vals.append(float(entry["mop_f"]))
                if "mop_cv_10" in entry and math.isfinite(float(entry["mop_cv_10"])):
                    mop_cv10_val = float(entry["mop_cv_10"])
                if "ar_set_type" in entry:
                    ar_types[response].append(str(entry["ar_set_type"]))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=len(frame) - offset - h,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        for h in range(spec.horizon + 1):
            samples.append({
                "horizon": h,
                "start": str(frame.index[offset]),
                "end": str(frame.index[len(frame) - h - 1]),
                "n_obs": len(frame) - offset - h,
            })
        min_mop = float(min(mop_f_vals)) if mop_f_vals else 0.0
        numerical.update(min_mop_effective_f=min_mop, mop_cv_10=mop_cv10_val, ar_set_types=ar_types)
        audit.append({
            "check": "weak_iv_first_stage",
            "status": "passed" if min_mop >= mop_cv10_val else "failed",
            "detail": f"Minimum Montiel Olea-Pflueger F_eff={min_mop:.4g} vs 10% bias cutoff {mop_cv10_val:.4g}.",
        })
        regressors_desc = "2SLS: shock[t] instrumented by declared instruments, conditional on lags and controls"
        inference = "Pointwise 2SLS Newey-West Bartlett HAC intervals (bandwidth h+1) with MOP F_eff diagnostic."

    elif spec.method == "bayesian_lp":
        from puremacro.lp import bayesian_lp
        prior_lambda = opts.get("prior_lambda", "ml")
        var_prior_lags = opts.get("var_prior_lags", None)
        train_frac = float(opts.get("training_fraction", 0.0))
        n_train = int(np.floor(train_frac * len(frame))) if train_frac > 0.0 else 0
        offset = n_train + max(1, spec.lags)
        log_mls: dict[str, float] = {}
        for response in spec.responses:
            ctl_df = frame.loc[:, list(spec.controls)] if spec.controls else None
            fit = bayesian_lp(
                y=frame[response],
                shock=frame[spec.shock],
                horizons=range(spec.horizon + 1),
                lags=spec.lags,
                controls=ctl_df,
                prior_lambda=prior_lambda,
                var_prior_lags=var_prior_lags,
                training_fraction=train_frac,
                ci=spec.ci,
                seed=spec.seed,
            )
            log_mls[response] = float(getattr(fit, "log_ml", 0.0))
            for h in range(spec.horizon + 1):
                entry = fit.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=len(frame) - offset - h,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        for h in range(spec.horizon + 1):
            samples.append({
                "horizon": h,
                "start": str(frame.index[offset]),
                "end": str(frame.index[len(frame) - h - 1]),
                "n_obs": len(frame) - offset - h,
            })
        numerical.update(prior_lambda=prior_lambda, training_fraction=train_frac, log_marginal_likelihood=log_mls)
        regressors_desc = "Bayesian NIG VAR-centered LP: intercept, shock[t], lags of response/shock/controls, controls"
        inference = "Exact Student-t marginal posterior credible intervals (Ferreira-Miranda-Agrippino-Ricco)."

    elif spec.method in ("panel_lp", "panel_lp_dk"):
        from puremacro.lp import panel_lp, panel_lp_dk
        ent_lvl = str(frame.index.names[0])
        time_lvl = str(frame.index.names[1])
        offset = max(1, spec.lags)
        samples = _panel_effective_samples(frame, offset=offset, horizon=spec.horizon, shrinks=True)
        cov_type = str(opts.get("cov_type", "cluster")) if spec.method == "panel_lp" else "driscoll-kraay"
        for response in spec.responses:
            p_df = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                p_df[key] = frame[name]
            if spec.method == "panel_lp_dk":
                fit = panel_lp_dk(
                    p_df, y="response", x="shock", horizons=range(spec.horizon + 1),
                    n_lags=spec.lags, controls=controls, ci=spec.ci,
                    entity_level=ent_lvl, time_level=time_lvl,
                )
            else:
                fit = panel_lp(
                    p_df, y="response", x="shock", horizons=range(spec.horizon + 1),
                    n_lags=spec.lags, controls=controls, ci=spec.ci,
                    entity_level=ent_lvl, time_level=time_lvl, cov_type=cov_type,
                )
            fit_indexed = fit.set_index("h") if "h" in fit.columns and fit.index.name != "h" else fit
            for h in range(spec.horizon + 1):
                entry = fit_indexed.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=samples[h]["n_obs"],
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        numerical.update(n_entities=int(frame.index.get_level_values(0).nunique()), cov_type=cov_type)
        regressors_desc = "two-way entity and time fixed effects, shock[i,t], within-entity lags and controls"
        inference = (
            "Driscoll-Kraay cross-sectionally and serially robust HAC intervals."
            if (spec.method == "panel_lp_dk" or cov_type in ("driscoll-kraay", "dk"))
            else "Entity-clustered sandwich confidence intervals."
        )

    elif spec.method == "panel_lp_iv":
        from puremacro.lp import panel_lp_iv
        ent_lvl = str(frame.index.names[0])
        time_lvl = str(frame.index.names[1])
        offset = max(1, spec.lags)
        samples = _panel_effective_samples(frame, offset=offset, horizon=spec.horizon, shrinks=True)
        fs_f_vals: list[float] = []
        for response in spec.responses:
            p_df = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                p_df[key] = frame[name]
            inst_cols = [f"inst{i}" for i in range(len(spec.instruments))]
            for key, name in zip(inst_cols, spec.instruments):
                p_df[key] = frame[name]
            fit = panel_lp_iv(
                p_df, y="response", x="shock", z=inst_cols,
                horizons=range(spec.horizon + 1), n_lags=spec.lags, controls=controls,
                ci=spec.ci, entity_level=ent_lvl, time_level=time_lvl,
            )
            fit_indexed = fit.set_index("h") if "h" in fit.columns and fit.index.name != "h" else fit
            for h in range(spec.horizon + 1):
                entry = fit_indexed.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                if "first_stage_f" in entry and math.isfinite(float(entry["first_stage_f"])):
                    fs_f_vals.append(float(entry["first_stage_f"]))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=samples[h]["n_obs"],
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        min_fs_f = float(min(fs_f_vals)) if fs_f_vals else 0.0
        numerical.update(n_entities=int(frame.index.get_level_values(0).nunique()), min_first_stage_f=min_fs_f)
        audit.append({
            "check": "weak_iv_first_stage",
            "status": "passed" if min_fs_f >= 10.0 else "failed",
            "detail": f"Minimum entity-clustered first-stage Wald F={min_fs_f:.4g} (rule-of-thumb threshold 10.0).",
        })
        regressors_desc = "two-way entity and time FE 2SLS: shock[i,t] instrumented by declared instruments + lags/controls"
        inference = "Entity-clustered two-way FE 2SLS sandwich intervals."

    elif spec.method == "cce_panel_lp":
        from puremacro.lp import cce_panel_lp
        ent_lvl = str(frame.index.names[0])
        time_lvl = str(frame.index.names[1])
        cce_est = str(opts.get("estimator", "pooled"))
        min_obs_opt = opts.get("min_obs", None)
        offset = max(1, spec.lags)
        samples = _panel_effective_samples(frame, offset=offset, horizon=spec.horizon, shrinks=True)
        for response in spec.responses:
            p_df = pd.DataFrame({"response": frame[response], "shock": frame[spec.shock]}, index=frame.index)
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                p_df[key] = frame[name]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                fit = cce_panel_lp(
                    p_df, y="response", x="shock", horizons=range(spec.horizon + 1),
                    n_lags=spec.lags, controls=controls, estimator=cce_est,  # type: ignore[arg-type]
                    min_obs=min_obs_opt, ci=spec.ci,
                    entity_level=ent_lvl, time_level=time_lvl,
                )
            fit_indexed = fit.set_index("h") if "h" in fit.columns and fit.index.name != "h" else fit
            n_obs_meta = fit.attrs.get("specification", {}).get("n_obs_by_horizon", {})
            for h in range(spec.horizon + 1):
                entry = fit_indexed.loc[h]
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                n_obs_val = int(n_obs_meta.get(h, samples[h]["n_obs"]))
                samples[h]["n_obs"] = n_obs_val
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=n_obs_val,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        numerical.update(n_entities=int(frame.index.get_level_values(0).nunique()), cce_estimator=cce_est)
        regressors_desc = f"Pesaran (2006) CCE ({cce_est}): entity intercepts, cross-sectional averages, shock, lags, controls"
        inference = (
            "Pesaran (2006) nonparametric cross-unit Mean Group intervals."
            if cce_est == "mean_group"
            else "Entity-clustered Pooled CCE sandwich intervals."
        )

    elif spec.method == "lp_did":
        from puremacro.lp import lp_did
        weights_mode = str(opts.get("weights", "equal"))
        clean_controls = bool(opts.get("clean_controls", True))
        t_all = frame.index.get_level_values(1)
        offset = 1 + spec.lags
        base_samples = _panel_effective_samples(frame, offset=offset, horizon=spec.horizon, shrinks=True)
        n_events_used = 0
        n_units_used = 0
        for r_idx, response in enumerate(spec.responses):
            flat_df = pd.DataFrame({
                "__unit__": frame.index.get_level_values(0),
                "__time__": t_all,
                "response": frame[response].to_numpy(dtype=float),
                "shock": frame[spec.shock].to_numpy(dtype=float),
            })
            controls = [f"control{i}" for i in range(len(spec.controls))]
            for key, name in zip(controls, spec.controls):
                flat_df[key] = frame[name].to_numpy(dtype=float)
            did_res = lp_did(
                flat_df, y="response", treat="shock", unit="__unit__", time="__time__",
                horizons=range(spec.horizon + 1), pre_window=0,
                clean_controls=clean_controls, weights=weights_mode,
                controls=controls, lags=spec.lags, ci=spec.ci,
            )
            n_events_used = int(did_res.n_events)
            n_units_used = int(did_res.n_units)
            post_df = did_res.post.set_index("h")
            for h in range(spec.horizon + 1):
                entry = post_df.loc[h]
                n_obs_h = int(entry["n_obs"])
                if n_obs_h <= 0 or not math.isfinite(float(entry["beta"])):
                    raise ValueError(f"lp_did has no identifying clean-control observations at horizon h={h}")
                if r_idx == 0:
                    base_samples[h]["n_obs"] = n_obs_h
                lo, hi = sorted((float(entry["lo"]) * spec.shock_size, float(entry["hi"]) * spec.shock_size))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(entry["beta"]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(entry["se"]) * abs(spec.shock_size),
                    n_obs=n_obs_h,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        samples = base_samples
        numerical.update(n_units=n_units_used, n_events=n_events_used, weights=weights_mode, clean_controls=clean_controls)
        regressors_desc = f"DGJT (2023) clean-control LP-DiD ({weights_mode} weights), time FE, {spec.lags} outcome-diff lags, controls"
        inference = "Unit-clustered clean-control event-study normal intervals."

    elif spec.method == "distributional_lp":
        from puremacro.lp import estimate_distributional_lp
        dist_type = str(opts.get("distribution_type", "shares"))
        enforce_add = bool(opts.get("enforce_adding_up", True))
        bw_opt = opts.get("bin_widths", None)
        cov_opt = str(opts.get("cov_type", "driscoll_kraay" if spec.is_panel else "hac"))
        offset = max(1, spec.lags)
        bin_keys = [f"bin{i}" for i in range(len(spec.responses))]
        controls = [f"control{i}" for i in range(len(spec.controls))]
        if spec.is_panel:
            samples = _panel_effective_samples(frame, offset=offset, horizon=spec.horizon, shrinks=True)
            d_df = pd.DataFrame({
                "__unit__": frame.index.get_level_values(0),
                "__time__": frame.index.get_level_values(1),
                "shock": frame[spec.shock].to_numpy(dtype=float),
            })
            for bk, rname in zip(bin_keys, spec.responses):
                d_df[bk] = frame[rname].to_numpy(dtype=float)
            for ck, cname in zip(controls, spec.controls):
                d_df[ck] = frame[cname].to_numpy(dtype=float)
            dist_fit = estimate_distributional_lp(
                d_df, shock="shock", bin_cols=bin_keys, horizons=range(spec.horizon + 1),
                n_lags=spec.lags, controls=controls, cov_type=cov_opt,
                unit_col="__unit__", time_col="__time__", ci=spec.ci,
                distribution_type=dist_type, bin_widths=bw_opt, enforce_adding_up=enforce_add,
            )
        else:
            for h in range(spec.horizon + 1):
                samples.append({
                    "horizon": h,
                    "start": str(frame.index[offset]),
                    "end": str(frame.index[len(frame) - h - 1]),
                    "n_obs": len(frame) - offset - h,
                })
            d_df = pd.DataFrame({"shock": frame[spec.shock]}, index=frame.index)
            for bk, rname in zip(bin_keys, spec.responses):
                d_df[bk] = frame[rname]
            for ck, cname in zip(controls, spec.controls):
                d_df[ck] = frame[cname]
            dist_fit = estimate_distributional_lp(
                d_df, shock="shock", bin_cols=bin_keys, horizons=range(spec.horizon + 1),
                n_lags=spec.lags, controls=controls, cov_type=cov_opt,
                ci=spec.ci, distribution_type=dist_type, bin_widths=bw_opt,
                enforce_adding_up=enforce_add,
            )
        for j_b, response in enumerate(spec.responses):
            for h in range(spec.horizon + 1):
                est_val = float(dist_fit.irf_matrix[h, j_b]) * spec.shock_size
                lo, hi = sorted((
                    float(dist_fit.ci_lower[h, j_b]) * spec.shock_size,
                    float(dist_fit.ci_upper[h, j_b]) * spec.shock_size,
                ))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=est_val, lower=lo, upper=hi,
                    se=float(dist_fit.se_matrix[h, j_b]) * abs(spec.shock_size),
                    n_obs=samples[h]["n_obs"],
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        add_err = float(dist_fit.adding_up_max_error)
        numerical.update(
            adding_up_max_error=add_err,
            distribution_type=dist_type,
            cov_type=cov_opt,
            enforce_adding_up=enforce_add,
        )
        audit.append({
            "check": "adding_up_conservation",
            "status": ("passed" if add_err <= 1e-10 else "failed") if enforce_add else "not_checked",
            "detail": f"Max cross-sectional adding-up error {add_err:.3e} (enforce_adding_up={enforce_add}).",
        })
        regressors_desc = f"Distributional LP ({dist_type}) across {len(spec.responses)} cross-sectional bins with shock, lags, controls"
        inference = f"Pointwise {cov_opt} intervals with orthogonal null-space adding-up projection."

    elif spec.method == "var_cholesky":
        from puremacro.var.estimate import companion, estimate_var
        from puremacro.var.identify.cholesky import cholesky_factor, cholesky_svar
        y = frame.loc[:, list(spec.ordering)].to_numpy()
        fit_var = estimate_var(y, spec.lags)
        impact = cholesky_factor(fit_var.Sigma)
        k = spec.ordering.index(spec.shock)
        factor = float(spec.shock_size / impact[k, k])
        fit_irf = cholesky_svar(y, p=spec.lags, horizon=spec.horizon, n_boot=spec.n_boot, ci=spec.ci, seed=spec.seed)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion(fit_var.A_list)))))
        numerical.update(spectral_radius=radius, impact_scale=factor, bootstrap_failures=fit_irf.n_fail)
        audit.append({"check": "var_stability", "status": "passed" if radius < 1 else "failed",
                      "detail": f"Companion spectral radius {radius:.12g}; threshold < 1."})
        audit.append({"check": "bootstrap", "status": "not_checked" if not spec.n_boot else ("failed" if fit_irf.n_fail else "passed"),
                      "detail": f"Requested {spec.n_boot}, rejected {fit_irf.n_fail} draws; existing engine drop/warn rules apply."})
        for response in spec.responses:
            j = spec.ordering.index(response)
            for h in range(spec.horizon + 1):
                row = dict(response=response, horizon=h, estimate=float(fit_irf.irf_point[h, j, k]) * factor,
                           n_obs=len(frame) - spec.lags, unit=units[response], shock_unit=units[spec.shock])
                if spec.n_boot:
                    lo, hi = sorted((float(fit_irf.irf_lower[h, j, k]) * factor, float(fit_irf.irf_upper[h, j, k]) * factor))
                    row.update(lower=lo, upper=hi)
                rows.append(row)
        samples = [{"horizon": h, "start": str(frame.index[spec.lags]), "end": str(frame.index[-1]),
                    "n_obs": len(frame) - spec.lags} for h in range(spec.horizon + 1)]
        regressors_desc = "constant and lags of all variables in the recursive ordering"
        inference = ("Residual-bootstrap pointwise percentile intervals; normalization fixed at the point-estimate impact, not renormalized per draw."
                     if spec.n_boot else "No uncertainty intervals requested (n_boot=0).")

    elif spec.method == "proxy_svar_ar":
        from puremacro.var.estimate import companion, estimate_var
        from puremacro.var.identify.proxy_robust import proxy_svar_ar_set
        endo = list(spec.endogenous_variables)
        Y_df = frame.loc[:, endo]
        z_series = frame[spec.instruments[0]]
        norm_idx = endo.index(spec.shock)
        hac_opt = str(opts.get("hac", "newey_west"))
        bw_opt = opts.get("bandwidth", None)
        fit_var = estimate_var(Y_df.to_numpy(dtype=float), spec.lags)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion(fit_var.A_list)))))
        first_stage_f = 0.0
        ar_sets_diag: dict[str, list[dict[str, Any]]] = {}
        for response in spec.responses:
            t_idx = endo.index(response)
            ar_res = proxy_svar_ar_set(
                Y_df, z_series, p=spec.lags, horizon=spec.horizon,
                target_var=t_idx, normalize_var=norm_idx,
                level=spec.ci, hac=hac_opt, bandwidth=bw_opt,
            )
            first_stage_f = float(ar_res.first_stage_F)
            ar_sets_diag[response] = []
            for h in range(spec.horizon + 1):
                lo, hi = sorted((
                    float(ar_res.dm_lower[h]) * spec.shock_size,
                    float(ar_res.dm_upper[h]) * spec.shock_size,
                ))
                ep0 = float(ar_res.endpoints[h, 0]) * spec.shock_size
                ep1 = float(ar_res.endpoints[h, 1]) * spec.shock_size
                ar_sets_diag[response].append({
                    "horizon": h,
                    "set_type": str(ar_res.set_type[h]),
                    "endpoints": [
                        ep0 if math.isfinite(ep0) else None,
                        ep1 if math.isfinite(ep1) else None,
                    ],
                })
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=float(ar_res.point[h]) * spec.shock_size,
                    lower=lo, upper=hi,
                    se=float(ar_res.se[h]) * abs(spec.shock_size),
                    n_obs=len(frame) - spec.lags,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        samples = [{"horizon": h, "start": str(frame.index[spec.lags]), "end": str(frame.index[-1]),
                    "n_obs": len(frame) - spec.lags} for h in range(spec.horizon + 1)]
        numerical.update(
            spectral_radius=radius,
            first_stage_F=first_stage_f,
            hac=hac_opt,
            ar_confidence_sets=ar_sets_diag,
        )
        audit.append({
            "check": "var_stability",
            "status": "passed" if radius < 1 else "failed",
            "detail": f"Companion spectral radius {radius:.12g}; threshold < 1.",
        })
        audit.append({
            "check": "weak_iv_first_stage",
            "status": "passed" if first_stage_f >= 23.1086 else "failed",
            "detail": f"Olea-Pflueger first-stage effective F={first_stage_f:.4g} vs 10% cutoff 23.11.",
        })
        regressors_desc = "VAR(p) on endogenous variables with external proxy instrument moment identification"
        inference = "Plug-in delta-method HAC intervals in results table + exact Montiel Olea-Stock-Watson (2021) quadratic AR sets in numerical_diagnostics."

    elif spec.method == "narrative_sign_svar":
        from puremacro.var.estimate import companion, estimate_var
        from puremacro.var.identify.narrative_sign import NarrativeRestriction, narrative_sign_svar
        endo = list(spec.endogenous_variables)
        Y_df = frame.loc[:, endo]
        n_vars = len(endo)
        shock_col = int(opts.get("shock_index", 0))
        n_draws = int(opts.get("n_draws", spec.n_boot if spec.n_boot >= 2 else 500))
        n_weight_sims = int(opts.get("n_weight_sims", 250))
        bayes_draws = bool(opts.get("bayes_draws", False))

        sign_by_h: dict[int, np.ndarray] = {}
        for item in opts.get("sign_restrictions", []):
            h_r = int(item.get("horizon", 0))
            sh_r = int(item.get("shock", shock_col))
            v_idx = endo.index(str(item["variable"]))
            mat = sign_by_h.setdefault(h_r, np.zeros((n_vars, n_vars), dtype=int))
            mat[v_idx, sh_r] = int(item["sign"])
        sign_arg: Any = sign_by_h if sign_by_h else None

        narr_list: list[NarrativeRestriction] = []
        for item in opts.get("narrative_restrictions", []):
            var_raw = item.get("variable")
            var_idx = endo.index(var_raw) if isinstance(var_raw, str) else var_raw
            narr_list.append(NarrativeRestriction(
                kind=str(item["kind"]),
                date=item["date"],
                shock=int(item.get("shock", shock_col)),
                sign=item.get("sign"),
                variable=var_idx,
                window=int(item.get("window", 0)),
                dominance=str(item.get("dominance", "most")),
                min_magnitude=item.get("min_magnitude"),
                max_magnitude=item.get("max_magnitude"),
            ))

        fit_var = estimate_var(Y_df.to_numpy(dtype=float), spec.lags)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion(fit_var.A_list)))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ns_res = narrative_sign_svar(
                Y_df, p=spec.lags, sign_matrix=sign_arg, restrictions=narr_list,
                horizon=spec.horizon, bayes_draws=bayes_draws,
                n_draws=n_draws, n_weight_sims=n_weight_sims,
                ci=spec.ci, seed=spec.seed,
            )
        irf_med = getattr(ns_res, "irf_median", getattr(ns_res, "irf_point", None))
        if irf_med is None:
            raise RuntimeError("narrative_sign_svar returned neither irf_median nor irf_point.")
        for response in spec.responses:
            j = endo.index(response)
            for h in range(spec.horizon + 1):
                est = float(irf_med[h, j, shock_col]) * spec.shock_size
                lo, hi = sorted((
                    float(ns_res.irf_lower[h, j, shock_col]) * spec.shock_size,
                    float(ns_res.irf_upper[h, j, shock_col]) * spec.shock_size,
                ))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=est, lower=lo, upper=hi,
                    n_obs=len(frame) - spec.lags,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        samples = [{"horizon": h, "start": str(frame.index[spec.lags]), "end": str(frame.index[-1]),
                    "n_obs": len(frame) - spec.lags} for h in range(spec.horizon + 1)]
        n_acc = int(getattr(ns_res, "n_accepted", len(ns_res.weights)))
        ess_val = float(getattr(ns_res, "ess", float(np.sum(ns_res.weights) ** 2 / np.sum(ns_res.weights ** 2))))
        numerical.update(
            spectral_radius=radius,
            n_draws=n_draws,
            n_accepted=n_acc,
            ess=ess_val,
            bayes_draws=bayes_draws,
            shock_index=shock_col,
        )
        audit.append({
            "check": "var_stability",
            "status": "passed" if radius < 1 else "failed",
            "detail": f"Companion spectral radius {radius:.12g}; threshold < 1.",
        })
        audit.append({
            "check": "narrative_importance_sampling",
            "status": "passed" if ess_val >= 5.0 else "failed",
            "detail": f"Accepted {n_acc}/{n_draws} Haar draws with AD-RR importance-weight Kish ESS={ess_val:.2f}.",
        })
        regressors_desc = "VAR(p) identified via Haar rotations + traditional sign and AD-RR (2018) narrative restrictions"
        inference = "Antolin-Diaz & Rubio-Ramirez (2018) 1/omega importance-weighted pointwise percentiles (1-SD structural shock scaled by shock_size)."

    elif spec.method == "sign_zero_arrw":
        from puremacro.var.estimate import companion, estimate_var
        from puremacro.var.identify.arrw import sign_zero_arrw
        endo = list(spec.endogenous_variables)
        Y_df = frame.loc[:, endo]
        shock_col = int(opts.get("shock_index", 0))
        n_draws = int(opts.get("n_draws", spec.n_boot if spec.n_boot >= 2 else 100))
        max_attempts = opts.get("max_attempts", None)
        prior_mode = str(opts.get("prior", "flat_niw"))
        weights_mode = str(opts.get("weights", "importance"))

        signs_map: dict[tuple[int, int, int], int] = {}
        for item in opts.get("sign_restrictions", []):
            h_r = int(item.get("horizon", 0))
            sh_r = int(item.get("shock", shock_col))
            v_idx = endo.index(str(item["variable"]))
            signs_map[(h_r, v_idx, sh_r)] = int(item["sign"])

        zeros_list: list[tuple[int, int, int]] = []
        for item in opts.get("zero_restrictions", []):
            h_r = int(item.get("horizon", 0))
            sh_r = int(item.get("shock", shock_col))
            v_idx = endo.index(str(item["variable"]))
            zeros_list.append((h_r, v_idx, sh_r))

        fit_var = estimate_var(Y_df.to_numpy(dtype=float), spec.lags)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion(fit_var.A_list)))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arrw_res = sign_zero_arrw(
                Y_df, p=spec.lags,
                signs=signs_map if signs_map else None,
                zeros=zeros_list if zeros_list else None,
                horizon=spec.horizon,
                n_draws=n_draws,
                max_attempts=max_attempts,
                prior=prior_mode,  # type: ignore[arg-type]
                weights=weights_mode,  # type: ignore[arg-type]
                ci=spec.ci,
                seed=spec.seed,
            )
        for response in spec.responses:
            j = endo.index(response)
            for h in range(spec.horizon + 1):
                est = float(arrw_res.irf_median[h, j, shock_col]) * spec.shock_size
                lo, hi = sorted((
                    float(arrw_res.irf_lower[h, j, shock_col]) * spec.shock_size,
                    float(arrw_res.irf_upper[h, j, shock_col]) * spec.shock_size,
                ))
                rows.append(dict(
                    response=response, horizon=h,
                    estimate=est, lower=lo, upper=hi,
                    n_obs=len(frame) - spec.lags,
                    unit=units[response], shock_unit=units[spec.shock],
                ))
        samples = [{"horizon": h, "start": str(frame.index[spec.lags]), "end": str(frame.index[-1]),
                    "n_obs": len(frame) - spec.lags} for h in range(spec.horizon + 1)]
        numerical.update(
            spectral_radius=radius,
            accepted_count=int(arrw_res.accepted_count),
            n_attempts=int(arrw_res.n_attempts),
            acceptance_rate=float(arrw_res.acceptance_rate),
            weight_ess=float(arrw_res.weight_ess),
            status=str(arrw_res.status),
            prior=prior_mode,
            weights_status=str(arrw_res.weights_status),
            shock_index=shock_col,
        )
        audit.append({
            "check": "var_stability",
            "status": "passed" if radius < 1 else "failed",
            "detail": f"OLS companion spectral radius {radius:.12g}; threshold < 1.",
        })
        audit.append({
            "check": "arrw_manifold_sampling",
            "status": "passed" if arrw_res.status == "complete" and arrw_res.weight_ess >= 5.0 else "failed",
            "detail": (
                f"ARRW status={arrw_res.status}, accepted={arrw_res.accepted_count}/{arrw_res.n_attempts}, "
                f"Kish ESS={arrw_res.weight_ess:.2f}."
            ),
        })
        regressors_desc = f"Bayesian SVAR(p) ({prior_mode}) under ARRW (2018) uniform sign + zero manifold restrictions"
        inference = "ARRW (2018) volume-element importance-weighted UNIW posterior percentiles."

    results = pd.DataFrame(rows)
    _finite(results, "results")
    audit.append({"check": "finite_output", "status": "passed", "detail": "Every exported numerical estimate and computed interval is finite."})
    frames = tuple((name, _encode(value, name)) for name, value in
                   (("inputs", raw), ("data", frame), ("results", results), ("audits", pd.DataFrame(audit))))
    caps = capabilities()
    specification = spec.to_dict()
    if spec.is_panel:
        raw_t = raw.index.get_level_values(1)
        tr_t = frame.index.get_level_values(1)
        raw_start, raw_end = str(raw_t.min()), str(raw_t.max())
        tr_start, tr_end = str(tr_t.min()), str(tr_t.max())
    else:
        raw_start, raw_end = str(raw.index[0]), str(raw.index[-1])
        tr_start, tr_end = str(frame.index[0]), str(frame.index[-1])

    manifest: dict[str, Any] = {
        "format": "puremacro-study",
        "schema_version": 3,
        "spec": specification,
        "spec_sha256": _hash(_json(specification).encode()),
        "frames": {name: {"sha256": _hash(payload), "bytes": len(payload)} for name, payload in frames},
        "versions": {
            "puremacro": __version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "runtime": {"host": caps.host, "device": caps.device},
        "sample": {
            "raw_start": raw_start,
            "raw_end": raw_end,
            "raw_n_obs": len(raw),
            "transformed_start": tr_start,
            "transformed_end": tr_end,
            "transformed_n_obs": len(frame),
            "effective_by_horizon": samples,
        },
        "assumptions": {
            "method": spec.method,
            "estimand": spec.estimand,
            "identification": spec.identification,
            "shock": spec.shock,
            "shock_size": spec.shock_size,
            "shock_unit": units[spec.shock],
            "response_convention": spec.response_convention,
            "frequency": spec.frequency,
            "lags": f"Fixed {spec.lags}; no automatic lag selection.",
            "regressors": regressors_desc,
            "inference": inference,
            "sample_policy": "Common transformed input window; actual estimator windows recorded per horizon.",
        },
        "numerical_diagnostics": numerical,
        "scope": "Conditional statistical responses; no economic-validity, causal-identification or global-accuracy certificate.",
    }
    manifest["record_sha256"] = _hash(_json(manifest).encode())
    return StudyResult(spec, frames, _json(manifest))


def compare_studies(*studies: StudyResult | ScenarioResult, comparison_note: str | None = None) -> StudyComparison:
    """Compare like estimands; reject mixed LP/VAR/DiD/IV conventions or unlike inputs."""
    return StudyComparison(tuple(studies), comparison_note)


def _check_comparable(studies: tuple[StudyResult | ScenarioResult, ...], comparison_note: str | None) -> None:
    from ._scenario import ScenarioResult
    if len(studies) < 2 or not all(isinstance(s, (StudyResult, ScenarioResult)) for s in studies):
        raise ValueError("comparison requires at least two study/scenario result objects")
    has_scenario = any(isinstance(s, ScenarioResult) for s in studies)
    if has_scenario:
        _label(comparison_note, "scenario comparison_note")
    if len({s.spec.name for s in studies}) != len(studies):
        raise ValueError("comparison study names must be unique")
    first = studies[0]

    def contract(s: StudyResult | ScenarioResult) -> dict[str, Any]:
        if isinstance(s, ScenarioResult):
            return {
                "variables": [
                    {"name": v.name, "unit": v.unit, "transform": v.transform, "scale": v.scale}
                    for v in s.spec.variables
                ],
                "responses": list(s.spec.responses),
                "shock": s.spec.shock,
                "frequency": s.spec.frequency,
                "identification": s.spec.identification,
                "horizon": s.spec.horizon,
                "shock_size": s.spec.shock_size,
                "response_convention": s.spec.response_convention,
            }
        d = s.spec.to_dict()
        if has_scenario:
            return {
                "variables": d["variables"],
                "responses": d["responses"],
                "shock": d["shock"],
                "frequency": d["frequency"],
                "identification": d["identification"],
                "horizon": d["horizon"],
                "shock_size": d["shock_size"],
                "response_convention": s.spec.response_convention,
            }
        for key in ("name", "method", "lags", "seed", "ci", "n_boot", "sample_start", "sample_end", "options"):
            d.pop(key, None)
        d["response_convention"] = s.spec.response_convention
        d["estimand"] = s.spec.estimand
        # Structural restriction sets define the identified shock in set-identified SVARs
        opts = s.spec.options_dict
        for id_opt in ("sign_restrictions", "narrative_restrictions", "zero_restrictions", "shock_index"):
            if id_opt in opts:
                d[id_opt] = opts[id_opt]
        return d

    reference = contract(first)
    for study in studies[1:]:
        candidate = contract(study)
        different = sorted(k for k in (set(reference) | set(candidate)) if reference.get(k) != candidate.get(k))
        if different:
            raise ValueError(
                f"unlike comparison contracts: {', '.join(different)}; "
                "incompatible estimands, identifications, or response conventions cannot be overlaid"
            )
        for key in ("inputs", "data"):
            if dict(first._frames)[key] != dict(study._frames)[key]:
                raise ValueError("comparison requires identical raw inputs, transformations, metadata and sample dates")
