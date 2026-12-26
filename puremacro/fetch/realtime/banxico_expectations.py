"""Banco de México (Banxico) SIE Private-Sector Expectations Vintage Archive.

Ingests **dated historical expectation vintages** from Banco de México's
*Encuesta sobre las Expectativas de los Especialistas en Economía del
Sector Privado* via the Banxico SIE REST API::

    https://www.banxico.org.mx/SieAPIRest/service/v1/series/{series_ids}/datos

In Banxico's expectations survey series, each observation's ``fecha``
(``DD/MM/YYYY``) is the **monthly survey release vintage** (`vintage`),
while the target reference period (`date`) is encoded either:
1. Explicitly per observation via ``periodo_referencia`` / ``target_date``;
2. Explicitly in the series title or ``target_map`` (e.g., ``"Expectativas
   PIB real 2025"`` -> ``2025-10-01`` / ``2025-01-01``, ``"2025-T2"`` ->
   ``2025-04-01``, ``"cierre de 2026"`` -> ``2026-12-01``); or
3. Relative to the survey month for rolling ``t`` / ``t+1`` year-end or
   12-month-ahead SIE expectations series (``year_offset=0`` for current-year
   series, ``year_offset=1`` for next-year series when a ``(t, t+1)`` pair of
   SIE series IDs such as ``"SR14138,SR14139"`` is requested).

Because multiple monthly survey rounds forecast the same target year or
quarter, a **single first-time download** yields a genuine multi-vintage
expectation-revision panel ``[date, vintage, value]`` persisted in SQLite
``realtime_vintages`` and exportable to ``.pmz`` cartridges.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
import urllib.parse
import urllib.request
import warnings

import pandas as pd

from ... import _cache_db, credentials
from ._base import (
    VINTAGE_COLUMNS,
    VINTAGE_SEMANTICS,
    VintagePanel,
    normalize_vintage_frame,
    register_provider,
)
from ._snapshot import (
    SNAPSHOT_COLUMNS,
    cached_snapshots,
    empty_snapshot,
    load_json,
    record_event,
    warn_skipped,
)
from .canary import (
    DRIFT_POLICIES,
    SchemaDriftError,
    SchemaDriftWarning,
    _brief,
    _coerce_json,
    _sample_observations,
    handle_drift,
)
from .cartridge import load_realtime_cartridge, pack_realtime_cartridge
from .catalog import BANXICO_EXPECTATIONS_SERIES, register_catalog

BANXICO_EXPECTATIONS_URL = (
    "https://www.banxico.org.mx/SieAPIRest/service/v1/series/{series_id}/datos"
)

BANXICO_EXPECTATIONS_SEMANTICS = (
    "Banco de México SIE Encuesta sobre las Expectativas de los Especialistas "
    "en Economía del Sector Privado. Each 'vintage' date is the monthly "
    "Banxico expectations survey edition ('fecha'), and 'date' is the forecast "
    "target period (fixed target year/quarter/month or year t / t+1 horizon). "
    "Revisions r_t = y_{t|v_2} - y_{t|v_1} measure consensus forecast revisions "
    "across successive monthly Banxico surveys."
)

_UA = "puremacro (real-time vintage reader)"
_MISSING_MARKERS = frozenset({"N/E", "NaN", "null", "None", ""})
_TITLE_YEAR_QUARTER_RE = re.compile(r"\b(20\d{2}|199\d)\s*[-\s/]?\s*(?:[TtQq]\s*([1-4]))\b")
_TITLE_YEAR_RE = re.compile(r"\b(20\d{2}|199\d)\b")
_NEXT_YEAR_HINTS = ("t+1", "siguiente año", "proximo año", "próximo año", "año siguiente")
_TWELVE_MONTH_HINTS = ("12 meses", "doce meses", "próximos 12", "siguientes 12")


def _parse_sie_date(text: str) -> pd.Timestamp | None:
    s = str(text or "").strip()
    if not s:
        return None
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 3 and len(parts[0]) == 2 and len(parts[1]) == 2 and len(parts[2]) == 4:
            try:
                return pd.to_datetime(s, format="%d/%m/%Y")
            except (ValueError, Exception):
                return None
    if "-" in s:
        parts = s.split("-")
        if len(parts) == 3 and len(parts[0]) == 4 and len(parts[1]) == 2 and len(parts[2]) == 2:
            try:
                return pd.to_datetime(s, format="%Y-%m-%d")
            except (ValueError, Exception):
                return None
    return None


def _infer_target_date(
    vintage_ts: pd.Timestamp,
    *,
    obs: Mapping[str, Any],
    titulo: str,
    series_idx: int,
    freq: str,
    explicit_target: str | pd.Timestamp | None,
) -> pd.Timestamp:
    """Resolve the forecast target reference date for one survey observation."""
    for key in ("periodo_referencia", "target_date", "fecha_objetivo"):
        raw_ref = obs.get(key)
        if raw_ref:
            s_ref = str(raw_ref).strip()
            m_yq = _TITLE_YEAR_QUARTER_RE.search(s_ref)
            if m_yq:
                yr, q = int(m_yq.group(1)), int(m_yq.group(2))
                return pd.Timestamp(year=yr, month=(q - 1) * 3 + 1, day=1)
            parsed = _parse_sie_date(s_ref)
            if parsed is not None:
                return parsed
            try:
                return pd.to_datetime(s_ref)
            except (ValueError, Exception):
                pass

    if explicit_target is not None:
        return pd.Timestamp(explicit_target)

    low_title = titulo.lower()
    m_yq_title = _TITLE_YEAR_QUARTER_RE.search(titulo)
    if m_yq_title:
        yr, q = int(m_yq_title.group(1)), int(m_yq_title.group(2))
        return pd.Timestamp(year=yr, month=(q - 1) * 3 + 1, day=1)

    m_yr_title = _TITLE_YEAR_RE.search(titulo)
    if m_yr_title:
        yr = int(m_yr_title.group(1))
        month = 10 if freq.upper() == "Q" else 12
        return pd.Timestamp(year=yr, month=month, day=1)

    if any(h in low_title for h in _TWELVE_MONTH_HINTS):
        shifted = vintage_ts + pd.DateOffset(months=12)
        return pd.Timestamp(year=shifted.year, month=shifted.month, day=1)

    year_offset = 1 if (any(h in low_title for h in _NEXT_YEAR_HINTS) or series_idx >= 1) else 0
    target_year = int(vintage_ts.year) + year_offset
    month = 10 if freq.upper() == "Q" else 12
    return pd.Timestamp(year=target_year, month=month, day=1)


def validate_banxico_expectations_payload(payload: Any) -> tuple[bool, str]:
    """Validate a Banxico SIE expectations JSON payload."""
    try:
        data = _coerce_json(payload)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return False, f"expected dict root, got {type(data).__name__}: {_brief(data)}"
    bmx = data.get("bmx")
    if not isinstance(bmx, dict):
        return False, "missing 'bmx' envelope object"
    series_list = bmx.get("series")
    if not isinstance(series_list, list) or len(series_list) == 0:
        return False, "missing or empty 'bmx.series' array"

    for s_idx, s_obj in enumerate(series_list):
        if not isinstance(s_obj, dict):
            return False, f"bmx.series[{s_idx}] is not an object"
        datos = s_obj.get("datos")
        if not isinstance(datos, list):
            return False, f"bmx.series[{s_idx}] missing or non-list 'datos'"
        for o_idx, obs in _sample_observations(datos):
            if not isinstance(obs, dict):
                return False, f"series[{s_idx}].datos[{o_idx}] is not an object"
            if "fecha" not in obs or "dato" not in obs:
                return False, f"series[{s_idx}].datos[{o_idx}] missing 'fecha' or 'dato'"
            f_str = str(obs["fecha"]).strip()
            if _parse_sie_date(f_str) is None:
                return False, (
                    f"series[{s_idx}].datos[{o_idx}] date {f_str!r} does not "
                    "match DD/MM/YYYY or YYYY-MM-DD"
                )
    return True, ""


def check_banxico_expectations_canary(
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Run Banxico expectations schema canary and apply ``on_drift`` policy."""
    policy = on_drift if on_drift is not None else ("raise" if raise_on_drift else "warn")
    if str(policy).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={policy!r} is not one of {DRIFT_POLICIES}")
    ok, reason = validate_banxico_expectations_payload(payload)
    if not ok:
        handle_drift("banxico_expectations", reason, policy, stacklevel=3)
    return ok, reason


def parse_banxico_expectations_json(
    raw: bytes | str | dict[str, Any],
    *,
    series_id: str = "",
    freq: str = "M",
    target_map: Mapping[str, str | pd.Timestamp] | None = None,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Parse Banxico SIE expectations JSON into multi-vintage ``[date, vintage, value]``."""
    if str(on_drift).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={on_drift!r} is not one of {DRIFT_POLICIES}")
    data = load_json(raw)
    if not data:
        return empty_snapshot()

    check_banxico_expectations_canary(data, on_drift=on_drift)

    bmx = data.get("bmx") if isinstance(data, dict) else None
    series_list = bmx.get("series") if isinstance(bmx, dict) else None
    if not isinstance(series_list, list) or not series_list:
        return empty_snapshot()

    records: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    skipped = 0
    total = 0
    for s_idx, s_obj in enumerate(series_list):
        if not isinstance(s_obj, dict):
            continue
        sid = str(s_obj.get("idSerie") or "").strip()
        titulo = str(s_obj.get("titulo") or "")
        explicit_target = target_map.get(sid) if (target_map and sid in target_map) else None
        datos = s_obj.get("datos")
        if not isinstance(datos, list):
            continue
        total += len(datos)
        for obs in datos:
            if not isinstance(obs, dict):
                skipped += 1
                continue
            f_str = str(obs.get("fecha") or "").strip()
            v_str = str(obs.get("dato") or "").strip()
            if not f_str or v_str in _MISSING_MARKERS:
                continue
            try:
                val = float(v_str.replace(",", ""))
            except ValueError:
                skipped += 1
                continue
            if not math.isfinite(val):
                continue
            vin_ts = _parse_sie_date(f_str)
            if vin_ts is None:
                try:
                    vin_ts = pd.to_datetime(f_str)
                except (ValueError, Exception):
                    skipped += 1
                    continue
            ref_ts = _infer_target_date(
                vin_ts,
                obs=obs,
                titulo=titulo,
                series_idx=s_idx,
                freq=freq,
                explicit_target=explicit_target,
            )
            records.append((ref_ts, vin_ts, val))

    warn_skipped("parse_banxico_expectations_json", skipped, total)
    if not records:
        return empty_snapshot()
    df = pd.DataFrame(records, columns=SNAPSHOT_COLUMNS)
    return (
        df.drop_duplicates(subset=["date", "vintage"], keep="last")
        .sort_values(["date", "vintage"])
        .reset_index(drop=True)
    )


def _build_banxico_expectations_url(
    series_id: str,
    *,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
) -> str:
    cleaned = ",".join(s.strip() for s in str(series_id).split(",") if s.strip())
    encoded = urllib.parse.quote(cleaned, safe=",")
    url = BANXICO_EXPECTATIONS_URL.format(series_id=encoded)
    if start_vintage is not None and end_vintage is not None:
        s_iso = pd.Timestamp(start_vintage).strftime("%Y-%m-%d")
        e_iso = pd.Timestamp(end_vintage).strftime("%Y-%m-%d")
        return f"{url}/{s_iso}/{e_iso}"
    return url


def fetch_banxico_expectations_vintages(
    series_id: str,
    *,
    token: str | None = None,
    freq: str = "M",
    target_map: Mapping[str, str | pd.Timestamp] | None = None,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Fetch Banxico SIE expectation vintages, store in SQLite, and fall back offline."""
    tok = token or credentials.get("banxico")
    if not tok:
        if use_cache:
            cached = cached_snapshots("banxico_expectations", "MEX", series_id)
            if not cached.empty:
                return cached
        credentials.require("banxico")
    assert tok is not None

    url = _build_banxico_expectations_url(
        series_id, start_vintage=start_vintage, end_vintage=end_vintage,
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Bmx-Token": tok, "Accept": "application/json"},
    )
    name = "fetch_banxico_expectations_vintages"
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
        df = parse_banxico_expectations_json(
            body,
            series_id=series_id,
            freq=freq,
            target_map=target_map,
            on_drift=on_drift,
        )
    except Exception as exc:
        if not use_cache:
            raise
        cached = cached_snapshots("banxico_expectations", "MEX", series_id)
        if cached.empty:
            raise
        category = SchemaDriftWarning if isinstance(exc, SchemaDriftError) else UserWarning
        warnings.warn(
            f"{name} failed ({exc}); falling back to cached vintages.",
            category,
            stacklevel=2,
        )
        record_event("banxico_expectations", "fallback", "sqlite_cache")
        return cached

    if not use_cache:
        return df

    if df.empty:
        cached = cached_snapshots("banxico_expectations", "MEX", series_id)
        if cached.empty:
            return df
        warnings.warn(
            f"{name} received empty observations; falling back to cached vintages.",
            UserWarning,
            stacklevel=2,
        )
        record_event("banxico_expectations", "fallback", "sqlite_cache")
        return cached

    store_df = df.assign(
        provider="banxico_expectations", country="MEX", series_id=series_id,
    )
    try:
        _cache_db.store_realtime_vintages(store_df)
    except Exception as exc:
        warnings.warn(
            f"{name}: could not store vintages in realtime_vintages ({exc}); "
            "returning live expectations only.",
            UserWarning,
            stacklevel=2,
        )
        record_event("banxico_expectations", "success", "none")
        return df
    record_event("banxico_expectations", "success", "none")
    if not history:
        return df
    cached = cached_snapshots("banxico_expectations", "MEX", series_id)
    return cached if not cached.empty else df


def fetch_banxico_expectations_panel(
    countries: Iterable[str],
    variables: Iterable[str],
    *,
    token: str | None = None,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
    **_ignored: Any,
) -> VintagePanel:
    """Registry entry point for Banxico SIE historical expectation vintages."""
    frames: list[pd.DataFrame] = []
    failed: dict[str, str] = {}
    for country in countries:
        if str(country).upper() != "MEX":
            continue
        for variable in variables:
            spec = BANXICO_EXPECTATIONS_SERIES.get(variable)
            if spec is None:
                continue
            try:
                long = fetch_banxico_expectations_vintages(
                    spec.series_id,
                    token=token,
                    freq=spec.freq or "M",
                    start_vintage=start_vintage,
                    end_vintage=end_vintage,
                    timeout=timeout,
                    use_cache=use_cache,
                    history=history,
                    on_drift=on_drift,
                )
            except Exception as exc:
                failed[f"{country}:{variable}"] = f"{type(exc).__name__}: {exc}"
                continue
            frames.append(
                normalize_vintage_frame(
                    long,
                    country="MEX",
                    variable=variable,
                    provider="banxico_expectations",
                    series_id=spec.series_id,
                    units=spec.units,
                )
            )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=VINTAGE_COLUMNS)
    )
    return VintagePanel(
        df=df, metadata={"provider": "banxico_expectations", "failed": failed},
    )


def export_banxico_expectations_cartridge(
    panel_or_df: VintagePanel | pd.DataFrame,
    path: str | Path,
    *,
    vintage: str | None = None,
    notes: str = "Banxico SIE historical private-sector expectations vintage cartridge",
) -> Path:
    """Export Banxico SIE expectation vintages to a portable ``.pmz`` cartridge."""
    return pack_realtime_cartridge(
        panel_or_df,
        path,
        source="Banco de Mexico SIE Encuesta de Expectativas",
        vintage=vintage,
        notes=notes,
    )


def load_banxico_expectations_cartridge(
    path: str | Path, *, verify: bool = True,
) -> VintagePanel:
    """Load a Banxico SIE expectations ``.pmz`` vintage cartridge."""
    return load_realtime_cartridge(path, verify=verify)


def _register() -> None:
    """Register Banxico expectations catalog, semantics, and provider."""
    VINTAGE_SEMANTICS["banxico_expectations"] = BANXICO_EXPECTATIONS_SEMANTICS
    register_catalog("banxico_expectations", {"MEX": BANXICO_EXPECTATIONS_SERIES})
    register_provider("banxico_expectations", fetch_banxico_expectations_panel, ["MEX"])


__all__ = [
    "BANXICO_EXPECTATIONS_URL",
    "BANXICO_EXPECTATIONS_SEMANTICS",
    "validate_banxico_expectations_payload",
    "check_banxico_expectations_canary",
    "parse_banxico_expectations_json",
    "fetch_banxico_expectations_vintages",
    "fetch_banxico_expectations_panel",
    "export_banxico_expectations_cartridge",
    "load_banxico_expectations_cartridge",
]
