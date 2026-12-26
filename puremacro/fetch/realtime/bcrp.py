"""Banco Central de Reserva del Perú (BCRPData) keyless REST real-time connector.

Retrieves Peruvian macroeconomic series from the open BCRPData REST API
(no API token required)::

    https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{series_id}/json

Documented BCRPData JSON envelope::

    {
      "config": {"title": "...", "series": [{"name": "...", "dec": "2"}]},
      "periods": [
        {"name": "T1.24", "values": ["145230.5"]},
        {"name": "Ene.2025", "values": ["112.34"]},
        {"name": "15.Set.25", "values": ["5.00"]}
      ]
    }

BCRP period labels use Spanish month abbreviations (including Peruvian
``"Set"`` for September alongside ``"Sep"``), quarterly ``"T1.24"`` /
``"T1.2024"`` tags, and ``"n.d."`` for unavailable observations.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Iterable
import urllib.parse
import urllib.request

import pandas as pd

from ._base import (
    VINTAGE_COLUMNS,
    VINTAGE_SEMANTICS,
    VintagePanel,
    normalize_vintage_frame,
    register_provider,
)
from ._snapshot import (
    empty_snapshot,
    fetch_snapshot_vintages,
    finish_snapshot,
    warn_skipped,
)
from .canary import DRIFT_POLICIES, _brief, _sample_observations, handle_drift
from .cartridge import load_realtime_cartridge, pack_realtime_cartridge
from .catalog import BCRP_SERIES, register_catalog

BCRP_API_URL = (
    "https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{series_id}/json"
)

BCRP_SEMANTICS = (
    "Banco Central de Reserva del Perú (BCRPData keyless REST API). "
    "Upstream overwrites series in place, so the vintage date is the local "
    "SNAPSHOT date: the day this machine fetched the series and stored it in "
    "the SQLite realtime_vintages cache. One vintage per stored snapshot; "
    "history begins with the first local fetch. Not a publication date."
)

_UA = "puremacro (real-time vintage reader)"

_SPANISH_MONTHS: dict[str, int] = {
    "ene": 1, "jan": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4, "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8, "aug": 8,
    "set": 9, "sep": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12, "dec": 12,
}

_MISSING_MARKERS = frozenset({"n.d.", "nd", "n/d", "null", "nan", "none", "-", ""})

_RE_QUARTER = re.compile(r"^[TtQq]([1-4])[\.\-/](\d{2}|\d{4})$")
_RE_YEAR_QUARTER = re.compile(r"^(\d{4})[\.\-/]?[TtQq]([1-4])$")
_RE_MONTH = re.compile(r"^([A-Za-zÁÉÍÓÚáéíóú]{3,4})[\.\-/](\d{2}|\d{4})$")
_RE_DAILY = re.compile(r"^(\d{1,2})[\.\-/]([A-Za-zÁÉÍÓÚáéíóú]{3,4})[\.\-/](\d{2}|\d{4})$")


def _expand_two_digit_year(yr_str: str) -> int:
    yr = int(yr_str)
    if len(yr_str) == 2:
        return 2000 + yr if yr <= 69 else 1900 + yr
    return yr


def _decode_bcrp_json(raw: Any) -> Any:
    """Decode BCRP JSON bytes/str (UTF-8 with Latin-1 fallback for accented headers)."""
    if isinstance(raw, (bytes, bytearray)):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        return json.loads(text) if text.strip() else None
    if isinstance(raw, str):
        return json.loads(raw) if raw.strip() else None
    if isinstance(raw, (dict, list)):
        return raw
    return None


def parse_bcrp_period(label: str) -> pd.Timestamp | None:
    """Parse a BCRPData period string (quarterly, monthly, daily, or ISO) to Timestamp."""
    text = str(label or "").strip()
    if not text:
        return None

    m_q = _RE_QUARTER.match(text)
    if m_q:
        q = int(m_q.group(1))
        year = _expand_two_digit_year(m_q.group(2))
        return pd.Timestamp(year=year, month=(q - 1) * 3 + 1, day=1)

    m_yq = _RE_YEAR_QUARTER.match(text)
    if m_yq:
        year = int(m_yq.group(1))
        q = int(m_yq.group(2))
        return pd.Timestamp(year=year, month=(q - 1) * 3 + 1, day=1)

    m_m = _RE_MONTH.match(text)
    if m_m:
        mon = _SPANISH_MONTHS.get(m_m.group(1).lower()[:3])
        if mon is not None:
            year = _expand_two_digit_year(m_m.group(2))
            return pd.Timestamp(year=year, month=mon, day=1)

    m_d = _RE_DAILY.match(text)
    if m_d:
        day = int(m_d.group(1))
        mon = _SPANISH_MONTHS.get(m_d.group(2).lower()[:3])
        if mon is not None:
            year = _expand_two_digit_year(m_d.group(3))
            try:
                return pd.Timestamp(year=year, month=mon, day=day)
            except ValueError:
                return None

    if text.isdigit() and len(text) == 4:
        return pd.Timestamp(year=int(text), month=1, day=1)

    try:
        ts = pd.to_datetime(text)
        return ts.tz_localize(None) if ts.tzinfo is not None else ts
    except (ValueError, Exception):
        return None


def validate_bcrp_payload(payload: Any) -> tuple[bool, str]:
    """Validate a BCRPData REST JSON response against its documented schema."""
    try:
        data = _decode_bcrp_json(payload)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return False, f"expected dict root, got {type(data).__name__}: {_brief(data)}"
    if "periods" not in data:
        return False, f"missing 'periods' array in BCRP response: {_brief(data)}"
    periods = data["periods"]
    if not isinstance(periods, list):
        return False, f"'periods' is not a list ({type(periods).__name__})"

    for idx, item in _sample_observations(periods):
        if not isinstance(item, dict):
            return False, f"periods[{idx}] is not an object"
        if "name" not in item or "values" not in item:
            return False, f"periods[{idx}] missing 'name' or 'values'"
        vals = item["values"]
        if not isinstance(vals, list) or len(vals) == 0:
            return False, f"periods[{idx}]['values'] must be a non-empty list"
        p_name = str(item["name"]).strip()
        if parse_bcrp_period(p_name) is None:
            return False, f"periods[{idx}] unparseable BCRP period label {p_name!r}"
    return True, ""


def check_bcrp_canary(
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Run BCRPData schema canary and apply ``on_drift`` policy."""
    policy = on_drift if on_drift is not None else ("raise" if raise_on_drift else "warn")
    if str(policy).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={policy!r} is not one of {DRIFT_POLICIES}")
    ok, reason = validate_bcrp_payload(payload)
    if not ok:
        handle_drift("bcrp", reason, policy, stacklevel=3)
    return ok, reason


def parse_bcrp_json(
    raw: bytes | str | dict[str, Any],
    *,
    series_id: str = "",
    vintage_date: str | pd.Timestamp | None = None,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Parse a BCRPData JSON response into tidy ``[date, vintage, value]``."""
    if str(on_drift).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={on_drift!r} is not one of {DRIFT_POLICIES}")
    data = _decode_bcrp_json(raw)
    if data is None or (isinstance(data, dict) and len(data) == 0):
        return empty_snapshot()

    check_bcrp_canary(data, on_drift=on_drift)

    if not isinstance(data, dict):
        return empty_snapshot()
    periods = data.get("periods")
    if not isinstance(periods, list) or not periods:
        return empty_snapshot()

    records: list[tuple[pd.Timestamp, float]] = []
    skipped = 0
    for item in periods:
        if not isinstance(item, dict):
            skipped += 1
            continue
        p_str = str(item.get("name") or "").strip()
        vals = item.get("values")
        if not p_str or not isinstance(vals, list) or len(vals) == 0:
            skipped += 1
            continue
        v_raw = str(vals[0] if vals[0] is not None else "").strip()
        if v_raw.lower() in _MISSING_MARKERS:
            continue
        try:
            val = float(v_raw.replace(",", ""))
        except ValueError:
            skipped += 1
            continue
        if not math.isfinite(val):
            continue
        dt_val = parse_bcrp_period(p_str)
        if dt_val is None:
            skipped += 1
            continue
        records.append((dt_val, val))

    warn_skipped("parse_bcrp_json", skipped, len(periods))
    return finish_snapshot(records, vintage_date)


def _build_bcrp_url(
    series_id: str,
    *,
    start_period: str | None = None,
    end_period: str | None = None,
) -> str:
    sid = urllib.parse.quote(str(series_id).strip(), safe="")
    url = BCRP_API_URL.format(series_id=sid)
    if start_period and end_period:
        s = urllib.parse.quote(str(start_period).strip(), safe="")
        e = urllib.parse.quote(str(end_period).strip(), safe="")
        return f"{url}/{s}/{e}"
    if start_period:
        s = urllib.parse.quote(str(start_period).strip(), safe="")
        return f"{url}/{s}"
    return url


def fetch_bcrp_vintages(
    series_id: str,
    *,
    start_period: str | None = None,
    end_period: str | None = None,
    vintage_date: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Fetch one BCRPData series and return its locally stored snapshot vintages."""
    url = _build_bcrp_url(
        series_id, start_period=start_period, end_period=end_period,
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept": "application/json"},
    )
    return fetch_snapshot_vintages(
        provider="bcrp",
        country="PER",
        series_id=series_id,
        request=req,
        parser=parse_bcrp_json,
        timeout=timeout,
        use_cache=use_cache,
        history=history,
        on_drift=on_drift,
        vintage_date=vintage_date,
    )


def fetch_bcrp_panel(
    countries: Iterable[str],
    variables: Iterable[str],
    *,
    start_period: str | None = None,
    end_period: str | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
    **_ignored: Any,
) -> VintagePanel:
    """Registry entry point for Banco Central de Reserva del Perú."""
    frames: list[pd.DataFrame] = []
    failed: dict[str, str] = {}
    for country in countries:
        if str(country).upper() != "PER":
            continue
        for variable in variables:
            spec = BCRP_SERIES.get(variable)
            if spec is None:
                continue
            try:
                long = fetch_bcrp_vintages(
                    spec.series_id,
                    start_period=start_period,
                    end_period=end_period,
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
                    country="PER",
                    variable=variable,
                    provider="bcrp",
                    series_id=spec.series_id,
                    units=spec.units,
                )
            )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=VINTAGE_COLUMNS)
    )
    return VintagePanel(df=df, metadata={"provider": "bcrp", "failed": failed})


def export_bcrp_cartridge(
    panel_or_df: VintagePanel | pd.DataFrame,
    path: str | Path,
    *,
    vintage: str | None = None,
    notes: str = "Banco Central de Reserva del Peru (BCRPData) real-time vintage cartridge",
) -> Path:
    """Export a Peru BCRP vintage panel or frame to a ``.pmz`` cartridge."""
    return pack_realtime_cartridge(
        panel_or_df,
        path,
        source="Banco Central de Reserva del Peru (BCRPData REST API)",
        vintage=vintage,
        notes=notes,
    )


def load_bcrp_cartridge(path: str | Path, *, verify: bool = True) -> VintagePanel:
    """Load a Peru BCRP ``.pmz`` vintage cartridge."""
    return load_realtime_cartridge(path, verify=verify)


def _register() -> None:
    """Register BCRP catalog, semantics, and provider."""
    VINTAGE_SEMANTICS["bcrp"] = BCRP_SEMANTICS
    register_catalog("bcrp", {"PER": BCRP_SERIES})
    register_provider("bcrp", fetch_bcrp_panel, ["PER"])


__all__ = [
    "BCRP_API_URL",
    "BCRP_SEMANTICS",
    "parse_bcrp_period",
    "validate_bcrp_payload",
    "check_bcrp_canary",
    "parse_bcrp_json",
    "fetch_bcrp_vintages",
    "fetch_bcrp_panel",
    "export_bcrp_cartridge",
    "load_bcrp_cartridge",
]
