"""Banco de la República / DANE (Colombia) SUAMECA real-time connector.

Retrieves Colombian macroeconomic series from Banco de la República's
open SUAMECA REST service (no API token required)::

    https://suameca.banrep.gov.co/estadisticas-economicas-back/rest/estadisticaEconomicaRestService/consultaInformacionSerie?idSerie={series_id}

SUAMECA publishes series payloads either as ``{"idSerie": ..., "data":
[[epoch_ms_or_iso, value], ...]}`` (Highcharts/SUAMECA time-value pairs)
or ``{"datos": [{"fecha": "YYYY-MM-DD" | "DD/MM/YYYY", "valor": 1.23}]}``.
Both documented envelopes are validated by :func:`validate_banrep_payload`
and normalized to tidy ``[date, vintage, value]`` snapshots.

Because SUAMECA overwrites historical series in place without an
observation-level publication timestamp, each fetch is persisted in the
local SQLite ``realtime_vintages`` table stamped with its capture date,
and offline ``.pmz`` cartridges are exported/imported via
:func:`export_banrep_cartridge` and :func:`load_banrep_cartridge`.
"""
from __future__ import annotations

import math
from pathlib import Path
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
    load_json,
    warn_skipped,
)
from .canary import DRIFT_POLICIES, _brief, _coerce_json, _sample_observations, handle_drift
from .cartridge import load_realtime_cartridge, pack_realtime_cartridge
from .catalog import BANREP_SERIES, register_catalog

BANREP_SUAMECA_URL = (
    "https://suameca.banrep.gov.co/estadisticas-economicas-back/rest/"
    "estadisticaEconomicaRestService/consultaInformacionSerie?idSerie={series_id}"
)

BANREP_SEMANTICS = (
    "Banco de la República SUAMECA / DANE REST time series (Colombia). "
    "Upstream overwrites series in place, so the vintage date is the local "
    "SNAPSHOT date: the day this machine fetched the series and stored it in "
    "the SQLite realtime_vintages cache. One vintage per stored snapshot; "
    "history begins with the first local fetch. Not a publication date."
)

_UA = "puremacro (real-time vintage reader)"
_MISSING_MARKERS = frozenset({"", "null", "None", "NaN", "nan", "N/A", "N/D", "-"})


def _parse_banrep_timestamp(raw_ts: Any) -> pd.Timestamp | None:
    """Parse an epoch-millisecond integer/float or ISO / DD/MM/YYYY date string."""
    if isinstance(raw_ts, bool) or raw_ts is None:
        return None
    if isinstance(raw_ts, (int, float)):
        if not math.isfinite(float(raw_ts)):
            return None
        # SUAMECA Highcharts timestamps are epoch milliseconds (or seconds if < 1e11)
        unit = "ms" if abs(float(raw_ts)) >= 1e10 else "s"
        try:
            ts = pd.to_datetime(float(raw_ts), unit=unit, utc=True)
            return ts.tz_localize(None).normalize()
        except (ValueError, OverflowError, Exception):
            return None
    text = str(raw_ts).strip()
    if not text:
        return None
    if text.lstrip("-").isdigit() and len(text.lstrip("-")) >= 9:
        val = float(text)
        unit = "ms" if abs(val) >= 1e10 else "s"
        try:
            return pd.to_datetime(val, unit=unit, utc=True).tz_localize(None).normalize()
        except (ValueError, OverflowError, Exception):
            return None
    if "/" in text:
        parts = text.split("/")
        if len(parts) == 3 and len(parts[0]) == 2 and len(parts[2]) == 4:
            try:
                return pd.to_datetime(text, format="%d/%m/%Y")
            except (ValueError, Exception):
                pass
    try:
        return pd.to_datetime(text).tz_localize(None) if pd.to_datetime(text).tzinfo else pd.to_datetime(text)
    except (ValueError, Exception):
        return None


def validate_banrep_payload(payload: Any) -> tuple[bool, str]:
    """Validate a Banco de la República SUAMECA JSON response payload."""
    try:
        data = _coerce_json(payload)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return False, f"expected dict root, got {type(data).__name__}: {_brief(data)}"

    if data.get("error") or data.get("codigoError"):
        return False, f"BanRep API error payload: {_brief(data)}"

    if "data" in data:
        items = data["data"]
        if not isinstance(items, list):
            return False, f"'data' is not a list ({type(items).__name__})"
        for idx, item in _sample_observations(items):
            if isinstance(item, (list, tuple)):
                if len(item) < 2:
                    return False, f"data[{idx}] pair has length {len(item)} (< 2)"
                if _parse_banrep_timestamp(item[0]) is None:
                    return False, f"data[{idx}][0] invalid timestamp {item[0]!r}"
            elif isinstance(item, dict):
                if "fecha" not in item or ("valor" not in item and "dato" not in item):
                    return False, f"data[{idx}] missing 'fecha' or 'valor'"
                if _parse_banrep_timestamp(item["fecha"]) is None:
                    return False, f"data[{idx}] invalid fecha {item['fecha']!r}"
            else:
                return False, f"data[{idx}] expected [timestamp, value] or object, got {type(item).__name__}"
        return True, ""

    if "datos" in data:
        items = data["datos"]
        if not isinstance(items, list):
            return False, f"'datos' is not a list ({type(items).__name__})"
        for idx, item in _sample_observations(items):
            if not isinstance(item, dict):
                return False, f"datos[{idx}] is not an object"
            if "fecha" not in item or ("valor" not in item and "dato" not in item):
                return False, f"datos[{idx}] missing 'fecha' or 'valor'"
            if _parse_banrep_timestamp(item["fecha"]) is None:
                return False, f"datos[{idx}] invalid fecha {item['fecha']!r}"
        return True, ""

    return False, "missing 'data' or 'datos' observation array in BanRep response"


def check_banrep_canary(
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Run BanRep schema canary and apply ``on_drift`` policy."""
    policy = on_drift if on_drift is not None else ("raise" if raise_on_drift else "warn")
    if str(policy).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={policy!r} is not one of {DRIFT_POLICIES}")
    ok, reason = validate_banrep_payload(payload)
    if not ok:
        handle_drift("banrep", reason, policy, stacklevel=3)
    return ok, reason


def parse_banrep_json(
    raw: bytes | str | dict[str, Any] | list[Any],
    *,
    series_id: str = "",
    vintage_date: str | pd.Timestamp | None = None,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Parse a BanRep SUAMECA JSON payload into tidy ``[date, vintage, value]``."""
    if str(on_drift).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={on_drift!r} is not one of {DRIFT_POLICIES}")
    data = load_json(raw)
    if data is None or (isinstance(data, dict) and len(data) == 0):
        return empty_snapshot()

    check_banrep_canary(data, on_drift=on_drift)

    if not isinstance(data, dict):
        return empty_snapshot()

    items = data.get("data") if isinstance(data.get("data"), list) else data.get("datos")
    if not isinstance(items, list) or not items:
        return empty_snapshot()

    records: list[tuple[pd.Timestamp, float]] = []
    skipped = 0
    for item in items:
        raw_d: Any = None
        raw_v: Any = None
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_d, raw_v = item[0], item[1]
        elif isinstance(item, dict):
            raw_d = item.get("fecha", item.get("date"))
            raw_v = item.get("valor", item.get("dato", item.get("value")))
        else:
            skipped += 1
            continue

        if raw_d is None or raw_v is None or str(raw_v).strip() in _MISSING_MARKERS:
            continue
        try:
            val = float(str(raw_v).strip().replace(",", "."))
        except (ValueError, TypeError):
            skipped += 1
            continue
        if not math.isfinite(val):
            continue
        dt_val = _parse_banrep_timestamp(raw_d)
        if dt_val is None:
            skipped += 1
            continue
        records.append((dt_val, val))

    warn_skipped("parse_banrep_json", skipped, len(items))
    return finish_snapshot(records, vintage_date)


def _build_banrep_url(series_id: str) -> str:
    encoded = urllib.parse.quote(str(series_id).strip(), safe="")
    return BANREP_SUAMECA_URL.format(series_id=encoded)


def fetch_banrep_vintages(
    series_id: str,
    *,
    vintage_date: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Fetch one BanRep SUAMECA series and return its stored snapshot vintages."""
    url = _build_banrep_url(series_id)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept": "application/json"},
    )
    return fetch_snapshot_vintages(
        provider="banrep",
        country="COL",
        series_id=series_id,
        request=req,
        parser=parse_banrep_json,
        timeout=timeout,
        use_cache=use_cache,
        history=history,
        on_drift=on_drift,
        vintage_date=vintage_date,
    )


def fetch_banrep_panel(
    countries: Iterable[str],
    variables: Iterable[str],
    *,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
    **_ignored: Any,
) -> VintagePanel:
    """Registry entry point for Banco de la República (Colombia)."""
    frames: list[pd.DataFrame] = []
    failed: dict[str, str] = {}
    for country in countries:
        if str(country).upper() != "COL":
            continue
        for variable in variables:
            spec = BANREP_SERIES.get(variable)
            if spec is None:
                continue
            try:
                long = fetch_banrep_vintages(
                    spec.series_id,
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
                    country="COL",
                    variable=variable,
                    provider="banrep",
                    series_id=spec.series_id,
                    units=spec.units,
                )
            )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=VINTAGE_COLUMNS)
    )
    return VintagePanel(df=df, metadata={"provider": "banrep", "failed": failed})


def export_banrep_cartridge(
    panel_or_df: VintagePanel | pd.DataFrame,
    path: str | Path,
    *,
    vintage: str | None = None,
    notes: str = "Banco de la Republica / DANE (Colombia) real-time vintage cartridge",
) -> Path:
    """Export a Colombia BanRep vintage panel or frame to a ``.pmz`` cartridge."""
    return pack_realtime_cartridge(
        panel_or_df,
        path,
        source="Banco de la Republica SUAMECA / DANE (Colombia)",
        vintage=vintage,
        notes=notes,
    )


def load_banrep_cartridge(path: str | Path, *, verify: bool = True) -> VintagePanel:
    """Load a Colombia BanRep ``.pmz`` vintage cartridge."""
    return load_realtime_cartridge(path, verify=verify)


def _register() -> None:
    """Register BanRep catalog, semantics, and provider."""
    VINTAGE_SEMANTICS["banrep"] = BANREP_SEMANTICS
    register_catalog("banrep", {"COL": BANREP_SERIES})
    register_provider("banrep", fetch_banrep_panel, ["COL"])


__all__ = [
    "BANREP_SUAMECA_URL",
    "BANREP_SEMANTICS",
    "validate_banrep_payload",
    "check_banrep_canary",
    "parse_banrep_json",
    "fetch_banrep_vintages",
    "fetch_banrep_panel",
    "export_banrep_cartridge",
    "load_banrep_cartridge",
]
