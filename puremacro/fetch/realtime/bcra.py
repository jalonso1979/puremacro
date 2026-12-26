"""Banco Central de la República Argentina (BCRA) Estadísticas Monetarias connector.

Retrieves Argentine macroeconomic series from BCRA's open Estadísticas
Monetarias REST API v3.0 (no API token required)::

    https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{series_id}

BCRA v3.0 envelopes carry ``{"status": 200, "results": [{"idVariable": 6,
"detalle": [{"fecha": "YYYY-MM-DD", "valor": 32.0}, ...]}]}`` or flat
``results`` lists of ``{"idVariable": 6, "fecha": "YYYY-MM-DD", "valor": 32.0}``
records. Both v3.0 shapes are validated by :func:`validate_bcra_payload`
and parsed into tidy ``[date, vintage, value]`` snapshots persisted in
SQLite ``realtime_vintages``.
"""
from __future__ import annotations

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
    load_json,
    warn_skipped,
)
from .canary import DRIFT_POLICIES, _brief, _coerce_json, _sample_observations, handle_drift
from .cartridge import load_realtime_cartridge, pack_realtime_cartridge
from .catalog import BCRA_SERIES, register_catalog

BCRA_MONETARIAS_URL = (
    "https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{series_id}"
)

BCRA_SEMANTICS = (
    "Banco Central de la República Argentina (BCRA Estadísticas Monetarias "
    "REST API). Upstream overwrites series in place, so the vintage date is "
    "the local SNAPSHOT date: the day this machine fetched the series and "
    "stored it in the SQLite realtime_vintages cache. One vintage per stored "
    "snapshot; history begins with the first local fetch. Not a publication date."
)

_UA = "puremacro (real-time vintage reader)"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MISSING_MARKERS = frozenset({"", "null", "None", "NaN", "nan", "s/d", "S/D"})


def _extract_bcra_observations(data: dict[str, Any]) -> tuple[list[Any] | None, str]:
    """Extract observation list from BCRA v3.0 flat or nested ``detalle`` results."""
    results = data.get("results")
    if not isinstance(results, list):
        return None, "missing or non-list 'results' in BCRA response"
    if len(results) == 0:
        return [], ""
    first = results[0]
    if isinstance(first, dict) and "detalle" in first:
        detalle = first.get("detalle")
        if not isinstance(detalle, list):
            return None, f"results[0]['detalle'] is not a list ({type(detalle).__name__})"
        return detalle, ""
    return results, ""


def validate_bcra_payload(payload: Any) -> tuple[bool, str]:
    """Validate a BCRA Estadísticas Monetarias v3.0 JSON payload."""
    try:
        data = _coerce_json(payload)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return False, f"expected dict root, got {type(data).__name__}: {_brief(data)}"

    status = data.get("status")
    if status is not None and int(status) != 200:
        err_msgs = data.get("errorMessages") or _brief(data)
        return False, f"BCRA API returned non-200 status {status}: {err_msgs}"
    if "errorMessages" in data and data["errorMessages"] and "results" not in data:
        return False, f"BCRA API returned errorMessages: {_brief(data['errorMessages'])}"

    obs_list, err = _extract_bcra_observations(data)
    if obs_list is None:
        return False, err

    for idx, obs in _sample_observations(obs_list):
        if not isinstance(obs, dict):
            return False, f"results[{idx}] is not an object"
        if "fecha" not in obs or "valor" not in obs:
            return False, f"results[{idx}] missing 'fecha' or 'valor'"
        f_str = str(obs["fecha"]).strip()
        if not _ISO_DATE_RE.match(f_str):
            return False, f"results[{idx}] fecha {f_str!r} does not match YYYY-MM-DD"
        try:
            pd.to_datetime(f_str, format="%Y-%m-%d")
        except Exception as exc:
            return False, f"results[{idx}] invalid YYYY-MM-DD date {f_str!r}: {exc}"
    return True, ""


def check_bcra_canary(
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Run BCRA schema canary and apply ``on_drift`` policy."""
    policy = on_drift if on_drift is not None else ("raise" if raise_on_drift else "warn")
    if str(policy).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={policy!r} is not one of {DRIFT_POLICIES}")
    ok, reason = validate_bcra_payload(payload)
    if not ok:
        handle_drift("bcra", reason, policy, stacklevel=3)
    return ok, reason


def parse_bcra_json(
    raw: bytes | str | dict[str, Any],
    *,
    series_id: str = "",
    vintage_date: str | pd.Timestamp | None = None,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Parse a BCRA Estadísticas Monetarias JSON payload into ``[date, vintage, value]``."""
    if str(on_drift).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={on_drift!r} is not one of {DRIFT_POLICIES}")
    data = load_json(raw)
    if data is None or (isinstance(data, dict) and len(data) == 0):
        return empty_snapshot()

    check_bcra_canary(data, on_drift=on_drift)

    if not isinstance(data, dict):
        return empty_snapshot()
    obs_list, _ = _extract_bcra_observations(data)
    if not isinstance(obs_list, list) or not obs_list:
        return empty_snapshot()

    records: list[tuple[pd.Timestamp, float]] = []
    skipped = 0
    for obs in obs_list:
        if not isinstance(obs, dict):
            skipped += 1
            continue
        f_str = str(obs.get("fecha") or "").strip()
        v_raw = obs.get("valor")
        if not f_str or v_raw is None or str(v_raw).strip() in _MISSING_MARKERS:
            continue
        try:
            val = float(str(v_raw).strip().replace(",", "."))
        except (ValueError, TypeError):
            skipped += 1
            continue
        if not math.isfinite(val):
            continue
        try:
            if "/" in f_str and len(f_str.split("/")[0]) == 2:
                dt_val = pd.to_datetime(f_str, format="%d/%m/%Y")
            else:
                dt_val = pd.to_datetime(f_str)
        except (ValueError, Exception):
            skipped += 1
            continue
        records.append((dt_val, val))

    warn_skipped("parse_bcra_json", skipped, len(obs_list))
    return finish_snapshot(records, vintage_date)


def _build_bcra_url(
    series_id: str,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> str:
    sid = urllib.parse.quote(str(series_id).strip(), safe="")
    url = BCRA_MONETARIAS_URL.format(series_id=sid)
    params: dict[str, str] = {}
    if start_date is not None:
        params["desde"] = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    if end_date is not None:
        params["hasta"] = pd.Timestamp(end_date).strftime("%Y-%m-%d")
    if params:
        return f"{url}?{urllib.parse.urlencode(params)}"
    return url


def fetch_bcra_vintages(
    series_id: str,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    vintage_date: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Fetch one BCRA series and return its locally stored snapshot vintages."""
    url = _build_bcra_url(series_id, start_date=start_date, end_date=end_date)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept": "application/json"},
    )
    return fetch_snapshot_vintages(
        provider="bcra",
        country="ARG",
        series_id=series_id,
        request=req,
        parser=parse_bcra_json,
        timeout=timeout,
        use_cache=use_cache,
        history=history,
        on_drift=on_drift,
        vintage_date=vintage_date,
    )


def fetch_bcra_panel(
    countries: Iterable[str],
    variables: Iterable[str],
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
    **_ignored: Any,
) -> VintagePanel:
    """Registry entry point for Banco Central de la República Argentina."""
    frames: list[pd.DataFrame] = []
    failed: dict[str, str] = {}
    for country in countries:
        if str(country).upper() != "ARG":
            continue
        for variable in variables:
            spec = BCRA_SERIES.get(variable)
            if spec is None:
                continue
            try:
                long = fetch_bcra_vintages(
                    spec.series_id,
                    start_date=start_date,
                    end_date=end_date,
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
                    country="ARG",
                    variable=variable,
                    provider="bcra",
                    series_id=spec.series_id,
                    units=spec.units,
                )
            )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=VINTAGE_COLUMNS)
    )
    return VintagePanel(df=df, metadata={"provider": "bcra", "failed": failed})


def export_bcra_cartridge(
    panel_or_df: VintagePanel | pd.DataFrame,
    path: str | Path,
    *,
    vintage: str | None = None,
    notes: str = "Banco Central de la Republica Argentina (BCRA) real-time vintage cartridge",
) -> Path:
    """Export an Argentina BCRA vintage panel or frame to a ``.pmz`` cartridge."""
    return pack_realtime_cartridge(
        panel_or_df,
        path,
        source="Banco Central de la Republica Argentina (BCRA Estadisticas Monetarias)",
        vintage=vintage,
        notes=notes,
    )


def load_bcra_cartridge(path: str | Path, *, verify: bool = True) -> VintagePanel:
    """Load an Argentina BCRA ``.pmz`` vintage cartridge."""
    return load_realtime_cartridge(path, verify=verify)


def _register() -> None:
    """Register BCRA catalog, semantics, and provider."""
    VINTAGE_SEMANTICS["bcra"] = BCRA_SEMANTICS
    register_catalog("bcra", {"ARG": BCRA_SERIES})
    register_provider("bcra", fetch_bcra_panel, ["ARG"])


__all__ = [
    "BCRA_MONETARIAS_URL",
    "BCRA_SEMANTICS",
    "validate_bcra_payload",
    "check_bcra_canary",
    "parse_bcra_json",
    "fetch_bcra_vintages",
    "fetch_bcra_panel",
    "export_bcra_cartridge",
    "load_bcra_cartridge",
]
