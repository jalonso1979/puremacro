"""Banco Central do Brasil (BCB) Olinda Focus Market Expectations Vintage Archive.

Retrieves **true historical dated market-expectation vintages** from BCB's
open, keyless Olinda OData service::

    https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/{endpoint}

Unlike SGS (which overwrites series in place), Olinda ``Expectativas``
archives every daily Focus survey cutoff (``Data``, ISO ``YYYY-MM-DD``)
alongside the target reference horizon (``DataReferencia``: ``"Q/YYYY"``
for ``ExpectativasMercadoTrimestrais``, ``"MM/YYYY"`` for
``ExpectativaMercadoMensais``, or ``"YYYY"`` for
``ExpectativasMercadoAnuais``) and cross-respondent summary moments
(``Mediana``, ``Media``, ``DesvioPadrao``, ``numeroRespondentes``,
``baseCalculo``).

Consequently, a **single first-time download** immediately yields a
multi-year real-time expectation-revision panel ``[date, vintage, value]``
where ``vintage`` is the historical Focus survey date ``Data`` and ``date``
is the target horizon ``DataReferencia``.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Iterable
import urllib.parse
import urllib.request
import warnings

import pandas as pd

from ... import _cache_db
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
from .catalog import BCB_FOCUS_SERIES, register_catalog

BCB_FOCUS_ODATA_BASE = (
    "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata"
)

BCB_FOCUS_ENDPOINTS: dict[str, str] = {
    "trimestrais": "ExpectativasMercadoTrimestrais",
    "mensais": "ExpectativaMercadoMensais",
    "anuais": "ExpectativasMercadoAnuais",
}

BCB_FOCUS_SEMANTICS = (
    "BCB Olinda Expectativas (Focus Market Expectations Survey OData archive). "
    "Each vintage date is the genuine daily Focus survey cutoff date ('Data'), "
    "and 'date' is the forecast target reference period ('DataReferencia'). "
    "Revisions r_t = y_{t|v_2} - y_{t|v_1} therefore measure market consensus "
    "forecast revisions across dated historical survey vintages."
)

_UA = "puremacro (real-time vintage reader)"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REF_SLASH_RE = re.compile(r"^(\d{1,2})/(\d{4})$")
_REF_YEAR_RE = re.compile(r"^(\d{4})$")


def parse_focus_series_spec(series_id: str) -> tuple[str, str, str]:
    """Resolve ``series_id`` (e.g. ``'Trimestrais:PIB Total'``) to ``(endpoint, indicator, freq)``."""
    raw = str(series_id).strip()
    if ":" in raw:
        kind_raw, indicator = raw.split(":", 1)
        kind = kind_raw.strip().lower()
        ind = indicator.strip()
    else:
        ind = raw
        kind = "trimestrais" if "pib" in ind.lower() else "mensais"

    if kind in ("trimestrais", "expectativasmercadotrimestrais", "q"):
        return BCB_FOCUS_ENDPOINTS["trimestrais"], ind, "Q"
    if kind in ("mensais", "expectativamercadomensais", "m"):
        return BCB_FOCUS_ENDPOINTS["mensais"], ind, "M"
    if kind in ("anuais", "expectativasmercadoanuais", "a"):
        return BCB_FOCUS_ENDPOINTS["anuais"], ind, "A"
    raise ValueError(
        f"unknown BCB Focus endpoint prefix {kind!r} in series_id={series_id!r}; "
        "use 'Trimestrais:<Indicador>', 'Mensais:<Indicador>', or 'Anuais:<Indicador>'"
    )


def parse_focus_reference_date(ref: str, *, freq: str = "") -> pd.Timestamp | None:
    """Parse Focus ``DataReferencia`` (``'1/2025'``, ``'03/2025'``, ``'2025'``) to Timestamp."""
    text = str(ref or "").strip()
    if not text:
        return None
    m_slash = _REF_SLASH_RE.match(text)
    if m_slash:
        num_str, yr_str = m_slash.group(1), m_slash.group(2)
        num, year = int(num_str), int(yr_str)
        f_upper = freq.upper()
        # In Olinda Trimestrais, DataReferencia is single-digit "1/2025".."4/2025";
        # in Mensais, DataReferencia is two-digit "01/2025".."12/2025".
        if f_upper == "Q" or (not f_upper and len(num_str) == 1 and 1 <= num <= 4):
            if not (1 <= num <= 4):
                return None
            return pd.Timestamp(year=year, month=(num - 1) * 3 + 1, day=1)
        if 1 <= num <= 12:
            return pd.Timestamp(year=year, month=num, day=1)
        return None

    m_yr = _REF_YEAR_RE.match(text)
    if m_yr:
        return pd.Timestamp(year=int(m_yr.group(1)), month=1, day=1)

    if _ISO_DATE_RE.match(text):
        try:
            return pd.to_datetime(text, format="%Y-%m-%d")
        except (ValueError, Exception):
            return None
    return None


def validate_bcb_focus_payload(payload: Any) -> tuple[bool, str]:
    """Validate a BCB Olinda ``Expectativas`` OData JSON payload."""
    try:
        data = _coerce_json(payload)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return False, f"expected OData dict root, got {type(data).__name__}: {_brief(data)}"
    if "value" not in data or not isinstance(data["value"], list):
        return False, f"missing OData 'value' list in BCB Focus payload: {_brief(data)}"

    rows = data["value"]
    for idx, row in _sample_observations(rows):
        if not isinstance(row, dict):
            return False, f"value[{idx}] is not an object"
        missing = {"Data", "DataReferencia"} - set(row.keys())
        if missing:
            return False, f"value[{idx}] missing {sorted(missing)}"
        if "Mediana" not in row and "Media" not in row:
            return False, f"value[{idx}] missing both 'Mediana' and 'Media'"
        v_str = str(row.get("Data") or "").strip()
        if not _ISO_DATE_RE.match(v_str):
            return False, f"value[{idx}] Data {v_str!r} does not match YYYY-MM-DD"
        try:
            pd.to_datetime(v_str, format="%Y-%m-%d")
        except Exception as exc:
            return False, f"value[{idx}] invalid survey Data {v_str!r}: {exc}"
        ref_str = str(row.get("DataReferencia") or "").strip()
        if parse_focus_reference_date(ref_str) is None:
            return False, f"value[{idx}] invalid DataReferencia {ref_str!r}"
    return True, ""


def check_bcb_focus_canary(
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Run BCB Focus Olinda schema canary and apply ``on_drift`` policy."""
    policy = on_drift if on_drift is not None else ("raise" if raise_on_drift else "warn")
    if str(policy).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={policy!r} is not one of {DRIFT_POLICIES}")
    ok, reason = validate_bcb_focus_payload(payload)
    if not ok:
        handle_drift("bcb_focus", reason, policy, stacklevel=3)
    return ok, reason


def parse_bcb_focus_json(
    raw: bytes | str | dict[str, Any],
    *,
    series_id: str = "",
    freq: str = "",
    stat: str = "Mediana",
    base_calculo: int | None = 0,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Parse BCB Focus Olinda OData JSON into multi-vintage ``[date, vintage, value]``."""
    if str(on_drift).lower() not in DRIFT_POLICIES:
        raise ValueError(f"on_drift={on_drift!r} is not one of {DRIFT_POLICIES}")
    if stat not in ("Mediana", "Media"):
        raise ValueError(f"stat must be 'Mediana' or 'Media'; got {stat!r}")

    inferred_freq = freq
    expected_indicator = ""
    if series_id and ":" in series_id:
        _, expected_indicator, inferred_freq_from_id = parse_focus_series_spec(series_id)
        if not inferred_freq:
            inferred_freq = inferred_freq_from_id

    data = load_json(raw)
    if data is None or (isinstance(data, dict) and len(data) == 0):
        return empty_snapshot()

    check_bcb_focus_canary(data, on_drift=on_drift)

    if not isinstance(data, dict) or not isinstance(data.get("value"), list):
        return empty_snapshot()

    items = data["value"]
    if not items:
        return empty_snapshot()

    records: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    skipped = 0
    for item in items:
        if not isinstance(item, dict):
            skipped += 1
            continue
        if base_calculo is not None and "baseCalculo" in item and item["baseCalculo"] is not None:
            try:
                if int(item["baseCalculo"]) != int(base_calculo):
                    continue
            except (ValueError, TypeError):
                pass
        if expected_indicator and item.get("Indicador"):
            if str(item["Indicador"]).strip().lower() != expected_indicator.lower():
                continue

        v_raw = item.get(stat)
        if v_raw is None:
            continue
        try:
            val = float(str(v_raw).replace(",", ".")) if isinstance(v_raw, str) else float(v_raw)
        except (ValueError, TypeError):
            skipped += 1
            continue
        if not math.isfinite(val):
            continue

        vin_str = str(item.get("Data") or "").strip()
        ref_str = str(item.get("DataReferencia") or "").strip()
        if not vin_str or not ref_str:
            skipped += 1
            continue
        try:
            vin_ts = pd.to_datetime(vin_str)
        except (ValueError, Exception):
            skipped += 1
            continue
        ref_ts = parse_focus_reference_date(ref_str, freq=inferred_freq)
        if ref_ts is None:
            skipped += 1
            continue
        records.append((ref_ts, vin_ts, val))

    warn_skipped("parse_bcb_focus_json", skipped, len(items))
    if not records:
        return empty_snapshot()
    df = pd.DataFrame(records, columns=SNAPSHOT_COLUMNS)
    return (
        df.drop_duplicates(subset=["date", "vintage"], keep="last")
        .sort_values(["date", "vintage"])
        .reset_index(drop=True)
    )


def _build_bcb_focus_url(
    series_id: str,
    *,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
    top: int = 10000,
    base_calculo: int | None = 0,
) -> str:
    endpoint, indicator, _ = parse_focus_series_spec(series_id)
    ind_escaped = indicator.replace("'", "''")
    filters = [f"Indicador eq '{ind_escaped}'"]
    if base_calculo is not None:
        filters.append(f"baseCalculo eq {int(base_calculo)}")
    if start_vintage is not None:
        s_iso = pd.Timestamp(start_vintage).strftime("%Y-%m-%d")
        filters.append(f"Data ge '{s_iso}'")
    if end_vintage is not None:
        e_iso = pd.Timestamp(end_vintage).strftime("%Y-%m-%d")
        filters.append(f"Data le '{e_iso}'")

    query = urllib.parse.urlencode({
        "$filter": " and ".join(filters),
        "$orderby": "Data asc",
        "$top": str(int(top)),
        "$format": "json",
        "$select": "Indicador,Data,DataReferencia,Media,Mediana,DesvioPadrao,numeroRespondentes,baseCalculo",
    })
    return f"{BCB_FOCUS_ODATA_BASE}/{endpoint}?{query}"


def fetch_bcb_focus_vintages(
    series_id: str,
    *,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
    stat: str = "Mediana",
    base_calculo: int | None = 0,
    top: int = 10000,
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
) -> pd.DataFrame:
    """Fetch historical BCB Focus expectation vintages and persist to SQLite."""
    _, _, freq = parse_focus_series_spec(series_id)
    url = _build_bcb_focus_url(
        series_id,
        start_vintage=start_vintage,
        end_vintage=end_vintage,
        top=top,
        base_calculo=base_calculo,
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept": "application/json"},
    )
    name = "fetch_bcb_focus_vintages"
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
        df = parse_bcb_focus_json(
            body,
            series_id=series_id,
            freq=freq,
            stat=stat,
            base_calculo=base_calculo,
            on_drift=on_drift,
        )
    except Exception as exc:
        if not use_cache:
            raise
        cached = cached_snapshots("bcb_focus", "BRA", series_id)
        if cached.empty:
            raise
        category = SchemaDriftWarning if isinstance(exc, SchemaDriftError) else UserWarning
        warnings.warn(
            f"{name} failed ({exc}); falling back to cached vintages.",
            category,
            stacklevel=2,
        )
        record_event("bcb_focus", "fallback", "sqlite_cache")
        return cached

    if not use_cache:
        return df

    if df.empty:
        cached = cached_snapshots("bcb_focus", "BRA", series_id)
        if cached.empty:
            return df
        warnings.warn(
            f"{name} received empty observations; falling back to cached vintages.",
            UserWarning,
            stacklevel=2,
        )
        record_event("bcb_focus", "fallback", "sqlite_cache")
        return cached

    store_df = df.assign(provider="bcb_focus", country="BRA", series_id=series_id)
    try:
        _cache_db.store_realtime_vintages(store_df)
    except Exception as exc:
        warnings.warn(
            f"{name}: could not store vintages in realtime_vintages ({exc}); "
            "returning live expectations only.",
            UserWarning,
            stacklevel=2,
        )
        record_event("bcb_focus", "success", "none")
        return df
    record_event("bcb_focus", "success", "none")
    if not history:
        return df
    cached = cached_snapshots("bcb_focus", "BRA", series_id)
    return cached if not cached.empty else df


def fetch_bcb_focus_panel(
    countries: Iterable[str],
    variables: Iterable[str],
    *,
    start_vintage: str | pd.Timestamp | None = None,
    end_vintage: str | pd.Timestamp | None = None,
    stat: str = "Mediana",
    timeout: float = 60.0,
    use_cache: bool = True,
    history: bool = True,
    on_drift: str = "raise",
    **_ignored: Any,
) -> VintagePanel:
    """Registry entry point for BCB Olinda Focus historical expectation vintages."""
    frames: list[pd.DataFrame] = []
    failed: dict[str, str] = {}
    for country in countries:
        if str(country).upper() != "BRA":
            continue
        for variable in variables:
            spec = BCB_FOCUS_SERIES.get(variable)
            if spec is None:
                continue
            try:
                long = fetch_bcb_focus_vintages(
                    spec.series_id,
                    start_vintage=start_vintage,
                    end_vintage=end_vintage,
                    stat=stat,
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
                    country="BRA",
                    variable=variable,
                    provider="bcb_focus",
                    series_id=spec.series_id,
                    units=spec.units,
                )
            )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=VINTAGE_COLUMNS)
    )
    return VintagePanel(df=df, metadata={"provider": "bcb_focus", "failed": failed})


def export_bcb_focus_cartridge(
    panel_or_df: VintagePanel | pd.DataFrame,
    path: str | Path,
    *,
    vintage: str | None = None,
    notes: str = "BCB Olinda Focus historical market-expectations vintage cartridge",
) -> Path:
    """Export BCB Focus expectation vintages to a portable ``.pmz`` cartridge."""
    return pack_realtime_cartridge(
        panel_or_df,
        path,
        source="Banco Central do Brasil Olinda Expectativas (Focus OData)",
        vintage=vintage,
        notes=notes,
    )


def load_bcb_focus_cartridge(path: str | Path, *, verify: bool = True) -> VintagePanel:
    """Load a BCB Focus ``.pmz`` vintage cartridge."""
    return load_realtime_cartridge(path, verify=verify)


def _register() -> None:
    """Register BCB Focus catalog, semantics, and provider."""
    VINTAGE_SEMANTICS["bcb_focus"] = BCB_FOCUS_SEMANTICS
    register_catalog("bcb_focus", {"BRA": BCB_FOCUS_SERIES})
    register_provider("bcb_focus", fetch_bcb_focus_panel, ["BRA"])


__all__ = [
    "BCB_FOCUS_ODATA_BASE",
    "BCB_FOCUS_ENDPOINTS",
    "BCB_FOCUS_SEMANTICS",
    "parse_focus_series_spec",
    "parse_focus_reference_date",
    "validate_bcb_focus_payload",
    "check_bcb_focus_canary",
    "parse_bcb_focus_json",
    "fetch_bcb_focus_vintages",
    "fetch_bcb_focus_panel",
    "export_bcb_focus_cartridge",
    "load_bcb_focus_cartridge",
]
