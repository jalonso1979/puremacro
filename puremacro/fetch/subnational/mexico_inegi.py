"""Mexican 32-state subnational macroeconomic panel builder (INEGI / IMSS / ENOE).

Assembles harmonized 32-state panels combining:
- **ITAEE** (Indicador Trimestral de la Actividad Económica Estatal, INEGI BIE);
- **IMSS / STPS formal employment and base contribution wages**
  (``emp_imss_formal``, ``wage_imss_daily``);
- **ENOE state labor-market stocks and 4-state F/I/U/N flows**
  (``lf_enoe``, ``emp_enoe``, ``emp_formal_enoe``, ``emp_informal_enoe``,
  ``une_enoe``, ``nilf_enoe``, ``urate_enoe``, ``informality_rate_enoe``,
  reusing :func:`puremacro.labor_flows_enoe.assign_labor_status`);
- **Regional / state CPI** (``cpi_regional``, INEGI INPC by state/region);
- **32-state geographic centroids and symmetric border adjacency**
  (``mx_state_centroids.csv`` for ``spatial_did`` and ``AllenArkolakisModel``);
- **Regional-to-national accounting and labor-force identity checks**
  (:func:`validate_mexico_state_accounting`).

Pure byte-to-tidy parsers and ``.pmz`` / CSV loaders import only the
standard library, ``numpy``, and ``pandas`` (Pyodide 4-package core).
All optional live HTTP requests route through :mod:`puremacro._http` and
:mod:`puremacro.credentials` without ``requests`` or pickle deserialization.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from puremacro import credentials, pocket
from puremacro._http import safe_get_bytes_cached

_CENTROIDS_PATH = (
    Path(__file__).resolve().parents[2] / "datasets" / "data" / "mx_state_centroids.csv"
)

INEGI_BIE_STATE_URL = (
    "https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/"
    "INDICATOR/{indicator_id}/es/{geo_code}/false/BIE/2.0/{token}?type=json"
)

MX_STATE_CODES: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 33))

# Canonical mapping of common state abbreviations / names -> 2-digit INEGI code
_NAME_TO_INEGI: dict[str, str] = {
    "01": "01", "1": "01", "AGS": "01", "MX-AGU": "01", "AGUASCALIENTES": "01",
    "02": "02", "2": "02", "BC": "02", "BCN": "02", "MX-BCN": "02", "BAJA CALIFORNIA": "02",
    "03": "03", "3": "03", "BCS": "03", "MX-BCS": "03", "BAJA CALIFORNIA SUR": "03",
    "04": "04", "4": "04", "CAM": "04", "MX-CAM": "04", "CAMPECHE": "04",
    "05": "05", "5": "05", "COAH": "05", "COA": "05", "MX-COA": "05", "COAHUILA": "05", "COAHUILA DE ZARAGOZA": "05",
    "06": "06", "6": "06", "COL": "06", "MX-COL": "06", "COLIMA": "06",
    "07": "07", "7": "07", "CHIS": "07", "CHP": "07", "MX-CHP": "07", "CHIAPAS": "07",
    "08": "08", "8": "08", "CHIH": "08", "CHH": "08", "MX-CHH": "08", "CHIHUAHUA": "08",
    "09": "09", "9": "09", "CDMX": "09", "DF": "09", "CMX": "09", "MX-CMX": "09", "CIUDAD DE MEXICO": "09", "CIUDAD DE MÉXICO": "09", "DISTRITO FEDERAL": "09",
    "10": "10", "DGO": "10", "DUR": "10", "MX-DUR": "10", "DURANGO": "10",
    "11": "11", "GTO": "11", "GUA": "11", "MX-GUA": "11", "GUANAJUATO": "11",
    "12": "12", "GRO": "12", "MX-GRO": "12", "GUERRERO": "12",
    "13": "13", "HGO": "13", "HID": "13", "MX-HID": "13", "HIDALGO": "13",
    "14": "14", "JAL": "14", "MX-JAL": "14", "JALISCO": "14",
    "15": "15", "MEX": "15", "EDOMEX": "15", "MX-MEX": "15", "MEXICO": "15", "MÉXICO": "15", "ESTADO DE MEXICO": "15",
    "16": "16", "MICH": "16", "MIC": "16", "MX-MIC": "16", "MICHOACAN": "16", "MICHOACÁN": "16", "MICHOACÁN DE OCAMPO": "16",
    "17": "17", "MOR": "17", "MX-MOR": "17", "MORELOS": "17",
    "18": "18", "NAY": "18", "MX-NAY": "18", "NAYARIT": "18",
    "19": "19", "NL": "19", "NLE": "19", "MX-NLE": "19", "NUEVO LEON": "19", "NUEVO LEÓN": "19",
    "20": "20", "OAX": "20", "MX-OAX": "20", "OAXACA": "20",
    "21": "21", "PUE": "21", "MX-PUE": "21", "PUEBLA": "21",
    "22": "22", "QRO": "22", "QUE": "22", "MX-QUE": "22", "QUERETARO": "22", "QUERÉTARO": "22",
    "23": "23", "QROO": "23", "ROO": "23", "MX-ROO": "23", "QUINTANA ROO": "23",
    "24": "24", "SLP": "24", "MX-SLP": "24", "SAN LUIS POTOSI": "24", "SAN LUIS POTOSÍ": "24",
    "25": "25", "SIN": "25", "MX-SIN": "25", "SINALOA": "25",
    "26": "26", "SON": "26", "MX-SON": "26", "SONORA": "26",
    "27": "27", "TAB": "27", "MX-TAB": "27", "TABASCO": "27",
    "28": "28", "TAMPS": "28", "TAM": "28", "MX-TAM": "28", "TAMAULIPAS": "28",
    "29": "29", "TLAX": "29", "TLA": "29", "MX-TLA": "29", "TLAXCALA": "29",
    "30": "30", "VER": "30", "MX-VER": "30", "VERACRUZ": "30", "VERACRUZ DE IGNACIO DE LA LLAVE": "30",
    "31": "31", "YUC": "31", "MX-YUC": "31", "YUCATAN": "31", "YUCATÁN": "31",
    "32": "32", "ZAC": "32", "MX-ZAC": "32", "ZACATECAS": "32",
}


def normalize_mx_state_code(value: Any) -> str | None:
    """Normalize an INEGI state code, abbreviation, or name to 2-digit ``'01'``..``'32'``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        code = f"{int(value):02d}"
        return code if code in MX_STATE_CODES else None
    text = str(value).strip().upper()
    if not text:
        return None
    # INEGI geo prefixes like "07000001" or "00001" where last two digits are 01..32
    if text.isdigit():
        if len(text) <= 2:
            code = text.zfill(2)
            return code if code in MX_STATE_CODES else None
        if text.startswith("0700") and len(text) >= 6:
            code = text[-2:]
            return code if code in MX_STATE_CODES else None
    return _NAME_TO_INEGI.get(text)


def load_mx_state_centroids(path: str | Path | None = None) -> pd.DataFrame:
    """Load the bundled 32-state Mexican geographic centroids and border graph.

    Returns
    -------
    pd.DataFrame
        32 rows (INEGI codes ``'01'``..``'32'``), with columns
        ``[state_inegi, state, iso_3166_2, state_name, region_banxico,
        lat, lon, area_km2, n_municipios, neighbors]``.
    """
    target = Path(path) if path is not None else _CENTROIDS_PATH
    df = pd.read_csv(target, dtype={"state_inegi": str})
    df["state_inegi"] = df["state_inegi"].str.zfill(2)
    df["neighbors"] = df["neighbors"].fillna("")
    return df.sort_values("state_inegi").reset_index(drop=True)


def _decode_json_payload(raw: bytes | str | Mapping[str, Any] | list[Any]) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        return json.loads(raw.decode("utf-8-sig"))
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _parse_inegi_time_period(tp: str, *, quarterly: bool) -> pd.Timestamp | None:
    text = str(tp or "").strip()
    if not text:
        return None
    if "/" in text:
        parts = text.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            yr, num = int(parts[0]), int(parts[1])
            if quarterly and 1 <= num <= 4:
                return pd.Timestamp(year=yr, month=(num - 1) * 3 + 1, day=1)
            if not quarterly and 1 <= num <= 12:
                return pd.Timestamp(year=yr, month=num, day=1)
    if "Q" in text.upper() or "T" in text.upper():
        norm = text.upper().replace("T", "Q").replace("-", "")
        try:
            return pd.Period(norm, freq="Q").to_timestamp(how="start")
        except (ValueError, Exception):
            return None
    try:
        return pd.to_datetime(text)
    except (ValueError, Exception):
        return None


def parse_inegi_itaee_json(
    raw: bytes | str | Mapping[str, Any],
    *,
    state_inegi: str | None = None,
) -> pd.DataFrame:
    """Parse INEGI BIE quarterly state ITAEE JSON into ``[state_inegi, date, itaee]``.

    Accepts either a single-state INEGI ``{"Series": [...]}`` payload (with
    ``state_inegi`` passed or carried in ``COBER_GEO``) or a multi-state
    ``Series`` array covering multiple ``COBER_GEO`` codes ``"01"``..``"32"``
    (and optional national ``"00"`` rows, returned separately only if no
    state code applies — here filtered to valid 32 states).
    """
    data = _decode_json_payload(raw)
    if not isinstance(data, dict) or not isinstance(data.get("Series"), list):
        raise ValueError("INEGI ITAEE payload must be a JSON object with a 'Series' list")

    rows: list[tuple[str, pd.Timestamp, float]] = []
    for s_obj in data["Series"]:
        if not isinstance(s_obj, dict):
            continue
        obs_list = s_obj.get("OBSERVATIONS")
        if not isinstance(obs_list, list):
            continue
        s_geo = normalize_mx_state_code(state_inegi or s_obj.get("STATE_INEGI") or s_obj.get("COBER_GEO"))
        # Infer whether slash periods are quarterly (max period <= 4)
        nums: list[int] = []
        for obs in obs_list:
            if isinstance(obs, dict):
                tp = str(obs.get("TIME_PERIOD") or "")
                if "/" in tp and tp.split("/")[-1].isdigit():
                    nums.append(int(tp.split("/")[-1]))
        is_q = (max(nums) <= 4) if nums else True
        for obs in obs_list:
            if not isinstance(obs, dict):
                continue
            geo = s_geo or normalize_mx_state_code(obs.get("COBER_GEO") or obs.get("state_inegi"))
            if geo is None:
                continue
            val_raw = obs.get("OBS_VALUE")
            if val_raw is None or str(val_raw).strip() in ("", "N/D", "null", "NaN"):
                continue
            try:
                val = float(str(val_raw).replace(",", ""))
            except ValueError:
                continue
            dt_val = _parse_inegi_time_period(str(obs.get("TIME_PERIOD") or ""), quarterly=is_q)
            if dt_val is None or not np.isfinite(val):
                continue
            rows.append((geo, dt_val, val))

    if not rows:
        return pd.DataFrame(columns=["state_inegi", "date", "itaee"])
    out = pd.DataFrame(rows, columns=["state_inegi", "date", "itaee"])
    return (
        out.drop_duplicates(subset=["state_inegi", "date"], keep="last")
        .sort_values(["state_inegi", "date"])
        .reset_index(drop=True)
    )


def parse_imss_formal_employment(
    raw: bytes | str | pd.DataFrame,
) -> pd.DataFrame:
    """Parse IMSS / STPS state formal employment & daily wage CSV/JSON/DataFrame.

    Returns tidy ``[state_inegi, date, emp_imss_formal, wage_imss_daily]``.
    """
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8-sig")
        if text.lstrip().startswith(("{", "[")):
            df = pd.DataFrame(json.loads(text))
        else:
            df = pd.read_csv(io.StringIO(text))
    elif isinstance(raw, str):
        if raw.lstrip().startswith(("{", "[")):
            df = pd.DataFrame(json.loads(raw))
        else:
            df = pd.read_csv(io.StringIO(raw))
    else:
        raise TypeError(f"Unsupported IMSS payload type: {type(raw).__name__}")

    col_map = {c.lower().strip(): c for c in df.columns}
    state_col = next(
        (col_map[k] for k in ("state_inegi", "cve_entidad", "entidad", "state", "cve_ent") if k in col_map),
        None,
    )
    date_col = next(
        (col_map[k] for k in ("date", "fecha", "periodo", "mes") if k in col_map),
        None,
    )
    emp_col = next(
        (col_map[k] for k in ("emp_imss_formal", "asegurados", "puestos_trabajo", "ta", "employment") if k in col_map),
        None,
    )
    wage_col = next(
        (col_map[k] for k in ("wage_imss_daily", "sbc", "salario_diario", "salario_base", "wage") if k in col_map),
        None,
    )
    if state_col is None or date_col is None or emp_col is None:
        raise ValueError(
            f"IMSS payload missing required state/date/employment columns; got {list(df.columns)}"
        )

    out = pd.DataFrame({
        "state_inegi": df[state_col].map(normalize_mx_state_code),
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "emp_imss_formal": pd.to_numeric(df[emp_col], errors="coerce"),
        "wage_imss_daily": (
            pd.to_numeric(df[wage_col], errors="coerce")
            if wage_col is not None
            else np.nan
        ),
    })
    out = out.dropna(subset=["state_inegi", "date", "emp_imss_formal"])
    return (
        out.drop_duplicates(subset=["state_inegi", "date"], keep="last")
        .sort_values(["state_inegi", "date"])
        .reset_index(drop=True)
    )


def parse_enoe_state_labor(
    raw: bytes | str | pd.DataFrame,
) -> pd.DataFrame:
    """Parse or aggregate ENOE state labor stocks and 4-state (F/I/U/N) rates.

    Accepts either:
    1. Pre-tabulated state ENOE CSV/JSON/DataFrame with columns
       ``(state_inegi, date, emp_formal_enoe, emp_informal_enoe, une_enoe, nilf_enoe)``
       or ``(lf_enoe, emp_enoe, une_enoe)``; OR
    2. Person-level ENOE micro-extract DataFrame carrying ``ENT``, ``CLASE2``,
       formality flag (``P3J`` / ``P3K1`` / ``A_SEG_SOC``), expansion weight
       ``FAC`` / ``FAC_TRI``, and ``date``, classified through
       :func:`puremacro.labor_flows_enoe.assign_labor_status`.

    Returns
    -------
    pd.DataFrame
        Columns ``[state_inegi, date, lf_enoe, emp_enoe, emp_formal_enoe,
        emp_informal_enoe, une_enoe, nilf_enoe, urate_enoe,
        informality_rate_enoe]``.
    """
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8-sig")
        df = pd.DataFrame(json.loads(text)) if text.lstrip().startswith(("{", "[")) else pd.read_csv(io.StringIO(text))
    elif isinstance(raw, str):
        df = pd.DataFrame(json.loads(raw)) if raw.lstrip().startswith(("{", "[")) else pd.read_csv(io.StringIO(raw))
    else:
        raise TypeError(f"Unsupported ENOE payload type: {type(raw).__name__}")

    if "CLASE2" in df.columns:
        from puremacro.labor_flows_enoe import assign_labor_status

        ent_col = "ENT" if "ENT" in df.columns else "state_inegi"
        w_col = next((c for c in ("FAC_TRI", "FAC", "weight") if c in df.columns), None)
        df = df.copy()
        df["_state"] = df[ent_col].map(normalize_mx_state_code)
        df["_date"] = pd.to_datetime(df["date"])
        df["_status"] = assign_labor_status(df)
        df["_w"] = pd.to_numeric(df[w_col], errors="coerce").fillna(1.0) if w_col else 1.0
        sub = df.dropna(subset=["_state", "_date", "_status"])
        piv = (
            sub.groupby(["_state", "_date", "_status"])["_w"]
            .sum()
            .unstack("_status", fill_value=0.0)
            .reset_index()
            .rename(columns={"_state": "state_inegi", "_date": "date"})
        )
        for st in ("F", "I", "U", "N"):
            if st not in piv.columns:
                piv[st] = 0.0
        emp_f = piv["F"].astype(float)
        emp_i = piv["I"].astype(float)
        une = piv["U"].astype(float)
        nilf = piv["N"].astype(float)
        emp = emp_f + emp_i
        lf = emp + une
        out = pd.DataFrame({
            "state_inegi": piv["state_inegi"],
            "date": piv["date"],
            "lf_enoe": lf,
            "emp_enoe": emp,
            "emp_formal_enoe": emp_f,
            "emp_informal_enoe": emp_i,
            "une_enoe": une,
            "nilf_enoe": nilf,
        })
    else:
        col_map = {c.lower().strip(): c for c in df.columns}
        s_col = next((col_map[k] for k in ("state_inegi", "ent", "entidad", "state") if k in col_map), None)
        d_col = next((col_map[k] for k in ("date", "fecha", "periodo") if k in col_map), None)
        if s_col is None or d_col is None:
            raise ValueError(f"ENOE table requires state and date columns; got {list(df.columns)}")
        emp_f_s = pd.to_numeric(df[col_map["emp_formal_enoe"]], errors="coerce") if "emp_formal_enoe" in col_map else pd.Series(np.nan, index=df.index)
        emp_i_s = pd.to_numeric(df[col_map["emp_informal_enoe"]], errors="coerce") if "emp_informal_enoe" in col_map else pd.Series(np.nan, index=df.index)
        if "emp_enoe" in col_map:
            emp_s = pd.to_numeric(df[col_map["emp_enoe"]], errors="coerce")
        else:
            emp_s = emp_f_s + emp_i_s
        une_s = pd.to_numeric(df[col_map["une_enoe"]], errors="coerce") if "une_enoe" in col_map else pd.Series(0.0, index=df.index)
        lf_s = pd.to_numeric(df[col_map["lf_enoe"]], errors="coerce") if "lf_enoe" in col_map else (emp_s + une_s)
        nilf_s = pd.to_numeric(df[col_map["nilf_enoe"]], errors="coerce") if "nilf_enoe" in col_map else pd.Series(np.nan, index=df.index)
        out = pd.DataFrame({
            "state_inegi": df[s_col].map(normalize_mx_state_code),
            "date": pd.to_datetime(df[d_col], errors="coerce"),
            "lf_enoe": lf_s,
            "emp_enoe": emp_s,
            "emp_formal_enoe": emp_f_s,
            "emp_informal_enoe": emp_i_s,
            "une_enoe": une_s,
            "nilf_enoe": nilf_s,
        }).dropna(subset=["state_inegi", "date"])

    out["urate_enoe"] = np.where(out["lf_enoe"] > 0, 100.0 * out["une_enoe"] / out["lf_enoe"], np.nan)
    out["informality_rate_enoe"] = np.where(
        out["emp_enoe"] > 0, 100.0 * out["emp_informal_enoe"] / out["emp_enoe"], np.nan,
    )
    return (
        out.drop_duplicates(subset=["state_inegi", "date"], keep="last")
        .sort_values(["state_inegi", "date"])
        .reset_index(drop=True)
    )


def parse_inegi_regional_cpi_json(
    raw: bytes | str | Mapping[str, Any] | pd.DataFrame,
    *,
    centroids: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Parse regional or state-level INEGI INPC CPI into 32-state ``[state_inegi, date, cpi_regional]``.

    Accepts either:
    - State-level ``(state_inegi, date, cpi_regional)`` JSON/CSV/DataFrame;
    - Banxico/INEGI 7-region ``(region_banxico, date, cpi_regional)`` tables,
      automatically broadcast onto all 32 states via ``mx_state_centroids.csv``;
    - INEGI BIE ``{"Series": [...]}`` payloads tagged with ``COBER_GEO`` or
      ``REGION_BANXICO``.
    """
    geo = load_mx_state_centroids() if centroids is None else centroids
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    else:
        if isinstance(raw, (bytes, bytearray)):
            text = raw.decode("utf-8-sig")
        elif isinstance(raw, str):
            text = raw
        else:
            text = ""
        if isinstance(raw, Mapping) or text.lstrip().startswith("{"):
            payload = dict(raw) if isinstance(raw, Mapping) else json.loads(text)
            if "Series" in payload:
                rec_rows: list[dict[str, Any]] = []
                for s_obj in payload["Series"]:
                    if not isinstance(s_obj, dict):
                        continue
                    reg = s_obj.get("REGION_BANXICO")
                    st_code = normalize_mx_state_code(s_obj.get("STATE_INEGI") or s_obj.get("COBER_GEO"))
                    for obs in s_obj.get("OBSERVATIONS", []):
                        if not isinstance(obs, dict):
                            continue
                        dt_val = _parse_inegi_time_period(str(obs.get("TIME_PERIOD") or ""), quarterly=False)
                        try:
                            val = float(str(obs.get("OBS_VALUE") or "").replace(",", ""))
                        except ValueError:
                            continue
                        if dt_val is not None and np.isfinite(val):
                            rec_rows.append({
                                "state_inegi": st_code,
                                "region_banxico": reg,
                                "date": dt_val,
                                "cpi_regional": val,
                            })
                df = pd.DataFrame(rec_rows)
            else:
                df = pd.DataFrame(payload)
        elif text.lstrip().startswith("["):
            df = pd.DataFrame(json.loads(text))
        else:
            df = pd.read_csv(io.StringIO(text))

    if df.empty:
        return pd.DataFrame(columns=["state_inegi", "date", "cpi_regional"])

    col_map = {c.lower().strip(): c for c in df.columns}
    d_col = col_map.get("date") or col_map.get("fecha") or col_map.get("periodo")
    v_col = col_map.get("cpi_regional") or col_map.get("inpc") or col_map.get("cpi") or col_map.get("value")
    if d_col is None or v_col is None:
        raise ValueError(f"Regional CPI payload missing date/value columns; got {list(df.columns)}")

    df["_date"] = pd.to_datetime(df[d_col], errors="coerce")
    df["_val"] = pd.to_numeric(df[v_col], errors="coerce")

    if "state_inegi" in col_map and df[col_map["state_inegi"]].notna().any():
        out = pd.DataFrame({
            "state_inegi": df[col_map["state_inegi"]].map(normalize_mx_state_code),
            "date": df["_date"],
            "cpi_regional": df["_val"],
        }).dropna(subset=["state_inegi", "date", "cpi_regional"])
    elif "region_banxico" in col_map or "region" in col_map:
        r_col = col_map.get("region_banxico") or col_map["region"]
        reg_df = pd.DataFrame({
            "region_banxico": df[r_col].astype(str).str.strip(),
            "date": df["_date"],
            "cpi_regional": df["_val"],
        }).dropna(subset=["region_banxico", "date", "cpi_regional"])
        out = geo[["state_inegi", "region_banxico"]].merge(
            reg_df, on="region_banxico", how="inner",
        )[["state_inegi", "date", "cpi_regional"]]
    else:
        raise ValueError("Regional CPI payload requires either 'state_inegi' or 'region_banxico'")

    return (
        out.drop_duplicates(subset=["state_inegi", "date"], keep="last")
        .sort_values(["state_inegi", "date"])
        .reset_index(drop=True)
    )


@dataclass(frozen=True)
class MexicoAccountingReport:
    """Domain and regional-to-national accounting report for a 32-state Mexican panel."""

    passed: bool
    n_states: int
    missing_states: tuple[str, ...]
    max_lf_identity_gap: float
    max_formality_identity_gap: float
    max_national_emp_rel_gap: float
    max_national_itaee_rel_gap: float
    tol: float

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "passed": self.passed,
            "n_states": self.n_states,
            "missing_states": ",".join(self.missing_states),
            "max_lf_identity_gap": self.max_lf_identity_gap,
            "max_formality_identity_gap": self.max_formality_identity_gap,
            "max_national_emp_rel_gap": self.max_national_emp_rel_gap,
            "max_national_itaee_rel_gap": self.max_national_itaee_rel_gap,
            "tol": self.tol,
        }])


def validate_mexico_state_accounting(
    panel: pd.DataFrame,
    *,
    national_df: pd.DataFrame | None = None,
    state_itaee_weights: Mapping[str, float] | None = None,
    require_all_32_states: bool = True,
    tol: float = 1e-4,
) -> MexicoAccountingReport:
    """Verify labor-force identities and regional-to-national aggregation on a MX state panel.

    Checks:
    1. 32-state coverage (``'01'``..``'32'`` when ``require_all_32_states=True``).
    2. Within-state ENOE labor force identity ``lf_enoe == emp_enoe + une_enoe``.
    3. Within-state formality split ``emp_enoe == emp_formal_enoe + emp_informal_enoe``.
    4. Regional-to-national sum consistency against ``national_df`` (columns
       ``date`` plus any of ``emp_imss_formal``, ``lf_enoe``, ``emp_enoe``, ``itaee``).
    """
    present = {str(s).zfill(2) for s in panel["state_inegi"].dropna().unique()}
    missing = tuple(sorted(set(MX_STATE_CODES) - present))

    max_lf_gap = 0.0
    if {"lf_enoe", "emp_enoe", "une_enoe"} <= set(panel.columns):
        valid = panel[["lf_enoe", "emp_enoe", "une_enoe"]].dropna()
        if not valid.empty:
            denom = np.maximum(np.abs(valid["lf_enoe"].to_numpy(dtype=float)), 1.0)
            gaps = np.abs(
                valid["lf_enoe"].to_numpy(dtype=float)
                - (valid["emp_enoe"].to_numpy(dtype=float) + valid["une_enoe"].to_numpy(dtype=float))
            ) / denom
            max_lf_gap = float(np.max(gaps))

    max_form_gap = 0.0
    if {"emp_enoe", "emp_formal_enoe", "emp_informal_enoe"} <= set(panel.columns):
        valid_f = panel[["emp_enoe", "emp_formal_enoe", "emp_informal_enoe"]].dropna()
        if not valid_f.empty:
            denom_f = np.maximum(np.abs(valid_f["emp_enoe"].to_numpy(dtype=float)), 1.0)
            gaps_f = np.abs(
                valid_f["emp_enoe"].to_numpy(dtype=float)
                - (
                    valid_f["emp_formal_enoe"].to_numpy(dtype=float)
                    + valid_f["emp_informal_enoe"].to_numpy(dtype=float)
                )
            ) / denom_f
            max_form_gap = float(np.max(gaps_f))

    max_nat_emp_gap = 0.0
    max_nat_itaee_gap = 0.0
    if national_df is not None and not national_df.empty:
        nat = national_df.copy()
        nat["date"] = pd.to_datetime(nat["date"])
        for col in ("emp_imss_formal", "emp_enoe", "lf_enoe"):
            if col in panel.columns and col in nat.columns:
                reg_sum = (
                    panel.dropna(subset=[col])
                    .groupby("date", as_index=False)[col]
                    .sum()
                    .rename(columns={col: "reg_total"})
                )
                cmp = reg_sum.merge(nat[["date", col]].dropna(), on="date", how="inner")
                if not cmp.empty:
                    rel = np.abs(cmp["reg_total"] - cmp[col]) / np.maximum(np.abs(cmp[col]), 1.0)
                    max_nat_emp_gap = max(max_nat_emp_gap, float(rel.max()))

        if "itaee" in panel.columns and "itaee" in nat.columns:
            sub_it = panel.dropna(subset=["itaee"]).copy()
            if state_itaee_weights is not None:
                w_map = {str(k).zfill(2): float(v) for k, v in state_itaee_weights.items()}
                sub_it["_w"] = sub_it["state_inegi"].map(w_map).fillna(0.0)
                agg = (
                    sub_it.assign(_wi=sub_it["_w"] * sub_it["itaee"])
                    .groupby("date", as_index=False)[["_wi", "_w"]]
                    .sum()
                )
                agg["reg_itaee"] = np.where(agg["_w"] > 0, agg["_wi"] / agg["_w"], np.nan)
            else:
                agg = (
                    sub_it.groupby("date", as_index=False)["itaee"]
                    .mean()
                    .rename(columns={"itaee": "reg_itaee"})
                )
            cmp_it = agg.merge(nat[["date", "itaee"]].dropna(), on="date", how="inner").dropna()
            if not cmp_it.empty:
                rel_it = np.abs(cmp_it["reg_itaee"] - cmp_it["itaee"]) / np.maximum(
                    np.abs(cmp_it["itaee"]), 1.0
                )
                max_nat_itaee_gap = float(rel_it.max())

    states_ok = (len(missing) == 0) if require_all_32_states else (len(present) >= 1)
    passed = bool(
        states_ok
        and max_lf_gap <= tol
        and max_form_gap <= tol
        and max_nat_emp_gap <= tol
        and max_nat_itaee_gap <= tol
    )
    return MexicoAccountingReport(
        passed=passed,
        n_states=len(present),
        missing_states=missing,
        max_lf_identity_gap=max_lf_gap,
        max_formality_identity_gap=max_form_gap,
        max_national_emp_rel_gap=max_nat_emp_gap,
        max_national_itaee_rel_gap=max_nat_itaee_gap,
        tol=tol,
    )


def fetch_mexico_itaee_bie(
    indicator_by_state: Mapping[str, str],
    *,
    token: str | None = None,
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Fetch quarterly ITAEE series per Mexican state from the INEGI BIE API."""
    tok = credentials.require("inegi", explicit=token)
    frames: list[pd.DataFrame] = []
    for st_raw, ind_id in sorted(indicator_by_state.items()):
        st_code = normalize_mx_state_code(st_raw)
        if st_code is None:
            raise ValueError(f"Unrecognized Mexican state code {st_raw!r}")
        url = INEGI_BIE_STATE_URL.format(
            indicator_id=ind_id, geo_code=f"070000{st_code}", token=tok,
        )
        raw = safe_get_bytes_cached(url, timeout=timeout)
        frames.append(parse_inegi_itaee_json(raw, state_inegi=st_code))
    if not frames:
        return pd.DataFrame(columns=["state_inegi", "date", "itaee"])
    return pd.concat(frames, ignore_index=True).sort_values(["state_inegi", "date"]).reset_index(drop=True)


def build_mexico_state_panel(
    *,
    itaee: pd.DataFrame | bytes | str | Mapping[str, Any] | None = None,
    imss: pd.DataFrame | bytes | str | None = None,
    enoe: pd.DataFrame | bytes | str | None = None,
    regional_cpi: pd.DataFrame | bytes | str | Mapping[str, Any] | None = None,
    centroids: pd.DataFrame | None = None,
    national_df: pd.DataFrame | None = None,
    state_itaee_weights: Mapping[str, float] | None = None,
    cartridge_path: str | Path | None = None,
    save_cartridge_path: str | Path | None = None,
    require_all_32_states: bool = True,
    accounting_tol: float = 1e-4,
    strict_accounting: bool = False,
) -> pd.DataFrame:
    """Assemble the 32-state Mexican subnational macroeconomic panel.

    Combines quarterly ITAEE activity, IMSS formal employment & daily wages,
    ENOE labor-market stocks & 4-state formality/unemployment rates, regional
    CPI, and the 32-state ``mx_state_centroids.csv`` geography.

    When ``cartridge_path`` is provided (and raw inputs are omitted), loads
    offline directly from the ``.pmz`` cartridge (`allow_pickle=False`).
    """
    if cartridge_path is not None and all(x is None for x in (itaee, imss, enoe, regional_cpi)):
        cart = pocket.load(Path(cartridge_path), verify=True)
        loaded = cart["mexico_state_panel"].copy()
        loaded["date"] = pd.to_datetime(loaded["date"])
        report = validate_mexico_state_accounting(
            loaded,
            national_df=national_df,
            state_itaee_weights=state_itaee_weights,
            require_all_32_states=require_all_32_states,
            tol=accounting_tol,
        )
        loaded.attrs["accounting"] = report
        return loaded

    geo = load_mx_state_centroids() if centroids is None else centroids.copy()
    geo["state_inegi"] = geo["state_inegi"].astype(str).str.zfill(2)

    frames: list[pd.DataFrame] = []
    if itaee is not None:
        if isinstance(itaee, pd.DataFrame) and {"state_inegi", "date", "itaee"} <= set(itaee.columns):
            it_df = itaee[["state_inegi", "date", "itaee"]].copy()
            it_df["state_inegi"] = it_df["state_inegi"].map(normalize_mx_state_code)
            it_df["date"] = pd.to_datetime(it_df["date"])
        else:
            assert not isinstance(itaee, pd.DataFrame)
            it_df = parse_inegi_itaee_json(itaee)
        frames.append(it_df)

    if imss is not None:
        im_df = parse_imss_formal_employment(imss)
        frames.append(im_df)

    if enoe is not None:
        en_df = parse_enoe_state_labor(enoe)
        frames.append(en_df)

    if regional_cpi is not None:
        cpi_df = parse_inegi_regional_cpi_json(regional_cpi, centroids=geo)
        frames.append(cpi_df)

    if not frames:
        raise ValueError(
            "build_mexico_state_panel requires at least one component frame/payload "
            "(itaee, imss, enoe, regional_cpi) or cartridge_path"
        )

    merged = frames[0]
    for nxt in frames[1:]:
        merged = merged.merge(nxt, on=["state_inegi", "date"], how="outer")

    # Broadcast quarterly series (ITAEE / quarterly ENOE) across months when
    # merged with a monthly spine, or keep exact date grid if pure quarterly.
    merged = merged.sort_values(["state_inegi", "date"]).reset_index(drop=True)
    merged = merged.merge(geo, on="state_inegi", how="left")

    for col in ("itaee", "emp_imss_formal", "wage_imss_daily", "cpi_regional", "lf_enoe", "emp_enoe"):
        if col in merged.columns:
            vals = pd.to_numeric(merged[col], errors="coerce")
            merged[f"log_{col}"] = np.log(vals.where(vals > 0, np.nan))

    report = validate_mexico_state_accounting(
        merged,
        national_df=national_df,
        state_itaee_weights=state_itaee_weights,
        require_all_32_states=require_all_32_states,
        tol=accounting_tol,
    )
    if strict_accounting and not report.passed:
        raise ValueError(
            f"Mexico 32-state accounting check failed: {report.to_frame().to_dict(orient='records')[0]}"
        )

    if save_cartridge_path is not None:
        pocket.pack(
            {"mexico_state_panel": merged, "accounting": report.to_frame()},
            Path(save_cartridge_path),
            source="INEGI / IMSS / ENOE 32-State Subnational Panel",
            notes="Mexican 32-state macroeconomic panel with geographic centroids",
        )

    # Store only JSON-safe primitives in attrs if the frame itself is packed later,
    # while exposing the structured report via attrs["accounting_report"] or returning it.
    merged.attrs["accounting"] = {
        "passed": report.passed,
        "n_states": report.n_states,
        "missing_states": list(report.missing_states),
        "max_lf_identity_gap": report.max_lf_identity_gap,
        "max_formality_identity_gap": report.max_formality_identity_gap,
        "max_national_emp_rel_gap": report.max_national_emp_rel_gap,
        "max_national_itaee_rel_gap": report.max_national_itaee_rel_gap,
        "tol": report.tol,
    }
    return merged


__all__ = [
    "INEGI_BIE_STATE_URL",
    "MX_STATE_CODES",
    "MexicoAccountingReport",
    "normalize_mx_state_code",
    "load_mx_state_centroids",
    "parse_inegi_itaee_json",
    "parse_imss_formal_employment",
    "parse_enoe_state_labor",
    "parse_inegi_regional_cpi_json",
    "validate_mexico_state_accounting",
    "fetch_mexico_itaee_bie",
    "build_mexico_state_panel",
]
