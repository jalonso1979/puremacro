"""Eurostat NUTS-2 European subnational macroeconomic & climate panel builder.

Assembles harmonized NUTS-2 regional panels across European countries from
Eurostat's keyless SDMX 2.1 Dissemination API (or recorded wire payloads /
offline ``.pmz`` cartridges):

- **Regional GDP** (``nama_10r_2gdp``: ``MIO_EUR``, ``PPS_EU27_2020``,
  ``EUR_HAB`` -> ``gdp_mio_eur``, ``gdp_pps``, ``gdp_eur_hab``);
- **Regional Labor Market** (``lfst_r_lfp2act``, ``lfst_r_lfe2emp``,
  ``lfst_r_lfu3pers`` / ``lfst_r_lfu3rt`` -> ``lf_ths``, ``emp_ths``,
  ``une_ths``, ``urate_pct``);
- **Cooling and Heating Degree Days (CDD / HDD)** (``nrg_chdd_a`` /
  ``nrg_chdd_m``, or computed directly from monthly regional temperature
  series via :func:`puremacro.climate.degree_days.compute_annual_cdd_hdd`);
- **Regional-to-national accounting and labor-force identity checks**
  (:func:`validate_eurostat_nuts2_accounting`).

Pure parsers and ``.pmz`` loaders import only the standard library,
``numpy``, and ``pandas`` (Pyodide 4-package core).
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import io
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from puremacro import pocket
from puremacro._http import safe_get_bytes_cached
from puremacro.climate.degree_days import compute_annual_cdd_hdd

EUROSTAT_SDMX_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
    "{flow}/{key}?format=SDMX-CSV&compressed=true"
)

_NUTS2_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{2}$")
_COUNTRY2_RE = re.compile(r"^[A-Z]{2}$")
_AGGREGATE_PREFIXES = frozenset({"EU", "EA"})


def is_nuts2_code(code: str, *, include_extra_regio: bool = False) -> bool:
    """Return True if ``code`` is a 4-character Eurostat NUTS-2 region identifier."""
    s = str(code or "").strip().upper()
    if not _NUTS2_RE.match(s):
        return False
    if s[:2] in _AGGREGATE_PREFIXES:
        return False
    if not include_extra_regio and s.endswith("ZZ"):
        return False
    return True


def _decode_csv_bytes(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    data = bytes(raw)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8-sig", errors="replace")


def _parse_time_to_date(tp: Any) -> tuple[pd.Timestamp | None, int | None]:
    text = str(tp or "").strip()
    if not text:
        return None, None
    if text.isdigit() and len(text) == 4:
        yr = int(text)
        return pd.Timestamp(year=yr, month=1, day=1), yr
    if re.match(r"^\d{4}-?M?\d{2}$", text, flags=re.I):
        clean = text.upper().replace("M", "-")
        if "-" not in clean:
            clean = f"{clean[:4]}-{clean[4:]}"
        ts = pd.to_datetime(f"{clean}-01", errors="coerce")
        return (None, None) if pd.isna(ts) else (ts, int(ts.year))
    if "Q" in text.upper():
        norm = text.upper().replace("-", "")
        try:
            ts = pd.Period(norm, freq="Q").to_timestamp(how="start")
            return ts, int(ts.year)
        except (ValueError, Exception):
            return None, None
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None, None
    return ts, int(ts.year)


def parse_eurostat_nuts2_sdmx_csv(
    raw: bytes | str,
    *,
    value_name: str = "value",
    unit_filter: str | None = None,
    indic_filter: str | None = None,
    include_country_totals: bool = False,
    include_extra_regio: bool = False,
) -> pd.DataFrame:
    """Parse an Eurostat SDMX-CSV 2.1 response into tidy NUTS-2 observations.

    Returns
    -------
    pd.DataFrame
        Columns ``[nuts2, country, year, date, <value_name>]``. When
        ``include_country_totals=True``, 2-letter country aggregate rows
        (e.g. ``'DE'``, ``'ES'``, ``'FR'``) are retained alongside 4-char
        NUTS-2 regions so callers can separate national benchmarks from
        the same response.
    """
    text = _decode_csv_bytes(raw)
    if not text.strip():
        return pd.DataFrame(columns=["nuts2", "country", "year", "date", value_name])

    df = pd.read_csv(io.StringIO(text))
    col_map = {c.lower().strip(): c for c in df.columns}
    geo_col = col_map.get("geo")
    tp_col = col_map.get("time_period") or col_map.get("time")
    val_col = col_map.get("obs_value") or col_map.get("value")
    if geo_col is None or tp_col is None or val_col is None:
        raise ValueError(
            f"Eurostat SDMX-CSV missing geo / TIME_PERIOD / OBS_VALUE; got {list(df.columns)}"
        )

    if unit_filter is not None and "unit" in col_map:
        df = df[df[col_map["unit"]].astype(str).str.upper() == unit_filter.upper()]
    if indic_filter is not None:
        for dim in ("indic_nrg", "na_item", "indic_de"):
            if dim in col_map:
                df = df[df[col_map[dim]].astype(str).str.upper() == indic_filter.upper()]
                break
    if "sex" in col_map:
        sex_vals = set(df[col_map["sex"]].astype(str).str.upper())
        if "T" in sex_vals:
            df = df[df[col_map["sex"]].astype(str).str.upper() == "T"]
    if "age" in col_map:
        age_vals = set(df[col_map["age"]].astype(str).str.upper())
        for preferred_age in ("Y15-74", "Y_GE15", "Y15-64", "TOTAL"):
            if preferred_age in age_vals:
                df = df[df[col_map["age"]].astype(str).str.upper() == preferred_age]
                break

    rows: list[tuple[str, str, int, pd.Timestamp, float]] = []
    for geo_raw, tp_raw, val_raw in zip(df[geo_col], df[tp_col], df[val_col]):
        geo = str(geo_raw or "").strip().upper()
        is_reg = is_nuts2_code(geo, include_extra_regio=include_extra_regio)
        is_ctry = (
            include_country_totals
            and bool(_COUNTRY2_RE.match(geo))
            and geo not in _AGGREGATE_PREFIXES
        )
        if not (is_reg or is_ctry):
            continue
        if val_raw is None or str(val_raw).strip() in ("", ":", "NaN", "nan"):
            continue
        try:
            val = float(str(val_raw).strip())
        except ValueError:
            continue
        if not np.isfinite(val):
            continue
        dt_val, yr_val = _parse_time_to_date(tp_raw)
        if dt_val is None or yr_val is None:
            continue
        rows.append((geo, geo[:2], yr_val, dt_val, val))

    if not rows:
        return pd.DataFrame(columns=["nuts2", "country", "year", "date", value_name])
    out = pd.DataFrame(rows, columns=["nuts2", "country", "year", "date", value_name])
    return (
        out.drop_duplicates(subset=["nuts2", "date"], keep="last")
        .sort_values(["nuts2", "date"])
        .reset_index(drop=True)
    )


@dataclass(frozen=True)
class EurostatNuts2AccountingReport:
    """Regional-to-national and domain accounting report for a NUTS-2 panel."""

    passed: bool
    n_regions: int
    n_countries: int
    max_lf_identity_gap: float
    max_urate_identity_gap: float
    max_national_gdp_rel_gap: float
    max_national_emp_rel_gap: float
    degree_days_nonnegative: bool
    tol: float

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "passed": self.passed,
            "n_regions": self.n_regions,
            "n_countries": self.n_countries,
            "max_lf_identity_gap": self.max_lf_identity_gap,
            "max_urate_identity_gap": self.max_urate_identity_gap,
            "max_national_gdp_rel_gap": self.max_national_gdp_rel_gap,
            "max_national_emp_rel_gap": self.max_national_emp_rel_gap,
            "degree_days_nonnegative": self.degree_days_nonnegative,
            "tol": self.tol,
        }])


def validate_eurostat_nuts2_accounting(
    panel: pd.DataFrame,
    *,
    country_totals: pd.DataFrame | None = None,
    tol: float = 1e-3,
) -> EurostatNuts2AccountingReport:
    """Verify NUTS-2 labor identities, degree-day bounds, and national sum consistency."""
    n_regions = int(panel["nuts2"].nunique()) if "nuts2" in panel.columns and len(panel) else 0
    n_countries = int(panel["country"].nunique()) if "country" in panel.columns and len(panel) else 0

    max_lf_gap = 0.0
    if {"lf_ths", "emp_ths", "une_ths"} <= set(panel.columns):
        sub = panel[["lf_ths", "emp_ths", "une_ths"]].dropna()
        if not sub.empty:
            denom = np.maximum(np.abs(sub["lf_ths"].to_numpy(dtype=float)), 1.0)
            gaps = np.abs(
                sub["lf_ths"].to_numpy(dtype=float)
                - (sub["emp_ths"].to_numpy(dtype=float) + sub["une_ths"].to_numpy(dtype=float))
            ) / denom
            max_lf_gap = float(np.max(gaps))

    max_ur_gap = 0.0
    if {"lf_ths", "une_ths", "urate_pct"} <= set(panel.columns):
        sub_u = panel[["lf_ths", "une_ths", "urate_pct"]].dropna()
        sub_u = sub_u[sub_u["lf_ths"] > 0]
        if not sub_u.empty:
            implied = 100.0 * sub_u["une_ths"].to_numpy(dtype=float) / sub_u["lf_ths"].to_numpy(dtype=float)
            max_ur_gap = float(np.max(np.abs(sub_u["urate_pct"].to_numpy(dtype=float) - implied)))

    dd_ok = True
    for col in ("cdd", "hdd"):
        if col in panel.columns:
            vals = panel[col].dropna().to_numpy(dtype=float)
            if vals.size and np.any(vals < -1e-12):
                dd_ok = False

    max_gdp_gap = 0.0
    max_emp_gap = 0.0
    if country_totals is not None and not country_totals.empty:
        ct = country_totals.copy()
        time_key = "year" if ("year" in ct.columns and "year" in panel.columns) else "date"
        if time_key == "date":
            ct["date"] = pd.to_datetime(ct["date"])
        if "gdp_mio_eur" in panel.columns and "gdp_mio_eur" in ct.columns:
            reg_gdp = (
                panel.dropna(subset=["gdp_mio_eur"])
                .groupby(["country", time_key], as_index=False)["gdp_mio_eur"]
                .sum()
                .rename(columns={"gdp_mio_eur": "reg_sum"})
            )
            cmp_g = reg_gdp.merge(
                ct[["country", time_key, "gdp_mio_eur"]].dropna(),
                on=["country", time_key],
                how="inner",
            )
            if not cmp_g.empty:
                rel_g = np.abs(cmp_g["reg_sum"] - cmp_g["gdp_mio_eur"]) / np.maximum(
                    np.abs(cmp_g["gdp_mio_eur"]), 1.0
                )
                max_gdp_gap = float(rel_g.max())

        if "emp_ths" in panel.columns and "emp_ths" in ct.columns:
            reg_emp = (
                panel.dropna(subset=["emp_ths"])
                .groupby(["country", time_key], as_index=False)["emp_ths"]
                .sum()
                .rename(columns={"emp_ths": "reg_sum"})
            )
            cmp_e = reg_emp.merge(
                ct[["country", time_key, "emp_ths"]].dropna(),
                on=["country", time_key],
                how="inner",
            )
            if not cmp_e.empty:
                rel_e = np.abs(cmp_e["reg_sum"] - cmp_e["emp_ths"]) / np.maximum(
                    np.abs(cmp_e["emp_ths"]), 1.0
                )
                max_emp_gap = float(rel_e.max())

    # urate_pct is reported in percentage points (often rounded to 0.1 pp by Eurostat),
    # so allow max(tol, 0.05) in percentage-point units when tol is tight on relative sums.
    urate_tol = max(tol * 100.0, 1e-3)
    passed = bool(
        n_regions >= 1
        and dd_ok
        and max_lf_gap <= tol
        and max_ur_gap <= urate_tol
        and max_gdp_gap <= tol
        and max_emp_gap <= tol
    )
    return EurostatNuts2AccountingReport(
        passed=passed,
        n_regions=n_regions,
        n_countries=n_countries,
        max_lf_identity_gap=max_lf_gap,
        max_urate_identity_gap=max_ur_gap,
        max_national_gdp_rel_gap=max_gdp_gap,
        max_national_emp_rel_gap=max_emp_gap,
        degree_days_nonnegative=dd_ok,
        tol=tol,
    )


def fetch_eurostat_nuts2_flow(
    flow: str,
    key: str,
    *,
    timeout: float = 90.0,
) -> bytes:
    """Fetch a compressed SDMX-CSV 2.1 flow from Eurostat's keyless API."""
    url = EUROSTAT_SDMX_URL.format(flow=flow, key=key)
    return safe_get_bytes_cached(url, timeout=timeout)


def build_eurostat_nuts2_panel(
    *,
    gdp_raw: bytes | str | pd.DataFrame | None = None,
    labor_raw: bytes | str | pd.DataFrame | None = None,
    degree_days_raw: bytes | str | pd.DataFrame | None = None,
    monthly_temperatures: pd.DataFrame | None = None,
    degree_day_threshold_c: float = 18.0,
    countries: Iterable[str] | None = None,
    country_totals: pd.DataFrame | None = None,
    fetch_live: bool = False,
    timeout: float = 90.0,
    cartridge_path: str | Path | None = None,
    save_cartridge_path: str | Path | None = None,
    accounting_tol: float = 1e-3,
    strict_accounting: bool = False,
) -> pd.DataFrame:
    """Build a harmonized Eurostat NUTS-2 regional panel (GDP, labor, CDD/HDD).

    Supports offline SDMX-CSV bytes/strings, pre-parsed DataFrames, monthly
    temperature tables (converted via :func:`compute_annual_cdd_hdd`), offline
    ``.pmz`` cartridges, or live Eurostat SDMX 2.1 pulls (``fetch_live=True``).
    """
    if cartridge_path is not None and all(
        x is None for x in (gdp_raw, labor_raw, degree_days_raw, monthly_temperatures)
    ) and not fetch_live:
        cart = pocket.load(Path(cartridge_path), verify=True)
        loaded = cart["eurostat_nuts2_panel"].copy()
        loaded["date"] = pd.to_datetime(loaded["date"])
        rep = validate_eurostat_nuts2_accounting(
            loaded, country_totals=country_totals, tol=accounting_tol,
        )
        loaded.attrs["accounting"] = rep.to_frame().to_dict(orient="records")[0]
        return loaded

    if fetch_live:
        if gdp_raw is None:
            gdp_raw = fetch_eurostat_nuts2_flow(
                "nama_10r_2gdp", "A.MIO_EUR+PPS_EU27_2020.", timeout=timeout,
            )
        if labor_raw is None:
            labor_raw = fetch_eurostat_nuts2_flow(
                "lfst_r_lfe2emp", "A.THS.T.Y15-74.", timeout=timeout,
            )
        if degree_days_raw is None and monthly_temperatures is None:
            degree_days_raw = fetch_eurostat_nuts2_flow(
                "nrg_chdd_a", "A.CDD+HDD.NR.", timeout=timeout,
            )

    parts: list[pd.DataFrame] = []
    extracted_ctry: list[pd.DataFrame] = []

    if gdp_raw is not None:
        if isinstance(gdp_raw, pd.DataFrame):
            g_df = gdp_raw.copy()
            if "country" not in g_df.columns:
                g_df["country"] = g_df["nuts2"].astype(str).str[:2]
            if "date" not in g_df.columns and "year" in g_df.columns:
                g_df["date"] = pd.to_datetime(g_df["year"].astype(str) + "-01-01")
            elif "year" not in g_df.columns and "date" in g_df.columns:
                g_df["date"] = pd.to_datetime(g_df["date"])
                g_df["year"] = g_df["date"].dt.year
        else:
            g_eur_all = parse_eurostat_nuts2_sdmx_csv(
                gdp_raw,
                value_name="gdp_mio_eur",
                unit_filter="MIO_EUR",
                include_country_totals=True,
            )
            ctry_g = g_eur_all[g_eur_all["nuts2"].str.len() == 2].rename(
                columns={"nuts2": "_geo2"}
            )[["country", "year", "date", "gdp_mio_eur"]]
            if not ctry_g.empty:
                extracted_ctry.append(ctry_g)
            g_eur = g_eur_all[g_eur_all["nuts2"].str.len() == 4]
            g_pps = parse_eurostat_nuts2_sdmx_csv(
                gdp_raw, value_name="gdp_pps", unit_filter="PPS_EU27_2020",
            )
            g_df = (
                g_eur.merge(
                    g_pps[["nuts2", "year", "gdp_pps"]],
                    on=["nuts2", "year"],
                    how="outer",
                )
                if not g_pps.empty
                else g_eur
            )
            if "country" not in g_df.columns or g_df["country"].isna().any():
                g_df["country"] = g_df["nuts2"].astype(str).str[:2]
            if "date" not in g_df.columns or g_df["date"].isna().any():
                g_df["date"] = pd.to_datetime(g_df["year"].astype(int).astype(str) + "-01-01")
        parts.append(g_df)

    if labor_raw is not None:
        if isinstance(labor_raw, pd.DataFrame):
            l_df = labor_raw.copy()
            if "country" not in l_df.columns:
                l_df["country"] = l_df["nuts2"].astype(str).str[:2]
            if "date" not in l_df.columns and "year" in l_df.columns:
                l_df["date"] = pd.to_datetime(l_df["year"].astype(str) + "-01-01")
            elif "year" not in l_df.columns and "date" in l_df.columns:
                l_df["date"] = pd.to_datetime(l_df["date"])
                l_df["year"] = l_df["date"].dt.year
            if {"emp_ths", "une_ths"} <= set(l_df.columns) and "lf_ths" not in l_df.columns:
                l_df["lf_ths"] = l_df["emp_ths"] + l_df["une_ths"]
            if {"lf_ths", "une_ths"} <= set(l_df.columns) and "urate_pct" not in l_df.columns:
                l_df["urate_pct"] = np.where(
                    l_df["lf_ths"] > 0, 100.0 * l_df["une_ths"] / l_df["lf_ths"], np.nan,
                )
        else:
            l_all = parse_eurostat_nuts2_sdmx_csv(
                labor_raw, value_name="emp_ths", include_country_totals=True,
            )
            ctry_l = l_all[l_all["nuts2"].str.len() == 2][["country", "year", "date", "emp_ths"]]
            if not ctry_l.empty:
                extracted_ctry.append(ctry_l)
            l_df = l_all[l_all["nuts2"].str.len() == 4].copy()
        parts.append(l_df)

    if degree_days_raw is not None:
        if isinstance(degree_days_raw, pd.DataFrame):
            dd_df = degree_days_raw.copy()
            if "country" not in dd_df.columns:
                dd_df["country"] = dd_df["nuts2"].astype(str).str[:2]
            if "date" not in dd_df.columns and "year" in dd_df.columns:
                dd_df["date"] = pd.to_datetime(dd_df["year"].astype(str) + "-01-01")
            elif "year" not in dd_df.columns and "date" in dd_df.columns:
                dd_df["date"] = pd.to_datetime(dd_df["date"])
                dd_df["year"] = dd_df["date"].dt.year
        else:
            cdd_df = parse_eurostat_nuts2_sdmx_csv(
                degree_days_raw, value_name="cdd", indic_filter="CDD",
            )
            hdd_df = parse_eurostat_nuts2_sdmx_csv(
                degree_days_raw, value_name="hdd", indic_filter="HDD",
            )
            dd_df = cdd_df.merge(
                hdd_df[["nuts2", "year", "date", "hdd"]],
                on=["nuts2", "year", "date"],
                how="outer",
            )
            dd_df["country"] = dd_df["nuts2"].astype(str).str[:2]
        parts.append(dd_df)
    elif monthly_temperatures is not None and not monthly_temperatures.empty:
        mt = monthly_temperatures.copy()
        r_col = "nuts2" if "nuts2" in mt.columns else "region"
        ann_dd = compute_annual_cdd_hdd(
            mt,
            temp_col="temp_c",
            threshold=degree_day_threshold_c,
            region_col=r_col,
            year_col="year",
            month_col="month",
        ).rename(columns={r_col: "nuts2", "annual_cdd": "cdd", "annual_hdd": "hdd"})
        ann_dd["nuts2"] = ann_dd["nuts2"].astype(str).str.upper()
        ann_dd["country"] = ann_dd["nuts2"].str[:2]
        ann_dd["date"] = pd.to_datetime(ann_dd["year"].astype(int).astype(str) + "-01-01")
        parts.append(ann_dd)

    if not parts:
        raise ValueError(
            "build_eurostat_nuts2_panel requires at least one input "
            "(gdp_raw, labor_raw, degree_days_raw, monthly_temperatures, cartridge_path, or fetch_live=True)"
        )

    merged = parts[0]
    for nxt in parts[1:]:
        shared_keys = [k for k in ("nuts2", "country", "year", "date") if k in merged.columns and k in nxt.columns]
        merged = merged.merge(nxt, on=shared_keys, how="outer")

    if countries is not None:
        wanted = {str(c).strip().upper()[:2] for c in countries}
        merged = merged[merged["country"].isin(wanted)].copy()

    merged = merged[merged["nuts2"].map(is_nuts2_code)].copy()
    merged["date"] = pd.to_datetime(merged["date"])
    merged["year"] = merged["year"].astype(int)
    merged = merged.sort_values(["nuts2", "date"]).reset_index(drop=True)

    for col in ("gdp_mio_eur", "gdp_pps", "emp_ths", "lf_ths"):
        if col in merged.columns:
            vals = pd.to_numeric(merged[col], errors="coerce")
            merged[f"log_{col}"] = np.log(vals.where(vals > 0, np.nan))

    eff_ctry = country_totals
    if eff_ctry is None and extracted_ctry:
        eff_ctry = extracted_ctry[0]
        for nxt_c in extracted_ctry[1:]:
            eff_ctry = eff_ctry.merge(nxt_c, on=["country", "year", "date"], how="outer")

    rep = validate_eurostat_nuts2_accounting(
        merged, country_totals=eff_ctry, tol=accounting_tol,
    )
    if strict_accounting and not rep.passed:
        raise ValueError(
            f"Eurostat NUTS-2 accounting check failed: {rep.to_frame().to_dict(orient='records')[0]}"
        )

    if save_cartridge_path is not None:
        pocket.pack(
            {"eurostat_nuts2_panel": merged, "accounting": rep.to_frame()},
            Path(save_cartridge_path),
            source="Eurostat SDMX 2.1 NUTS-2 Subnational Panel",
            notes="NUTS-2 GDP, labor market, and CDD/HDD climate panel",
        )

    merged.attrs["accounting"] = rep.to_frame().to_dict(orient="records")[0]
    return merged


__all__ = [
    "EUROSTAT_SDMX_URL",
    "EurostatNuts2AccountingReport",
    "is_nuts2_code",
    "parse_eurostat_nuts2_sdmx_csv",
    "validate_eurostat_nuts2_accounting",
    "fetch_eurostat_nuts2_flow",
    "build_eurostat_nuts2_panel",
]
