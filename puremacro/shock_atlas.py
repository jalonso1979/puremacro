"""Unified shock-series registry for the labor-transitions & macro shock atlas.

Each loader returns a monthly ``pd.Series`` of shock values, z-scored against
its own sample. To work identically in wheel-only installs, Pyodide/browser
sessions (without ``data/raw/``, ``pyarrow``, or ``openpyxl``), and local
author checkouts, shock resolution follows a 3-tier hierarchy whenever an
explicit raw checkout file is absent under ``root``:

1. **Tier 1 — Portable ``.pmz`` Shock Cartridge** (:mod:`puremacro.pocket` /
   :mod:`puremacro.runtime.store`): searches explicit ``cartridge=`` path,
   ``$PUREMACRO_SHOCK_ATLAS_PMZ``, ``<root>/shock_atlas.pmz``, per-shock
   ``<root>/notebooks/data_cache/<slug>.pmz``, and the user cache directory.
2. **Tier 2 — Packaged Offline Replications & Datasets**
   (:mod:`puremacro.datasets`, :mod:`puremacro.narrative.replication`, and
   :mod:`puremacro.replication._data`): zero-network, zero-Excel/Parquet CSV
   snapshots shipped inside the wheel (Romer & Romer 2010, Mertens & Ravn 2013,
   Ramey / Ramey-Zubairy defense news).
3. **Tier 3 — Opt-in Live/Cached Fetchers** (:mod:`puremacro.fetch` +
   :mod:`puremacro.credentials`): ``epu``, ``wui``, ``gpr``, ``fernald``,
   keyless ``fetch_fred``, and ``fredapi`` when ``allow_fetch=True`` or
   ``PUREMACRO_SHOCK_ATLAS_FETCH=1``.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd


_ACTIVE_CARTRIDGE: ContextVar[Path | None] = ContextVar(
    "_ACTIVE_CARTRIDGE", default=None
)
_ACTIVE_ALLOW_FETCH: ContextVar[bool] = ContextVar(
    "_ACTIVE_ALLOW_FETCH", default=False
)


@dataclass(frozen=True)
class ShockSpec:
    name: str
    label: str
    category: str
    loader: Callable[[Path], pd.Series]


def _z(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return (s - s.mean()) / s.std(ddof=0)


def _fetch_enabled() -> bool:
    return _ACTIVE_ALLOW_FETCH.get() or os.environ.get("PUREMACRO_SHOCK_ATLAS_FETCH") == "1"


def _series_from_frame(df: pd.DataFrame, *, preferred_col: str | None = None) -> pd.Series:
    work = df.copy()
    if not isinstance(work.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        cols_low = {str(c).lower(): c for c in work.columns}
        dcol = cols_low.get("date") or cols_low.get("month") or cols_low.get("qdate")
        if dcol is not None:
            work[dcol] = pd.to_datetime(work[dcol])
            work = work.set_index(dcol)
    if isinstance(work.index, pd.PeriodIndex):
        work.index = work.index.to_timestamp()
    else:
        work.index = pd.to_datetime(work.index)

    if preferred_col is not None and preferred_col in work.columns:
        col = preferred_col
    elif "value" in work.columns:
        col = "value"
    elif work.shape[1] == 1:
        col = work.columns[0]
    else:
        num_cols = [
            c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])
        ]
        if not num_cols:
            raise ValueError(f"No numeric shock column in frame columns {list(work.columns)}")
        col = num_cols[0]
    s = work[col].astype(float).dropna().sort_index()
    return s


def pack_shock_cartridge(
    shocks: Mapping[str, pd.Series],
    path: Path | str,
    *,
    source: str = "puremacro.shock_atlas",
    vintage: str = "bundled",
) -> Path:
    """Pack a mapping of ``{shock_name: pd.Series}`` into a portable ``.pmz`` cartridge.

    Uses :func:`puremacro.pocket.pack` (pure NumPy/ZIP ``.pmz``, zero ``pyarrow``,
    ``openpyxl``, or ``pickle``) so the resulting cartridge loads identically on
    desktops, clean-room wheels, and Pyodide.
    """
    from . import pocket

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for name, ser in shocks.items():
        s = ser.dropna().astype(float)
        idx = s.index.to_timestamp() if isinstance(s.index, pd.PeriodIndex) else pd.to_datetime(s.index)
        frames[str(name)] = pd.DataFrame({"date": idx, "value": s.to_numpy(dtype=float)})
    pocket.pack(frames, target, source=source, vintage=vintage)
    return target


def load_shock_from_cartridge(path: Path | str, name: str) -> pd.Series | None:
    """Read shock ``name`` from a ``.pmz`` pocket cartridge or single-frame store."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        from . import pocket

        cart = pocket.load(p)
        if name in cart.frames:
            return _series_from_frame(cart[name], preferred_col="value")
        if len(cart.frames) == 1:
            only_df = next(iter(cart.frames.values()))
            if "shock" in only_df.columns and name in set(only_df["shock"]):
                sub = only_df.loc[only_df["shock"] == name]
                return _series_from_frame(sub, preferred_col="value")
            if name in only_df.columns:
                return _series_from_frame(only_df, preferred_col=name)
    except Exception:
        pass
    try:
        from .runtime.store import load_frame

        df = load_frame(p)
        if name in df.columns:
            return _series_from_frame(df, preferred_col=name)
        if "value" in df.columns or df.shape[1] == 1:
            return _series_from_frame(df)
    except Exception:
        pass
    return None


def _resolve_tier1_pmz(
    name: str,
    root: Path | None,
    *,
    cache_slug: str | None = None,
) -> pd.Series | None:
    """Tier 1: search portable ``.pmz`` shock cartridges and ``runtime.store`` caches."""
    from .cache import disk_cache_path

    candidates: list[Path] = []
    active = _ACTIVE_CARTRIDGE.get()
    if active is not None:
        candidates.append(active)
    env_pmz = os.environ.get("PUREMACRO_SHOCK_ATLAS_PMZ")
    if env_pmz:
        candidates.append(Path(env_pmz))
    if root is not None:
        r = Path(root)
        if r.is_file() and r.suffix == ".pmz":
            candidates.append(r)
        else:
            candidates.append(r / "shock_atlas.pmz")
            candidates.append(r / "data" / "shock_atlas.pmz")
            if cache_slug:
                candidates.append(r / "notebooks" / "data_cache" / f"{cache_slug}.pmz")
    candidates.append(disk_cache_path(f"shock_{name}", namespace="shock_atlas", suffix=".pmz"))
    candidates.append(disk_cache_path("shock_atlas", namespace="shock_atlas", suffix=".pmz"))

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen or not cand.exists():
            continue
        seen.add(cand)
        if cache_slug and cand.name == f"{cache_slug}.pmz":
            try:
                from .runtime.store import load_frame

                return _series_from_frame(load_frame(cand))
            except Exception:
                pass
        s = load_shock_from_cartridge(cand, name)
        if s is not None and len(s) > 0:
            return s
    return None


def _write_cache_frame(df: pd.DataFrame, pq_path: Path) -> None:
    """Write ``df`` to ``pq_path`` when a parquet engine exists, else ``.pmz``."""
    from ._optional import has_engine

    pq_path.parent.mkdir(parents=True, exist_ok=True)
    if has_engine("parquet"):
        df.to_parquet(pq_path, index=False)
    else:
        from .runtime.store import save_frame

        save_frame(df, pq_path.with_suffix(".pmz"))


def _quarterly_shock_to_monthly_zero_fill(s: pd.Series) -> pd.Series:
    idx = s.index.to_timestamp() if isinstance(s.index, pd.PeriodIndex) else pd.to_datetime(s.index)
    q = pd.Series(s.to_numpy(dtype=float), index=idx).dropna().sort_index()
    return q.resample("MS").asfreq().fillna(0.0)


def _quarterly_level_to_monthly_ffill(s: pd.Series) -> pd.Series:
    idx = (
        s.index.to_timestamp(how="end")
        if isinstance(s.index, pd.PeriodIndex)
        else pd.to_datetime(s.index)
    )
    q = pd.Series(s.to_numpy(dtype=float), index=idx).dropna().sort_index()
    return q.resample("MS").ffill()


# -------------------- individual loaders --------------------------


def _load_ltui(root: Path | None = None) -> pd.Series:
    from ._optional import has_engine, require_engines

    pq: Path | None = None
    if root is not None:
        r = Path(root)
        pq = r / "notebooks" / "data_cache" / "ltui_usa_monthly.parquet"
        if pq.exists() and has_engine("parquet"):
            df = pd.read_parquet(pq)
            df["date"] = pd.to_datetime(df["date"])
            return _z(df.set_index("date")["ltui_z"])
    s_pmz = _resolve_tier1_pmz("LTUI", root, cache_slug="ltui_usa_monthly")
    if s_pmz is not None:
        return _z(s_pmz)
    if pq is not None and pq.exists():
        require_engines("parquet", feature="load_all_shocks")
    raise FileNotFoundError(
        "LTUI shock series not found in .pmz cartridge or notebooks/data_cache/ltui_usa_monthly.parquet."
    )


def _load_epu_national(root: Path | None = None) -> pd.Series:
    from ._optional import has_engine, require_engines

    xls: Path | None = None
    if root is not None:
        xls = Path(root) / "data" / "raw" / "www.policyuncertainty.com" / "media_US_Historical_EPU_data.xlsx"
        if xls.exists() and has_engine("excel"):
            df = pd.read_excel(xls)
            cols = {c.lower(): c for c in df.columns}
            year_col = cols.get("year")
            month_col = cols.get("month")
            epu_col = (
                next((cols[c] for c in cols if "us" in c.lower() and "epu" in c.lower()), None)
                or next((cols[c] for c in cols if "news" in c.lower() and "based" in c.lower()), None)
                or next((cols[c] for c in cols if "epu" in c.lower()), None)
            )
            if year_col is None or epu_col is None:
                raise ValueError(f"Could not parse EPU columns: {list(df.columns)}")
            df = df.dropna(subset=[year_col, epu_col]).copy()
            df["date"] = pd.to_datetime(
                df[year_col].astype(int).astype(str)
                + "-"
                + df[month_col].astype(int).astype(str).str.zfill(2)
                + "-01"
            )
            return _z(df.set_index("date")[epu_col].astype(float))

    s_pmz = _resolve_tier1_pmz("EPU_US", root)
    if s_pmz is not None:
        return _z(s_pmz)
    if xls is not None and xls.exists():
        require_engines("excel", feature="load_all_shocks")

    if _fetch_enabled():
        from .fetch import epu_news_historical

        fetched = epu_news_historical.fetch()
        sub = fetched.loc[fetched["code"] == "USA"] if "code" in fetched.columns else fetched
        s = sub.set_index(pd.to_datetime(sub["date"]))["value"].astype(float).sort_index()
        return _z(s)

    raise FileNotFoundError(
        "EPU_US shock series not found in .pmz cartridge; pack a cartridge or pass allow_fetch=True."
    )


def _load_wui(root: Path | None = None) -> pd.Series:
    """World Uncertainty Index, GDP-weighted (Ahir, Bloom, Furceri)."""
    from ._optional import has_engine, require_engines

    xls: Path | None = None
    if root is not None:
        xls = Path(root) / "data" / "raw" / "worlduncertaintyindex.com" / "wp-content_uploads_2024_10_WUI_Data.xlsx"
        if xls.exists() and has_engine("excel"):
            df = pd.read_excel(xls, sheet_name="F1", header=2)
            date_col = df.columns[0]
            val_col = next((c for c in df.columns if "WUI" in str(c).upper()), None)
            if val_col is None:
                raise ValueError(f"WUI column not found: {list(df.columns)}")
            df = df.dropna(subset=[date_col, val_col]).copy()
            raw = df[date_col].astype(str).str.lower().str.replace(" ", "")
            valid = raw.str.match(r"^\d{4}q[1-4]$", na=False)
            df = df.loc[valid].copy()
            df["qdate"] = pd.PeriodIndex(
                df[date_col].astype(str).str.replace(" ", ""), freq="Q"
            ).to_timestamp(how="end")
            q = df.set_index("qdate")[val_col].astype(float).dropna()
            m = q.resample("MS").ffill()
            return _z(m)

    s_pmz = _resolve_tier1_pmz("WUI", root)
    if s_pmz is not None:
        return _z(s_pmz)
    if xls is not None and xls.exists():
        require_engines("excel", feature="load_all_shocks")

    if _fetch_enabled():
        from .fetch import wui

        fetched = wui.fetch_q()
        sub = fetched.loc[fetched["code"] == "USA"] if ("code" in fetched.columns and "USA" in set(fetched["code"])) else fetched
        q = sub.groupby(pd.to_datetime(sub["date"]))["value"].mean().sort_index()
        return _z(q.resample("MS").ffill())

    raise FileNotFoundError(
        "WUI shock series not found in .pmz cartridge; pack a cartridge or pass allow_fetch=True."
    )


def _load_gpr(root: Path | None = None) -> pd.Series:
    if root is not None:
        xls = Path(root) / "data" / "raw" / "www.matteoiacoviello.com" / "gpr_files_data_gpr_export.xls"
        if xls.exists():
            df = pd.read_excel(xls)
            date_col = next(
                (c for c in df.columns if "month" in str(c).lower() or "date" in str(c).lower()),
                df.columns[0],
            )
            val_col = next(
                (c for c in df.columns if str(c).upper() == "GPR" or "GPR_RECENT" in str(c).upper()),
                None,
            )
            if val_col is None:
                val_col = next((c for c in df.columns if "gpr" in str(c).lower()), None)
            if val_col is None:
                raise ValueError(f"GPR column not found in {list(df.columns)}")
            df["date"] = pd.to_datetime(df[date_col])
            return _z(df.set_index("date")[val_col].astype(float).dropna())

    s_pmz = _resolve_tier1_pmz("GPR", root)
    if s_pmz is not None:
        return _z(s_pmz)

    if _fetch_enabled():
        from .fetch import gpr

        fetched = gpr.fetch()
        sub = fetched.loc[fetched["code"] == "WLD"] if "code" in fetched.columns else fetched
        s = sub.set_index(pd.to_datetime(sub["date"]))["value"].astype(float).sort_index()
        return _z(s)

    raise FileNotFoundError(
        "GPR shock series not found in .pmz cartridge; pack a cartridge or pass allow_fetch=True."
    )


def _parse_romer_tax_df(df: pd.DataFrame) -> pd.Series:
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = (
        cols_lower.get("date")
        or cols_lower.get("qdate")
        or cols_lower.get("quarter")
        or cols_lower.get("yyyyq")
        or df.columns[0]
    )
    val_col = (
        cols_lower.get("exogenous")
        or cols_lower.get("rr")
        or cols_lower.get("shock")
        or cols_lower.get("rr_exog")
        or cols_lower.get("romer_romer_exog")
    )
    if val_col is None:
        for c in df.columns:
            if c == date_col:
                continue
            try:
                df[c].astype(float)
                val_col = c
                break
            except Exception:
                continue
    if val_col is None:
        raise ValueError(f"Could not find RR shock column in {list(df.columns)}")
    raw_dates = df[date_col]
    try:
        idx = pd.PeriodIndex(raw_dates.astype(str), freq="Q").to_timestamp()
    except Exception:
        idx = pd.to_datetime(raw_dates)
    s = pd.Series(df[val_col].astype(float).to_numpy(), index=idx).dropna().sort_index()
    out = s.resample("MS").asfreq().fillna(0.0)
    return _z(out)


def _load_romer_tax(root: Path | None = None) -> pd.Series:
    if root is not None:
        csv_path = Path(root) / "data" / "raw" / "romer_romer_2010_tax_shocks.csv"
        if csv_path.exists():
            return _parse_romer_tax_df(pd.read_csv(csv_path))

    s_pmz = _resolve_tier1_pmz("RR_tax", root)
    if s_pmz is not None:
        return _z(s_pmz)

    # Tier 2: packaged offline datasets / narrative.replication
    try:
        from .datasets import load_narrative_tax_shocks

        tax_df = load_narrative_tax_shocks()
        col = "romer_romer_exog" if "romer_romer_exog" in tax_df.columns else "rr_exog"
        return _z(_quarterly_shock_to_monthly_zero_fill(tax_df[col].astype(float)))
    except Exception:
        from .narrative.replication import load_romer_romer_2010

        inst = load_romer_romer_2010()
        return _z(_quarterly_shock_to_monthly_zero_fill(inst.announcement_series.astype(float)))


def _parse_ramey_df(df: pd.DataFrame) -> pd.Series:
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = cols_lower.get("date") or cols_lower.get("qdate") or df.columns[0]
    val_col = (
        cols_lower.get("news")
        or cols_lower.get("ramey_news")
        or cols_lower.get("ramey_def_news")
    )
    if val_col is None:
        for c in df.columns:
            if c == date_col:
                continue
            try:
                df[c].astype(float)
                val_col = c
                break
            except Exception:
                continue
    if val_col is None:
        raise ValueError(f"Could not find Ramey news column in {list(df.columns)}")
    raw_dates = df[date_col]
    try:
        idx = pd.PeriodIndex(raw_dates.astype(str), freq="Q").to_timestamp()
    except Exception:
        idx = pd.to_datetime(raw_dates)
    s = pd.Series(df[val_col].astype(float).to_numpy(), index=idx).dropna().sort_index()
    out = s.resample("MS").asfreq().fillna(0.0)
    return _z(out)


def _load_ramey_defense(root: Path | None = None) -> pd.Series:
    if root is not None:
        csv_path = Path(root) / "data" / "raw" / "ramey_2011_defense_news.csv"
        if csv_path.exists():
            return _parse_ramey_df(pd.read_csv(csv_path))

    s_pmz = _resolve_tier1_pmz("Ramey_def", root)
    if s_pmz is not None:
        return _z(s_pmz)

    # Tier 2: packaged Ramey-Zubairy (2018) defense-news snapshot in wheel
    try:
        from .replication._data import load_csv as _load_repl_csv

        rz_df = _load_repl_csv("rz2018")
        return _parse_ramey_df(rz_df[["date", "news"]].dropna())
    except Exception:
        if _fetch_enabled():
            from .narrative.replication import load_ramey_2011_defense

            inst = load_ramey_2011_defense()
            return _z(_quarterly_shock_to_monthly_zero_fill(inst.announcement_series.astype(float)))
        raise


def _parse_mertens_ravn_df(df: pd.DataFrame) -> pd.Series:
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = cols_lower.get("date", df.columns[0])
    val_col = cols_lower.get("unanticipated") or cols_lower.get("mtr_u")
    if val_col is None:
        for c in df.columns:
            if c == date_col:
                continue
            try:
                df[c].astype(float)
                val_col = c
                break
            except Exception:
                continue
    if val_col is None:
        raise ValueError("No numeric column in Mertens-Ravn")
    raw_dates = df[date_col]
    try:
        idx = pd.PeriodIndex(raw_dates.astype(str), freq="Q").to_timestamp()
    except Exception:
        idx = pd.to_datetime(raw_dates)
    s = pd.Series(df[val_col].astype(float).to_numpy(), index=idx).dropna().sort_index()
    out = s.resample("MS").asfreq().fillna(0.0)
    return _z(out)


def _load_mertens_ravn(root: Path | None = None) -> pd.Series:
    if root is not None:
        csv_path = Path(root) / "data" / "raw" / "mertens_ravn_2013_unanticipated_tax.csv"
        if csv_path.exists():
            return _parse_mertens_ravn_df(pd.read_csv(csv_path))

    s_pmz = _resolve_tier1_pmz("MR_tax", root)
    if s_pmz is not None:
        return _z(s_pmz)

    # Tier 2: packaged offline datasets / narrative.replication
    try:
        from .datasets import load_narrative_tax_shocks

        tax_df = load_narrative_tax_shocks()
        col = "unanticipated" if "unanticipated" in tax_df.columns else "mtr_u"
        return _z(_quarterly_shock_to_monthly_zero_fill(tax_df[col].astype(float)))
    except Exception:
        from .narrative.replication import load_mertens_ravn_2013

        inst = load_mertens_ravn_2013()
        return _z(_quarterly_shock_to_monthly_zero_fill(inst.announcement_series.astype(float)))


def _load_tpu_us(root: Path | None = None) -> pd.Series:
    """USA trade-policy uncertainty from the WUI Excel T8 sheet or ``.pmz`` cartridge."""
    from ._optional import has_engine, require_engines

    xls: Path | None = None
    if root is not None:
        xls = Path(root) / "data" / "raw" / "worlduncertaintyindex.com" / "wp-content_uploads_2024_10_WUI_Data.xlsx"
        if xls.exists() and has_engine("excel"):
            df = pd.read_excel(xls, sheet_name="T8", header=0)
            if "USA" not in df.columns:
                raise ValueError("USA column not in T8")
            date_col = df.columns[0]
            raw = df[date_col].astype(str).str.lower().str.replace(" ", "")
            valid = raw.str.match(r"^\d{4}q[1-4]$", na=False)
            df = df.loc[valid].copy()
            df["qdate"] = pd.PeriodIndex(
                df[date_col].astype(str).str.replace(" ", ""), freq="Q"
            ).to_timestamp(how="end")
            q = df.set_index("qdate")["USA"].astype(float).dropna()
            m = q.resample("MS").ffill()
            return _z(m)

    s_pmz = _resolve_tier1_pmz("TPU_US", root)
    if s_pmz is not None:
        return _z(s_pmz)
    if xls is not None and xls.exists():
        require_engines("excel", feature="load_all_shocks")

    raise FileNotFoundError(
        "TPU_US shock series not found in .pmz cartridge or WUI workbook."
    )


def _load_fred_series(series_id: str) -> pd.Series:
    """Fetch a single FRED series via ``puremacro.credentials`` + ``fredapi``."""
    from . import credentials

    key = credentials.get("fred")
    if not key:
        raise RuntimeError(
            "FRED_API_KEY must be set in environment (or configured via "
            "puremacro.credentials for service 'fred')"
        )
    try:
        from fredapi import Fred
    except ImportError as exc:
        raise RuntimeError(
            f"fetching {series_id} from FRED needs the optional fredapi "
            f"package: pip install 'puremacro[data]' (or pip install fredapi)"
        ) from exc
    s = Fred(api_key=key).get_series(series_id)
    s.index = pd.to_datetime(s.index)
    s.name = series_id
    return s


def _fetch_fred_with_fallback(series_id: str) -> pd.Series:
    """Try ``_load_fred_series`` first, falling back to keyless ``fetch_fred`` when opted in."""
    try:
        return _load_fred_series(series_id)
    except RuntimeError:
        if not _fetch_enabled():
            raise
        from .fetch import fetch_fred

        df = fetch_fred(series_id)
        if isinstance(df, pd.Series):
            s = df.astype(float)
        else:
            dcol = "date" if "date" in df.columns else df.columns[0]
            vcol = "value" if "value" in df.columns else df.columns[-1]
            s = df.set_index(pd.to_datetime(df[dcol]))[vcol].astype(float)
        s.index = pd.to_datetime(s.index)
        s.name = series_id
        return s


def _load_wpui_us(root: Path | None = None) -> pd.Series:
    """Ahir-Bloom-Furceri pandemic uncertainty for the United States."""
    from ._optional import has_engine, require_engines

    cache_pq: Path | None = None
    if root is not None:
        cache_pq = Path(root) / "notebooks" / "data_cache" / "wpui_us.parquet"
        if cache_pq.exists() and has_engine("parquet"):
            df = pd.read_parquet(cache_pq)
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["wpui"].astype(float)
            s.index = pd.to_datetime(s.index)
            s = s.sort_index()
            full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
            return _z(s.reindex(full_idx).ffill())

    s_pmz = _resolve_tier1_pmz("WPUI_US", root, cache_slug="wpui_us")
    if s_pmz is not None:
        s = s_pmz.sort_index()
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        return _z(s.reindex(full_idx).ffill())
    if cache_pq is not None and cache_pq.exists():
        require_engines("parquet", feature="load_all_shocks")

    raw = _fetch_fred_with_fallback("WUPIUSA")
    s = raw.dropna().astype(float)
    s.name = "wpui"
    if cache_pq is not None and cache_pq.parent.exists():
        _write_cache_frame(s.to_frame().rename_axis("date").reset_index(), cache_pq)
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    return _z(s.reindex(full_idx).ffill())


def _load_pandemic_emv(root: Path | None = None) -> pd.Series:
    """BBD Equity Market Volatility: Infectious Disease Tracker (monthly)."""
    from ._optional import has_engine, require_engines

    cache_pq: Path | None = None
    if root is not None:
        cache_pq = Path(root) / "notebooks" / "data_cache" / "pandemic_emv.parquet"
        if cache_pq.exists() and has_engine("parquet"):
            df = pd.read_parquet(cache_pq)
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["emv"].astype(float)
            return _z(s)

    s_pmz = _resolve_tier1_pmz("Pandemic_EMV", root, cache_slug="pandemic_emv")
    if s_pmz is not None:
        return _z(s_pmz)
    if cache_pq is not None and cache_pq.exists():
        require_engines("parquet", feature="load_all_shocks")

    raw = _fetch_fred_with_fallback("INFECTDISEMVTRACK")
    s = raw.dropna().astype(float)
    s.name = "emv"
    if cache_pq is not None and cache_pq.parent.exists():
        _write_cache_frame(s.to_frame().rename_axis("date").reset_index(), cache_pq)
    return _z(s)


def _load_frbsf_tfp(root: Path | None = None) -> pd.Series:
    """Fernald utilization-adjusted TFP growth (quarterly)."""
    from ._optional import has_engine, require_engines

    xls: Path | None = None
    if root is not None:
        xls = Path(root) / "data" / "raw" / "www.frbsf.org" / "wp-content_uploads_quarterly_tfp.xlsx"
        if xls.exists() and has_engine("excel"):
            df = pd.read_excel(xls, sheet_name="quarterly", skiprows=1)
            date_col = df.columns[0]
            tfp_col = next(
                (c for c in df.columns if "tfp" in str(c).lower() and "util" in str(c).lower()),
                None,
            )
            if tfp_col is None:
                tfp_col = next((c for c in df.columns if "dtfp_util" in str(c).lower()), None)
            if tfp_col is None:
                raise ValueError(f"Could not find TFP util-adjusted col in {list(df.columns)}")
            df = df.dropna(subset=[date_col, tfp_col]).copy()
            raw = df[date_col].astype(str).str.strip()
            valid = raw.str.match(r"^\d{4}[:\s]?Q?[1-4]$", na=False)
            df = df.loc[valid].copy()
            cleaned = (
                df[date_col]
                .astype(str)
                .str.strip()
                .str.replace(":", "Q")
                .str.replace("QQ", "Q")
                .str.replace(" ", "")
            )
            df["qdate"] = pd.PeriodIndex(cleaned, freq="Q").to_timestamp(how="end")
            q = df.set_index("qdate")[tfp_col].astype(float)
            m = q.resample("MS").ffill()
            return _z(m)

    s_pmz = _resolve_tier1_pmz("Fernald_TFP", root)
    if s_pmz is not None:
        return _z(s_pmz)
    if xls is not None and xls.exists():
        require_engines("excel", feature="load_all_shocks")

    if _fetch_enabled():
        from .fetch import fernald

        fetched = fernald.fetch()
        q = fetched.set_index(pd.to_datetime(fetched["date"]))["value"].astype(float).sort_index().diff().dropna()
        return _z(q.resample("MS").ffill())

    raise FileNotFoundError(
        "Fernald_TFP shock series not found in .pmz cartridge; pack a cartridge or pass allow_fetch=True."
    )


# -------------------- registry --------------------------

SHOCK_REGISTRY: list[ShockSpec] = [
    ShockSpec("LTUI",         "Fed labor-tech-uncertainty",        "uncertainty",  _load_ltui),
    ShockSpec("EPU_US",       "Baker-Bloom-Davis EPU (national)",  "uncertainty",  _load_epu_national),
    ShockSpec("WUI",          "World Uncertainty Index (US)",      "uncertainty",  _load_wui),
    ShockSpec("TPU_US",       "WUI Trade-Policy Uncertainty (US)", "trade",        _load_tpu_us),
    ShockSpec("WPUI_US",      "World Pandemic Uncertainty (US)",   "pandemic",     _load_wpui_us),
    ShockSpec("Pandemic_EMV", "BBD Infectious-Disease EMV",        "pandemic",     _load_pandemic_emv),
    ShockSpec("GPR",          "Iacoviello geopolitical risk",      "geopolitical", _load_gpr),
    ShockSpec("RR_tax",       "Romer-Romer exogenous tax",         "tax",          _load_romer_tax),
    ShockSpec("Ramey_def",    "Ramey defense-news",                "fiscal",       _load_ramey_defense),
    ShockSpec("MR_tax",       "Mertens-Ravn unanticipated tax",    "tax",          _load_mertens_ravn),
    ShockSpec("Fernald_TFP",  "Fernald util-adj TFP growth",       "tfp",          _load_frbsf_tfp),
]


def load_all_shocks(
    root: Path | str | None = None,
    *,
    cartridge: Path | str | None = None,
    allow_fetch: bool = False,
) -> dict[str, pd.Series]:
    """Attempt to load each registered shock via 3-tier resolution; skip those unavailable.

    Does not require ``pyarrow`` or ``openpyxl``: Tier-1 ``.pmz`` shock cartridges
    and Tier-2 packaged replication/dataset snapshots work out-of-the-box in
    wheel-only and Pyodide installs.
    """
    from ._optional import MissingEngineError

    root_path = Path(root) if root is not None else None
    cart_token = _ACTIVE_CARTRIDGE.set(Path(cartridge) if cartridge is not None else None)
    fetch_token = _ACTIVE_ALLOW_FETCH.set(bool(allow_fetch))
    out: dict[str, pd.Series] = {}
    try:
        for spec in SHOCK_REGISTRY:
            try:
                s = spec.loader(root_path)  # type: ignore[arg-type]
                if len(s.dropna()) > 24:
                    out[spec.name] = s
                    print(
                        f"  loaded {spec.name:12s} ({spec.category:13s}): "
                        f"n={len(s.dropna()):4d}, "
                        f"{s.dropna().index.min().date()} -> {s.dropna().index.max().date()}"
                    )
                else:
                    print(f"  skipped {spec.name:12s}: too short ({len(s)} obs)")
            except MissingEngineError:
                raise
            except Exception as e:
                print(f"  failed {spec.name:12s}: {type(e).__name__}: {e}")
    finally:
        _ACTIVE_CARTRIDGE.reset(cart_token)
        _ACTIVE_ALLOW_FETCH.reset(fetch_token)
    return out


def categorise(name: str) -> str:
    for spec in SHOCK_REGISTRY:
        if spec.name == name:
            return spec.category
    return "other"


__all__ = [
    "ShockSpec",
    "SHOCK_REGISTRY",
    "load_all_shocks",
    "categorise",
    "pack_shock_cartridge",
    "load_shock_from_cartridge",
]
