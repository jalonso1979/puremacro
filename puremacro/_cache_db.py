"""SQLite connection manager + schema bootstrap for puremacro's data
infrastructure.

A single SQLite file at ``~/.cache/puremacro/cache.db`` (overridable
via ``$PUREMACRO_HTTP_CACHE_DIR``) hosts five tables:

- ``http_cache`` — replaces the flat-file HTTP cache; backs
  ``puremacro._http_cache.cache_read``/``cache_write``.
- ``alfred_vintages`` — persistent FRED-ALFRED vintage panel; backs
  ``puremacro.vintages.AlfredVintageStore``.
- ``connector_events`` — fetch telemetry (``record_connector_event``,
  ``puremacro.narrative.sources._telemetry.log_event``).
- ``realtime_vintages`` — local snapshot history of the central-bank
  connectors (Banxico, INEGI, BCB, BCCh), one row per (series,
  observation, snapshot date).
- ``schema_version`` — registry for future migrations.

Bootstrap is additive (``CREATE TABLE IF NOT EXISTS`` + ``INSERT OR
IGNORE``), so a cache file written by an earlier release gains the
newer tables on first open and keeps its rows.

WAL journal mode is enabled so multiple notebooks against the same DB
do not block each other on writes. One ``sqlite3.Connection`` per
process is kept alive in a module-level singleton. A cache file the
process cannot write (read-only permissions, a mounted snapshot) is
opened read-only: reads work, writes raise ``sqlite3.OperationalError``
as usual, and the callers that write only opportunistically (telemetry,
snapshot storage) degrade to a warning.
"""
from __future__ import annotations

import os
import re
from puremacro._optional_stdlib import sqlite3
from pathlib import Path
from typing import Any


_DDL_HTTP_CACHE = """
CREATE TABLE IF NOT EXISTS http_cache (
    key            TEXT PRIMARY KEY,
    url            TEXT NOT NULL,
    fetched_at     INTEGER NOT NULL,
    content_type   TEXT,
    body           BLOB NOT NULL
);
"""

_DDL_HTTP_CACHE_IDX = (
    "CREATE INDEX IF NOT EXISTS http_cache_fetched_at_idx "
    "ON http_cache(fetched_at);"
)

_DDL_ALFRED_VINTAGES = """
CREATE TABLE IF NOT EXISTS alfred_vintages (
    series_id        TEXT NOT NULL,
    observation_date TEXT NOT NULL,
    vintage_date     TEXT NOT NULL,
    value            REAL,
    PRIMARY KEY (series_id, observation_date, vintage_date)
);
"""

_DDL_ALFRED_VINTAGES_IDX = (
    "CREATE INDEX IF NOT EXISTS alfred_vintages_series_vintage_idx "
    "ON alfred_vintages(series_id, vintage_date);"
)

_DDL_CONNECTOR_EVENTS = """
CREATE TABLE IF NOT EXISTS connector_events (
    ts             INTEGER NOT NULL,
    source         TEXT NOT NULL,
    outcome        TEXT NOT NULL,
    fallback_used  TEXT NOT NULL
);
"""

_DDL_CONNECTOR_EVENTS_IDX = (
    "CREATE INDEX IF NOT EXISTS connector_events_ts_source_idx "
    "ON connector_events(ts, source);"
)

_DDL_REALTIME_VINTAGES = """
CREATE TABLE IF NOT EXISTS realtime_vintages (
    provider         TEXT NOT NULL,
    country          TEXT NOT NULL,
    series_id        TEXT NOT NULL,
    observation_date TEXT NOT NULL,
    vintage_date     TEXT NOT NULL,
    value            REAL,
    PRIMARY KEY (provider, country, series_id, observation_date, vintage_date)
);
"""

_DDL_REALTIME_VINTAGES_IDX = (
    "CREATE INDEX IF NOT EXISTS realtime_vintages_idx "
    "ON realtime_vintages(provider, country, series_id, vintage_date);"
)

_DDL_SCHEMA_VERSION = """
CREATE TABLE IF NOT EXISTS schema_version (
    component TEXT PRIMARY KEY,
    version   INTEGER NOT NULL
);
"""

_SCHEMA_SEED = [("http_cache", 1), ("alfred_vintages", 1),
                ("connector_events", 1), ("realtime_vintages", 1)]


def resolve_cache_dir(*, prefer_http: bool = False) -> Path:
    """Resolve the canonical puremacro cache directory.

    Unifies ``$PUREMACRO_CACHE_DIR`` and ``$PUREMACRO_HTTP_CACHE_DIR`` across
    :mod:`puremacro.cache` and :mod:`puremacro._cache_db`:
      - When ``prefer_http=True``, checks ``PUREMACRO_HTTP_CACHE_DIR`` first,
        then ``PUREMACRO_CACHE_DIR``.
      - When ``prefer_http=False``, checks ``PUREMACRO_CACHE_DIR`` first,
        then ``PUREMACRO_HTTP_CACHE_DIR``.
      - If an environment variable points at a ``*.db`` file, returns its
        parent directory.
      - Default: ``~/.cache/puremacro``.
    """
    keys = (
        ("PUREMACRO_HTTP_CACHE_DIR", "PUREMACRO_CACHE_DIR")
        if prefer_http
        else ("PUREMACRO_CACHE_DIR", "PUREMACRO_HTTP_CACHE_DIR")
    )
    for key in keys:
        env = os.environ.get(key)
        if env:
            p = Path(env)
            return p.parent if p.suffix == ".db" else p
    return Path.home() / ".cache" / "puremacro"


def default_db_path() -> Path:
    """Resolve the canonical cache DB path.

    Checks ``$PUREMACRO_HTTP_CACHE_DIR`` first and ``$PUREMACRO_CACHE_DIR``
    second:
      - if the matched value ends with ``.db``, return that path verbatim;
      - otherwise treat as a directory and return ``<dir>/cache.db``.
    Default: ``~/.cache/puremacro/cache.db``.
    """
    for key in ("PUREMACRO_HTTP_CACHE_DIR", "PUREMACRO_CACHE_DIR"):
        env = os.environ.get(key)
        if env:
            p = Path(env)
            if p.suffix == ".db":
                return p
            return p / "cache.db"
    return Path.home() / ".cache" / "puremacro" / "cache.db"


def bootstrap_schema(conn: sqlite3.Connection) -> None:
    """Idempotent: create tables + seed schema_version rows if missing."""
    cur = conn.cursor()
    cur.execute(_DDL_HTTP_CACHE)
    cur.execute(_DDL_HTTP_CACHE_IDX)
    cur.execute(_DDL_ALFRED_VINTAGES)
    cur.execute(_DDL_ALFRED_VINTAGES_IDX)
    cur.execute(_DDL_CONNECTOR_EVENTS)
    cur.execute(_DDL_CONNECTOR_EVENTS_IDX)
    cur.execute(_DDL_REALTIME_VINTAGES)
    cur.execute(_DDL_REALTIME_VINTAGES_IDX)
    cur.execute(_DDL_SCHEMA_VERSION)
    for component, version in _SCHEMA_SEED:
        cur.execute(
            "INSERT OR IGNORE INTO schema_version (component, version) "
            "VALUES (?, ?)",
            (component, version),
        )
    conn.commit()


_CONN: sqlite3.Connection | None = None
_CONN_PATH: Path | None = None


def _connect_readonly(target: Path) -> sqlite3.Connection:
    """Open ``target`` read-only (SQLite URI ``mode=ro``).

    No WAL switch and no schema bootstrap: both are writes. Reads work;
    writes raise ``sqlite3.OperationalError`` exactly as they would on
    any read-only database.
    """
    uri = target.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(
        uri, uri=True, timeout=30.0, isolation_level=None,
        check_same_thread=False,
    )
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    """Return the module-level singleton SQLite connection.

    Lazily opens on first call. Enables WAL mode and bootstraps the
    schema. If called twice with different ``db_path`` arguments
    (e.g., in tests), closes the previous connection and opens a new one.

    A database file the process cannot write is opened read-only
    instead of failing on the WAL switch, so a cache on a read-only
    volume can still be queried.
    """
    global _CONN, _CONN_PATH
    target = Path(db_path) if db_path is not None else default_db_path()
    if _CONN is not None and _CONN_PATH == target:
        return _CONN
    if _CONN is not None:
        _CONN.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not os.access(target, os.W_OK):
        conn = _connect_readonly(target)
    else:
        conn = sqlite3.connect(
            target, timeout=30.0, isolation_level=None, check_same_thread=False,
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            bootstrap_schema(conn)
        except sqlite3.OperationalError as exc:
            conn.close()
            if "readonly" not in str(exc).lower():
                raise
            conn = _connect_readonly(target)
    _CONN = conn
    _CONN_PATH = target
    return _CONN


def close_conn() -> None:
    """Close the singleton connection (used by tests)."""
    global _CONN, _CONN_PATH
    if _CONN is not None:
        try:
            _CONN.close()
        finally:
            _CONN = None
            _CONN_PATH = None


def migrate_from_flat_files(
    conn: sqlite3.Connection,
    flat_cache_dir: Path,
    *,
    remove: bool = False,
) -> int:
    """Walk ``flat_cache_dir`` for ``*.bin`` + ``*.json`` sidecar pairs.

    Inserts missing keys into ``http_cache`` (idempotent), in bounded batches
    within one write transaction. If ``remove=True``, unlinks each migrated
    file pair only after commit. Existing keys keep both their database value
    and their original files. Returns the count actually migrated.

    Unreadable or malformed file pairs are warned-and-skipped. Database errors
    roll back the migration and retain the original files.
    """
    import json
    import warnings

    if not flat_cache_dir.exists():
        return 0
    from itertools import islice

    paths = iter(flat_cache_dir.glob("*.bin"))
    migrated = 0
    removals: list[tuple[Path, Path]] = []
    try:
        # The singleton uses autocommit. One explicit transaction avoids an
        # fsync for every body and keeps existence checks valid across writers.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        else:
            # Acquire the write lock even if the caller began a deferred txn.
            conn.execute("UPDATE http_cache SET key = key WHERE 0")
        while batch := list(islice(paths, 128)):
            placeholders = ",".join("?" * len(batch))
            existing = {row[0] for row in conn.execute(
                f"SELECT key FROM http_cache WHERE key IN ({placeholders})",
                [path.stem for path in batch],
            )}
            records = []
            for bin_path in batch:
                sidecar = bin_path.with_suffix(".json")
                if bin_path.stem in existing or not sidecar.exists():
                    continue
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    record = (bin_path.stem, meta["url"], int(float(meta["fetched_at"])),
                              meta.get("content_type"), bin_path.read_bytes())
                except (OSError, ValueError, KeyError) as exc:
                    warnings.warn(
                        f"puremacro._cache_db: skipping {bin_path.name}: {exc}",
                        UserWarning, stacklevel=2,
                    )
                    continue
                records.append(record)
                if remove:
                    removals.append((bin_path, sidecar))
            # The write lock rules out insertion between SELECT and INSERT.
            # Do not count ignored rows or delete a file that was not imported.
            conn.executemany(
                "INSERT INTO http_cache (key, url, fetched_at, content_type, body) "
                "VALUES (?, ?, ?, ?, ?)", records,
            )
            migrated += len(records)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    # Files are expendable only after SQLite has committed their bodies.
    for bin_path, sidecar in removals:
        try:
            bin_path.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(
                f"puremacro._cache_db: could not remove {bin_path.name}: {exc}",
                UserWarning, stacklevel=2,
            )
    return migrated


_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _iso_day(x) -> str | None:
    """``pd.to_datetime(x)`` as ``YYYY-MM-DD``; None if it fails or is NaT."""
    import pandas as pd
    try:
        parsed = pd.to_datetime(x)
        if pd.isna(parsed):
            return None
        return parsed.strftime("%Y-%m-%d")
    except (ValueError, ArithmeticError, Exception):
        return None


def _iso_days(col) -> list[str | None]:
    """:func:`_iso_day` of every element of ``col``, parsed once per distinct value.

    A vintage frame repeats each observation date across vintages and each
    vintage date across observations, so distinct values are few. They keep
    the scalar parse because one vectorised ``pd.to_datetime`` over the column
    infers a single format from the first element and turns every row written
    another way into NaT, which would silently drop those rows. Only values the
    scalar parse cannot disagree with are vectorised: a datetime64 column, and
    strings already written ``YYYY-MM-DD``.
    """
    import pandas as pd
    codes, uniques = pd.factorize(col)
    days: list[str | None] = [None] * len(uniques)
    if isinstance(uniques, pd.DatetimeIndex):
        days = list(uniques.strftime("%Y-%m-%d"))
    else:
        iso = [i for i, u in enumerate(uniques)
               if isinstance(u, str) and _ISO_DAY.fullmatch(u)]
        if iso:
            parsed = pd.to_datetime(pd.Index([uniques[i] for i in iso]),
                                    format="%Y-%m-%d", errors="coerce")
            for i, p in zip(iso, parsed):
                if not pd.isna(p):
                    days[i] = p.strftime("%Y-%m-%d")
    for i, d in enumerate(days):
        if d is None:
            days[i] = _iso_day(uniques[i])
    return [days[k] if k >= 0 else None for k in codes]


def store_realtime_vintages(
    df,
    *,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Insert or replace rows into `realtime_vintages`.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: provider, country, series_id,
        date (or observation_date), vintage (or vintage_date), and value.
    conn : sqlite3.Connection | None
        SQLite connection. Defaults to `get_conn()`.

    Returns
    -------
    int
        Number of rows inserted or updated.
    """
    if df is None or len(df) == 0:
        return 0
    import pandas as pd
    c = conn or get_conn()
    date_col = "date" if "date" in df.columns else "observation_date"
    vin_col = "vintage" if "vintage" in df.columns else "vintage_date"
    required = {"provider", "country", "series_id", date_col, vin_col, "value"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"store_realtime_vintages missing columns: {sorted(missing)}")

    records = []
    for provider, country, series_id, obs_d, vin_d, val in zip(
        df["provider"].tolist(),
        df["country"].tolist(),
        df["series_id"].tolist(),
        _iso_days(df[date_col]),
        _iso_days(df[vin_col]),
        df["value"].tolist(),
    ):
        if pd.isna(val):
            val_float = None
        else:
            try:
                val_float = float(val)
            except (ValueError, TypeError, Exception):
                continue
        if obs_d is None or vin_d is None:
            continue
        records.append((
            str(provider),
            str(country).upper(),
            str(series_id),
            obs_d,
            vin_d,
            val_float,
        ))
    if not records:
        return 0
    c.executemany(
        "INSERT OR REPLACE INTO realtime_vintages "
        "(provider, country, series_id, observation_date, vintage_date, value) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        records,
    )
    c.commit()
    return len(records)


def query_realtime_vintages(
    provider: str,
    country: str,
    series_id: str,
    *,
    vintage_date: str | None = None,
    conn: sqlite3.Connection | None = None,
) -> Any:
    """Query `realtime_vintages` for a given provider, country, and series_id.

    Every stored snapshot is returned, one ``vintage`` per snapshot
    date; ``vintage_date`` is an *as-of* cutoff that keeps snapshots
    taken on or before it.

    Returns DataFrame with columns:
    date, vintage, value, provider, country, series_id
    """
    import pandas as pd
    c = conn or get_conn()
    c_code = str(country).upper()
    if vintage_date is not None:
        vin_str = pd.to_datetime(vintage_date).strftime("%Y-%m-%d")
        cur = c.execute(
            "SELECT observation_date, vintage_date, value, provider, country, series_id "
            "FROM realtime_vintages "
            "WHERE provider = ? AND country = ? AND series_id = ? AND vintage_date <= ? "
            "ORDER BY observation_date, vintage_date",
            (provider, c_code, series_id, vin_str),
        )
    else:
        cur = c.execute(
            "SELECT observation_date, vintage_date, value, provider, country, series_id "
            "FROM realtime_vintages "
            "WHERE provider = ? AND country = ? AND series_id = ? "
            "ORDER BY observation_date, vintage_date",
            (provider, c_code, series_id),
        )
    rows = cur.fetchall()
    cols = ["date", "vintage", "value", "provider", "country", "series_id"]
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=cols)
    out["date"] = pd.to_datetime(out["date"])
    out["vintage"] = pd.to_datetime(out["vintage"])
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def record_connector_event(
    source: str,
    outcome: str,
    fallback_used: str,
    *,
    conn: sqlite3.Connection | None = None,
) -> None:
    """Log an event into the ``connector_events`` table.

    Telemetry never breaks a fetch: a locked, read-only or unreachable
    database emits a ``UserWarning`` and returns. The
    ``PUREMACRO_NARRATIVE_TELEMETRY=0`` kill-switch turns the call into
    a no-op (explicit ``conn`` included), matching
    ``puremacro.narrative.sources._telemetry.log_event``.
    """
    import time
    import warnings

    if os.environ.get("PUREMACRO_NARRATIVE_TELEMETRY", "1") == "0":
        return
    ts = int(time.time())
    try:
        c = conn or get_conn()
        c.execute(
            "INSERT INTO connector_events (ts, source, outcome, fallback_used) "
            "VALUES (?, ?, ?, ?)",
            (ts, source, outcome, fallback_used),
        )
        c.commit()
    except (sqlite3.Error, OSError) as exc:
        warnings.warn(
            f"puremacro._cache_db.record_connector_event failed "
            f"({source}/{outcome}): {exc}",
            UserWarning, stacklevel=2,
        )


__all__ = [
    "default_db_path",
    "bootstrap_schema",
    "get_conn",
    "close_conn",
    "migrate_from_flat_files",
    "store_realtime_vintages",
    "query_realtime_vintages",
    "record_connector_event",
]

