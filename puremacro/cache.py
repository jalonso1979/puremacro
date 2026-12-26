"""Disk cache abstraction (zero executable deserialization).

Provides a unified namespace-keyed cache backed by portable ``.pmz``
(:mod:`puremacro.runtime.store` for ``DataFrame`` / ``Series``), ``.npz``
(for ``numpy.ndarray`` with ``allow_pickle=False``), and strict RFC 8259
JSON (``.json`` for scalar/list/dict payloads) under ``~/.cache/puremacro/``.

Zero ``pickle`` deserialization is used anywhere in this module. Legacy
``*.pkl`` files left by older versions are never loaded; encountering one
emits a one-time migration ``UserWarning`` and re-evaluates ``loader()``.

Env vars (unified across :mod:`puremacro.cache` and :mod:`puremacro._cache_db`):
  PUREMACRO_CACHE_DIR       — primary override for the cache root directory.
  PUREMACRO_HTTP_CACHE_DIR  — fallback override when ``PUREMACRO_CACHE_DIR`` is unset.
  PUREMACRO_CACHE_DISABLE=1 — bypass the cache (always call loader).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, TypeVar
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import _cache_db

T = TypeVar("T")

_SERIES_ATTR_KIND = "__puremacro_cache_kind__"
_SERIES_ATTR_NAME = "__puremacro_series_name__"
_UNNAMED_SERIES_COL = "__puremacro_unnamed_series__"


def _default_root() -> Path:
    return _cache_db.resolve_cache_dir(prefer_http=False)


def disk_cache_path(
    key: str,
    *,
    namespace: str = "default",
    suffix: str = ".parquet",
) -> Path:
    """Return the canonical path for a ``(namespace, key)`` cache entry."""
    safe_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    return _default_root() / namespace / f"{safe_key}{suffix}"


def _is_stale(path: Path, ttl_seconds: int | None) -> bool:
    if ttl_seconds is None:
        return False
    if not path.exists():
        return True
    return (time.time() - path.stat().st_mtime) > ttl_seconds


def _restore_frame_or_series(df: pd.DataFrame) -> pd.DataFrame | pd.Series:
    if df.attrs.get(_SERIES_ATTR_KIND) == "series" and df.shape[1] == 1:
        s = df.iloc[:, 0].copy()
        s.name = df.attrs.get(_SERIES_ATTR_NAME)
        return s
    return df


def disk_cache(
    key: str,
    loader: Callable[[], T],
    *,
    namespace: str = "default",
    ttl_seconds: int | None = None,
    refetch: bool = False,
) -> T:
    """Cache the return value of ``loader()`` keyed by ``(namespace, key)``.

    Storage format chosen by inspecting ``loader()``'s return type on miss:
      - ``pd.DataFrame`` / ``pd.Series`` → ``.pmz`` (:mod:`puremacro.runtime.store`,
        pyarrow-free and Pyodide-safe; legacy ``.parquet`` entries remain readable
        when ``pyarrow`` is installed)
      - ``np.ndarray`` → compressed ``.npz`` (loaded strictly with ``allow_pickle=False``)
      - JSON-compatible scalars / lists / dicts → strict RFC 8259 ``.json``
        (``allow_nan=False``)

    Executable ``pickle`` serialization is strictly prohibited.
    """
    disabled = os.environ.get("PUREMACRO_CACHE_DISABLE") == "1" or refetch
    pmz = disk_cache_path(key, namespace=namespace, suffix=".pmz")
    pq = disk_cache_path(key, namespace=namespace, suffix=".parquet")
    npz = disk_cache_path(key, namespace=namespace, suffix=".npz")
    js = disk_cache_path(key, namespace=namespace, suffix=".json")
    pkl = disk_cache_path(key, namespace=namespace, suffix=".pkl")

    if not disabled:
        if pmz.exists() and not _is_stale(pmz, ttl_seconds):
            from .runtime.store import load_frame

            return _restore_frame_or_series(load_frame(pmz))  # type: ignore[return-value]
        if pq.exists() and not _is_stale(pq, ttl_seconds):
            try:
                return pd.read_parquet(pq)  # type: ignore[return-value]
            except Exception:
                pass
        if npz.exists() and not _is_stale(npz, ttl_seconds):
            with np.load(npz, allow_pickle=False) as archive:
                return archive["data"].copy()  # type: ignore[return-value]
        if js.exists() and not _is_stale(js, ttl_seconds):
            return json.loads(js.read_text(encoding="utf-8"))  # type: ignore[return-value]
        if pkl.exists():
            warnings.warn(
                f"puremacro.cache: ignoring legacy pickle cache entry {pkl.name!r} "
                "(executable pickle deserialization was removed in v7.2.0); "
                "recomputing via loader and migrating to .pmz/.json.",
                UserWarning,
                stacklevel=2,
            )

    value = loader()
    if isinstance(value, (pd.DataFrame, pd.Series)):
        from .runtime.store import save_frame

        pmz.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, pd.Series):
            col_name = str(value.name) if value.name is not None else _UNNAMED_SERIES_COL
            to_save = value.to_frame(name=col_name)
            to_save.attrs = {
                _SERIES_ATTR_KIND: "series",
                _SERIES_ATTR_NAME: value.name,
            }
        else:
            to_save = value.copy(deep=False)
        save_frame(to_save, pmz)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            raise TypeError(
                "puremacro.cache.disk_cache rejects object-dtype ndarrays "
                "(pickle serialization is disabled); convert to a typed array "
                "or DataFrame."
            )
        npz.parent.mkdir(parents=True, exist_ok=True)
        with npz.open("wb") as fh:
            np.savez_compressed(fh, data=value)
    else:
        payload = json.dumps(value, allow_nan=False, sort_keys=True)
        js.parent.mkdir(parents=True, exist_ok=True)
        js.write_text(payload, encoding="utf-8")
    return value


# ── HTTP-cache introspection (0.66.0+) ───────────────────────────────


def http_list_urls() -> list[str]:
    """Return all URLs currently in the HTTP cache, sorted alphabetically."""
    conn = _cache_db.get_conn()
    rows = conn.execute("SELECT url FROM http_cache ORDER BY url").fetchall()
    return [r[0] for r in rows]


def http_cache_size_bytes() -> int:
    """Total bytes stored in the ``http_cache.body`` column."""
    conn = _cache_db.get_conn()
    row = conn.execute(
        "SELECT COALESCE(SUM(LENGTH(body)), 0) FROM http_cache"
    ).fetchone()
    return int(row[0])


def http_cache_clear(older_than: pd.Timedelta | None = None) -> int:
    """Delete entries older than ``older_than`` (``None`` = delete all).

    Returns the number of rows deleted. Issues a ``VACUUM`` after large
    deletions (>1000 rows) so the SQLite file actually shrinks on disk.
    """
    conn = _cache_db.get_conn()
    if older_than is None:
        cur = conn.execute("DELETE FROM http_cache")
    else:
        cutoff = int(time.time() - older_than.total_seconds())
        cur = conn.execute(
            "DELETE FROM http_cache WHERE fetched_at < ?", (cutoff,)
        )
    deleted = cur.rowcount or 0
    if deleted > 1000:
        conn.execute("VACUUM")
    return deleted


__all__ = [
    "disk_cache",
    "disk_cache_path",
    "http_list_urls",
    "http_cache_size_bytes",
    "http_cache_clear",
]
