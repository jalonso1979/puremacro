"""Completion cache for :mod:`puremacro.llm`.

One SQLite file maps ``(model, prompt, system prompt, sampling parameters)`` to
the text a local model returned, so a completion computed once, on any machine,
answers the same call everywhere: a cache built on a laptop can be shipped with
a course and read by a tablet that cannot run the model.

* **Location.** ``~/.cache/puremacro/llm_cache.sqlite``, or the file named by the
  environment variable ``PUREMACRO_LLM_CACHE``. The narrative score cache of
  ``llm_prob_kernel`` is another cache in another file, named by
  ``PUREMACRO_LLM_SCORES_CACHE``; this variable never moves it.
* **Other tables are not ours.** The file is an ordinary SQLite file and may hold
  tables that belong to other code. This module reads and writes ``completions``
  (and its index) and nothing else: it creates its table beside whatever is
  there, never alters or drops another table, and :meth:`CompletionCache.export`
  and :meth:`CompletionCache.merge` copy ``completions`` rows only, so exporting
  a shared file ships the completions alone. ``stats()["bytes"]`` is the size of
  the whole file.
* **Key (format ``v1``).** The model is the *canonical alias* (``qwen3-4b``),
  never an engine-specific id, and the prompt is hashed as the caller wrote it,
  *before* any chat template, so the engine that produced a row does not matter.
  The engine and its model id are stored for provenance only. The key function
  is fixed for the life of the format: rows written by one release stay
  readable by every later one, and the golden values pinned in the test suite
  keep any other implementation of the algorithm compatible with this file.
* **Never an error.** A cache is an optimisation. A file or directory that
  cannot be written, a corrupt file, or a Python without ``sqlite3`` (in
  Pyodide 0.28, run ``await pyodide.loadPackage('sqlite3')`` before importing
  puremacro) turns the cache into a no-op: lookups find nothing, writes are
  skipped, and one warning per cache file says why. A completion that is not
  valid Unicode text (a lone surrogate, left behind by a bad decode) has no
  UTF-8 form for SQLite to store, so that one row is skipped and the cache goes
  on writing; a prompt that is not valid Unicode cannot be hashed and is a
  ``ValueError`` from :func:`cache_key`, a bad argument rather than a cache
  failure. :meth:`CompletionCache.export` and :meth:`CompletionCache.merge` are
  explicit actions, so they raise instead. :attr:`CompletionCache.readable`
  tells a lookup that could not read the file from one that found no row, and
  :attr:`CompletionCache.reason` says why, so that ``cache`` mode in
  :mod:`puremacro.llm` raises :class:`CacheUnavailable`, not a plain
  :class:`CacheMiss`, for the first. "No file" means exactly that: a path that
  cannot be looked up at all (its parent is a file, a directory on the way
  cannot be searched) is a cache that cannot be read, not an empty one.
* **No shared state.** Every method opens its own connection and closes it
  before returning; nothing is kept at module level except the record of which
  files were already reported as unusable. A write that finds the file locked by
  another connection waits (five seconds, the default of :func:`sqlite3.connect`)
  and is then skipped like any other failed write, so code that shares the file
  must not keep a write transaction open on it while a completion is being made.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import warnings
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from puremacro._optional_stdlib import sqlite3

__all__ = [
    "CACHE_FORMAT",
    "CacheMiss",
    "CacheRow",
    "CacheUnavailable",
    "CompletionCache",
    "cache_key",
    "default_cache_path",
    "open_cache",
    "pack_completion_cartridge",
    "prompt_sha256",
]

CACHE_FORMAT = "v1"
"""Version of the key function and of the table layout; it is part of every key."""

_ENV_PATH = "PUREMACRO_LLM_CACHE"
_ENV_FALLBACK_PATH = "PUREMACRO_LLM_FALLBACK_CACHE"

_CREATE_TABLE = """\
CREATE TABLE IF NOT EXISTS completions (
  key            TEXT PRIMARY KEY,
  model          TEXT NOT NULL,    -- canonical alias
  prompt_sha256  TEXT NOT NULL,
  max_tokens     INTEGER NOT NULL,
  temperature    REAL NOT NULL,
  json_mode      INTEGER NOT NULL,
  completion     TEXT NOT NULL,
  engine         TEXT,             -- provenance only
  engine_model_id TEXT,            -- provenance only
  created_at     TEXT DEFAULT CURRENT_TIMESTAMP
)"""
_CREATE_INDEX = "CREATE INDEX IF NOT EXISTS completions_model ON completions(model)"

_COLUMNS = ("key, model, prompt_sha256, max_tokens, temperature, json_mode, "
            "completion, engine, engine_model_id, created_at")

# Cache files already reported as unusable, so each is reported once per process
# however many CompletionCache objects (the facade makes one per call) point at it.
_WARNED: set[str] = set()


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

def _utf8(text: str, what: str) -> bytes:
    """``text`` as UTF-8. A lone surrogate (text that is not valid Unicode, what a
    bad decode leaves behind) has no UTF-8 form: a ``ValueError`` naming ``what``,
    not a ``UnicodeEncodeError`` from inside the key function."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"the {what} is not valid Unicode text (a lone surrogate at position {exc.start}) "
            f"and cannot be hashed for the cache key") from exc


def prompt_sha256(prompt: str, system: str | None = None) -> str:
    """SHA-256 (hex) of the system prompt and the prompt, as the caller wrote them.

    The two are joined by the unit separator ``"\\x1f"``; a missing system
    prompt counts as the empty string. Nothing is templated first: templates
    differ between engines, and hashing after templating would defeat
    cross-engine cache hits.

    Raises
    ------
    ValueError
        The prompt or the system prompt is not valid Unicode text (a lone
        surrogate), so it has no UTF-8 to hash.
    """
    return hashlib.sha256(_utf8((system or "") + "\x1f" + prompt,
                                "system prompt or prompt")).hexdigest()


def cache_key(model: str, prompt: str, *, system: str | None = None,
              max_tokens: int, temperature: float, json_mode: bool) -> str:
    """Cache key (SHA-256, hex) of one completion request, format ``v1``.

    ``model`` is the canonical alias (``"qwen3-4b"``), not an engine-specific
    id. ``temperature`` is rounded to three decimals, ``max_tokens`` truncated
    to an integer, ``json_mode`` reduced to 0 or 1. The engine is not part of
    the key: the same request gives the same key on every engine.

    Raises
    ------
    ValueError
        ``prompt``, ``system`` or ``model`` is not valid Unicode text (a lone
        surrogate); see :func:`prompt_sha256`.
    """
    fields = [CACHE_FORMAT, model, prompt_sha256(prompt, system), str(int(max_tokens)),
              f"{float(temperature):.3f}", "1" if json_mode else "0"]
    return hashlib.sha256(_utf8("|".join(fields), "model name")).hexdigest()


def default_cache_path() -> Path:
    """Where the cache lives: ``$PUREMACRO_LLM_CACHE``, else the user cache directory.

    The default is ``~/.cache/puremacro/llm_cache.sqlite``.
    """
    env = os.environ.get(_ENV_PATH)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "puremacro" / "llm_cache.sqlite"


# ---------------------------------------------------------------------------
# Rows and errors
# ---------------------------------------------------------------------------

class CacheMiss(LookupError):
    """No cached completion for a request made in ``cache`` mode.

    Attributes
    ----------
    key : str
        The cache key that was looked up.
    model : str
        The canonical model alias of the request.
    """

    def __init__(self, key: str, model: str) -> None:
        super().__init__(key, model)        # args round-trip through pickle
        self.key = key
        self.model = model

    def __str__(self) -> str:
        return (f"no cached completion for model {self.model!r} (key {self.key[:12]}...); "
                "run it once with a local model, or load a cache that has it")


class CacheUnavailable(CacheMiss):
    """A ``cache``-mode request whose lookup could not read the cache at all.

    Raised by :func:`puremacro.llm.complete` in ``cache`` mode instead of a plain
    :class:`CacheMiss` when :attr:`CompletionCache.readable` is ``False``: no
    ``sqlite3`` (Pyodide 0.28 without ``await pyodide.loadPackage('sqlite3')``
    run before puremacro was imported), or a file that exists but cannot be
    opened as a cache, such as a Git LFS pointer. Being a :class:`CacheMiss`,
    it is caught wherever a miss is.

    Attributes
    ----------
    key : str
        The cache key that was looked up.
    model : str
        The canonical model alias of the request.
    reason : str or None
        Why the cache cannot be read: :attr:`CompletionCache.reason`, which for a
        missing ``sqlite3`` carries the hint on loading it.
    """

    def __init__(self, key: str, model: str, reason: str | None) -> None:
        super().__init__(key, model)
        self.args = (key, model, reason)    # all three round-trip through pickle
        self.reason = reason

    def __str__(self) -> str:
        return (f"the completion cache cannot be read here, so the completion for model "
                f"{self.model!r} (key {self.key[:12]}...) could not be looked up: {self.reason}")


@dataclass(frozen=True)
class CacheRow:
    """One cached completion, in the order of the table's columns.

    ``engine`` and ``engine_model_id`` record which engine produced the text and
    under which id; they are provenance only and never part of the key.
    """

    key: str
    model: str
    prompt_sha256: str
    max_tokens: int
    temperature: float
    json_mode: bool
    completion: str
    engine: str | None = None
    engine_model_id: str | None = None


# ---------------------------------------------------------------------------
# SQLite plumbing
# ---------------------------------------------------------------------------

def _runs_through_a_file(path: Path) -> bool:
    """Whether the nearest existing ancestor of ``path`` is not a directory.

    Such a path can never hold a file. POSIX says so with ``NotADirectoryError``;
    Windows reports it as a missing path, so ``os.stat`` alone cannot tell it
    from "no file yet".
    """
    parent = os.path.dirname(os.path.abspath(path))
    while True:
        if os.path.exists(parent):
            return not os.path.isdir(parent)
        up = os.path.dirname(parent)
        if up == parent:
            return False
        parent = up


def _unusable() -> tuple[type[BaseException], ...]:
    """The exceptions that mean "this cache cannot be used here", not "this code is wrong".

    ``sqlite3`` may be the placeholder of :mod:`puremacro._optional_stdlib`,
    whose every attribute, ``Error`` included, raises ImportError, so the
    exception classes are looked up defensively.
    """
    try:
        return (sqlite3.Error, OSError, ImportError)
    except ImportError:
        return (OSError, ImportError)


@contextlib.contextmanager
def _connect(path: Path, *, write: bool) -> Iterator[Any]:
    """One connection for one operation, closed whatever happens.

    ``write=True`` opens read-write and first makes the parent directory, the file
    and the table, all idempotently. ``write=False`` opens read-only (SQLite URI
    ``mode=ro``): it never creates or modifies the file, it works in a directory
    the process cannot write, and a missing file raises ``OperationalError``.
    """
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
    else:
        conn = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        if write:
            conn.execute(_CREATE_TABLE)
            conn.execute(_CREATE_INDEX)
            conn.commit()
        yield conn
    finally:
        conn.close()


def _utc_text(moment: str) -> str:
    """An ISO-8601 date or date-time as ``created_at`` is stored: ``YYYY-MM-DD HH:MM:SS`` in UTC.

    SQLite writes ``CURRENT_TIMESTAMP`` in UTC, with a space between date and
    time and no fraction, and the comparison is on text, so the value has to be
    put in exactly that form: a ``T`` separator, a ``Z``, an offset or a
    fraction would otherwise sort the rows of that second away silently.
    ``datetime.fromisoformat`` parses it; an aware value is converted to UTC, a
    naive one is taken as UTC already, a date alone means its midnight.

    Raises
    ------
    ValueError
        ``moment`` is not an ISO-8601 date or date-time.
    """
    text = str(moment).strip()
    if text.endswith(("Z", "z")):          # the UTC designator, which fromisoformat takes too
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"since={moment!r} is not an ISO-8601 date or date-time (such as '2026-10-01' or "
            f"'2026-10-01T08:00:00Z'): {exc}") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def _copy_rows(src: Path, dst: Path, *, model: str | None = None, since: str | None = None) -> int:
    """Copy rows of the cache file ``src`` into ``dst``, creating ``dst``; return the number added.

    ``INSERT OR IGNORE``: a key ``dst`` already has is left as it is.
    """
    if not src.is_file():
        raise FileNotFoundError(f"no cache file at {src}")
    if dst.exists() and os.path.samefile(src, dst):
        return 0                                  # attaching a file to itself deadlocks on commit
    conditions: list[str] = []
    params: list[str] = []
    if model is not None:
        conditions.append("model = ?")
        params.append(model)
    if since is not None:
        conditions.append("created_at >= ?")
        params.append(_utc_text(since))
    where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect(dst, write=True) as conn:
        conn.execute("ATTACH DATABASE ? AS src", (str(src),))
        cur = conn.execute(
            f"INSERT OR IGNORE INTO main.completions ({_COLUMNS}) "
            f"SELECT {_COLUMNS} FROM src.completions{where}", params)
        added = cur.rowcount
        conn.commit()
    return int(added)


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

def _dedup_paths(primary: Path, candidates: Sequence[str | Path]) -> tuple[Path, ...]:
    """Deduplicate fallback paths in order, excluding ``primary``."""
    out: list[Path] = []
    seen: set[Path] = {primary}
    for item in candidates:
        p = Path(item).expanduser().absolute()
        if p not in seen:
            seen.add(p)
            out.append(p)
    return tuple(out)


_JSON_CACHE_HEADER = "puremacro.llm.cache.v1"
_ROW_KEYS = (
    "key",
    "model",
    "prompt_sha256",
    "max_tokens",
    "temperature",
    "json_mode",
    "completion",
    "engine",
    "engine_model_id",
    "created_at",
)


def _cache_kind(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".json":
        return "json"
    if suf == ".pmz":
        return "pmz"
    return "sqlite"


def _now_utc_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _normalize_row_dict(item: Mapping[str, Any]) -> dict[str, Any]:
    if "key" not in item or "completion" not in item:
        raise ValueError("completion cache row missing 'key' or 'completion'")
    return {
        "key": str(item["key"]),
        "model": str(item.get("model") or "qwen3-4b"),
        "prompt_sha256": str(item.get("prompt_sha256") or ""),
        "max_tokens": int(item.get("max_tokens", 256)),
        "temperature": float(item.get("temperature", 0.0)),
        "json_mode": 1 if bool(item.get("json_mode", False)) else 0,
        "completion": str(item["completion"]),
        "engine": None if item.get("engine") in (None, "") else str(item.get("engine")),
        "engine_model_id": (
            None if item.get("engine_model_id") in (None, "") else str(item.get("engine_model_id"))
        ),
        "created_at": str(item.get("created_at") or _now_utc_text()),
    }


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_rows: list[Any]
    if isinstance(data, list):
        raw_rows = data
    elif isinstance(data, dict):
        if "rows" in data and isinstance(data["rows"], list):
            raw_rows = data["rows"]
        elif "completions" in data and isinstance(data["completions"], list):
            raw_rows = data["completions"]
        elif data and all(
            isinstance(k, str) and (isinstance(v, str) or (isinstance(v, dict) and "completion" in v))
            for k, v in data.items()
        ):
            raw_rows = [
                ({"key": k, **v} if isinstance(v, dict) else {"key": k, "completion": v})
                for k, v in data.items()
            ]
        elif len(data) == 0:
            raw_rows = []
        else:
            raise ValueError("file is not a valid JSON completion cache")
    else:
        raise ValueError("file is not a valid JSON completion cache")
    return [_normalize_row_dict(r) for r in raw_rows if isinstance(r, Mapping)]


def _write_json_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = {
        "format": _JSON_CACHE_HEADER,
        "rows": [_normalize_row_dict(r) for r in rows],
    }
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)


def _read_pmz_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"no cache cartridge at {path}")
    from puremacro import pocket

    cart = pocket.load(path, verify=True)
    df = cart["completions"] if "completions" in cart else cart.frame()
    if "key" not in df.columns or "completion" not in df.columns:
        raise ValueError("cartridge has no 'completions' frame with 'key' and 'completion' columns")
    records: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        records.append(_normalize_row_dict(rec))
    return records


def _write_pmz_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import pandas as pd
    from puremacro import pocket

    norm = [_normalize_row_dict(r) for r in rows]
    for r in norm:
        r["completion"].encode("utf-8")
        r["engine"] = "" if r["engine"] is None else str(r["engine"])
        r["engine_model_id"] = "" if r["engine_model_id"] is None else str(r["engine_model_id"])
    if norm:
        df = pd.DataFrame(norm, columns=list(_ROW_KEYS))
    else:
        df = pd.DataFrame({
            "key": pd.Series(dtype="string"),
            "model": pd.Series(dtype="string"),
            "prompt_sha256": pd.Series(dtype="string"),
            "max_tokens": pd.Series(dtype="int64"),
            "temperature": pd.Series(dtype="float64"),
            "json_mode": pd.Series(dtype="int64"),
            "completion": pd.Series(dtype="string"),
            "engine": pd.Series(dtype="string"),
            "engine_model_id": pd.Series(dtype="string"),
            "created_at": pd.Series(dtype="string"),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    pocket.pack(
        {"completions": df},
        path,
        source="puremacro.llm.CompletionCache",
        notes="Portable Pyodide-ready LLM completion cache cartridge (no sqlite3 required)",
    )


def _read_all_tier_rows(path: Path) -> list[dict[str, Any]]:
    kind = _cache_kind(path)
    if kind == "json":
        if not path.is_file():
            raise FileNotFoundError(f"no cache file at {path}")
        return _read_json_rows(path)
    if kind == "pmz":
        return _read_pmz_rows(path)
    if not path.is_file():
        raise FileNotFoundError(f"no cache file at {path}")
    with _connect(path, write=False) as conn:
        cur = conn.execute(f"SELECT {_COLUMNS} FROM completions")
        out: list[dict[str, Any]] = []
        for row in cur.fetchall():
            out.append(dict(zip(_ROW_KEYS, row)))
        return out


class CompletionCache:
    """A file of cached completions, optionally backed by read-only fallback tiers.

    Parameters
    ----------
    path : str, Path, or Sequence of (str or Path), optional
        The writable SQLite file, or a sequence ``[primary, fallback_1, ...]``
        where ``primary`` is the writable cache and the remaining paths are
        read-only fallback caches (such as a shipped course cache). Defaults to
        :func:`default_cache_path`. The parent directory, the file and the table
        of ``primary`` are created if they do not exist; a relative path is
        anchored at the current directory once, here.
    fallback_paths : Sequence of (str or Path), optional
        Additional read-only fallback SQLite files consulted in order when a key
        is absent from :attr:`path`. When omitted and ``path`` is not a sequence,
        ``$PUREMACRO_LLM_FALLBACK_CACHE`` (separated by :data:`os.pathsep`) is
        used if set. Fallback files are never created or modified.

    Attributes
    ----------
    path : Path
        Absolute path of the primary cache file.
    fallback_paths : tuple of Path
        Read-only fallback cache paths in lookup order, excluding :attr:`path`.
    writable : bool
        Whether writes are expected to work: ``False`` when the file could not
        be prepared (unwritable directory, corrupt file, no ``sqlite3``), and
        otherwise settled by the first write. Preparing the file runs
        ``CREATE ... IF NOT EXISTS`` statements only, which write nothing to a
        file that already has the table, so a read-only file reads ``True``
        until its first :meth:`set` fails and sets it ``False``. Lookups still
        work on an existing, readable file, so a cache shipped on a read-only
        volume serves hits.
    readable : bool
        Whether a lookup can read the file (read-only property): ``False`` when
        ``sqlite3`` is unavailable or the file exists but cannot be opened as a
        cache; ``True`` otherwise, also when the file does not exist yet.
    reason : str or None
        Why the cache cannot be used, or ``None`` when it can be read and
        written (read-only property).
    """

    def __init__(
        self,
        path: str | Path | Sequence[str | Path] | None = None,
        *,
        fallback_paths: Sequence[str | Path] | str | Path | None = None,
    ) -> None:
        if isinstance(path, Sequence) and not isinstance(path, (str, bytes, bytearray, os.PathLike)):
            if len(path) == 0:
                raise ValueError("CompletionCache requires at least one path when a sequence is given")
            chosen = Path(path[0]).expanduser()
            self.path: Path = chosen.absolute()
            combined: list[str | Path] = list(path[1:])
            if fallback_paths is not None:
                if isinstance(fallback_paths, (str, bytes, os.PathLike)):
                    combined.append(fallback_paths)
                else:
                    combined.extend(fallback_paths)
            self.fallback_paths: tuple[Path, ...] = _dedup_paths(self.path, combined)
        else:
            chosen = default_cache_path() if path is None else Path(path).expanduser()
            self.path = chosen.absolute()
            if fallback_paths is not None:
                if isinstance(fallback_paths, (str, bytes, os.PathLike)):
                    raw_fb: Sequence[str | Path] = (fallback_paths,)
                else:
                    raw_fb = fallback_paths
            else:
                env_fb = os.environ.get(_ENV_FALLBACK_PATH, "").strip()
                raw_fb = [p.strip() for p in env_fb.split(os.pathsep) if p.strip()] if env_fb else ()
            self.fallback_paths = _dedup_paths(self.path, raw_fb)
        self._reason = ""            # why the file could not be prepared, or a write failed
        self._read_error = ""        # why the last lookup could not read the file
        self.writable: bool = self._prepare()

    def __repr__(self) -> str:
        if self.fallback_paths:
            fbs = [str(p) for p in self.fallback_paths]
            return f"CompletionCache({str(self.path)!r}, fallback_paths={fbs!r}, writable={self.writable})"
        return f"CompletionCache({str(self.path)!r}, writable={self.writable})"

    @property
    def readable(self) -> bool:
        """Whether a lookup can read the cache.

        ``False`` when ``sqlite3`` is unavailable (in Pyodide 0.28, unless
        ``await pyodide.loadPackage('sqlite3')`` ran before puremacro was
        imported) or when the file exists but cannot be opened as a cache: not
        an SQLite file (a Git LFS pointer, a corrupt file), no ``completions``
        table, no permission to read it. ``True`` otherwise, also when the file
        does not exist yet: a lookup then finds no row. Found when the cache is
        created and again by every :meth:`get`, so after a lookup that returned
        ``None`` it says whether the row is absent (``True``) or the lookup
        could not be made (``False``).
        """
        return not self._read_error

    @property
    def reason(self) -> str | None:
        """Why the cache cannot be used, or ``None`` when it can be read and written.

        The error of the last lookup, when it could not read the file; else the
        error that stopped the cache from writing (see ``writable``).
        """
        return self._read_error or self._reason or None

    def _prepare(self) -> bool:
        kind = _cache_kind(self.path)
        if kind == "pmz":
            self._reason = "read-only .pmz completion cartridge"
            self.get("")
            return False
        if kind == "json":
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists():
                    _read_json_rows(self.path)
                    with open(self.path, "a", encoding="utf-8"):
                        pass
                else:
                    _write_json_rows(self.path, ())
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                self._reason = f"{type(exc).__name__}: {exc}"
                self.get("")
                return False
            return True
        try:
            with _connect(self.path, write=True):
                pass
        except _unusable() as exc:
            self._reason = f"{type(exc).__name__}: {exc}"
            self.get("")        # can lookups still read it? A cache on a read-only volume can.
            return False
        return True

    def _warn_once(self) -> None:
        name = str(self.path)
        if name in _WARNED:
            return
        _WARNED.add(name)
        warnings.warn(
            f"puremacro.llm: the completion cache at {name} cannot be written ({self._reason}); "
            "completions will be recomputed instead of cached. Point PUREMACRO_LLM_CACHE at "
            "a writable file to keep them.",
            UserWarning, stacklevel=3)

    def _read_failure(self, exc: BaseException, path: Path | None = None) -> str:
        """Why a lookup that raised ``exc`` could not read ``path`` (default ``self.path``),
        or ``""`` when there is simply no file yet.

        Only a path that could hold a file but does not (``os.stat`` raises
        ``FileNotFoundError``) is an empty cache. A file that is there and that
        SQLite cannot read as a cache, a path that cannot be looked up at all
        (its parent is a file, a directory on the way cannot be searched: any
        other ``OSError``, which is added to the text) and a missing ``sqlite3``
        all mean that no lookup was made.
        """
        target = self.path if path is None else path
        text = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ImportError):
            return text
        try:
            os.stat(target)
        except FileNotFoundError:
            # Windows reports a path that runs through a file as missing (ENOENT), where POSIX
            # raises NotADirectoryError: look at the nearest ancestor that exists.
            if _runs_through_a_file(target):
                return f"{text} (NotADirectoryError: a component of the path is a file)"
            return ""
        except OSError as problem:
            return f"{text} ({type(problem).__name__}: {problem})"
        return text

    def _lookup_tier(self, tier: Path, key: str) -> tuple[str | None, str]:
        kind = _cache_kind(tier)
        if kind == "json":
            try:
                for item in _read_json_rows(tier):
                    if item["key"] == key:
                        return item["completion"], ""
                return None, ""
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                return None, self._read_failure(exc, tier)
        if kind == "pmz":
            try:
                for item in _read_pmz_rows(tier):
                    if item["key"] == key:
                        return item["completion"], ""
                return None, ""
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, Exception) as exc:
                return None, self._read_failure(exc, tier)
        try:
            with _connect(tier, write=False) as conn:
                row = conn.execute(
                    "SELECT completion FROM completions WHERE key = ?", (key,),
                ).fetchone()
            return (str(row[0]) if row is not None else None), ""
        except _unusable() as exc:
            return None, self._read_failure(exc, tier)

    def get(self, key: str) -> str | None:
        """The cached completion for ``key``, or ``None`` (also when the cache is unusable).

        Consults :attr:`path` first, then each path in :attr:`fallback_paths` in
        read-only mode without creating or modifying any fallback file. Supports
        SQLite (``.sqlite``), pure-JSON (``.json``), and portable ``.pmz``
        cartridges (zero ``sqlite3`` required in Pyodide).
        Sets :attr:`readable`: ``False`` when the lookup could not read the file,
        with the error in :attr:`reason`; ``True`` when it could, or found no file.
        """
        hit, primary_error = self._lookup_tier(self.path, key)
        if hit is not None:
            self._read_error = ""
            return hit
        if not self.fallback_paths:
            self._read_error = primary_error
            return None
        fallback_error = ""
        any_fallback_ok = False
        for fb in self.fallback_paths:
            fb_hit, fb_err = self._lookup_tier(fb, key)
            if fb_hit is not None:
                self._read_error = ""
                return fb_hit
            if not fb_err:
                any_fallback_ok = True
            elif not fallback_error:
                fallback_error = fb_err
        if any_fallback_ok and primary_error and not self.path.exists():
            self._read_error = ""
            return None
        self._read_error = primary_error or fallback_error
        return None

    def set(self, row: CacheRow) -> None:
        """Store ``row`` in :attr:`path` only (``INSERT OR IGNORE``); fallback caches are never written.

        Never raises because of the cache: when the write cannot be done, the
        cache stops writing (``writable`` becomes ``False``) and one warning per
        cache file says why. A row whose text is not valid Unicode (a lone
        surrogate in the completion, which SQLite cannot store as UTF-8) is
        skipped on its own, without a word and without touching ``writable``:
        the file is fine, that one answer has no storable form.
        """
        if not self.writable:
            self._warn_once()
            return
        kind = _cache_kind(self.path)
        if kind == "json":
            try:
                row.completion.encode("utf-8")
            except UnicodeEncodeError:
                return
            try:
                existing = _read_json_rows(self.path) if self.path.exists() else []
                if any(item["key"] == row.key for item in existing):
                    return
                existing.append({
                    "key": row.key,
                    "model": row.model,
                    "prompt_sha256": row.prompt_sha256,
                    "max_tokens": int(row.max_tokens),
                    "temperature": float(row.temperature),
                    "json_mode": 1 if row.json_mode else 0,
                    "completion": row.completion,
                    "engine": row.engine,
                    "engine_model_id": row.engine_model_id,
                    "created_at": _now_utc_text(),
                })
                _write_json_rows(self.path, existing)
            except (OSError, ValueError) as exc:
                self.writable = False
                self._reason = f"{type(exc).__name__}: {exc}"
                self._warn_once()
            return
        try:
            with _connect(self.path, write=True) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO completions "
                    "(key, model, prompt_sha256, max_tokens, temperature, json_mode, "
                    "completion, engine, engine_model_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (row.key, row.model, row.prompt_sha256, int(row.max_tokens),
                     float(row.temperature), 1 if row.json_mode else 0, row.completion,
                     row.engine, row.engine_model_id))
                conn.commit()
        except UnicodeEncodeError:
            return                        # this row cannot be stored; the cache can go on
        except _unusable() as exc:
            self.writable = False
            self._reason = f"{type(exc).__name__}: {exc}"
            self._warn_once()

    def export(self, dest: str | Path, *, model: str | None = None,
               since: str | None = None) -> int:
        """Copy rows into the cache file ``dest``, creating it; return the number added.

        Parameters
        ----------
        dest : str or Path
            The target cache file; its directory and table are created if needed.
            Rows whose key it already has are left as they are.
        model : str, optional
            Only rows of this canonical model alias.
        since : str, optional
            Only rows with ``created_at >= since``. An ISO-8601 date
            (``"2026-10-01"``, meaning its midnight) or date-time, with a space
            or a ``T`` between date and time, with or without a fraction, naive
            (taken as UTC, which is how ``created_at`` is written) or with a
            ``Z`` or an offset (converted to UTC): every form
            ``datetime.isoformat()`` writes.

        Raises
        ------
        ValueError
            ``since`` is not an ISO-8601 date or date-time; nothing is created.
        FileNotFoundError
            This cache has no file yet, so there is nothing to export.
        sqlite3.Error, OSError
            ``dest`` cannot be written; an export that did not happen is not hidden.
        """
        dst_path = Path(dest).expanduser()
        if _cache_kind(self.path) == "sqlite" and _cache_kind(dst_path) == "sqlite":
            return _copy_rows(self.path, dst_path, model=model, since=since)
        cutoff = _utc_text(since) if since is not None else None
        src_rows = _read_all_tier_rows(self.path)
        if dst_path.exists() and self.path.exists() and os.path.samefile(self.path, dst_path):
            return 0
        filtered = [
            r
            for r in src_rows
            if (model is None or r["model"] == model)
            and (cutoff is None or str(r["created_at"]) >= cutoff)
        ]
        dst_kind = _cache_kind(dst_path)
        if dst_kind == "sqlite":
            with _connect(dst_path, write=True) as conn:
                added = 0
                for r in filtered:
                    cur = conn.execute(
                        f"INSERT OR IGNORE INTO completions ({_COLUMNS}) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        tuple(r[k] for k in _ROW_KEYS),
                    )
                    added += max(int(cur.rowcount), 0)
                conn.commit()
            return added
        existing = _read_all_tier_rows(dst_path) if dst_path.exists() else []
        seen = {r["key"] for r in existing}
        new_rows = [r for r in filtered if r["key"] not in seen]
        combined = [*existing, *new_rows]
        if dst_kind == "json":
            _write_json_rows(dst_path, combined)
        else:
            _write_pmz_rows(dst_path, combined)
        return len(new_rows)

    def merge(self, src: str | Path) -> int:
        """Add the rows of the cache file ``src`` that this cache lacks; return the number added.

        Rows whose key is already here are left as they are. Supports merging
        from ``.sqlite``, ``.json``, and ``.pmz`` sources.

        Raises
        ------
        FileNotFoundError
            ``src`` does not exist (it is not created).
        sqlite3.Error, OSError, ValueError
            This cache cannot be written, or ``src`` is not a completion cache.
        """
        src_path = Path(src).expanduser()
        if _cache_kind(src_path) == "sqlite" and _cache_kind(self.path) == "sqlite":
            return _copy_rows(src_path, self.path)
        if self.path.exists() and src_path.exists() and os.path.samefile(src_path, self.path):
            return 0
        incoming = _read_all_tier_rows(src_path)
        dst_kind = _cache_kind(self.path)
        if dst_kind == "sqlite":
            with _connect(self.path, write=True) as conn:
                added = 0
                for r in incoming:
                    cur = conn.execute(
                        f"INSERT OR IGNORE INTO completions ({_COLUMNS}) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        tuple(r[k] for k in _ROW_KEYS),
                    )
                    added += max(int(cur.rowcount), 0)
                conn.commit()
            return added
        if dst_kind == "pmz":
            raise OSError(f"CompletionCache at {self.path} is a read-only .pmz cartridge")
        existing = _read_json_rows(self.path) if self.path.exists() else []
        seen = {r["key"] for r in existing}
        new_rows = [r for r in incoming if r["key"] not in seen]
        _write_json_rows(self.path, [*existing, *new_rows])
        return len(new_rows)

    def stats(self) -> dict[str, Any]:
        """Row counts and file size; an unusable cache reports zero rows.

        Returns
        -------
        dict
            ``rows`` (int), ``by_model`` (canonical alias -> row count, sorted by
            alias; ``completions`` only), ``bytes`` (size of the primary file,
            whatever else it holds; 0 if absent), ``path`` (str), and when
            :attr:`fallback_paths` is non-empty, ``fallback_paths`` (list of str).
        """
        def _iter_tier_keys(tier: Path) -> list[tuple[str, str]]:
            kind = _cache_kind(tier)
            if kind in ("json", "pmz"):
                try:
                    rows = _read_json_rows(tier) if kind == "json" else _read_pmz_rows(tier)
                    return [(r["key"], r["model"]) for r in rows]
                except Exception:
                    return []
            try:
                with _connect(tier, write=False) as conn:
                    return [(str(k), str(m)) for k, m in conn.execute("SELECT key, model FROM completions")]
            except _unusable():
                return []

        by_model: dict[str, int] = {}
        if not self.fallback_paths and _cache_kind(self.path) == "sqlite":
            try:
                with _connect(self.path, write=False) as conn:
                    counts = conn.execute(
                        "SELECT model, COUNT(*) FROM completions GROUP BY model ORDER BY model")
                    by_model = dict(counts.fetchall())
            except _unusable():
                pass
        else:
            seen_keys: set[str] = set()
            counts_by_model: dict[str, int] = {}
            for tier in (self.path, *self.fallback_paths):
                for key, model in _iter_tier_keys(tier):
                    if key not in seen_keys:
                        seen_keys.add(key)
                        counts_by_model[model] = counts_by_model.get(model, 0) + 1
            by_model = dict(sorted(counts_by_model.items()))
        try:
            size = self.path.stat().st_size
        except OSError:
            size = 0
        out: dict[str, Any] = {
            "rows": sum(by_model.values()),
            "by_model": by_model,
            "bytes": size,
            "path": str(self.path),
        }
        if self.fallback_paths:
            out["fallback_paths"] = [str(p) for p in self.fallback_paths]
        return out


def open_cache(
    path: str | Path | Sequence[str | Path] | None = None,
    *,
    fallback_paths: Sequence[str | Path] | str | Path | None = None,
) -> CompletionCache:
    """Open a single-file or multi-tier :class:`CompletionCache`.

    When ``path`` is a sequence ``[student_cache, course_cache, ...]``, lookups
    check ``student_cache`` first and then each fallback cache in read-only mode
    without creating or modifying any fallback file, while new completions are
    written only to ``student_cache``.

    Parameters
    ----------
    path : str, Path, or Sequence of (str or Path), optional
        Primary writable cache path, or ``[primary, fallback_1, ...]``.
    fallback_paths : Sequence of (str or Path), optional
        Additional read-only fallback cache paths.

    Returns
    -------
    CompletionCache
    """
    return CompletionCache(path, fallback_paths=fallback_paths)


def pack_completion_cartridge(
    source: CompletionCache | Sequence[CacheRow | Mapping[str, Any]] | Mapping[str, str],
    dest: str | Path,
    *,
    default_model: str = "qwen3-4b",
) -> Path:
    """Write a Pyodide-ready ``.pmz`` or ``.json`` completion cache without ``sqlite3``.

    Parameters
    ----------
    source : CompletionCache, sequence of CacheRow/dict, or {key: completion} mapping
        Completions to package.
    dest : str or Path
        Destination path ending in ``.pmz`` or ``.json``.
    default_model : str, default ``"qwen3-4b"``
        Canonical model alias recorded when ``source`` is a ``{key: completion}`` map.

    Returns
    -------
    Path
        Path to the written ``.pmz`` or ``.json`` cache artifact.
    """
    dst_path = Path(dest).expanduser().absolute()
    kind = _cache_kind(dst_path)
    if kind not in ("pmz", "json"):
        raise ValueError(
            f"pack_completion_cartridge destination must end in '.pmz' or '.json'; got {dst_path}"
        )

    rows: list[dict[str, Any]] = []
    if isinstance(source, CompletionCache):
        rows = _read_all_tier_rows(source.path)
    elif isinstance(source, Mapping):
        for k, v in source.items():
            rows.append(_normalize_row_dict({"key": str(k), "model": default_model, "completion": str(v)}))
    else:
        for item in source:
            if isinstance(item, CacheRow):
                rows.append(_normalize_row_dict({
                    "key": item.key,
                    "model": item.model,
                    "prompt_sha256": item.prompt_sha256,
                    "max_tokens": item.max_tokens,
                    "temperature": item.temperature,
                    "json_mode": item.json_mode,
                    "completion": item.completion,
                    "engine": item.engine,
                    "engine_model_id": item.engine_model_id,
                }))
            elif isinstance(item, Mapping):
                rows.append(_normalize_row_dict(item))
            else:
                raise TypeError(f"Unsupported completion entry type: {type(item).__name__}")

    if kind == "json":
        _write_json_rows(dst_path, rows)
    else:
        _write_pmz_rows(dst_path, rows)
    return dst_path

