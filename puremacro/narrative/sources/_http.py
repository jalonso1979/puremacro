"""Narrative source HTTP wrapper with opt-in ``connector_events`` telemetry.

Re-exports :mod:`puremacro._http` transport helpers while adding lightweight
opt-in health telemetry across all 74+ narrative text connectors.

Telemetry activation (opt-in so unit tests without an isolated DB never touch
``~/.cache/puremacro/cache.db``):
  - ``PUREMACRO_NARRATIVE_HTTP_TELEMETRY=1`` in the environment;
  - ``with telemetry_scope(source=...):`` or ``enable_http_telemetry(True)``;
  - explicit ``telemetry=True`` or ``source="<connector>"`` on a helper call;
  - ``iter_with_telemetry(connector_or_source_id, *args, **kwargs)``.

Respects the global kill-switch ``PUREMACRO_NARRATIVE_TELEMETRY=0`` in
:mod:`puremacro.narrative.sources._telemetry`, suppresses duplicate logging on
nested ``safe_get_json -> safe_get_text -> safe_get_bytes`` calls, and skips
calls originating inside :mod:`puremacro.narrative.sources._fallback` (which
already logs per-stage ``connector_events`` rows).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import os
import socket
import sys
import urllib.error
from typing import Any, Callable, Iterator

from puremacro._optional_stdlib import ssl
from ... import _http as _root_http
from ..._http import DEFAULT_TIMEOUT, USER_AGENT

_INFRA_SUBMODULES: frozenset[str] = frozenset({
    "_http",
    "_rss",
    "_rss_filtered",
    "_speeches",
    "_ratedoc",
    "_wayback",
    "_extractors",
    "_schema",
    "_schema_check",
    "_telemetry",
    "_playwright_helper",
    "health",
})

_GLOBAL_OPT_IN: bool = False
_SCOPE_OPT_IN: ContextVar[bool | None] = ContextVar("_SCOPE_OPT_IN", default=None)
_SCOPE_SOURCE: ContextVar[str | None] = ContextVar("_SCOPE_SOURCE", default=None)
_IN_NARRATIVE_HTTP: ContextVar[bool] = ContextVar("_IN_NARRATIVE_HTTP", default=False)
_EVENT_COUNTER: ContextVar[int] = ContextVar("_EVENT_COUNTER", default=0)

_ORIG_ROOT_FETCH = _root_http._fetch
_ROOT_HOOK_INSTALLED: bool = False


def http_telemetry_enabled(*, explicit: bool | None = None, source: str | None = None) -> bool:
    """Return True when narrative HTTP telemetry is opted in and not killed."""
    from ._telemetry import telemetry_enabled

    if not telemetry_enabled():
        return False
    if explicit is not None:
        return bool(explicit)
    if source is not None:
        return True
    scoped = _SCOPE_OPT_IN.get()
    if scoped is not None:
        return scoped
    if _GLOBAL_OPT_IN:
        return True
    return os.environ.get("PUREMACRO_NARRATIVE_HTTP_TELEMETRY") == "1"


def _classify_http_exception(exc: BaseException) -> str:
    """Map an HTTP / transport exception onto ``_telemetry.VALID_OUTCOMES``."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 404:
            return "404"
        if 500 <= exc.code < 600:
            return "server_5xx"
        return "other_network_error"
    try:
        if isinstance(exc, ssl.SSLError):
            return "ssl_fail"
    except (ImportError, TypeError):
        pass
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "timeout"
        try:
            if isinstance(reason, ssl.SSLError):
                return "ssl_fail"
        except (ImportError, TypeError):
            pass
        return "other_network_error"
    # Optional requests exception classification when requests is used by a connector
    exc_cls_name = type(exc).__name__.lower()
    if "timeout" in exc_cls_name:
        return "timeout"
    if "ssl" in exc_cls_name:
        return "ssl_fail"
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int):
        if status_code == 404:
            return "404"
        if 500 <= status_code < 600:
            return "server_5xx"
    return "other_network_error"


def _infer_caller_source() -> tuple[str | None, bool]:
    """Inspect Python call frames to identify the active narrative connector.

    Returns ``(source_name, from_fallback)``. When ``from_fallback`` is True,
    ``_fallback.fetch_with_fallback`` is already recording telemetry for this
    request and ``_http`` must not emit a duplicate row.
    """
    prefix = "puremacro.narrative.sources."
    inferred: str | None = None
    from_fallback = False
    frame: Any = sys._getframe(1)
    while frame is not None:
        mod_name = frame.f_globals.get("__name__", "")
        if isinstance(mod_name, str) and mod_name.startswith(prefix):
            sub = mod_name[len(prefix):].split(".", 1)[0]
            if sub == "_fallback":
                from_fallback = True
            elif sub and sub not in _INFRA_SUBMODULES and inferred is None:
                inferred = sub
        frame = frame.f_back
    if inferred is None:
        inferred = _SCOPE_SOURCE.get()
    return inferred, from_fallback


def _emit_telemetry(source: str, outcome: str, fallback_used: str = "live") -> None:
    from ._telemetry import log_event

    log_event(source=source, outcome=outcome, fallback_used=fallback_used)
    _EVENT_COUNTER.set(_EVENT_COUNTER.get() + 1)


def _install_root_http_hook() -> None:
    """Hook ``puremacro._http._fetch`` when opt-in telemetry is enabled so
    connectors importing ``from ..._http import safe_get_*`` also report."""
    global _ROOT_HOOK_INSTALLED
    if _ROOT_HOOK_INSTALLED:
        return

    def _hooked_fetch(url: str, timeout: float, user_agent: str | None, headers: dict | None) -> bytes:
        if _IN_NARRATIVE_HTTP.get() or not http_telemetry_enabled():
            return _ORIG_ROOT_FETCH(url, timeout, user_agent, headers)
        src, from_fb = _infer_caller_source()
        if from_fb or src is None:
            return _ORIG_ROOT_FETCH(url, timeout, user_agent, headers)
        tok = _IN_NARRATIVE_HTTP.set(True)
        try:
            data = _ORIG_ROOT_FETCH(url, timeout, user_agent, headers)
        except Exception as exc:
            _emit_telemetry(src, _classify_http_exception(exc), "live")
            raise
        finally:
            _IN_NARRATIVE_HTTP.reset(tok)
        _emit_telemetry(src, "success", "live")
        return data

    _root_http._fetch = _hooked_fetch  # type: ignore[assignment]
    _ROOT_HOOK_INSTALLED = True


def enable_http_telemetry(enabled: bool = True) -> None:
    """Enable or disable opt-in narrative HTTP ``connector_events`` logging."""
    global _GLOBAL_OPT_IN
    _GLOBAL_OPT_IN = bool(enabled)
    if _GLOBAL_OPT_IN:
        _install_root_http_hook()


@contextmanager
def telemetry_scope(
    source: str | None = None,
    *,
    enabled: bool = True,
) -> Iterator[None]:
    """Context manager enabling opt-in ``connector_events`` logging for narrative connectors."""
    if enabled:
        _install_root_http_hook()
    tok_opt = _SCOPE_OPT_IN.set(bool(enabled))
    tok_src = _SCOPE_SOURCE.set(source if source is not None else _SCOPE_SOURCE.get())
    try:
        yield
    finally:
        _SCOPE_OPT_IN.reset(tok_opt)
        _SCOPE_SOURCE.reset(tok_src)


def _call_with_telemetry(
    fn: Callable[..., Any],
    *args: Any,
    source: str | None = None,
    telemetry: bool | None = None,
    **kwargs: Any,
) -> Any:
    if _IN_NARRATIVE_HTTP.get() or not http_telemetry_enabled(explicit=telemetry, source=source):
        return fn(*args, **kwargs)
    inferred_src, from_fallback = _infer_caller_source()
    if from_fallback and source is None and telemetry is not True:
        return fn(*args, **kwargs)
    resolved_source = source or inferred_src or "narrative_http"
    tok = _IN_NARRATIVE_HTTP.set(True)
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        _emit_telemetry(resolved_source, _classify_http_exception(exc), "live")
        raise
    finally:
        _IN_NARRATIVE_HTTP.reset(tok)
    _emit_telemetry(resolved_source, "success", "live")
    return result


@functools.wraps(_root_http.safe_get_bytes)
def safe_get_bytes(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    user_agent: str | None = None,
    headers: dict | None = None,
    source: str | None = None,
    telemetry: bool | None = None,
) -> bytes:
    """Fetch ``url`` as bytes with optional ``connector_events`` telemetry."""
    return _call_with_telemetry(
        _root_http.safe_get_bytes,
        url,
        timeout,
        user_agent=user_agent,
        headers=headers,
        source=source,
        telemetry=telemetry,
    )


@functools.wraps(_root_http.safe_get_text)
def safe_get_text(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    user_agent: str | None = None,
    headers: dict | None = None,
    source: str | None = None,
    telemetry: bool | None = None,
) -> str:
    """Fetch ``url`` as UTF-8 text with optional ``connector_events`` telemetry."""
    return _call_with_telemetry(
        _root_http.safe_get_text,
        url,
        timeout,
        user_agent=user_agent,
        headers=headers,
        source=source,
        telemetry=telemetry,
    )


@functools.wraps(_root_http.safe_get_json)
def safe_get_json(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    user_agent: str | None = None,
    headers: dict | None = None,
    source: str | None = None,
    telemetry: bool | None = None,
) -> dict:
    """Fetch ``url`` as decoded JSON with optional ``connector_events`` telemetry."""
    return _call_with_telemetry(
        _root_http.safe_get_json,
        url,
        timeout,
        user_agent=user_agent,
        headers=headers,
        source=source,
        telemetry=telemetry,
    )


@functools.wraps(_root_http.safe_get_bytes_cached)
def safe_get_bytes_cached(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    user_agent: str | None = None,
    headers: dict | None = None,
    ttl_seconds: int = 30 * 24 * 3600,
    rate_limit_seconds: float = 0.5,
    refresh: bool = False,
    source: str | None = None,
    telemetry: bool | None = None,
) -> bytes:
    """Cached byte fetch with optional ``connector_events`` telemetry."""
    return _call_with_telemetry(
        _root_http.safe_get_bytes_cached,
        url,
        timeout,
        user_agent=user_agent,
        headers=headers,
        ttl_seconds=ttl_seconds,
        rate_limit_seconds=rate_limit_seconds,
        refresh=refresh,
        source=source,
        telemetry=telemetry,
    )


@functools.wraps(_root_http.safe_get_text_cached)
def safe_get_text_cached(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    user_agent: str | None = None,
    headers: dict | None = None,
    ttl_seconds: int = 30 * 24 * 3600,
    rate_limit_seconds: float = 0.5,
    refresh: bool = False,
    source: str | None = None,
    telemetry: bool | None = None,
) -> str:
    """Cached UTF-8 text fetch with optional ``connector_events`` telemetry."""
    return _call_with_telemetry(
        _root_http.safe_get_text_cached,
        url,
        timeout,
        user_agent=user_agent,
        headers=headers,
        ttl_seconds=ttl_seconds,
        rate_limit_seconds=rate_limit_seconds,
        refresh=refresh,
        source=source,
        telemetry=telemetry,
    )


def instrument_connector(fn: Callable[..., Iterator[Any]], *, source: str) -> Callable[..., Iterator[Any]]:
    """Wrap any of the 74+ ``iter_*`` narrative text connectors with opt-in telemetry.

    Ensures even connectors using ``requests``, ``puremacro._http``, or local
    parsers emit a ``connector_events`` row when opt-in telemetry is active,
    without duplicating rows already recorded by ``_http`` or ``_fallback``.
    """

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Iterator[Any]:
        if not http_telemetry_enabled():
            yield from fn(*args, **kwargs)
            return
        with telemetry_scope(source=source, enabled=True):
            before = _EVENT_COUNTER.get()
            try:
                for record in fn(*args, **kwargs):
                    yield record
            except Exception as exc:
                if _EVENT_COUNTER.get() == before:
                    _emit_telemetry(source, _classify_http_exception(exc), "live")
                raise
            else:
                if _EVENT_COUNTER.get() == before:
                    _emit_telemetry(source, "success", "live")

    return _wrapped


def iter_with_telemetry(
    connector: Callable[..., Iterator[Any]] | str,
    *args: Any,
    source: str | None = None,
    **kwargs: Any,
) -> Iterator[Any]:
    """Execute a narrative text connector (callable or ``iter_*`` / ``text.*`` name)
    with ``connector_events`` logging enabled across all 74+ connectors."""
    from . import _MODULE_OF

    if isinstance(connector, str):
        attr_name = (
            f"iter_{connector[len('text.'):]}"
            if connector.startswith("text.")
            else connector
        )
        from . import __getattr__ as _load_source_attr

        fn = _load_source_attr(attr_name)
        resolved_source = source or _MODULE_OF.get(attr_name, attr_name)
    else:
        fn = connector
        fn_name = getattr(fn, "__name__", "")
        mod_tail = getattr(fn, "__module__", "").rsplit(".", 1)[-1]
        resolved_source = source or _MODULE_OF.get(fn_name) or mod_tail or "narrative_source"

    with telemetry_scope(source=resolved_source, enabled=True):
        yield from instrument_connector(fn, source=resolved_source)(*args, **kwargs)


if os.environ.get("PUREMACRO_NARRATIVE_HTTP_TELEMETRY") == "1":
    _install_root_http_hook()


__all__ = [
    "USER_AGENT",
    "DEFAULT_TIMEOUT",
    "safe_get_bytes",
    "safe_get_text",
    "safe_get_json",
    "safe_get_bytes_cached",
    "safe_get_text_cached",
    "http_telemetry_enabled",
    "enable_http_telemetry",
    "telemetry_scope",
    "instrument_connector",
    "iter_with_telemetry",
]
