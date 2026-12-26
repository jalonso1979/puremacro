"""Tests confirming puremacro._http is the canonical home of HTTP helpers,
and that the legacy narrative.sources._http path keeps working as a shim."""
from __future__ import annotations

import pytest


def test_top_level_http_module_imports():
    """puremacro._http must expose the 5 canonical names."""
    from puremacro._http import (
        safe_get_bytes, safe_get_text, safe_get_json,
        USER_AGENT, DEFAULT_TIMEOUT,
    )
    assert callable(safe_get_bytes)
    assert callable(safe_get_text)
    assert callable(safe_get_json)
    assert isinstance(USER_AGENT, str)
    assert isinstance(DEFAULT_TIMEOUT, float)


def test_legacy_narrative_path_still_imports():
    """puremacro.narrative.sources._http must remain importable."""
    from puremacro.narrative.sources._http import (
        safe_get_bytes, safe_get_text, safe_get_json,
        USER_AGENT, DEFAULT_TIMEOUT,
    )
    assert callable(safe_get_bytes)


def test_legacy_path_returns_same_objects():
    """The telemetry shim wraps and delegates directly to the canonical helpers."""
    from unittest.mock import patch
    import puremacro._http as root_http
    import puremacro.narrative.sources._http as narrative_http

    for name in ("safe_get_bytes", "safe_get_text", "safe_get_json"):
        canonical = getattr(root_http, name)
        shim = getattr(narrative_http, name)
        assert getattr(shim, "__wrapped__", shim) is canonical

    with patch.object(root_http, "safe_get_bytes", return_value=b"ok") as mocked:
        assert narrative_http.safe_get_bytes("https://example.invalid/ping", telemetry=False) == b"ok"
        mocked.assert_called_once()


def test_user_agent_override_kwarg_present():
    """Verify the keyword-only `user_agent=` override survives the move."""
    import inspect
    from puremacro._http import safe_get_bytes
    sig = inspect.signature(safe_get_bytes)
    params = sig.parameters
    assert "user_agent" in params
    assert params["user_agent"].kind == inspect.Parameter.KEYWORD_ONLY
