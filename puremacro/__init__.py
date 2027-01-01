"""puremacro — Pyodide-compatible empirical macro toolbox.

See README.md for the install instructions (a local install is the
supported target) and the module-by-module overview. Public API is
curated in submodules; top-level entry points expose core panel builders
and the package version string.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dynamic import dynare as dynare, load as load
    from .climate_panel import build_climate_panel as build_climate_panel
    from .financial_panel import build_financial_panel as build_financial_panel

__version__ = "7.5.0"
__all__ = [
    "__version__",
    "load",
    "dynare",
    "build_climate_panel",
    "build_financial_panel",
]

_LAZY_SUBMODULES: dict[str, str] = {
    "load": ".dynamic",
    "dynare": ".dynamic",
    "build_climate_panel": ".climate_panel",
    "build_financial_panel": ".financial_panel",
}


def __getattr__(name: str) -> Any:
    """Lazily load top-level entry points on first attribute access."""
    mod_name = _LAZY_SUBMODULES.get(name)
    if mod_name is not None:
        import importlib

        mod = importlib.import_module(mod_name, __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy top-level exports in ``dir(puremacro)``."""
    return sorted(set(globals()) | set(__all__))
