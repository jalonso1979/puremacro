"""PEP 562 lazy subpackage export binder (100% Python stdlib-only)."""
from __future__ import annotations

import importlib
import sys
import types
from typing import Any, Callable


def bind_lazy_exports(
    package_name: str,
    package_globals: dict[str, Any],
    lazy_exports: dict[str, tuple[str, str | None]],
    *,
    extra_getattr: Callable[[str], Any] | None = None,
    post_resolve: Callable[[str, Any, types.ModuleType], Any] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return PEP 562 ``(__getattr__, __dir__)`` caching resolved attributes in ``package_globals``.

    Also installs a lightweight ``ModuleType`` subclass on ``sys.modules[package_name]``
    so that importing a submodule whose filename collides with a re-exported callable
    (e.g. ``from puremacro.dsge.build import LinearModel`` vs ``puremacro.dsge.build``)
    preserves the configured package-level export in ``package_globals`` while keeping
    the submodule intact in ``sys.modules``.
    """

    def _resolve(name: str, preloaded_mod: types.ModuleType | None = None) -> Any:
        rel_mod, sym_name = lazy_exports[name]
        mod = preloaded_mod if preloaded_mod is not None else importlib.import_module(rel_mod, package_name)
        val = mod if sym_name is None else getattr(mod, sym_name)
        if post_resolve is not None:
            val = post_resolve(name, val, mod)
        package_globals[name] = val
        return val

    def __getattr__(name: str) -> Any:
        if name in lazy_exports:
            return _resolve(name)
        if extra_getattr is not None:
            return extra_getattr(name)
        raise AttributeError(f"module {package_name!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        public_all = package_globals.get("__all__", ())
        return sorted(set(package_globals) | set(lazy_exports) | set(public_all))

    pkg_mod = sys.modules.get(package_name)
    if pkg_mod is not None and type(pkg_mod) is types.ModuleType:

        class _LazyPackageModule(types.ModuleType):
            def __setattr__(self, attr_name: str, value: Any) -> None:
                spec = lazy_exports.get(attr_name)
                if (
                    spec is not None
                    and isinstance(value, types.ModuleType)
                    and getattr(value, "__name__", None) == f"{package_name}.{attr_name}"
                    and spec[0] == f".{attr_name}"
                    and (spec[1] is not None or post_resolve is not None)
                ):
                    resolved = _resolve(attr_name, preloaded_mod=value)
                    super().__setattr__(attr_name, resolved)
                    return
                super().__setattr__(attr_name, value)

        pkg_mod.__class__ = _LazyPackageModule

    return __getattr__, __dir__


__all__ = ["bind_lazy_exports"]
