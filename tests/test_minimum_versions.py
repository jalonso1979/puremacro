"""Every NumPy, SciPy and pandas name that the package uses exists in the installed version.

The declared minimum versions are older than those of most test machines, and a call that is
too new fails only when it is reached. This test reads the source instead, so the CI job with
the minimum versions finds such a call at once.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import warnings
from pathlib import Path

import puremacro

ROOT = Path(puremacro.__file__).parent
LIBRARIES = {"numpy", "scipy", "pandas"}
_MISSING = object()


def _resolve(path: str):
    first, *rest = path.split(".")
    value, name = importlib.import_module(first), first
    for part in rest:
        name = f"{name}.{part}"
        if not hasattr(value, part) and inspect.ismodule(value):
            try:
                importlib.import_module(name)
            except ImportError:
                return _MISSING
        value = getattr(value, part, _MISSING)
        if value is _MISSING:
            return _MISSING
    return value


def _problems(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    lines = source.splitlines()
    known: dict[str, str] = {}
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                first = item.name.split(".")[0]
                if first in LIBRARIES:
                    known[item.asname or first] = item.name if item.asname else first
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if node.module.split(".")[0] in LIBRARIES:
                for item in node.names:
                    known[item.asname or item.name] = name = f"{node.module}.{item.name}"
                    if _resolve(name) is _MISSING:
                        found.append((node.lineno, name))

    def full_name(node: ast.AST) -> str | None:
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in known:
            return ".".join([known[node.id], *reversed(parts)])
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name = full_name(node)
            guarded = "hasattr(" in lines[node.lineno - 1]
            if name and not guarded and _resolve(name) is _MISSING:
                found.append((node.lineno, name))
        elif isinstance(node, ast.Call):
            name = full_name(node.func)
            function = _resolve(name) if name else _MISSING
            try:
                parameters = inspect.signature(function).parameters     # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
                continue
            found += [(node.lineno, f"{name}({k.arg}=)") for k in node.keywords
                      if k.arg and k.arg not in parameters]
    return found


def test_the_package_calls_nothing_that_the_installed_versions_lack():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problems = [f"{path.relative_to(ROOT)}:{line} {what}"
                    for path in sorted(ROOT.rglob("*.py"))
                    for line, what in _problems(path.read_text(encoding="utf-8"))]
    assert problems == []


def test_a_call_that_is_too_new_is_found():
    source = ("import numpy as np\nfrom scipy.sparse.linalg import gmres, no_such_solver\n"
              "np.linalg.no_such_norm(1)\nnp.zeros(3)\ngmres(1, 2, no_such_option=3)\n")
    assert {what for _, what in _problems(source)} == {
        "scipy.sparse.linalg.no_such_solver", "numpy.linalg.no_such_norm",
        "scipy.sparse.linalg.gmres(no_such_option=)",
    }
