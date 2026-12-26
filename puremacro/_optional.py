"""Unified optional-dependency registry across all PureMacro pip extras (Q6a).

Covers ``io``, ``narrative``, ``data``, ``accel`` (and legacy ``backend`` alias),
``torch``, ``cuda``, ``llm``, ``embeddings``, ``local-llm``, ``notebooks``, and
``workstation`` — raising :class:`MissingOptionalDependencyError` (a subclass of
:class:`MissingEngineError` and :class:`ImportError`) with exact
``pip install "puremacro[<extra>]"`` instructions.

``pyarrow`` (parquet) and ``openpyxl`` (.xlsx) stopped being base dependencies in
3.3.0: neither ships with every Pyodide distribution, and the JupyterLite
playground resolves its install with PyPI fallback disabled. Code that cannot
work without optional engines calls :func:`require_engines` or :func:`require_extra`
before doing any work, so a missing engine surfaces as one clear ``ImportError``
naming the extra.
"""
from __future__ import annotations

from importlib.util import find_spec as _find_spec
import platform
import sys
from types import MappingProxyType
from typing import Mapping

INSTALL_HINT = 'pip install "puremacro[io]"'


def install_hint_for_extra(extra: str) -> str:
    """Return canonical ``pip install "puremacro[<extra>]"`` hint (normalizing ``backend`` -> ``accel``)."""
    canonical = "accel" if extra == "backend" else extra
    return f'pip install "puremacro[{canonical}]"'


# Engine kind -> (modules any one of which provides it, name shown to the user).
# Kept as a 2-tuple mapping for backward compatibility with callers inspecting `_ENGINES`.
_ENGINES: dict[str, tuple[tuple[str, ...], str]] = {
    # [io]
    "parquet": (("pyarrow", "fastparquet"), "a parquet engine (pyarrow)"),
    "excel": (("openpyxl",), "the .xlsx engine openpyxl"),
    # [narrative]
    "pypdf": (("pypdf",), "pypdf"),
    "bs4": (("bs4",), "beautifulsoup4 (bs4)"),
    "beautifulsoup4": (("bs4",), "beautifulsoup4 (bs4)"),
    "pdfplumber": (("pdfplumber",), "pdfplumber"),
    # [data]
    "yfinance": (("yfinance",), "yfinance"),
    "fredapi": (("fredapi",), "fredapi"),
    "xlrd": (("xlrd",), "the legacy .xls engine xlrd"),
    "dotenv": (("dotenv",), "python-dotenv (dotenv)"),
    # [accel]
    "numba": (("numba",), "numba"),
    "mlx": (("mlx",), "mlx"),
    # [torch]
    "torch": (("torch",), "PyTorch (torch)"),
    # [cuda]
    "cupy": (("cupy",), "CuPy (cupy)"),
    "cuda": (("cupy",), "CuPy (cupy)"),
    # [llm]
    "anthropic": (("anthropic",), "the Anthropic SDK (anthropic)"),
    "llm": (("anthropic",), "the Anthropic SDK (anthropic)"),
    # [embeddings]
    "sentence_transformers": (("sentence_transformers",), "sentence-transformers"),
    "embeddings": (("sentence_transformers",), "sentence-transformers"),
    # [local-llm]
    "llama_cpp": (("llama_cpp",), "llama-cpp-python (llama_cpp)"),
    "mlx_lm": (("mlx_lm",), "mlx-lm (mlx_lm)"),
    "huggingface_hub": (("huggingface_hub",), "huggingface_hub"),
    # [notebooks]
    "jupytext": (("jupytext",), "jupytext"),
    "nbconvert": (("nbconvert",), "nbconvert"),
    "ipykernel": (("ipykernel",), "ipykernel"),
}

_ENGINE_TO_EXTRA: dict[str, str] = {
    "parquet": "io",
    "excel": "io",
    "pypdf": "narrative",
    "bs4": "narrative",
    "beautifulsoup4": "narrative",
    "pdfplumber": "narrative",
    "yfinance": "data",
    "fredapi": "data",
    "xlrd": "data",
    "dotenv": "data",
    "numba": "accel",
    "mlx": "accel",
    "torch": "torch",
    "cupy": "cuda",
    "cuda": "cuda",
    "anthropic": "llm",
    "llm": "llm",
    "sentence_transformers": "embeddings",
    "embeddings": "embeddings",
    "llama_cpp": "local-llm",
    "mlx_lm": "local-llm",
    "huggingface_hub": "local-llm",
    "jupytext": "notebooks",
    "nbconvert": "notebooks",
    "ipykernel": "notebooks",
}


def _platform_accel_engines() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("numba", "mlx")
    return ("numba",)


def _platform_local_llm_engines() -> tuple[str, ...]:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return ("llama_cpp", "mlx_lm", "huggingface_hub")
    return ("llama_cpp", "huggingface_hub")


# Canonical extra -> engine kinds declared under that extra.
_OPTIONAL_EXTRAS_MAP: dict[str, tuple[str, ...]] = {
    "io": ("parquet", "excel"),
    "narrative": ("pypdf", "bs4", "pdfplumber"),
    "data": ("yfinance", "fredapi", "xlrd", "dotenv", "parquet", "excel"),
    "accel": ("numba", "mlx"),
    "backend": ("numba", "mlx"),
    "torch": ("torch",),
    "cuda": ("cupy",),
    "llm": ("anthropic",),
    "embeddings": ("sentence_transformers",),
    "local-llm": ("llama_cpp", "mlx_lm", "huggingface_hub"),
    "notebooks": ("jupytext", "nbconvert", "ipykernel"),
    "workstation": (
        "parquet",
        "excel",
        "yfinance",
        "fredapi",
        "xlrd",
        "dotenv",
        "pypdf",
        "bs4",
        "pdfplumber",
        "numba",
        "jupytext",
        "nbconvert",
        "ipykernel",
    ),
}

OPTIONAL_EXTRAS: Mapping[str, tuple[str, ...]] = MappingProxyType(_OPTIONAL_EXTRAS_MAP)


class MissingEngineError(ImportError):
    """An optional engine or extra dependency is not installed."""


class MissingOptionalDependencyError(MissingEngineError):
    """An optional dependency from ``puremacro[<extra>]`` is not installed."""

    def __init__(
        self,
        message: str,
        *,
        extra: str = "io",
        missing: tuple[str, ...] = (),
        install_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.extra = "accel" if extra == "backend" else extra
        self.missing = tuple(missing)
        self.install_hint = install_hint or install_hint_for_extra(self.extra)


def _installed(module: str) -> bool:
    try:
        return _find_spec(module) is not None
    except (ImportError, ValueError, Exception):  # a blocking finder, or a half-initialised module
        return False


def _required_engines_for_extra(extra: str) -> tuple[str, ...]:
    if extra not in _OPTIONAL_EXTRAS_MAP:
        raise ValueError(
            f"unknown optional extra {extra!r}; expected one of {sorted(_OPTIONAL_EXTRAS_MAP)}"
        )
    if extra in ("accel", "backend"):
        return _platform_accel_engines()
    if extra == "local-llm":
        return _platform_local_llm_engines()
    if extra == "workstation":
        base = (
            "parquet",
            "excel",
            "yfinance",
            "fredapi",
            "xlrd",
            "dotenv",
            "pypdf",
            "bs4",
            "pdfplumber",
            "jupytext",
            "nbconvert",
            "ipykernel",
        )
        return base + _platform_accel_engines()
    return _OPTIONAL_EXTRAS_MAP[extra]


def has_engine(kind: str) -> bool:
    """True if the ``kind`` engine (e.g. ``"parquet"``, ``"excel"``, ``"numba"``, ``"torch"``) is installed."""
    try:
        modules, _ = _ENGINES[kind]
    except KeyError:
        raise ValueError(
            f"unknown engine kind {kind!r}; expected one of {sorted(_ENGINES)}"
        ) from None
    return any(_installed(m) for m in modules)


def has_extra(extra: str) -> bool:
    """True if the optional dependencies for ``puremacro[<extra>]`` are installed on this platform."""
    kinds = _required_engines_for_extra(extra)
    if extra in ("accel", "backend"):
        # At least one accelerator backend available, or check all platform-eligible ones:
        return all(has_engine(k) for k in kinds)
    return all(has_engine(k) for k in kinds)


def require_engines(*kinds: str, feature: str, extra: str | None = None) -> None:
    """Raise :class:`MissingOptionalDependencyError` (a :class:`MissingEngineError`) unless every engine in ``kinds`` is installed."""
    missing_kinds = [k for k in kinds if not has_engine(k)]
    if not missing_kinds:
        return

    missing_labels = [_ENGINES[k][1] for k in missing_kinds]
    verb = "is" if len(missing_labels) == 1 else "are"

    if extra is not None:
        canonical_extra = "accel" if extra == "backend" else extra
    else:
        extras_seen: list[str] = []
        for k in missing_kinds:
            ex = _ENGINE_TO_EXTRA.get(k, "io")
            if ex not in extras_seen:
                extras_seen.append(ex)
        canonical_extra = ",".join(extras_seen) if extras_seen else "io"

    hint = install_hint_for_extra(canonical_extra)
    if canonical_extra == "io":
        msg = (
            f"{feature} needs {' and '.join(missing_labels)}, which {verb} not installed. "
            f"Install the file-format engines with:  {hint}"
        )
    else:
        msg = (
            f"{feature} needs {' and '.join(missing_labels)}, which {verb} not installed. "
            f"Install the optional dependencies with:  {hint}"
        )
    raise MissingOptionalDependencyError(
        msg,
        extra=canonical_extra,
        missing=tuple(missing_kinds),
        install_hint=hint,
    )


def require_extra(extra: str, *, feature: str) -> None:
    """Raise :class:`MissingOptionalDependencyError` with ``pip install \"puremacro[<extra>]\"`` if ``extra`` is not installed."""
    kinds = _required_engines_for_extra(extra)
    canonical = "accel" if extra == "backend" else extra
    require_engines(*kinds, feature=feature, extra=canonical)


__all__ = [
    "INSTALL_HINT",
    "OPTIONAL_EXTRAS",
    "MissingEngineError",
    "MissingOptionalDependencyError",
    "has_engine",
    "has_extra",
    "install_hint_for_extra",
    "require_engines",
    "require_extra",
]
