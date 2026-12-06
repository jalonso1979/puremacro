"""Regression tests for PEP 639 packaging metadata and warning-free wheel metadata builds."""
from __future__ import annotations

import email
import re
import shutil
import tomllib
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_version_prefix(version_str: str) -> tuple[int, ...]:
    nums = [int(part) for part in re.findall(r"\d+", version_str)[:3]]
    return tuple(nums)


def test_pyproject_uses_pep639_license_metadata() -> None:
    """pyproject.toml must use PEP 639 SPDX license strings and project.license-files.

    setuptools>=77 deprecated `project.license` tables, `tool.setuptools.license-files`,
    and `License ::` classifiers (scheduled for removal on 2027-02-18), emitting 12
    BuildBackendWarning banners during `python -m pip install .`.
    """
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    build_requires = cfg["build-system"]["requires"]
    setuptools_specs = [req for req in build_requires if req.startswith("setuptools")]
    assert setuptools_specs, "pyproject.toml [build-system].requires must include setuptools"
    floor_match = re.search(r">=\s*([0-9]+(?:\.[0-9]+)*)", setuptools_specs[0])
    assert floor_match is not None, f"setuptools requirement must declare a >= floor: {setuptools_specs[0]!r}"
    floor_tuple = tuple(int(x) for x in floor_match.group(1).split("."))
    assert floor_tuple >= (77, 0, 3), (
        f"PEP 639 metadata requires setuptools>=77.0.3 in [build-system].requires; got {setuptools_specs[0]!r}"
    )

    project = cfg["project"]
    assert isinstance(project.get("license"), str) and project["license"] == "MIT", (
        f"project.license must be the SPDX string 'MIT', got {project.get('license')!r}"
    )
    assert project.get("license-files") == ["LICENSE"], (
        f"project.license-files must be ['LICENSE'], got {project.get('license-files')!r}"
    )
    assert (REPO_ROOT / "LICENSE").is_file(), "LICENSE file must exist at repository root"

    license_classifiers = [
        c for c in project.get("classifiers", []) if c.startswith("License ::")
    ]
    assert not license_classifiers, (
        f"Deprecated License classifiers must be omitted under PEP 639: {license_classifiers}"
    )

    setuptools_tool = cfg.get("tool", {}).get("setuptools", {})
    assert "license-files" not in setuptools_tool, (
        "tool.setuptools.license-files is deprecated; use project.license-files instead"
    )


def _collect_setuptools_config_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Return warnings whose category originates from setuptools (SetuptoolsWarning,
    SetuptoolsDeprecationWarning, BuildBackendWarning), ignoring unrelated stdlib
    DeprecationWarnings such as third-party entry-point `pkg_resources` imports.
    """
    return [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if "setuptools" in (w.category.__module__ or "")
        or w.category.__name__ in ("SetuptoolsWarning", "SetuptoolsDeprecationWarning", "BuildBackendWarning")
    ]


def test_wheel_metadata_builds_without_setuptools_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building wheel metadata from pyproject.toml must emit zero setuptools warnings."""
    setuptools = pytest.importorskip("setuptools")
    if _parse_version_prefix(getattr(setuptools, "__version__", "0")) < (77, 0, 3):
        pytest.skip(f"setuptools>=77.0.3 required for PEP 639 build check (have {setuptools.__version__})")

    from setuptools import build_meta

    src_dir = tmp_path / "src"
    pkg_dir = src_dir / "puremacro"
    pkg_dir.mkdir(parents=True)
    for rel in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(REPO_ROOT / rel, src_dir / rel)
    shutil.copy2(REPO_ROOT / "puremacro" / "__init__.py", pkg_dir / "__init__.py")
    py_typed = REPO_ROOT / "puremacro" / "py.typed"
    if py_typed.is_file():
        shutil.copy2(py_typed, pkg_dir / "py.typed")

    meta_out = tmp_path / "meta"
    meta_out.mkdir()

    monkeypatch.chdir(src_dir)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_meta.get_requires_for_build_wheel()
        dist_info_name = build_meta.prepare_metadata_for_build_wheel(str(meta_out))

    setuptools_warnings = _collect_setuptools_config_warnings(caught)
    assert not setuptools_warnings, (
        "setuptools emitted build warnings while preparing metadata:\n  "
        + "\n  ".join(setuptools_warnings)
    )

    metadata_bytes = (meta_out / dist_info_name / "METADATA").read_bytes()
    msg = email.message_from_bytes(metadata_bytes)
    assert msg["Name"] == "puremacro"
    assert msg["License-Expression"] == "MIT"
    assert "LICENSE" in (msg.get_all("License-File") or [])
    classifiers = msg.get_all("Classifier") or []
    assert not [c for c in classifiers if c.startswith("License ::")]


@pytest.mark.mechanism_control
def test_setuptools_warning_filter_catches_deprecated_license_table_and_ignores_pkg_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive/negative control for `_collect_setuptools_config_warnings`."""
    setuptools = pytest.importorskip("setuptools")
    if _parse_version_prefix(getattr(setuptools, "__version__", "0")) < (77, 0, 3):
        pytest.skip(f"setuptools>=77.0.3 required (have {setuptools.__version__})")

    from setuptools import build_meta

    src_dir = tmp_path / "legacy_src"
    pkg_dir = src_dir / "demo_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")
    (src_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=77.0.3"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "demo_pkg"\nversion = "0.1.0"\nlicense = {text = "MIT"}\n',
        encoding="utf-8",
    )
    meta_out = tmp_path / "legacy_meta"
    meta_out.mkdir()

    monkeypatch.chdir(src_dir)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("pkg_resources is deprecated as an API.", DeprecationWarning)
        build_meta.prepare_metadata_for_build_wheel(str(meta_out))

    filtered = _collect_setuptools_config_warnings(caught)
    assert any("project.license" in item for item in filtered), filtered
    assert not any("pkg_resources" in item for item in filtered), filtered
