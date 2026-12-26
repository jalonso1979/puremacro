"""Unit and integration tests for Initiative Q1 (`tools/release_bump.py`, wheel hygiene,
iCloud eviction preflight, and parallel Gate 1).

All filesystem mutations run on isolated `tmp_path` fixtures so the live
workspace version (`7.2.0`) is never modified during test execution.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUMP_SCRIPT = REPO_ROOT / "tools" / "release_bump.py"
CHECK_SCRIPT = REPO_ROOT / "tools" / "release_check.py"
LOCAL_CI_SCRIPT = REPO_ROOT / "tools" / "local_ci.py"


def _load_tool(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


release_bump = _load_tool("release_bump_under_test", BUMP_SCRIPT)
release_check = _load_tool("release_check_q1_under_test", CHECK_SCRIPT)
local_ci = _load_tool("local_ci_q1_under_test", LOCAL_CI_SCRIPT)


def _seed_release_tree(
    root: Path,
    *,
    version: str = "7.1.1",
    changelog_heading: str = "## Unreleased",
    citation_doi: str | None = "10.5281/zenodo.24791178",
    use_version_guide: bool = False,
) -> Path:
    """Create a realistic 9-file puremacro release tree inside `root`."""
    (root / "puremacro").mkdir(parents=True, exist_ok=True)
    (root / "playground").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "es").mkdir(parents=True, exist_ok=True)

    (root / "pyproject.toml").write_text(
        f'[build-system]\nrequires = ["setuptools>=77.0.3", "wheel"]\n'
        f'[project]\nname = "puremacro"\nversion = "{version}"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (root / "puremacro" / "__init__.py").write_text(
        f'"""puremacro package."""\n__version__ = "{version}"\n',
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(
        f"# Changelog\n\n{changelog_heading}\n\n### Added\n\n- Feature A.\n\n## 7.1.0 (2026-12-18)\n\n- Prior.\n",
        encoding="utf-8",
    )
    doi_line = f'doi: "{citation_doi}"\n' if citation_doi else ""
    (root / "CITATION.cff").write_text(
        f"cff-version: 1.2.0\ntitle: puremacro\nversion: {version}\ndate-released: 2026-12-21\n{doi_line}license: MIT\n",
        encoding="utf-8",
    )
    (root / "playground" / "jupyter_lite_config.json").write_text(
        json.dumps(
            {
                "PipliteAddon": {
                    "piplite_urls": [f"./wheels/puremacro-{version}-py3-none-any.whl"],
                },
                "ExtraKey": {"preserved": True},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if use_version_guide:
        en_status = (
            f"**Version guide:** This repository tracks **{version}**; check "
            "[PyPI](https://pypi.org/project/puremacro/) for published distributions."
        )
        es_status = (
            f"**Guía de versiones:** Este repositorio corresponde a **{version}**; consulte "
            "[PyPI](https://pypi.org/project/puremacro/) para las distribuciones publicadas."
        )
    else:
        en_status = (
            f"**Status checked 2026-12-21:** **{version}** is published on "
            f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
            f"Install with `python -m pip install puremacro=={version}`."
        )
        es_status = (
            f"**Estado comprobado 2026-12-21:** **{version}** está publicada en "
            f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
            f"Instálela con `python -m pip install puremacro=={version}`."
        )

    (root / "README.md").write_text(
        "> 🇬🇧 English · 🇪🇸 [Español](README.es.md)\n\n# puremacro\n\n"
        "**Citing PureMacro**\n\n"
        f"For {version}, use the [citation metadata](https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff).\n\n"
        "| Start with your task | First steps |\n|---|---|\n| **Analyze** | Quickstart |\n\n"
        f"{en_status}\n\n## Status\n\nThe **{version} source tree** includes all modules.\n",
        encoding="utf-8",
    )
    (root / "README.es.md").write_text(
        "> 🇬🇧 [English](README.md) · 🇪🇸 Español\n\n# puremacro\n\n"
        "**Cómo citar PureMacro**\n\n"
        f"Para {version} use los [datos de la cita](https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff).\n\n"
        "| Comience por su tarea | Primeros pasos |\n|---|---|\n| **Analizar** | Inicio |\n\n"
        f"{es_status}\n\n## Estado\n\nEl **código fuente {version}** incluye todos los módulos.\n",
        encoding="utf-8",
    )
    (root / "docs" / "index.md").write_text(
        "> 🇬🇧 English · 🇪🇸 [Español](es/index.md)\n\n# puremacro\n\n"
        "| Start with your task | First steps |\n|---|---|\n"
        f"| **Cite the software** | Use the [citation metadata](https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) for {version}. |\n\n"
        f"{en_status}\n",
        encoding="utf-8",
    )
    (root / "docs" / "es" / "index.md").write_text(
        "> 🇪🇸 Español · 🇬🇧 [English](../index.md)\n\n# puremacro\n\n"
        "| Comience por su tarea | Primeros pasos |\n|---|---|\n"
        f"| **Citar el software** | Use los [datos de la cita](https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) para {version}. |\n\n"
        f"{es_status}\n",
        encoding="utf-8",
    )
    return root


def test_release_bump_is_stdlib_only():
    """`tools/release_bump.py` must import only Python standard-library modules."""
    import ast

    tree = ast.parse(BUMP_SCRIPT.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(imported - stdlib)
    assert not non_stdlib, f"release_bump.py imports non-stdlib module(s): {non_stdlib}"


def test_prepare_updates_all_five_gate4_files_and_clears_stale_doi(tmp_path: Path):
    repo = _seed_release_tree(tmp_path, version="7.1.1", changelog_heading="## Unreleased")
    updated = release_bump.prepare_release(repo, "7.3.0", rel_date="2027-01-15")
    assert len(updated) == 5

    g4 = release_check.gate_version_sync(
        pyproject_version=release_check.read_pyproject_version(repo / "pyproject.toml"),
        init_version=release_check.read_init_version(repo / "puremacro" / "__init__.py"),
        changelog_version=release_check.read_changelog_version(repo / "CHANGELOG.md"),
        citation_version=release_check.read_citation_version(repo / "CITATION.cff"),
        playground_pin_version=release_check.read_playground_pin_version(
            repo / "playground" / "jupyter_lite_config.json"
        ),
    )
    assert g4["passed"] is True, g4["report"]
    assert "7.3.0" in g4["report"]

    cff = (repo / "CITATION.cff").read_text(encoding="utf-8")
    assert "date-released: 2027-01-15" in cff
    assert "doi:" not in cff, "stale prior-version DOI must be stripped unless --doi is supplied"

    changelog = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## 7.3.0 (2027-01-15)" in changelog
    assert "## Unreleased" not in changelog

    pg_cfg = json.loads((repo / "playground" / "jupyter_lite_config.json").read_text(encoding="utf-8"))
    assert pg_cfg["ExtraKey"] == {"preserved": True}
    assert pg_cfg["PipliteAddon"]["piplite_urls"] == ["./wheels/puremacro-7.3.0-py3-none-any.whl"]


def test_prepare_handles_older_changelog_heading_prereleases_and_idempotency(tmp_path: Path):
    repo = _seed_release_tree(
        tmp_path,
        version="7.2.0",
        changelog_heading="## 7.2.0 (2026-12-25)",
        citation_doi=None,
    )
    release_bump.prepare_release(
        repo,
        "7.3.0rc1",
        rel_date="2027-01-10",
        doi="https://doi.org/10.5281/zenodo.99999999",
    )
    assert release_check.read_changelog_version(repo / "CHANGELOG.md") == "7.3.0rc1"
    assert release_check.read_pyproject_version(repo / "pyproject.toml") == "7.3.0rc1"
    assert 'doi: "10.5281/zenodo.99999999"' in (repo / "CITATION.cff").read_text(encoding="utf-8")

    # Re-running --prepare with the same version updates the date in place without duplicating headings.
    release_bump.prepare_release(repo, "7.3.0rc1", rel_date="2027-01-12")
    cl = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert cl.count("## 7.3.0rc1") == 1
    assert "## 7.3.0rc1 (2027-01-12)" in cl


def test_prepare_is_atomic_on_malformed_target(tmp_path: Path):
    """If the 5th file is corrupt JSON, none of the first 4 files may be modified."""
    repo = _seed_release_tree(tmp_path, version="7.1.1")
    (repo / "playground" / "jupyter_lite_config.json").write_text("{corrupt json", encoding="utf-8")
    snapshots_before = {
        rel: (repo / rel).read_text(encoding="utf-8")
        for rel in ("pyproject.toml", "puremacro/__init__.py", "CHANGELOG.md", "CITATION.cff")
    }

    with pytest.raises(ValueError, match="malformed JSON"):
        release_bump.prepare_release(repo, "7.2.0", rel_date="2026-12-25")

    for rel, original in snapshots_before.items():
        assert (repo / rel).read_text(encoding="utf-8") == original, f"{rel} was mutated despite failure!"


def test_post_publish_updates_all_four_frontdoors_and_citation_doi(tmp_path: Path):
    repo = _seed_release_tree(
        tmp_path,
        version="7.2.0",
        changelog_heading="## 7.2.0 (2026-12-25)",
        citation_doi=None,
        use_version_guide=True,
    )
    rc = release_bump.main([
        "--repo", str(repo),
        "--post-publish", "7.2.0",
        "--date", "2026-12-26",
        "--doi", "10.5281/zenodo.87654321",
    ])
    assert rc == 0

    for rel in ("README.md", "docs/index.md"):
        txt = (repo / rel).read_text(encoding="utf-8")
        assert (
            "**Status checked 2026-12-26:** **7.2.0** is published on "
            "[PyPI](https://pypi.org/project/puremacro/7.2.0/). "
            "Install with `python -m pip install puremacro==7.2.0`."
        ) in txt
        assert "**Version guide:**" not in txt
        assert "blob/v7.2.0/CITATION.cff" in txt
        assert "10.5281/zenodo.87654321" in txt

    for rel in ("README.es.md", "docs/es/index.md"):
        txt = (repo / rel).read_text(encoding="utf-8")
        assert (
            "**Estado comprobado 2026-12-26:** **7.2.0** está publicada en "
            "[PyPI](https://pypi.org/project/puremacro/7.2.0/). "
            "Instálela con `python -m pip install puremacro==7.2.0`."
        ) in txt
        assert "**Guía de versiones:**" not in txt
        assert "blob/v7.2.0/CITATION.cff" in txt
        assert "10.5281/zenodo.87654321" in txt

    cff = (repo / "CITATION.cff").read_text(encoding="utf-8")
    assert 'doi: "10.5281/zenodo.87654321"' in cff


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--prepare", "not-a-version"],
        ["--prepare", "7.2.0", "--date", "2026/12/25"],
        ["--post-publish", "7.2.0", "--doi", "invalid_doi"],
    ],
)
def test_cli_rejects_invalid_inputs_cleanly(tmp_path: Path, bad_args: list[str]):
    repo = _seed_release_tree(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(BUMP_SCRIPT), "--repo", str(repo), *bad_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 2
    assert "release_bump error" in proc.stderr


def test_wheel_hygiene_rejects_png_test_files_and_oversized_wheels(tmp_path: Path):
    clean_whl = tmp_path / "puremacro-7.2.0-py3-none-any.whl"
    with zipfile.ZipFile(clean_whl, "w") as zf:
        zf.writestr("puremacro/__init__.py", '__version__ = "7.2.0"\n')
        zf.writestr("puremacro/stat_tests/unit_root.py", "def dfgls_test(): pass\n")
    assert release_check.check_wheel_hygiene(clean_whl) == []

    polluted_whl = tmp_path / "puremacro-polluted.whl"
    with zipfile.ZipFile(polluted_whl, "w") as zf:
        zf.writestr("puremacro/__init__.py", '__version__ = "7.2.0"\n')
        zf.writestr("puremacro/tests/test_capital.py", "def test_x(): pass\n")
        zf.writestr("puremacro/examples/output/fig.png", b"\x89PNG\r\n")
    issues = release_check.check_wheel_hygiene(polluted_whl, max_bytes=10)
    assert len(issues) == 3
    assert any("exceeds" in i for i in issues)
    assert any("test_*.py" in i for i in issues)
    assert any(".png" in i for i in issues)


def test_icloud_eviction_preflight_detects_zero_blocks_and_sf_dataless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "puremacro").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "tools" / "pyodide" / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / ".git" / "objects" / "pack").mkdir(parents=True)

    src_file = tmp_path / "puremacro" / "mod.py"
    src_file.write_text("x = 1\n", encoding="utf-8")
    nm_file = tmp_path / "tools" / "pyodide" / "node_modules" / "pkg" / "index.js"
    nm_file.write_text("module.exports = {}\n", encoding="utf-8")
    pack_file = tmp_path / ".git" / "objects" / "pack" / "pack-abc.pack"
    pack_file.write_bytes(b"PACK0000")

    real_lstat = os.lstat

    class _FakeStat:
        def __init__(self, base: os.stat_result, *, st_blocks: int, st_flags: int = 0):
            self.st_mode = base.st_mode
            self.st_size = max(base.st_size, 64)
            self.st_blocks = st_blocks
            self.st_flags = st_flags

    evicted_targets: dict[Path, tuple[int, int]] = {
        nm_file: (0, getattr(stat, "SF_DATALESS", 0x40000000)),
        pack_file: (0, 0),
    }

    def fake_lstat(p, *args, **kwargs):
        path_obj = Path(p)
        base = real_lstat(p, *args, **kwargs)
        if path_obj in evicted_targets:
            blks, flgs = evicted_targets[path_obj]
            return _FakeStat(base, st_blocks=blks, st_flags=flgs)
        return base

    monkeypatch.setattr(release_check.os, "lstat", fake_lstat)
    monkeypatch.setattr(local_ci.os, "lstat", fake_lstat)

    # node_modules is always skipped; .git/objects/pack is opt-in via check_git_packs=True.
    assert release_check.scan_icloud_evicted_files(tmp_path, check_git_packs=False) == []
    assert local_ci.scan_icloud_evicted_files(tmp_path, check_git_packs=False) == []

    pack_hits = release_check.scan_icloud_evicted_files(tmp_path, check_git_packs=True)
    assert pack_hits == [".git/objects/pack/pack-abc.pack"]
    report = release_check.format_icloud_eviction_report(pack_hits, tmp_path)
    assert "brctl download" in report

    # Evicting a shippable puremacro/*.py file triggers default preflight immediately.
    evicted_targets[src_file] = (0, getattr(stat, "SF_DATALESS", 0x40000000))
    default_hits = release_check.scan_icloud_evicted_files(tmp_path, check_git_packs=False)
    assert default_hits == ["puremacro/mod.py"]
    assert "brctl download" in local_ci.format_icloud_eviction_report(default_hits, tmp_path)


def test_gate1_builds_parallel_xdist_loadfile_command(tmp_path: Path):
    (tmp_path / "tests").mkdir()
    cmd_parallel = release_check._build_gate1_pytest_command(tmp_path, use_xdist=True)
    assert cmd_parallel[:7] == [
        sys.executable, "-m", "pytest", "-n", "auto", "--dist", "loadfile"
    ]
    assert "--no-loadscope-reorder" in cmd_parallel
    assert "puremacro/tests/" not in cmd_parallel
    assert "tests/" in cmd_parallel

    cmd_serial = release_check._build_gate1_pytest_command(tmp_path, use_xdist=False)
    assert "-n" not in cmd_serial

    lci_auto = local_ci._pytest_command("python3", workers=0, has_xdist=True, extra_args=["tests/"])
    assert lci_auto[:7] == ["python3", "-m", "pytest", "-n", "auto", "--dist", "loadfile"]
