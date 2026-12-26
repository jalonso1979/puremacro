"""Local CI harness for puremacro.

Replicates the GitHub Actions CI matrix and checks locally across three
profiles:

- ``quick``: affected tests from ``tools/affected_tests.py`` plus
  ``tests/test_public_api.py``.
- ``track --paths ...``: focused pytest run on explicit test paths.
- ``full``: multi-interpreter pytest, mypy (native and win32), release gate
  checks, strict mkdocs build, isolated wheel build + installed examples smoke
  check, and optional ``--opt-in`` markers.

Writes structured outputs to ``reviews/local-ci/<UTC timestamp>/report.json``,
``report.md``, and per-step ``<step>.log`` files. Standard library only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

_TOOLS_DIR = Path(__file__).resolve().parent
_SF_DATALESS: int = getattr(stat, "SF_DATALESS", 0x40000000)
_EVICTION_DEFAULT_DIRS: tuple[str, ...] = ("puremacro", "tests", "docs")
_EVICTION_SKIP_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", ".git", "dist", "build", ".ipynb_checkpoints", ".pytest_cache"}
)
_WHEEL_MAX_BYTES: int = int(10.5 * 1_000_000)


def scan_icloud_evicted_files(
    repo_root: Path,
    *,
    check_git_packs: bool = False,
) -> list[str]:
    """Scan ``puremacro/``, ``tests/``, ``docs/``, and ``tools/*.py`` via ``os.lstat`` for evicted files."""
    root = Path(repo_root)
    evicted: list[str] = []

    def _evicted(st: os.stat_result) -> bool:
        if getattr(st, "st_flags", 0) & _SF_DATALESS:
            return True
        return bool(stat.S_ISREG(st.st_mode) and st.st_size > 0 and getattr(st, "st_blocks", 1) == 0)

    for rel_dir in _EVICTION_DEFAULT_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _EVICTION_SKIP_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                if _evicted(st):
                    evicted.append(full.relative_to(root).as_posix())

    tools_dir = root / "tools"
    if tools_dir.is_dir():
        for py_file in sorted(tools_dir.glob("*.py")):
            try:
                st = os.lstat(py_file)
            except OSError:
                continue
            if _evicted(st):
                evicted.append(py_file.relative_to(root).as_posix())

    if check_git_packs:
        pack_dir = root / ".git" / "objects" / "pack"
        if pack_dir.is_dir():
            for entry in sorted(pack_dir.iterdir()):
                try:
                    st = os.lstat(entry)
                except OSError:
                    continue
                if _evicted(st):
                    evicted.append(entry.relative_to(root).as_posix())

    return sorted(set(evicted))


def format_icloud_eviction_report(evicted: list[str], repo_root: Path) -> str:
    """Return actionable ``brctl download`` hydration guidance for evicted files."""
    root = Path(repo_root).resolve()
    top_dirs = sorted({rel.split("/", 1)[0] for rel in evicted})
    lines = [
        f"local_ci iCloud preflight FAILED: {len(evicted)} evicted file(s) (SF_DATALESS / st_blocks == 0):"
    ]
    for rel in evicted[:15]:
        lines.append(f"  - {rel}")
    if len(evicted) > 15:
        lines.append(f"  ... and {len(evicted) - 15} more")
    lines.append("Hydrate before running local_ci:")
    for d in top_dirs:
        target = root / (".git/objects/pack" if d == ".git" else d)
        lines.append(f'  brctl download "{target}"')
    return "\n".join(lines)


def _load_affected_tests():
    mod_path = _TOOLS_DIR / "affected_tests.py"
    spec = importlib.util.spec_from_file_location("affected_tests", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_affected_tests = _load_affected_tests()

_BLAS_THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

_PYTEST_BASE_ENV: dict[str, str] = {
    "PUREMACRO_TIMING_SCALE": "3",
    "PUREMACRO_LLM_MODE": "cache",
    "PYTHONFAULTHANDLER": "1",
    "MPLBACKEND": "Agg",
    **_BLAS_THREAD_ENV,
}

_GIT_ENV_STRIP = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


@dataclass
class StepSpec:
    """Planned local CI step."""

    name: str
    description: str
    command: list[str]
    env_overrides: dict[str, str] = field(default_factory=dict)
    interpreter: str | None = None
    interpreter_version: str | None = None
    skip_reason: str | None = None
    runner: Callable[[StepSpec, Path, Path], tuple[int, str]] | None = None


def _clean_git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in _GIT_ENV_STRIP:
        env.pop(key, None)
    return env


def _run_git(
    repo_root: Path,
    args: list[str],
    *,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-c", "core.quotepath=false", *args],
            cwd=str(repo_root),
            env=_clean_git_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return subprocess.CompletedProcess(["git", *args], 1, stdout="", stderr="git timed out or unavailable")


def _read_git_head_fallback(repo_root: Path) -> tuple[str, str]:
    """Read `(branch, sha)` directly from `.git/HEAD` without spawning `git`."""
    dot_git = repo_root / ".git"
    if dot_git.is_file():
        txt = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        if txt.startswith("gitdir:"):
            rel = txt.split(":", 1)[1].strip()
            dot_git = (repo_root / rel).resolve()
    head_file = dot_git / "HEAD"
    if not head_file.is_file():
        return "unknown", "unknown"
    head_txt = head_file.read_text(encoding="utf-8", errors="replace").strip()
    if head_txt.startswith("ref:"):
        ref = head_txt.split(":", 1)[1].strip()
        branch = ref.removeprefix("refs/heads/")
        ref_path = dot_git / ref
        if ref_path.is_file():
            return branch, ref_path.read_text(encoding="utf-8", errors="replace").strip()
        common_dir_file = dot_git / "commondir"
        if common_dir_file.is_file():
            common_dir = (dot_git / common_dir_file.read_text(encoding="utf-8").strip()).resolve()
            common_ref = common_dir / ref
            if common_ref.is_file():
                return branch, common_ref.read_text(encoding="utf-8", errors="replace").strip()
        return branch, "unknown"
    return "HEAD", head_txt or "unknown"


def _git_common_root(repo_root: Path) -> Path | None:
    """Return the main checkout root when running inside a git worktree."""
    dot_git = repo_root / ".git"
    if dot_git.is_file():
        txt = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        if txt.startswith("gitdir:"):
            gitdir = Path(txt.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
            commondir_file = gitdir / "commondir"
            if commondir_file.is_file():
                common = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
                return common.parent if common.name == ".git" else common
    res = _run_git(repo_root, ["rev-parse", "--git-common-dir"])
    if res.returncode != 0 or not res.stdout.strip():
        return None
    common = Path(res.stdout.strip())
    if not common.is_absolute():
        common = (repo_root / common).resolve()
    else:
        common = common.resolve()
    return common.parent if common.name == ".git" else common


def _venv_python(root: Path, venv_name: str) -> Path | None:
    for rel in ("bin/python", "Scripts/python.exe"):
        cand = root / venv_name / rel
        if cand.is_file():
            return cand
    return None


def _find_venv_python(repo_root: Path, venv_name: str) -> str | None:
    roots = [repo_root]
    common = _git_common_root(repo_root)
    if common is not None and common != repo_root:
        roots.append(common)
    for root in roots:
        found = _venv_python(root, venv_name)
        if found is not None:
            return str(found)
    return None


def resolve_primary_python(repo_root: Path, explicit: str | None) -> str:
    """Resolve the primary Python interpreter from ``--python``, ``.venv311``, or ``sys.executable``."""
    if explicit is not None:
        cand = Path(explicit)
        if not cand.exists():
            raise ValueError(f"--python interpreter does not exist: {explicit}")
        return str(cand)
    venv311 = _find_venv_python(repo_root, ".venv311")
    if venv311 is not None:
        return venv311
    return sys.executable


def _probe_python_version(python_exe: str) -> str | None:
    try:
        res = subprocess.run(
            [python_exe, "-c", "import platform; print(platform.python_version())"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    ver = res.stdout.strip()
    return ver or None


def _has_module(python_exe: str, module: str) -> bool:
    """Return True if ``module`` is an importable non-namespace module in ``python_exe``."""
    probe_code = (
        "import importlib.util, sys; "
        "spec = importlib.util.find_spec(sys.argv[1]); "
        "ok = spec is not None and bool(getattr(spec, 'has_location', False)); "
        "sys.exit(0 if ok else 1)"
    )
    try:
        res = subprocess.run(
            [python_exe, "-c", probe_code, module],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _build_env(repo_root: Path, overrides: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    repo_resolved = repo_root.resolve()
    repo_str = str(repo_resolved)
    existing_pp = env.get("PYTHONPATH", "")
    parts: list[str] = []
    for p in existing_pp.split(os.pathsep):
        if not p:
            continue
        try:
            if Path(p).resolve() == repo_resolved:
                continue
        except OSError:
            pass
        parts.append(p)
    env["PYTHONPATH"] = os.pathsep.join([repo_str, *parts])
    env.update(overrides)
    return env


def _git_metadata(repo_root: Path) -> dict[str, object]:
    fb_branch, fb_sha = _read_git_head_fallback(repo_root)
    if scan_icloud_evicted_files(repo_root, check_git_packs=True):
        return {"sha": fb_sha, "branch": fb_branch, "dirty": False}
    sha_res = _run_git(repo_root, ["rev-parse", "HEAD"])
    branch_res = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])
    status_res = _run_git(repo_root, ["status", "--porcelain"])
    return {
        "sha": sha_res.stdout.strip() if sha_res.returncode == 0 else fb_sha,
        "branch": branch_res.stdout.strip() if branch_res.returncode == 0 else fb_branch,
        "dirty": bool(status_res.stdout.strip()) if status_res.returncode == 0 else False,
    }


def _pytest_command(
    python_exe: str,
    *,
    workers: int | str,
    has_xdist: bool,
    extra_args: list[str],
) -> list[str]:
    cmd = [python_exe, "-m", "pytest"]
    if has_xdist:
        if workers == "auto" or workers == 0:
            cmd.extend(["-n", "auto", "--dist", "loadfile", "--no-loadscope-reorder"])
        elif isinstance(workers, int) and workers > 1:
            cmd.extend(["-n", str(workers), "--dist", "loadfile", "--no-loadscope-reorder"])
    cmd.extend(extra_args)
    return cmd


def _run_wheel_examples(spec: StepSpec, repo_root: Path, log_path: Path) -> tuple[int, str]:
    """Build a wheel in a temporary directory and exercise ``check_installed_examples.py``."""
    py = spec.interpreter or sys.executable
    env = _build_env(repo_root, spec.env_overrides)
    chunks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="puremacro-local-ci-wheel-") as tmp_dir:
        build_cmd = [py, "-m", "build", "--wheel", "-o", tmp_dir]
        chunks.append(f"$ {' '.join(build_cmd)}\n")
        build_res = subprocess.run(
            build_cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        chunks.append(build_res.stdout)
        if build_res.stderr:
            chunks.append(build_res.stderr)
        if build_res.returncode != 0:
            log_path.write_text("\n".join(chunks), encoding="utf-8")
            return build_res.returncode, "\n".join(chunks)

        wheels = sorted(Path(tmp_dir).glob("puremacro-*.whl"))
        if not wheels:
            msg = f"wheel build succeeded but no puremacro-*.whl found in {tmp_dir}"
            chunks.append(msg)
            log_path.write_text("\n".join(chunks), encoding="utf-8")
            return 1, "\n".join(chunks)

        built_wheel = wheels[-1]
        hygiene_errors: list[str] = []
        wheel_bytes = built_wheel.stat().st_size
        if wheel_bytes >= _WHEEL_MAX_BYTES:
            hygiene_errors.append(
                f"wheel size {wheel_bytes / 1e6:.2f} MB >= {_WHEEL_MAX_BYTES / 1e6:.2f} MB budget"
            )
        with zipfile.ZipFile(built_wheel) as zf:
            names = zf.namelist()
        test_entries = [n for n in names if Path(n).name.startswith("test_") and n.endswith(".py")]
        png_entries = [n for n in names if n.lower().endswith(".png")]
        if test_entries:
            hygiene_errors.append(f"wheel ships {len(test_entries)} test_*.py file(s): {test_entries[:5]}")
        if png_entries:
            hygiene_errors.append(f"wheel ships {len(png_entries)} .png file(s): {png_entries[:5]}")
        if hygiene_errors:
            chunks.append("\nwheel hygiene FAIL:\n  " + "\n  ".join(hygiene_errors))
            text = "\n".join(chunks)
            log_path.write_text(text, encoding="utf-8")
            return 1, text
        chunks.append(
            f"\nwheel hygiene PASS: {wheel_bytes / 1e6:.2f} MB, 0 test_*.py, 0 .png ({len(names)} entries)\n"
        )

        guard_script = repo_root / "tools" / "research_guard.py"
        if guard_script.is_file():
            guard_cmd = [py, str(guard_script), str(built_wheel)]
            chunks.append(f"\n$ {' '.join(guard_cmd)}\n")
            guard_res = subprocess.run(
                guard_cmd,
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            chunks.append(guard_res.stdout)
            if guard_res.stderr:
                chunks.append(guard_res.stderr)
            if guard_res.returncode != 0:
                text = "\n".join(chunks)
                log_path.write_text(text, encoding="utf-8")
                return guard_res.returncode, text

        smoke_cmd = [py, str(repo_root / "tools" / "check_installed_examples.py"), str(built_wheel)]
        chunks.append(f"\n$ {' '.join(smoke_cmd)}\n")
        smoke_res = subprocess.run(
            smoke_cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        chunks.append(smoke_res.stdout)
        if smoke_res.stderr:
            chunks.append(smoke_res.stderr)
        text = "\n".join(chunks)
        log_path.write_text(text, encoding="utf-8")
        return smoke_res.returncode, text


def _plan_quick(
    repo_root: Path,
    *,
    primary_py: str,
    primary_ver: str | None,
    workers: int,
    base: str,
    base_explicit: bool,
) -> list[StepSpec]:
    sel = _affected_tests.select_affected_tests(
        repo_root,
        base=base,
        base_explicit=base_explicit,
    )
    paths = list(sel.selected_tests)
    pub_api = "tests/test_public_api.py"
    if (repo_root / pub_api).is_file() and pub_api not in paths:
        paths.append(pub_api)
        paths.sort()

    if not paths:
        return [
            StepSpec(
                name="pytest_quick",
                description="Affected tests + public API freeze",
                command=[],
                interpreter=primary_py,
                interpreter_version=primary_ver,
                skip_reason="no affected test paths found",
            )
        ]

    if not _has_module(primary_py, "pytest"):
        return [
            StepSpec(
                name="pytest_quick",
                description="Affected tests + public API freeze",
                command=[primary_py, "-m", "pytest", *paths],
                env_overrides=_PYTEST_BASE_ENV,
                interpreter=primary_py,
                interpreter_version=primary_ver,
                skip_reason=f"pytest is not installed in {primary_py}",
            )
        ]

    has_xdist = _has_module(primary_py, "xdist")
    cmd = _pytest_command(
        primary_py,
        workers=workers,
        has_xdist=has_xdist,
        extra_args=paths,
    )
    return [
        StepSpec(
            name="pytest_quick",
            description=f"Affected tests ({len(paths)} file(s)) + public API freeze",
            command=cmd,
            env_overrides=_PYTEST_BASE_ENV,
            interpreter=primary_py,
            interpreter_version=primary_ver,
        )
    ]


def _plan_track(
    repo_root: Path,
    *,
    primary_py: str,
    primary_ver: str | None,
    workers: int,
    paths: list[str],
) -> list[StepSpec]:
    cleaned = [p for p in paths if p]
    if not cleaned:
        raise ValueError("track profile requires at least one path via --paths")
    for item in cleaned:
        file_part = item.split("::", 1)[0]
        target = Path(file_part)
        if not target.is_absolute():
            target = repo_root / file_part
        if not target.exists():
            raise ValueError(f"track test path does not exist: {item}")

    if not _has_module(primary_py, "pytest"):
        return [
            StepSpec(
                name="pytest_track",
                description=f"Focused track tests ({len(cleaned)} path(s))",
                command=[primary_py, "-m", "pytest", *cleaned],
                env_overrides=_PYTEST_BASE_ENV,
                interpreter=primary_py,
                interpreter_version=primary_ver,
                skip_reason=f"pytest is not installed in {primary_py}",
            )
        ]

    has_xdist = _has_module(primary_py, "xdist")
    cmd = _pytest_command(
        primary_py,
        workers=workers,
        has_xdist=has_xdist,
        extra_args=cleaned,
    )
    return [
        StepSpec(
            name="pytest_track",
            description=f"Focused track tests ({len(cleaned)} path(s))",
            command=cmd,
            env_overrides=_PYTEST_BASE_ENV,
            interpreter=primary_py,
            interpreter_version=primary_ver,
        )
    ]


def _plan_full(
    repo_root: Path,
    *,
    primary_py: str,
    primary_ver: str | None,
    workers: int,
    single_python: bool,
    opt_in: bool,
) -> list[StepSpec]:
    steps: list[StepSpec] = []

    # 1. Primary pytest leg (Python 3.11 or --python)
    has_pytest_primary = _has_module(primary_py, "pytest")
    has_xdist_primary = has_pytest_primary and _has_module(primary_py, "xdist")
    cmd_primary = _pytest_command(
        primary_py,
        workers=workers,
        has_xdist=has_xdist_primary,
        extra_args=[],
    )
    steps.append(
        StepSpec(
            name="pytest_primary",
            description="Full pytest suite on primary interpreter",
            command=cmd_primary,
            env_overrides=_PYTEST_BASE_ENV,
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=None if has_pytest_primary else f"pytest is not installed in {primary_py}",
        )
    )

    # 2. Python 3.14 pytest leg (.venv) unless --single-python
    py314 = _find_venv_python(repo_root, ".venv")
    py314_ver = _probe_python_version(py314) if py314 else None
    if single_python:
        steps.append(
            StepSpec(
                name="pytest_py314",
                description="Full pytest suite on .venv (Python 3.14)",
                command=[py314 or "python3.14", "-m", "pytest"],
                env_overrides=_PYTEST_BASE_ENV,
                interpreter=py314,
                interpreter_version=py314_ver,
                skip_reason="skipped by --single-python",
            )
        )
    elif py314 is None:
        steps.append(
            StepSpec(
                name="pytest_py314",
                description="Full pytest suite on .venv (Python 3.14)",
                command=["python3.14", "-m", "pytest"],
                env_overrides=_PYTEST_BASE_ENV,
                interpreter=None,
                interpreter_version=None,
                skip_reason="Python 3.14 venv (.venv) not found",
            )
        )
    else:
        has_pytest_314 = _has_module(py314, "pytest")
        has_xdist_314 = has_pytest_314 and _has_module(py314, "xdist")
        steps.append(
            StepSpec(
                name="pytest_py314",
                description="Full pytest suite on .venv (Python 3.14)",
                command=_pytest_command(
                    py314,
                    workers=workers,
                    has_xdist=has_xdist_314,
                    extra_args=[],
                ),
                env_overrides=_PYTEST_BASE_ENV,
                interpreter=py314,
                interpreter_version=py314_ver,
                skip_reason=None if has_pytest_314 else f"pytest is not installed in {py314}",
            )
        )

    # 3. mypy native and win32
    has_mypy = _has_module(primary_py, "mypy")
    mypy_skip = None if has_mypy else f"mypy is not installed in {primary_py}"
    steps.append(
        StepSpec(
            name="mypy_native",
            description="Static type check (mypy native)",
            command=[primary_py, "-m", "mypy", "puremacro", "--ignore-missing-imports"],
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=mypy_skip,
        )
    )
    steps.append(
        StepSpec(
            name="mypy_win32",
            description="Static type check (mypy --platform win32 --no-incremental)",
            command=[
                primary_py,
                "-m",
                "mypy",
                "puremacro",
                "--ignore-missing-imports",
                "--platform",
                "win32",
                "--no-incremental",
            ],
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=mypy_skip,
        )
    )

    # 4. release_check --no-tests
    rc_script = repo_root / "tools" / "release_check.py"
    steps.append(
        StepSpec(
            name="release_check",
            description="Pre-tag fast gates (tools/release_check.py --no-tests)",
            command=[primary_py, str(rc_script), "--no-tests"],
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=None if rc_script.is_file() else "tools/release_check.py not found",
        )
    )

    # 5. mkdocs build --strict
    site_dir = str(Path(tempfile.gettempdir()) / "pm-site")
    mkdocs_cfg = repo_root / "mkdocs.yml"
    mkdocs_cmd: list[str]
    mkdocs_skip: str | None = None
    if not mkdocs_cfg.is_file():
        mkdocs_cmd = ["mkdocs", "build", "--strict", "--site-dir", site_dir]
        mkdocs_skip = "mkdocs.yml not found"
    elif _has_module(primary_py, "mkdocs"):
        mkdocs_cmd = [primary_py, "-m", "mkdocs", "build", "--strict", "--site-dir", site_dir]
    else:
        mkdocs_bin = shutil.which("mkdocs")
        if mkdocs_bin is not None:
            mkdocs_cmd = [mkdocs_bin, "build", "--strict", "--site-dir", site_dir]
        else:
            mkdocs_cmd = ["mkdocs", "build", "--strict", "--site-dir", site_dir]
            mkdocs_skip = "mkdocs is not installed"

    steps.append(
        StepSpec(
            name="mkdocs_build",
            description="Strict MkDocs build check",
            command=mkdocs_cmd,
            interpreter=primary_py if mkdocs_cmd[0] == primary_py else None,
            interpreter_version=primary_ver if mkdocs_cmd[0] == primary_py else None,
            skip_reason=mkdocs_skip,
        )
    )

    # 6. Wheel build + check_installed_examples.py
    examples_script = repo_root / "tools" / "check_installed_examples.py"
    has_build = _has_module(primary_py, "build.__main__")
    wheel_skip: str | None = None
    if not has_build:
        wheel_skip = f"python 'build' module is not installed in {primary_py}"
    elif not examples_script.is_file():
        wheel_skip = "tools/check_installed_examples.py not found"
    steps.append(
        StepSpec(
            name="wheel_examples",
            description="Build wheel in temp dir and run check_installed_examples.py",
            command=[
                primary_py,
                "-m",
                "build",
                "--wheel",
                "&&",
                primary_py,
                str(examples_script),
                "<wheel>",
            ],
            env_overrides={"MPLBACKEND": "Agg", "PUREMACRO_LLM_MODE": "off"},
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=wheel_skip,
            runner=_run_wheel_examples,
        )
    )

    # 7. Optional --opt-in marker suite
    opt_in_cmd = _pytest_command(
        primary_py,
        workers=workers,
        has_xdist=has_xdist_primary,
        extra_args=["-m", "slow or reference or replication"],
    )
    opt_in_skip: str | None = None
    if not opt_in:
        opt_in_skip = "--opt-in not passed"
    elif not has_pytest_primary:
        opt_in_skip = f"pytest is not installed in {primary_py}"
    steps.append(
        StepSpec(
            name="pytest_opt_in",
            description='Opt-in pytest suite (-m "slow or reference or replication")',
            command=opt_in_cmd,
            env_overrides=_PYTEST_BASE_ENV,
            interpreter=primary_py,
            interpreter_version=primary_ver,
            skip_reason=opt_in_skip,
        )
    )

    return steps


def _allocate_report_dir(repo_root: Path, explicit_dir: Path | None, utc_now: datetime) -> Path:
    if explicit_dir is not None:
        out = Path(explicit_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        return out
    base = repo_root / "reviews" / "local-ci"
    stamp = utc_now.strftime("%Y%m%dT%H%M%SZ")
    cand = base / stamp
    suffix = 1
    while cand.exists():
        cand = base / f"{stamp}-{suffix}"
        suffix += 1
    cand.mkdir(parents=True, exist_ok=True)
    return cand


def _render_markdown(report: dict[str, object]) -> str:
    git_info = report["git"]
    assert isinstance(git_info, dict)
    summary = report["summary"]
    assert isinstance(summary, dict)
    lines = [
        f"# Local CI Report ({report['profile']})",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Repository:** `{report['repo_root']}`",
        f"- **Git:** `{git_info['branch']}` @ `{git_info['sha']}` (dirty={git_info['dirty']})",
        f"- **Report-only:** `{report['report_only']}`",
        f"- **Overall:** `{'PASS' if report['passed'] else 'FAIL'}` ({report['total_duration_s']}s)",
        f"- **Counts:** passed={summary['passed']}, failed={summary['failed']}, skipped={summary['skipped']}, planned={summary['planned']}",
        "",
        "| Step | Status | Duration (s) | Interpreter | Notes / Log |",
        "|---|---|---:|---|---|",
    ]
    steps = report["steps"]
    assert isinstance(steps, list)
    for st in steps:
        assert isinstance(st, dict)
        interp = st.get("interpreter_version") or "-"
        note = st.get("skip_reason") or st.get("log_file") or "-"
        lines.append(
            f"| `{st['name']}` | `{st['status']}` | {st['duration_s']:.2f} | `{interp}` | `{note}` |"
        )
    lines.append("")
    return "\n".join(lines)


def execute_plan(
    *,
    profile: str,
    repo_root: Path,
    steps: list[StepSpec],
    interpreters: dict[str, dict[str, str | None]],
    report_only: bool,
    report_dir: Path | None = None,
) -> tuple[dict[str, object], Path, int]:
    """Execute (or dry-run) ``steps`` and persist JSON/Markdown reports and logs."""
    utc_now = datetime.now(timezone.utc)
    out_dir = _allocate_report_dir(repo_root, report_dir, utc_now)
    git_info = _git_metadata(repo_root)

    step_records: list[dict[str, object]] = []
    t_total_start = time.monotonic()

    for spec in steps:
        if spec.skip_reason is not None:
            step_records.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "command": spec.command,
                    "cwd": str(repo_root),
                    "interpreter": spec.interpreter,
                    "interpreter_version": spec.interpreter_version,
                    "status": "skipped",
                    "returncode": None,
                    "duration_s": 0.0,
                    "skip_reason": spec.skip_reason,
                    "log_file": None,
                }
            )
            if not report_only:
                print(f"[SKIP] {spec.name}: {spec.skip_reason}", flush=True)
            continue

        if report_only:
            step_records.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "command": spec.command,
                    "cwd": str(repo_root),
                    "interpreter": spec.interpreter,
                    "interpreter_version": spec.interpreter_version,
                    "status": "planned",
                    "returncode": None,
                    "duration_s": 0.0,
                    "skip_reason": None,
                    "log_file": None,
                }
            )
            continue

        log_name = f"{spec.name}.log"
        log_path = out_dir / log_name
        print(f"[RUN]  {spec.name}: {' '.join(spec.command)}", flush=True)
        t0 = time.monotonic()
        if spec.runner is not None:
            rc, _ = spec.runner(spec, repo_root, log_path)
        else:
            env = _build_env(repo_root, spec.env_overrides)
            proc = subprocess.run(
                spec.command,
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            rc = proc.returncode
            header = f"$ {' '.join(spec.command)}\n(cwd={repo_root})\n\n"
            body = proc.stdout + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else "")
            log_path.write_text(header + body, encoding="utf-8")

        dt = round(time.monotonic() - t0, 3)
        status = "passed" if rc == 0 else "failed"
        print(f"[{status.upper():4s}] {spec.name} ({dt:.2f}s) -> {log_path}", flush=True)
        step_records.append(
            {
                "name": spec.name,
                "description": spec.description,
                "command": spec.command,
                "cwd": str(repo_root),
                "interpreter": spec.interpreter,
                "interpreter_version": spec.interpreter_version,
                "status": status,
                "returncode": rc,
                "duration_s": dt,
                "skip_reason": None,
                "log_file": log_name,
            }
        )

    total_dt = round(time.monotonic() - t_total_start, 3)
    counts = {"passed": 0, "failed": 0, "skipped": 0, "planned": 0}
    for rec in step_records:
        st = str(rec["status"])
        counts[st] = counts.get(st, 0) + 1

    overall_passed = counts["failed"] == 0
    report: dict[str, object] = {
        "schema_version": 1,
        "profile": profile,
        "repo_root": str(repo_root),
        "timestamp_utc": utc_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "report_only": report_only,
        "git": git_info,
        "interpreters": interpreters,
        "total_duration_s": total_dt,
        "passed": overall_passed,
        "summary": counts,
        "report_dir": str(out_dir),
        "steps": step_records,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(_render_markdown(report), encoding="utf-8")

    exit_code = 0 if overall_passed else 1
    return report, out_dir, exit_code


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--python",
        default=None,
        help="Primary Python interpreter (default: .venv311/bin/python or sys.executable).",
    )
    common.add_argument(
        "--workers",
        type=int,
        default=0,
        help="pytest-xdist worker count when xdist is available (0 = -n auto, default: 0).",
    )
    common.add_argument(
        "--check-git-packs",
        action="store_true",
        help="Also scan .git/objects/pack/ for iCloud-evicted packfiles before running.",
    )
    common.add_argument(
        "--report-only",
        action="store_true",
        help="Dry run: plan steps, write report.json/report.md, and print JSON plan.",
    )
    common.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository root to test (default: git toplevel of cwd or script repo).",
    )
    common.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Override report directory (default: <repo>/reviews/local-ci/<UTC ts>).",
    )

    parser = argparse.ArgumentParser(
        prog="local_ci",
        description="Run local CI qualification profiles for puremacro.",
    )
    sub = parser.add_subparsers(dest="profile", required=True)

    p_quick = sub.add_parser(
        "quick",
        parents=[common],
        help="Run affected tests from tools/affected_tests.py + tests/test_public_api.py.",
    )
    p_quick.add_argument(
        "--base",
        default="main",
        help="Base git ref for affected-test selection (default: main).",
    )

    p_track = sub.add_parser(
        "track",
        parents=[common],
        help="Run pytest on explicit --paths.",
    )
    p_track.add_argument(
        "--paths",
        nargs="+",
        required=True,
        help="Test file paths (or pytest nodeids) to execute.",
    )

    p_full = sub.add_parser(
        "full",
        parents=[common],
        help="Run full CI matrix (pytest 3.11/3.14, mypy, release_check, mkdocs, wheel smoke).",
    )
    p_full.add_argument(
        "--single-python",
        action="store_true",
        help="Skip the secondary .venv (Python 3.14) pytest leg.",
    )
    p_full.add_argument(
        "--opt-in",
        action="store_true",
        help='Also run -m "slow or reference or replication".',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``tools/local_ci.py``."""
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    if args.workers < 0:
        print(f"local_ci error: --workers must be >= 0 (got {args.workers}; 0 = auto)", file=sys.stderr)
        return 2

    try:
        repo_root = _affected_tests.resolve_repo_root(args.repo)
        primary_py = resolve_primary_python(repo_root, args.python)
    except (ValueError, RuntimeError) as exc:
        print(f"local_ci error: {exc}", file=sys.stderr)
        return 2

    evicted = scan_icloud_evicted_files(repo_root, check_git_packs=args.check_git_packs)
    if evicted:
        print(format_icloud_eviction_report(evicted, repo_root), file=sys.stderr)
        return 1

    primary_ver = _probe_python_version(primary_py)
    py314 = _find_venv_python(repo_root, ".venv")
    py314_ver = _probe_python_version(py314) if py314 else None

    interpreters: dict[str, dict[str, str | None]] = {
        "primary": {"path": primary_py, "version": primary_ver},
        "py314": {"path": py314, "version": py314_ver},
    }

    try:
        if args.profile == "quick":
            base_explicit = any(a == "--base" or a.startswith("--base=") for a in raw_argv)
            steps = _plan_quick(
                repo_root,
                primary_py=primary_py,
                primary_ver=primary_ver,
                workers=args.workers,
                base=args.base,
                base_explicit=base_explicit,
            )
        elif args.profile == "track":
            steps = _plan_track(
                repo_root,
                primary_py=primary_py,
                primary_ver=primary_ver,
                workers=args.workers,
                paths=args.paths,
            )
        elif args.profile == "full":
            steps = _plan_full(
                repo_root,
                primary_py=primary_py,
                primary_ver=primary_ver,
                workers=args.workers,
                single_python=args.single_python,
                opt_in=args.opt_in,
            )
        else:
            print(f"local_ci error: unknown profile {args.profile!r}", file=sys.stderr)
            return 2
    except (ValueError, RuntimeError) as exc:
        print(f"local_ci error: {exc}", file=sys.stderr)
        return 2

    report, out_dir, exit_code = execute_plan(
        profile=args.profile,
        repo_root=repo_root,
        steps=steps,
        interpreters=interpreters,
        report_only=args.report_only,
        report_dir=args.report_dir,
    )

    if args.report_only:
        print(json.dumps(report, indent=2))
    else:
        summary = report["summary"]
        assert isinstance(summary, dict)
        print(
            f"local_ci ({args.profile}): {'PASS' if exit_code == 0 else 'FAIL'} "
            f"[passed={summary['passed']} failed={summary['failed']} skipped={summary['skipped']}] "
            f"-> {out_dir / 'report.md'}"
        )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
