"""AST-based affected-test selector for puremacro.

Builds an import graph of the ``puremacro/`` package (resolving absolute and
relative imports), collects changed files from git (branch diff against a base
ref plus unstaged, staged, and untracked files), computes the reverse-dependency
closure, and selects test files under ``tests/`` and ``puremacro/tests/`` whose
imports touch that closure.

Standard library only so it can run in any Python >= 3.11 environment.
"""
from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ALWAYS_INCLUDED_TESTS: tuple[str, ...] = (
    "tests/test_public_api.py",
    "tests/test_bilingual_docs.py",
)
DOCS_CODE_BLOCKS_TEST = "tests/test_docs_code_blocks.py"

_GIT_ENV_STRIP = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


@dataclasses.dataclass(frozen=True)
class ImportGraph:
    """Static module dependency graph for a Python package.

    Attributes
    ----------
    package : str
        Top-level package name (default ``"puremacro"``).
    module_to_file : dict[str, str]
        Mapping from dotted module name to repo-relative POSIX file path.
    file_to_module : dict[str, str]
        Mapping from repo-relative POSIX file path to dotted module name.
    forward_deps : dict[str, set[str]]
        Mapping from module name to modules it imports directly.
    reverse_deps : dict[str, set[str]]
        Mapping from module name to modules that import it directly.
    """

    package: str
    module_to_file: dict[str, str]
    file_to_module: dict[str, str]
    forward_deps: dict[str, set[str]]
    reverse_deps: dict[str, set[str]]


@dataclasses.dataclass(frozen=True)
class AffectedTestsResult:
    """Selection summary returned by :func:`select_affected_tests`."""

    repo_root: str
    base: str
    changed_files: list[str]
    seed_modules: list[str]
    closure_modules: list[str]
    selected_tests: list[str]
    reasons: dict[str, list[str]]


def _clean_git_env() -> dict[str, str]:
    """Return environment without inherited ``GIT_*`` hook overrides."""
    env = os.environ.copy()
    for key in _GIT_ENV_STRIP:
        env.pop(key, None)
    return env


def _run_git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(repo_root),
        env=_clean_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    return _run_git(repo_root, ["rev-parse", "--verify", "--quiet", ref]).returncode == 0


def resolve_repo_root(repo: Path | str | None = None) -> Path:
    """Resolve the repository root from ``--repo``, cwd, or this script's path."""
    if repo is not None:
        root = Path(repo).resolve()
        if not root.is_dir():
            raise ValueError(f"repository directory does not exist: {root}")
        return root
    probe = _run_git(Path.cwd(), ["rev-parse", "--show-toplevel"])
    if probe.returncode == 0 and probe.stdout.strip():
        return Path(probe.stdout.strip()).resolve()
    return Path(__file__).resolve().parent.parent


def _path_to_module_info(rel_path: str, package: str) -> tuple[str, list[str]] | None:
    """Map ``package/.../*.py`` to ``(dotted_module, package_parts)``."""
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    if not parts or parts[0] != package or not norm.endswith(".py"):
        return None
    if "__pycache__" in parts:
        return None
    if parts[-1] == "__init__.py":
        pkg_parts = parts[:-1]
        return ".".join(pkg_parts), pkg_parts
    stem = parts[-1][:-3]
    pkg_parts = parts[:-1]
    mod_parts = [*pkg_parts, stem]
    return ".".join(mod_parts), pkg_parts


def _resolve_relative_base(
    pkg_parts: list[str], level: int, module: str | None
) -> str | None:
    """Resolve ``from ...module import ...`` inside ``pkg_parts``."""
    up = level - 1
    if up < 0 or up >= len(pkg_parts):
        return None
    base_parts = list(pkg_parts[: len(pkg_parts) - up])
    if module:
        base_parts.append(module)
    return ".".join(base_parts)


def _resolve_importlib_call(
    node: ast.Call,
    *,
    pkg_parts: list[str] | None,
    current_module: str | None,
    known_modules: set[str],
) -> set[str]:
    """Extract static module targets from ``importlib.import_module(...)`` calls."""
    targets: set[str] = set()
    func = node.func
    is_import_module = (
        (isinstance(func, ast.Attribute) and func.attr == "import_module")
        or (isinstance(func, ast.Name) and func.id == "import_module")
    )
    if not is_import_module or not node.args:
        return targets

    arg0 = node.args[0]
    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
        raw = arg0.value
        if raw.startswith(".") and pkg_parts is not None:
            dots = len(raw) - len(raw.lstrip("."))
            tail = raw[dots:] or None
            resolved = _resolve_relative_base(pkg_parts, dots, tail)
            if resolved and resolved in known_modules:
                targets.add(resolved)
        elif raw in known_modules:
            targets.add(raw)
    elif isinstance(arg0, ast.JoinedStr) and current_module is not None:
        # Pattern such as f"{__name__}.widgets" used by lazy __init__ loaders.
        values = arg0.values
        if (
            len(values) == 2
            and isinstance(values[0], ast.FormattedValue)
            and isinstance(values[0].value, ast.Name)
            and values[0].value.id == "__name__"
            and isinstance(values[1], ast.Constant)
            and isinstance(values[1].value, str)
            and values[1].value.startswith(".")
        ):
            candidate = f"{current_module}{values[1].value}"
            if candidate in known_modules:
                targets.add(candidate)
    return targets


def extract_imports(
    source: str,
    *,
    pkg_parts: list[str] | None,
    known_modules: set[str],
    package: str = "puremacro",
    current_module: str | None = None,
) -> set[str]:
    """Parse ``source`` and return imported modules present in ``known_modules``.

    Parameters
    ----------
    source : str
        Python source text.
    pkg_parts : list[str] or None
        Enclosing package segments for relative imports inside the package.
    known_modules : set[str]
        Dotted module names belonging to the package graph.
    package : str, default "puremacro"
        Top-level package prefix.
    current_module : str or None, optional
        Dotted name of the file being parsed (excluded from returned deps).

    Returns
    -------
    set[str]
        Sorted-compatible set of imported dotted module names.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    deps: set[str] = set()
    pkg_prefix = f"{package}."
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name in known_modules:
                    deps.add(name)
                elif name.startswith(pkg_prefix):
                    # Walk parent dotted names in case an attribute was imported.
                    parts = name.split(".")
                    while len(parts) > 1:
                        parts.pop()
                        parent = ".".join(parts)
                        if parent in known_modules:
                            deps.add(parent)
                            break
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module
            else:
                if pkg_parts is None:
                    continue
                base = _resolve_relative_base(pkg_parts, node.level, node.module)
            if not base:
                continue
            for alias in node.names:
                if alias.name == "*":
                    if base in known_modules:
                        deps.add(base)
                    continue
                sub = f"{base}.{alias.name}"
                if sub in known_modules:
                    deps.add(sub)
                elif base in known_modules:
                    deps.add(base)
        elif isinstance(node, ast.Call):
            deps.update(
                _resolve_importlib_call(
                    node,
                    pkg_parts=pkg_parts,
                    current_module=current_module,
                    known_modules=known_modules,
                )
            )

    if current_module is not None:
        deps.discard(current_module)
    return deps


def build_import_graph(repo_root: Path, package: str = "puremacro") -> ImportGraph:
    """Build the AST import graph for ``repo_root / package``.

    Parameters
    ----------
    repo_root : Path
        Repository root directory.
    package : str, default "puremacro"
        Top-level package directory name to index.

    Returns
    -------
    ImportGraph
        Populated forward and reverse dependency graph.
    """
    repo_root = Path(repo_root).resolve()
    pkg_dir = repo_root / package
    if not pkg_dir.is_dir():
        raise ValueError(f"package directory does not exist: {pkg_dir}")

    module_to_file: dict[str, str] = {}
    file_to_module: dict[str, str] = {}
    pkg_parts_by_mod: dict[str, list[str]] = {}

    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(repo_root).as_posix()
        info = _path_to_module_info(rel, package)
        if info is None:
            continue
        mod_name, pkg_parts = info
        module_to_file[mod_name] = rel
        file_to_module[rel] = mod_name
        pkg_parts_by_mod[mod_name] = pkg_parts

    known_modules = set(module_to_file.keys())
    forward_deps: dict[str, set[str]] = {m: set() for m in known_modules}
    reverse_deps: dict[str, set[str]] = {m: set() for m in known_modules}

    for mod_name, rel in sorted(module_to_file.items()):
        try:
            source = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        deps = extract_imports(
            source,
            pkg_parts=pkg_parts_by_mod[mod_name],
            known_modules=known_modules,
            package=package,
            current_module=mod_name,
        )
        forward_deps[mod_name] = deps
        for target in deps:
            reverse_deps[target].add(mod_name)

    return ImportGraph(
        package=package,
        module_to_file=module_to_file,
        file_to_module=file_to_module,
        forward_deps=forward_deps,
        reverse_deps=reverse_deps,
    )


def reverse_closure_paths(
    graph: ImportGraph, seeds: Iterable[str]
) -> dict[str, list[str]]:
    """Compute reverse-dependency closure with shortest provenance chains.

    Returns a mapping ``{affected_module: [seed, ..., affected_module]}``.
    """
    paths: dict[str, list[str]] = {}
    queue: collections.deque[str] = collections.deque()

    for seed in sorted(set(seeds)):
        if seed:
            paths[seed] = [seed]
            queue.append(seed)

    while queue:
        cur = queue.popleft()
        for dep in sorted(graph.reverse_deps.get(cur, ())):
            if dep not in paths:
                paths[dep] = [*paths[cur], dep]
                queue.append(dep)

    return paths


def reverse_closure(graph: ImportGraph, seeds: Iterable[str]) -> set[str]:
    """Return the set of modules reachable via reverse imports from ``seeds``."""
    return set(reverse_closure_paths(graph, seeds).keys())


def _parse_nul_paths(raw: str) -> list[str]:
    return [p.replace("\\", "/") for p in raw.split("\0") if p]


def changed_files(
    repo_root: Path, base: str = "main", *, base_explicit: bool = False
) -> list[str]:
    """Return sorted repo-relative paths changed vs ``base`` plus working-tree edits.

    Combines:
    - ``git diff --name-only <base>...HEAD``
    - ``git diff --name-only``
    - ``git diff --cached --name-only``
    - ``git ls-files --others --exclude-standard``
    """
    repo_root = Path(repo_root).resolve()
    inside = _run_git(repo_root, ["rev-parse", "--is-inside-work-tree"])
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        raise ValueError(f"{repo_root} is not a git repository")

    changed: set[str] = set()
    has_head = _git_ref_exists(repo_root, "HEAD")
    if has_head:
        resolved_base: str | None = None
        if _git_ref_exists(repo_root, base):
            resolved_base = base
        elif base_explicit:
            raise ValueError(f"git base ref {base!r} not found in {repo_root}")
        elif base == "main" and _git_ref_exists(repo_root, "origin/main"):
            resolved_base = "origin/main"

        if resolved_base is not None:
            diff_branch = _run_git(
                repo_root, ["diff", "-z", "--name-only", f"{resolved_base}...HEAD"]
            )
            if diff_branch.returncode != 0:
                raise RuntimeError(
                    f"git diff {resolved_base}...HEAD failed: {diff_branch.stderr.strip()}"
                )
            changed.update(_parse_nul_paths(diff_branch.stdout))

    for git_args in (
        ["diff", "-z", "--name-only"],
        ["diff", "-z", "--cached", "--name-only"],
        ["ls-files", "-z", "--others", "--exclude-standard"],
    ):
        proc = _run_git(repo_root, git_args)
        if proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(git_args)} failed: {proc.stderr.strip()}"
            )
        changed.update(_parse_nul_paths(proc.stdout))

    return sorted(changed)


def _discover_test_files(repo_root: Path, package: str = "puremacro") -> list[str]:
    """Return sorted repo-relative test file paths under ``tests/`` and ``<pkg>/tests/``."""
    found: set[str] = set()
    for base in (repo_root / "tests", repo_root / package / "tests"):
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            name = path.name
            if name.startswith("test_") or name.endswith("_test.py"):
                found.add(path.relative_to(repo_root).as_posix())
    return sorted(found)


def _is_test_file_path(rel_path: str, package: str = "puremacro") -> bool:
    norm = rel_path.replace("\\", "/")
    name = norm.rsplit("/", 1)[-1]
    if not (name.startswith("test_") or name.endswith("_test.py")):
        return False
    return norm.startswith("tests/") or norm.startswith(f"{package}/tests/")


def select_affected_tests(
    repo_root: Path,
    *,
    base: str = "main",
    base_explicit: bool = False,
    package: str = "puremacro",
) -> AffectedTestsResult:
    """Determine affected test files from git changes and the package import graph.

    Parameters
    ----------
    repo_root : Path
        Repository root containing ``<package>/`` and ``tests/``.
    base : str, default "main"
        Git base ref for ``<base>...HEAD``.
    base_explicit : bool, default False
        If True, fail when ``base`` does not exist in git.
    package : str, default "puremacro"
        Package directory to build the AST import graph from.

    Returns
    -------
    AffectedTestsResult
        Selected test paths and per-test selection reasons.
    """
    repo_root = Path(repo_root).resolve()
    graph = build_import_graph(repo_root, package=package)
    changed = changed_files(repo_root, base=base, base_explicit=base_explicit)

    seeds: list[str] = []
    for rel in changed:
        info = _path_to_module_info(rel, package)
        if info is not None:
            seeds.append(info[0])

    closure_paths = reverse_closure_paths(graph, seeds)
    closure_set = set(closure_paths.keys())

    changed_tools_modules: set[str] = set()
    for rel in changed:
        if rel.startswith("tools/") and rel.endswith(".py"):
            stem = Path(rel).stem
            if stem != "__init__":
                changed_tools_modules.add(f"tools.{stem}")

    known_with_tools = set(graph.module_to_file.keys()) | changed_tools_modules
    candidate_tests = _discover_test_files(repo_root, package=package)
    reasons: dict[str, list[str]] = {}

    def add_reason(test_rel: str, msg: str) -> None:
        if (repo_root / test_rel).is_file():
            reasons.setdefault(test_rel, [])
            if msg not in reasons[test_rel]:
                reasons[test_rel].append(msg)

    for always in ALWAYS_INCLUDED_TESTS:
        add_reason(always, "always included")

    if any(p.startswith("docs/") for p in changed):
        add_reason(DOCS_CODE_BLOCKS_TEST, "docs/ changed")

    for rel in changed:
        if _is_test_file_path(rel, package=package):
            add_reason(rel, "test file changed")

    for test_rel in candidate_tests:
        info = _path_to_module_info(test_rel, package)
        pkg_parts = info[1] if info is not None else None
        cur_mod = info[0] if info is not None else None
        try:
            src = (repo_root / test_rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        imported = extract_imports(
            src,
            pkg_parts=pkg_parts,
            known_modules=known_with_tools,
            package=package,
            current_module=cur_mod,
        )
        for mod in sorted(imported & closure_set):
            chain = " -> ".join(closure_paths[mod])
            add_reason(test_rel, f"imports {mod} (closure: {chain})")
        for tmod in sorted(imported & changed_tools_modules):
            add_reason(test_rel, f"imports changed tool {tmod}")

    selected = sorted(reasons.keys())
    return AffectedTestsResult(
        repo_root=str(repo_root),
        base=base,
        changed_files=changed,
        seed_modules=sorted(set(seeds)),
        closure_modules=sorted(closure_set),
        selected_tests=selected,
        reasons=reasons,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``tools/affected_tests.py``."""
    parser = argparse.ArgumentParser(
        prog="affected_tests",
        description="Select puremacro tests affected by current git changes.",
    )
    parser.add_argument(
        "--base",
        default="main",
        help="Base git ref for <base>...HEAD diff (default: main).",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository root (default: git toplevel of cwd or script repo).",
    )
    parser.add_argument(
        "--print",
        dest="print_paths",
        action="store_true",
        help="Print selected test file paths, one per line.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Explain changed files, closure modules, and why each test was selected.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit selection details as JSON.",
    )
    args = parser.parse_args(argv)

    raw_argv = sys.argv[1:] if argv is None else argv
    base_explicit = any(a == "--base" or a.startswith("--base=") for a in raw_argv)
    try:
        repo_root = resolve_repo_root(args.repo)
        res = select_affected_tests(
            repo_root,
            base=args.base,
            base_explicit=base_explicit,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"affected_tests error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(dataclasses.asdict(res), indent=2))
        return 0

    if args.explain:
        print(f"Repository: {res.repo_root}")
        print(f"Base ref:   {res.base}")
        print(f"Changed files ({len(res.changed_files)}):")
        for f in res.changed_files:
            print(f"  {f}")
        print(f"Reverse-dependency closure ({len(res.closure_modules)}):")
        for m in res.closure_modules:
            print(f"  {m}")
        print(f"Selected tests ({len(res.selected_tests)}):")
        for t in res.selected_tests:
            why = "; ".join(res.reasons.get(t, ()))
            print(f"  {t}  [{why}]")
        if args.print_paths:
            print("---")
            for t in res.selected_tests:
                print(t)
        return 0

    # Default (and --print): print selected test paths one per line.
    for t in res.selected_tests:
        print(t)
    return 0


if __name__ == "__main__":
    # Bash mapfile -t removes LF only. Native Windows CRLF leaves a carriage
    # return in every path passed to pytest by the PR workflow.
    sys.stdout.reconfigure(newline="\n")
    sys.exit(main())
