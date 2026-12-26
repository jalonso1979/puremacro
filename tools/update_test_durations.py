"""tools/update_test_durations.py — Longest-Processing-Time-First (LPT) xdist duration table builder.

Parses ``pytest --durations=0`` terminal output and/or JUnit XML reports into
per-file execution durations (in seconds), merges with static AST complexity
estimates for newly added test files so heavy suites never serialize at the
tail of ``pytest -n auto --dist loadfile``, and writes the sorted LPT table to
``tests/fixtures/test_file_durations.json``.

Standard library only (Python >= 3.11).
"""
from __future__ import annotations

import argparse
import ast
import heapq
import json
import os
import re
import stat
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "test_file_durations.json"

_SF_DATALESS: int = getattr(stat, "SF_DATALESS", 0x40000000)

# Empirical baseline durations (seconds) recorded on heavy integration,
# structural, and notebook suites so LPT packing starts heavy workers first
# even before a full local --durations=0 refresh.
_EMPIRICAL_ANCHORS_S: dict[str, float] = {
    "tests/test_vfi/test_vfi_krusell_smith.py": 780.0,
    "tests/test_trade_tier5_adversarial_probing.py": 240.0,
    "tests/test_docs_code_blocks.py": 210.0,
    "tests/test_benchmarks/test_benchmark_continuous_vfi.py": 185.0,
    "tests/test_notebooks_trade_tutorials.py": 170.0,
    "tests/test_46_state_strikes_replicates.py": 155.0,
    "tests/test_spatial/test_models.py": 145.0,
    "tests/test_smc_inference.py": 140.0,
    "tests/test_m5_empirical_challenger2_icio.py": 130.0,
    "tests/test_gar/test_qar_skewt_fci.py": 120.0,
    "tests/replication/test_replication_cases.py": 115.0,
    "tests/e2e/test_v290_tier3_e2e.py": 110.0,
    "tests/test_e2e_upgrade.py": 105.0,
    "tests/test_vfi/test_vfi_huggett.py": 95.0,
    "tests/test_fix_MSAR_ms_var_em.py": 90.0,
    "tests/test_notebooks/test_m5_trade_tutorials_tier5_stress.py": 85.0,
}

# Match pytest `--durations` lines such as:
#   14.23s call     tests/test_vfi/test_vfi_huggett.py::test_equilibrium
#   0.05s setup    tests/test_var/test_irf.py::TestIRF::test_horizon[4]
_DURATION_LINE_RE = re.compile(
    r"^\s*(?P<sec>\d+(?:\.\d+)?)s\s+(?:call|setup|teardown)\s+(?P<nodeid>\S+)"
)

_HEAVY_DOMAIN_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("hank", 8.0),
    ("sovereign", 7.5),
    ("dynare", 6.5),
    ("dsge", 5.5),
    ("trade", 5.5),
    ("vfi", 5.0),
    ("dp", 4.5),
    ("smc", 6.0),
    ("e2e", 7.0),
    ("notebook", 6.0),
    ("hypothesis", 3.5),
    ("conformance", 3.0),
    ("spatial", 3.5),
    ("var", 2.0),
    ("lp", 2.0),
)


def _is_evicted(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if getattr(st, "st_flags", 0) & _SF_DATALESS:
        return True
    if stat.S_ISREG(st.st_mode) and st.st_size > 0 and getattr(st, "st_blocks", 1) == 0:
        return True
    return False


def discover_test_files(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return sorted repo-relative POSIX paths for all pytest files under ``tests/``."""
    root = Path(repo_root).resolve()
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(tests_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not d.startswith("."))
        for fname in sorted(filenames):
            if (fname.startswith("test_") or fname.endswith("_test.py")) and fname.endswith(".py"):
                full = Path(dirpath) / fname
                out.append(full.relative_to(root).as_posix())
    return sorted(out)


def parse_pytest_durations_text(text: str) -> dict[str, float]:
    """Aggregate ``pytest --durations=0`` lines into ``{test_file_posix: total_seconds}``."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        m = _DURATION_LINE_RE.match(line)
        if not m:
            continue
        sec = float(m.group("sec"))
        file_part = m.group("nodeid").split("::", 1)[0].replace("\\", "/")
        if file_part.endswith(".py"):
            totals[file_part] = totals.get(file_part, 0.0) + sec
    return {k: round(v, 4) for k, v in totals.items()}


def parse_junit_xml(xml_path: Path) -> dict[str, float]:
    """Aggregate per-file seconds from a pytest JUnit XML report (``--junitxml``)."""
    tree = ET.parse(xml_path)
    totals: dict[str, float] = {}
    for case in tree.iter("testcase"):
        sec = float(case.attrib.get("time", "0") or 0.0)
        file_attr = case.attrib.get("file", "").replace("\\", "/")
        if not file_attr:
            classname = case.attrib.get("classname", "")
            if classname:
                parts = classname.split(".")
                # Convert dotted module prefix tests.sub.test_foo -> tests/sub/test_foo.py
                for idx in range(len(parts), 0, -1):
                    cand = "/".join(parts[:idx]) + ".py"
                    if parts[idx - 1].startswith("test_"):
                        file_attr = cand
                        break
        if file_attr.endswith(".py"):
            totals[file_attr] = totals.get(file_attr, 0.0) + sec
    return {k: round(v, 4) for k, v in totals.items()}


def estimate_static_duration(repo_root: Path, rel_path: str) -> float:
    """Deterministic static duration heuristic when a test file lacks a recorded timing."""
    if rel_path in _EMPIRICAL_ANCHORS_S:
        return _EMPIRICAL_ANCHORS_S[rel_path]
    full = Path(repo_root) / rel_path
    try:
        st = os.lstat(full)
    except OSError:
        return 1.0
    size_kb = max(st.st_size / 1024.0, 0.25)
    low_rel = rel_path.lower()
    domain_bonus = 0.0
    for token, weight in _HEAVY_DOMAIN_WEIGHTS:
        if token in low_rel:
            domain_bonus = max(domain_bonus, weight)

    n_tests = 0
    if not _is_evicted(full):
        try:
            src = full.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    n_tests += 1
        except SyntaxError:
            n_tests = max(1, int(size_kb // 2))
    else:
        n_tests = max(1, int(size_kb // 2))

    est = 0.25 + 0.12 * n_tests + 0.08 * size_kb + domain_bonus
    return round(min(est, 80.0), 4)


def sort_lpt_durations(durations: Mapping[str, float]) -> dict[str, float]:
    """Sort ``{test_file: seconds}`` Longest-Processing-Time-First (descending duration, tie-break by path)."""
    ordered = sorted(
        durations.items(),
        key=lambda kv: (-float(kv[1]), kv[0]),
    )
    return {path: round(max(float(sec), 0.0001), 4) for path, sec in ordered}


def lpt_assign_workers(durations: Mapping[str, float], n_workers: int = 4) -> dict[str, object]:
    """Simulate greedy Longest-Processing-Time-First bin-packing across ``n_workers`` xdist workers."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    sorted_items = list(sort_lpt_durations(durations).items())
    # Min-heap of (accumulated_load_s, worker_index)
    heap: list[tuple[float, int]] = [(0.0, wid) for wid in range(n_workers)]
    heapq.heapify(heap)
    bins: list[list[str]] = [[] for _ in range(n_workers)]
    loads: list[float] = [0.0 for _ in range(n_workers)]

    for path, sec in sorted_items:
        load, wid = heapq.heappop(heap)
        bins[wid].append(path)
        new_load = load + sec
        loads[wid] = new_load
        heapq.heappush(heap, (new_load, wid))

    max_load = max(loads) if loads else 0.0
    min_load = min(loads) if loads else 0.0
    mean_load = (sum(loads) / n_workers) if loads else 0.0
    skew_ratio = ((max_load - min_load) / mean_load) if mean_load > 0 else 0.0
    return {
        "n_workers": n_workers,
        "n_files": len(sorted_items),
        "total_duration_s": round(sum(loads), 3),
        "makespan_s": round(max_load, 3),
        "min_worker_s": round(min_load, 3),
        "mean_worker_s": round(mean_load, 3),
        "skew_ratio": round(skew_ratio, 4),
        "worker_loads_s": [round(x, 3) for x in loads],
        "worker_bins": bins,
    }


def build_duration_table(
    repo_root: Path = REPO_ROOT,
    *,
    existing_fixture: Path | None = None,
    measured: Mapping[str, float] | None = None,
    prune_missing: bool = True,
) -> dict[str, float]:
    """Merge existing recorded durations, fresh measurements, and static seeds for all discovered tests."""
    root = Path(repo_root).resolve()
    discovered = set(discover_test_files(root))
    merged: dict[str, float] = {}

    if existing_fixture is not None and existing_fixture.is_file():
        try:
            payload = json.loads(existing_fixture.read_text(encoding="utf-8"))
            files_map = payload.get("files", {})
            if isinstance(files_map, dict):
                for k, v in files_map.items():
                    if (not prune_missing) or (k in discovered):
                        merged[str(k)] = float(v)
        except (OSError, ValueError, TypeError):
            pass

    for anchor_path, anchor_sec in _EMPIRICAL_ANCHORS_S.items():
        if (not prune_missing) or (anchor_path in discovered):
            merged.setdefault(anchor_path, anchor_sec)

    for rel in sorted(discovered):
        if rel not in merged:
            merged[rel] = estimate_static_duration(root, rel)

    if measured:
        for path, sec in measured.items():
            norm = path.replace("\\", "/")
            if (not prune_missing) or (norm in discovered) or (root / norm).is_file():
                merged[norm] = float(sec)

    return sort_lpt_durations(merged)


def write_duration_fixture(output_path: Path, durations: Mapping[str, float]) -> dict[str, object]:
    """Write ``tests/fixtures/test_file_durations.json`` in canonical LPT order."""
    ordered = sort_lpt_durations(durations)
    packing_4 = lpt_assign_workers(ordered, n_workers=4)
    payload: dict[str, object] = {
        "schema_version": 1,
        "strategy": "LPT",
        "description": (
            "Per-file pytest durations (seconds) sorted Longest-Processing-Time-First "
            "for pytest-xdist --dist loadfile --no-loadscope-reorder scheduling."
        ),
        "summary": {
            "n_files": len(ordered),
            "total_duration_s": packing_4["total_duration_s"],
            "simulated_4worker_makespan_s": packing_4["makespan_s"],
            "simulated_4worker_skew_ratio": packing_4["skew_ratio"],
        },
        "files": ordered,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="update_test_durations",
        description="Refresh tests/fixtures/test_file_durations.json for LPT xdist worker scheduling.",
    )
    parser.add_argument("--repo", type=Path, default=REPO_ROOT, help="Repository root.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Output JSON fixture path (default: tests/fixtures/test_file_durations.json).",
    )
    parser.add_argument(
        "--from-log",
        type=Path,
        default=None,
        help="Optional pytest --durations=0 log file (use '-' for stdin).",
    )
    parser.add_argument(
        "--from-junit",
        type=Path,
        default=None,
        help="Optional pytest --junitxml XML file.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Simulated xdist worker count for LPT balance summary (default: 4).",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print simulated LPT worker load balance summary.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    measured: dict[str, float] = {}
    if args.from_log is not None:
        raw_log = (
            sys.stdin.read()
            if str(args.from_log) == "-"
            else args.from_log.read_text(encoding="utf-8", errors="replace")
        )
        measured.update(parse_pytest_durations_text(raw_log))
    if args.from_junit is not None:
        for path, sec in parse_junit_xml(args.from_junit).items():
            measured[path] = sec

    durations = build_duration_table(
        args.repo,
        existing_fixture=args.output if args.output.is_file() else None,
        measured=measured,
    )
    payload = write_duration_fixture(args.output, durations)
    if args.report:
        stats = lpt_assign_workers(durations, n_workers=args.workers)
        print(
            f"Updated {args.output}: {stats['n_files']} files, "
            f"total={stats['total_duration_s']}s, "
            f"{args.workers}-worker LPT makespan={stats['makespan_s']}s "
            f"(skew={stats['skew_ratio']:.4f})"
        )
    else:
        summary = payload["summary"]
        assert isinstance(summary, dict)
        print(f"Wrote {summary['n_files']} LPT file durations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
