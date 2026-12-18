"""tools/render_examples_gallery.py — render the puremacro examples gallery.

Discovers `puremacro/examples/*.py`, subprocess-runs each, classifies the
result as PASS / SKIP / FAIL, captures figures from `examples/output/`,
joins the first paragraph of each script's module docstring into a one-line
description, and emits `docs/examples_gallery.{md,json}`.

Run me explicitly; a full render re-runs every example. The last full pass
spent 10.6 minutes inside the examples, 300 s of that a single timeout
(`hfi_gertler_karadi`). `--refresh` rewrites both docs files from the existing
JSON without running anything, which is what you want after editing
docstrings. Gate 5 in `tools/release_check.py` reads my JSON; it does not
invoke me.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent

NETWORK_MARKERS = re.compile(
    r"(urllib\.error\.URLError|urllib\.error\.HTTPError|"
    r"http\.client\.HTTPException|requests\.exceptions\.\w+|"
    r"httpx\.\w+Error|aiohttp\.client_exceptions|"
    r"socket\.gaierror|ssl\.SSLError)"
)
DATA_MARKERS = re.compile(
    r"FileNotFoundError.*\.(parquet|csv|feather|hdf5|h5|json|npz|pkl|txt|npy)"
)
SKIP_COMMENT = re.compile(r"^\s*#\s*skip:\s*(.+?)\s*$")
# POSIX home directories only. Nothing under .github/workflows/ invokes this
# script, so the only paths it ever sees are the ones the maintainer's own box
# produced; a Windows maintainer would need a second pattern for `C:\Users\...`.
# The lookbehind keeps `https://host/home/user/` from being mangled into a `~`.
HOME_PATH = re.compile(r"(?<!\w)/(?:Users|home)/[^/\s:]+/")
DESCRIPTION_MAX_CHARS = 200


def scrub_paths(text: str | None) -> str | None:
    """Rewrite absolute paths so the generated docs do not leak a home directory.

    Paths under REPO_ROOT come out repo-relative; any other path under a POSIX
    home directory comes out under `~/`. Exactly one example needs that second
    case: `asset_composition_dynamics` builds its data path off
    `MAV_ROOT = HERE.parents[3]`, two directories above the repo root, and
    raises SystemExit carrying it, so the absolute path arrives in `reason` as
    the last stderr line. That is why the scrub lives here and not in the
    example.
    """
    if not text:
        return text
    root = str(REPO_ROOT)
    text = text.replace(root + "/", "").replace(root, ".")
    return HOME_PATH.sub("~/", text)


def read_description(path: Path) -> str | None:
    """Return the first paragraph of `path`'s module docstring as a single line.

    Parsed with `ast`, never imported: the examples fit models, hit the network
    and write figures, and none of that should happen to build an index. Wrapped
    lines are joined, so a first sentence spanning two source lines still reads
    as a sentence; truncated at DESCRIPTION_MAX_CHARS.

    Returns:
        The description, or None if the file has no module docstring, is
        unreadable, or does not parse.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return None
    doc = ast.get_docstring(tree)
    if not doc:
        return None
    paragraph: list[str] = []
    for line in doc.strip().splitlines():
        if not line.strip():
            break
        paragraph.append(line.strip())
    desc = re.sub(r"\s+", " ", " ".join(paragraph)).strip()
    if not desc:
        return None
    if len(desc) > DESCRIPTION_MAX_CHARS:
        desc = desc[: DESCRIPTION_MAX_CHARS - 3].rstrip() + "..."
    return scrub_paths(desc)


def capture_figures(
    before_mtimes: dict[str, float],
    after_mtimes: dict[str, float],
    output_dir: Path,
) -> list[str]:
    """Return sorted list of figure basenames new or modified between snapshots.

    A file is "new or modified" if its post-run mtime is strictly greater than
    its pre-run mtime (or it didn't exist pre-run).

    The `output_dir` argument is currently unused but reserved for future
    extensions (e.g., filtering by glob pattern).
    """
    new_files = []
    for name, after_mt in after_mtimes.items():
        before_mt = before_mtimes.get(name)
        if before_mt is None or after_mt > before_mt:
            new_files.append(name)
    return sorted(new_files)


def classify(
    *,
    returncode: int | None,
    stderr: str,
    source_first_lines: list[str],
    timed_out: bool,
) -> dict:
    """Classify a subprocess result into PASS / SKIP / FAIL.

    Precedence:
        1. Explicit `# skip: <reason>` comment in source_first_lines (top-of-file marker wins).
        2. timed_out=True → FAIL with reason "timeout".
        3. returncode is None (signal-killed or never reaped) → FAIL with explicit reason.
        4. returncode == 0 → PASS.
        5. stderr matches network markers (dotted-name only) → SKIP.
        6. stderr matches data-file markers → SKIP.
        7. else → FAIL with the last stderr line truncated to 200 chars.

    Returns:
        dict with keys: status ("PASS"|"SKIP"|"FAIL"), reason (str|None).
    """
    # 1. Explicit skip comment wins over everything else.
    for line in source_first_lines[:10]:
        m = SKIP_COMMENT.match(line)
        if m:
            return {"status": "SKIP", "reason": m.group(1)}
    # 2. Timeout.
    if timed_out:
        return {"status": "FAIL", "reason": "timeout"}
    # 3. Process never returned a code (signal, kernel kill).
    if returncode is None:
        return {"status": "FAIL", "reason": "no return code (likely signal-killed)"}
    # 4. Clean exit.
    if returncode == 0:
        return {"status": "PASS", "reason": None}
    # 5/6. Non-zero — check stderr markers.
    if NETWORK_MARKERS.search(stderr):
        return {"status": "SKIP", "reason": "network unavailable"}
    if DATA_MARKERS.search(stderr):
        return {"status": "SKIP", "reason": "local data file missing"}
    # 7. Unknown error → FAIL with truncated stderr.
    reason = stderr.strip().splitlines()[-1] if stderr.strip() else "unknown error"
    if len(reason) > 200:
        reason = reason[:200]
    return {"status": "FAIL", "reason": reason}


def _read_source_first_lines(path: Path, n: int = 10) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()[:n]
    except (OSError, UnicodeDecodeError):
        return []


def _snapshot_mtimes(output_dir: Path) -> dict[str, float]:
    if not output_dir.exists():
        return {}
    return {p.name: p.stat().st_mtime for p in output_dir.iterdir() if p.is_file()}


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# With no arguments some report CLIs print help and exit successfully.
# Supply an unused destination even on a repeated gallery run.
_REPORT_ARGS = {
    "romer_romer_2010_replication": (),
    "first_brief_sovereign": ("--scenario", "baseline", "--grid", "61x11",
                              "--periods", "5000", "--n-seeds", "2"),
    "sovereign_own_data_brief": ("--demo",),
    "tariff_composite_lab": (),
    "study_workflows": (),
    "household_trade_policy": (),
    "trade_adjustment_households": (),
    "sovereign_adaptation": (),
    "sovereign_banking": (),
}


def _rr2010_only_published_t_missed(report: Path) -> bool:
    """The two printed numbers cannot reveal a second, independent failure."""
    try:
        data = json.loads((report / "benchmark_report.json").read_text(encoding="utf-8"))
        cases = {row["id"]: row for row in data["cases"]}
        software = cases["rr2010_baseline_software"]
        printed = cases["rr2010_published_peak"]
        metrics = printed["metrics"]
        return (
            len(data["cases"]) == 2 and data["passed"] is False
            and all(not c["error"] and c["negative_control_rejected"] is True
                    for c in cases.values())
            and software["passed"] is True
            and software["provenance"]["atol"] == 1e-11
            and software["provenance"]["rtol"] == 1e-10
            and set(software["metrics"]) == {
                "coefficients", "coefficient_covariance", "irf", "irf_covariance",
                "standard_errors", "t_statistics", "nobs", "df_resid",
            }
            and all(m["passed"] is True for m in software["metrics"].values())
            and printed["passed"] is False
            and set(metrics) == {"response_h10", "trough_horizon", "t_h10"}
            and metrics["response_h10"]["passed"] is True
            and metrics["response_h10"]["reference"] == -3.08
            and metrics["trough_horizon"]["passed"] is True
            and metrics["trough_horizon"]["reference"] == 10
            and metrics["t_h10"]["passed"] is False
            and metrics["t_h10"]["reference"] == -3.53
            and 0 < metrics["t_h10"]["max_tolerance_excess"] < 4e-6
            and printed["provenance"]["atol"] == .005
            and printed["provenance"]["rtol"] == 0
        )
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def run_example(
    name: str,
    *,
    examples_dir: Path,
    output_dir: Path,
    timeout: int = 300,
) -> dict:
    """Run one example via `python -m puremacro.examples.<name>` and classify.

    Returns:
        dict with keys: name, description, status, reason, runtime_s, figures,
        last_run.
    """
    src_path = examples_dir / f"{name}.py"
    source_lines = _read_source_first_lines(src_path)
    description = read_description(src_path)
    # Explicit # skip: comment shortcuts subprocess entirely.
    for line in source_lines[:10]:
        m = SKIP_COMMENT.match(line)
        if m:
            return {
                "name": name,
                "description": description,
                "status": "SKIP",
                "reason": m.group(1),
                "runtime_s": 0.0,
                "figures": [],
                "last_run": _now_iso(),
            }

    before = _snapshot_mtimes(output_dir)
    t0 = time.time()
    # Force a non-interactive backend. An example that calls plt.show() under
    # an interactive backend (macosx, TkAgg) blocks until `timeout` expires and
    # is then recorded as FAIL/timeout, costing that time on every render.
    env = {**os.environ, "MPLBACKEND": "Agg"}
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    cmd = [sys.executable, "-m", f"puremacro.examples.{name}"]
    try:
        destination = TemporaryDirectory() if name in _REPORT_ARGS else nullcontext()
        with destination as tmp:
            if tmp is not None:
                report = Path(tmp) / name
                cmd.extend([*_REPORT_ARGS[name], "--output", str(report)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=timeout,
                cwd=REPO_ROOT,
                env=env,
            )
            timed_out = False
            returncode = proc.returncode
            stderr = proc.stderr or (proc.stdout if proc.returncode else "")
            if tmp is not None:
                if (name == "romer_romer_2010_replication" and returncode == 1
                        and _rr2010_only_published_t_missed(report)):
                    # Matplotlib may have written a font-cache notice on stderr.
                    summary = proc.stdout.strip().splitlines()
                    if summary and summary[-1].startswith("RR2010 baseline: FAIL; "):
                        stderr = "Only t_h10 failed. " + summary[-1].split("; output=")[0]
                stderr = stderr.replace(tmp, "<temporary>")
                if returncode == 0 and not any(
                    f.is_file() and f.stat().st_size for f in report.rglob("*")
                ):
                    returncode = 1
                    stderr = "Expected a report, but the command produced no files"
    except subprocess.TimeoutExpired as e:
        timed_out = True
        returncode = None
        stderr = (e.stderr or b"").decode("utf-8", errors="replace") if e.stderr else ""
    runtime = time.time() - t0
    after = _snapshot_mtimes(output_dir)
    figures = capture_figures(before, after, output_dir)

    cls = classify(
        returncode=returncode,
        stderr=stderr,
        source_first_lines=source_lines,
        timed_out=timed_out,
    )
    return {
        "name": name,
        "description": description,
        "status": cls["status"],
        # Scrubbed here, not in classify(): classify is pure string logic, and
        # tests/test_render_examples_gallery.py asserts on the raw stderr line
        # it hands back.
        "reason": scrub_paths(cls["reason"]),
        "runtime_s": round(runtime, 3),
        # Path is relative to docs/examples_gallery.md location (docs/),
        # so we prepend ../ to reach puremacro/examples/output/ from there.
        "figures": [str(Path("../puremacro/examples/output") / f) for f in figures],
        "last_run": _now_iso(),
    }


def _discover_examples(examples_dir: Path) -> list[str]:
    names = []
    for p in sorted(examples_dir.glob("*.py")):
        if p.name == "__init__.py":
            continue
        if p.name.startswith("_"):
            continue
        names.append(p.stem)
    return names


def render_all(
    *,
    examples_dir: Path,
    output_dir: Path,
    docs_dir: Path,
    timeout: int = 300,
    only: str | None = None,
    limit: int | None = None,
) -> dict:
    """Render every (or filtered) example, write JSON + Markdown to docs_dir."""
    names = _discover_examples(examples_dir)
    if only is not None:
        names = [n for n in names if n == only]
    if limit is not None:
        names = names[:limit]

    entries: dict[str, dict] = {}
    for n in names:
        print(f"  rendering {n} ...", flush=True)
        r = run_example(n, examples_dir=examples_dir, output_dir=output_dir, timeout=timeout)
        entries[n] = {
            "description": r["description"],
            "status": r["status"],
            "reason": r["reason"],
            "runtime_s": r["runtime_s"],
            "figures": r["figures"],
            "last_run": r["last_run"],
        }

    # If --only was set, preserve any pre-existing entries for other examples.
    json_path = docs_dir / "examples_gallery.json"
    generated_at = _now_iso()
    if only is not None and json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        prior = saved.get("examples", {})
        if prior.keys() - entries.keys():
            # A targeted rerun cannot renew the date of the full gallery.
            generated_at = saved["generated_at"]
        for k, v in prior.items():
            if k not in entries:
                entries[k] = _canonical_entry(v, examples_dir / f"{k}.py")

    data = {
        "schema_version": 1,
        "generated_at": generated_at,
        "examples": dict(sorted(entries.items())),
    }
    json_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    _emit_markdown(data, docs_dir / "examples_gallery.md")
    if (docs_dir / "es").is_dir():
        _emit_es_markdown(data, docs_dir / "es" / "examples_gallery.md")
    return data


def _canonical_entry(entry: dict, src_path: Path) -> dict:
    """Return `entry` in field order, with a fresh description and a scrubbed reason.

    Used on entries loaded back from the JSON: they were written by an older
    run and may predate the description field or the path scrub.
    """
    return {
        "description": read_description(src_path),
        "status": entry.get("status", "FAIL"),
        "reason": scrub_paths(entry.get("reason")),
        "runtime_s": entry.get("runtime_s", 0.0),
        "figures": entry.get("figures", []),
        "last_run": entry.get("last_run"),
    }


def refresh_docs(*, examples_dir: Path, docs_dir: Path) -> dict:
    """Rewrite both docs files from the existing JSON, running no examples.

    Statuses, runtimes and `last_run` stamps carry over untouched — they still
    describe the last real run, which is why `generated_at` carries over too. A
    refresh stamps `refreshed_at` instead, so Gate 5 keeps measuring staleness
    against the date the statuses were actually earned. Descriptions are
    re-read from source and reasons re-scrubbed, so editing a docstring costs
    under 50 ms instead of a full re-render.

    The entry set is whatever the JSON already holds, so this cannot discover a
    new example or drop a deleted one; both cases are warned about and left
    alone, since fixing either needs a real run.
    """
    json_path = docs_dir / "examples_gallery.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    examples = data.get("examples", {})
    known = set(_discover_examples(examples_dir))
    for name in sorted(known - examples.keys()):
        print(f"  warning: {name} has no entry — run a full render or --only {name}")
    for name in sorted(examples.keys() - known):
        print(f"  warning: {name} has an entry but no source file")
    for name, entry in list(examples.items()):
        examples[name] = _canonical_entry(entry, examples_dir / f"{name}.py")
    data["examples"] = examples
    data["refreshed_at"] = _now_iso()
    json_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    _emit_markdown(data, docs_dir / "examples_gallery.md")
    if (docs_dir / "es").is_dir():
        _emit_es_markdown(data, docs_dir / "es" / "examples_gallery.md")
    return data


def _emit_markdown(data: dict, md_path: Path) -> None:
    examples = data["examples"]
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    for e in examples.values():
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    lines = []
    lines.append("> 🇬🇧 English · 🇪🇸 [Español](es/examples_gallery.md)")
    lines.append("")
    lines.append("# puremacro examples gallery")
    lines.append("")
    lines.append(f"Generated: {data['generated_at']}")
    lines.append("")
    if data.get("refreshed_at"):
        lines.append(
            f"Refreshed: {data['refreshed_at']} — descriptions and paths only; "
            f"every status below is from the {data['generated_at']} run."
        )
        lines.append("")
    lines.append("PASS means the example ran. Some examples use fallback data. "
                 "Report commands write to temporary directories. "
                 "The sovereign brief uses a 61 × 11 grid, 5,000 periods and two seeds "
                 "to test execution. See the [grid study](brief_sovereign_risk.md) for accuracy.")
    lines.append("")
    lines.append("| Status | Count |")
    lines.append("|---|---|")
    lines.append(f"| PASS | {counts['PASS']} |")
    lines.append(f"| SKIP | {counts['SKIP']} |")
    lines.append(f"| FAIL | {counts['FAIL']} |")
    lines.append("")

    for status in ("FAIL", "PASS", "SKIP"):
        section = [(name, e) for name, e in sorted(examples.items()) if e["status"] == status]
        if not section:
            continue
        lines.append(f"## {status} ({len(section)})")
        lines.append("")
        for name, e in section:
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"- **Description:** {e.get('description') or 'no module docstring'}")
            lines.append(f"- **Status:** {e['status']}")
            if e["reason"] is not None:
                lines.append(f"- **Reason:** {e['reason']}")
            lines.append(f"- **Runtime:** {e['runtime_s']} s")
            lines.append(f"- **Last run:** {e['last_run']}")
            if e["figures"]:
                lines.append("- **Figures:**")
                for f in e["figures"]:
                    lines.append(f"  - `{f}`")
            else:
                lines.append("- **Figures:** none")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def _emit_es_markdown(data: dict, md_path: Path) -> None:
    examples = data["examples"]
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    for e in examples.values():
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    lines = []
    lines.append("> 🇬🇧 [English](../examples_gallery.md) · 🇪🇸 Español")
    lines.append("")
    lines.append("# Galería de ejemplos de puremacro")
    lines.append("")
    lines.append(f"Generado: {data['generated_at']}")
    lines.append("")
    if data.get("refreshed_at"):
        lines.append(
            f"Actualizado: {data['refreshed_at']} — solo descripciones y rutas; "
            f"todos los estados provienen de la ejecución de {data['generated_at']}."
        )
        lines.append("")
    lines.append("PASS indica que el ejemplo se ejecutó. Algunos ejemplos usan datos de respaldo. "
                 "Los informes se generan en carpetas temporales. "
                 "El informe soberano usa una malla de 61 × 11, 5.000 periodos y dos semillas "
                 "para probar la ejecución. Consulte el [estudio de mallas](brief_sovereign_risk.md) "
                 "para evaluar la precisión.")
    lines.append("")
    lines.append("| Estado | Cantidad |")
    lines.append("|---|---|")
    lines.append(f"| PASS | {counts['PASS']} |")
    lines.append(f"| SKIP | {counts['SKIP']} |")
    lines.append(f"| FAIL | {counts['FAIL']} |")
    lines.append("")

    for status in ("FAIL", "PASS", "SKIP"):
        section = [(name, e) for name, e in sorted(examples.items()) if e["status"] == status]
        if not section:
            continue
        lines.append(f"## {status} ({len(section)})")
        lines.append("")
        for name, e in section:
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"- **Descripción:** {e.get('description') or 'sin docstring de módulo'}")
            lines.append(f"- **Estado:** {e['status']}")
            if e["reason"] is not None:
                lines.append(f"- **Motivo:** {e['reason']}")
            lines.append(f"- **Tiempo de ejecución:** {e['runtime_s']} s")
            lines.append(f"- **Última ejecución:** {e['last_run']}")
            if e["figures"]:
                lines.append("- **Figuras:**")
                for f in e["figures"]:
                    lines.append(f"  - `{f}`")
            else:
                lines.append("- **Figuras:** ninguna")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="render_examples_gallery",
        description="Render the puremacro examples gallery + JSON status.",
    )
    parser.add_argument("--only", help="render only this example by name (no .py)")
    parser.add_argument("--timeout", type=int, default=300, help="per-example timeout in seconds")
    parser.add_argument("--limit", type=int, default=None, help="process at most N examples")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="rewrite the docs from the existing JSON without running any example; "
             "warns if the entry set has drifted from the source tree",
    )
    args = parser.parse_args(argv)

    examples_dir = REPO_ROOT / "puremacro" / "examples"
    output_dir = examples_dir / "output"
    docs_dir = REPO_ROOT / "docs"

    if not examples_dir.exists():
        print(f"error: {examples_dir} not found", file=sys.stderr)
        return 2

    output_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)

    print(f"render_examples_gallery — examples_dir={examples_dir}")
    if args.refresh:
        json_path = docs_dir / "examples_gallery.json"
        if not json_path.exists():
            print(f"error: --refresh needs {json_path}; run a full render first", file=sys.stderr)
            return 2
        data = refresh_docs(examples_dir=examples_dir, docs_dir=docs_dir)
        print(f"  refreshed {len(data['examples'])} entries from {json_path.name}"
              f" (statuses unchanged, generated_at {data['generated_at']})")
        return 0

    print(f"  timeout={args.timeout} only={args.only} limit={args.limit}")
    data = render_all(
        examples_dir=examples_dir,
        output_dir=output_dir,
        docs_dir=docs_dir,
        timeout=args.timeout,
        only=args.only,
        limit=args.limit,
    )
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    for e in data["examples"].values():
        counts[e["status"]] += 1
    print(f"done: {counts['PASS']} PASS, {counts['SKIP']} SKIP, {counts['FAIL']} FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
