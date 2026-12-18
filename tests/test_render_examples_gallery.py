"""Tests for tools/render_examples_gallery.py classifier logic."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "tools" / "render_examples_gallery.py"

_spec = importlib.util.spec_from_file_location("render_examples_gallery", SCRIPT)
render_examples_gallery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_examples_gallery)


def test_classify_pass():
    r = render_examples_gallery.classify(
        returncode=0,
        stderr="",
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "PASS"
    assert r["reason"] is None


def test_classify_fail_unknown_error():
    r = render_examples_gallery.classify(
        returncode=1,
        stderr="ValueError: bad input\n",
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "FAIL"
    assert "ValueError" in r["reason"]


def test_classify_skip_network_urllib():
    r = render_examples_gallery.classify(
        returncode=1,
        stderr='urllib.error.URLError: <urlopen error [Errno 8]>\n',
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "SKIP"
    assert "network" in r["reason"].lower()


def test_classify_skip_network_requests():
    r = render_examples_gallery.classify(
        returncode=1,
        stderr="requests.exceptions.ConnectionError: HTTPSConnectionPool...\n",
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "SKIP"
    assert "network" in r["reason"].lower()


def test_classify_skip_data_missing_parquet():
    r = render_examples_gallery.classify(
        returncode=1,
        stderr="FileNotFoundError: [Errno 2] No such file: 'data/processed/panel_Q.parquet'\n",
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "SKIP"
    assert "data" in r["reason"].lower()


def test_classify_skip_explicit_comment():
    r = render_examples_gallery.classify(
        returncode=99,
        stderr="this would normally fail",
        source_first_lines=["# skip: requires CUDA GPU", "import torch"],
        timed_out=False,
    )
    assert r["status"] == "SKIP"
    assert r["reason"] == "requires CUDA GPU"


def test_classify_explicit_skip_wins_over_stderr():
    """If both an explicit # skip: comment AND a network error are present, the comment wins."""
    r = render_examples_gallery.classify(
        returncode=1,
        stderr="urllib.error.URLError: ...",
        source_first_lines=["# skip: by design"],
        timed_out=False,
    )
    assert r["status"] == "SKIP"
    assert r["reason"] == "by design"


def test_classify_timeout():
    r = render_examples_gallery.classify(
        returncode=None,
        stderr="",
        source_first_lines=["import puremacro"],
        timed_out=True,
    )
    assert r["status"] == "FAIL"
    assert "timeout" in r["reason"].lower()


def test_classify_fail_truncates_long_stderr():
    long_err = "X" * 1000
    r = render_examples_gallery.classify(
        returncode=1,
        stderr=long_err,
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "FAIL"
    assert len(r["reason"]) <= 200


def test_classify_returncode_none_without_timeout():
    """returncode=None when timed_out=False is treated as a failure with explicit reason."""
    r = render_examples_gallery.classify(
        returncode=None,
        stderr="",
        source_first_lines=["import puremacro"],
        timed_out=False,
    )
    assert r["status"] == "FAIL"
    assert "no return code" in r["reason"].lower() or "signal" in r["reason"].lower()


def test_capture_figures_attributes_only_new(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # Pre-existing file from another example.
    (output_dir / "a.png").write_bytes(b"old")
    before = {p.name: p.stat().st_mtime for p in output_dir.iterdir()}
    # Sleep briefly so mtime resolution can distinguish before/after.
    import time
    time.sleep(0.05)
    (output_dir / "b.png").write_bytes(b"new")
    after = {p.name: p.stat().st_mtime for p in output_dir.iterdir()}
    figures = render_examples_gallery.capture_figures(before, after, output_dir)
    assert figures == ["b.png"]


def test_capture_figures_includes_modified(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "a.png").write_bytes(b"v1")
    before = {p.name: p.stat().st_mtime for p in output_dir.iterdir()}
    import time
    time.sleep(0.05)
    # Modify the existing file.
    (output_dir / "a.png").write_bytes(b"v2")
    after = {p.name: p.stat().st_mtime for p in output_dir.iterdir()}
    figures = render_examples_gallery.capture_figures(before, after, output_dir)
    assert figures == ["a.png"]


def test_capture_figures_empty_when_no_change(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "a.png").write_bytes(b"unchanged")
    before = {p.name: p.stat().st_mtime for p in output_dir.iterdir()}
    after = before
    figures = render_examples_gallery.capture_figures(before, after, output_dir)
    assert figures == []


def test_run_example_pass(tmp_path, monkeypatch):
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    output_dir = examples_dir / "output"
    output_dir.mkdir()
    # Write a tiny synthetic "example" that succeeds.
    src = examples_dir / "syn_pass.py"
    src.write_text("print('hello')\n", encoding="utf-8")
    # Monkeypatch subprocess.run to avoid relying on a real Python module import path.
    class P:
        returncode = 0
        stdout = "hello\n"
        stderr = ""
    monkeypatch.setattr(render_examples_gallery.subprocess, "run", lambda *a, **kw: P())
    r = render_examples_gallery.run_example(
        "syn_pass", examples_dir=examples_dir, output_dir=output_dir, timeout=5,
    )
    assert r["name"] == "syn_pass"
    assert r["status"] == "PASS"
    assert r["reason"] is None
    assert r["runtime_s"] >= 0
    assert r["figures"] == []
    assert r["last_run"].endswith("Z")


def test_run_example_explicit_skip_no_subprocess(tmp_path, monkeypatch):
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    output_dir = examples_dir / "output"
    output_dir.mkdir()
    src = examples_dir / "syn_skip.py"
    src.write_text("# skip: synthetic\nraise RuntimeError('should not run')\n", encoding="utf-8")
    # Set subprocess.run to a sentinel that would mark the test as broken if invoked.
    def must_not_be_called(*a, **kw):
        raise AssertionError("subprocess.run should not be invoked for explicit-skip examples")
    monkeypatch.setattr(render_examples_gallery.subprocess, "run", must_not_be_called)
    r = render_examples_gallery.run_example(
        "syn_skip", examples_dir=examples_dir, output_dir=output_dir, timeout=5,
    )
    assert r["status"] == "SKIP"
    assert r["reason"] == "synthetic"


def test_render_emits_json_with_schema(tmp_path, monkeypatch):
    """End-to-end: render against a tmp directory of 2 examples, check JSON shape."""
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    output_dir = examples_dir / "output"
    output_dir.mkdir()
    (examples_dir / "a_pass.py").write_text("print('a')\n", encoding="utf-8")
    (examples_dir / "b_skip.py").write_text("# skip: synthetic\n", encoding="utf-8")

    class P:
        returncode = 0
        stdout = ""
        stderr = ""
    monkeypatch.setattr(render_examples_gallery.subprocess, "run", lambda *a, **kw: P())

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    render_examples_gallery.render_all(
        examples_dir=examples_dir,
        output_dir=output_dir,
        docs_dir=docs_dir,
        timeout=5,
    )
    import json
    data = json.loads((docs_dir / "examples_gallery.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert "generated_at" in data
    assert set(data["examples"].keys()) == {"a_pass", "b_skip"}
    assert data["examples"]["a_pass"]["status"] == "PASS"
    assert data["examples"]["b_skip"]["status"] == "SKIP"


def test_render_emits_markdown_with_status_counts(tmp_path, monkeypatch):
    """Markdown contains a summary table with PASS/SKIP/FAIL counts."""
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    output_dir = examples_dir / "output"
    output_dir.mkdir()
    (examples_dir / "a_pass.py").write_text("print('a')\n", encoding="utf-8")
    (examples_dir / "b_skip.py").write_text("# skip: synthetic\n", encoding="utf-8")

    class P:
        returncode = 0
        stdout = ""
        stderr = ""
    monkeypatch.setattr(render_examples_gallery.subprocess, "run", lambda *a, **kw: P())

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    render_examples_gallery.render_all(
        examples_dir=examples_dir,
        output_dir=output_dir,
        docs_dir=docs_dir,
        timeout=5,
    )
    md = (docs_dir / "examples_gallery.md").read_text(encoding="utf-8")
    assert "# puremacro examples gallery" in md
    assert "PASS" in md and "SKIP" in md
    # FAIL section appears even when zero, for predictability.
    assert "FAIL" in md
    assert "a_pass" in md
    assert "b_skip" in md


# --- description parsing, path scrubbing, and --refresh ------------------------


def test_scrub_paths_rewrites_repo_and_home_but_not_urls():
    """Repo paths go relative, foreign home directories go to `~/`, URLs survive."""
    root = str(render_examples_gallery.REPO_ROOT)
    assert render_examples_gallery.scrub_paths(f"{root}/puremacro/examples/x.py") == (
        "puremacro/examples/x.py"
    )
    assert render_examples_gallery.scrub_paths(
        "missing /" + "Users/someone/data/panel.parquet"
    ) == "missing ~/data/panel.parquet"
    assert render_examples_gallery.scrub_paths(
        "/" + "home/someone/data/panel.parquet"
    ) == "~/data/panel.parquet"
    # The lookbehind protects URLs: no `~` may appear.
    url = "see https://host/home/user/notes.html"
    assert render_examples_gallery.scrub_paths(url) == url
    assert render_examples_gallery.scrub_paths(None) is None


def test_read_description_joins_first_paragraph_only(tmp_path):
    """The first paragraph is joined onto one line; later paragraphs are dropped."""
    src = tmp_path / "e.py"
    src.write_text(
        '"""First line of the summary\nwrapped onto a second line.\n\n'
        'A second paragraph that must not appear.\n"""\nprint(1)\n',
        encoding="utf-8",
    )
    assert render_examples_gallery.read_description(src) == (
        "First line of the summary wrapped onto a second line."
    )

    bare = tmp_path / "bare.py"
    bare.write_text("print(1)\n", encoding="utf-8")
    assert render_examples_gallery.read_description(bare) is None

    broken = tmp_path / "broken.py"
    broken.write_text("def (:\n", encoding="utf-8")
    assert render_examples_gallery.read_description(broken) is None

    assert render_examples_gallery.read_description(tmp_path / "absent.py") is None


def test_refresh_docs_preserves_run_fields_and_warns_on_drift(tmp_path, capsys):
    """--refresh re-reads descriptions but never touches statuses or timings."""
    import json

    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    (examples_dir / "kept.py").write_text('"""A fresh description."""\n', encoding="utf-8")
    (examples_dir / "brand_new.py").write_text('"""Never rendered."""\n', encoding="utf-8")

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "examples_gallery.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-01-01T00:00:00Z",
                "examples": {
                    "kept": {
                        "status": "FAIL",
                        "reason": "missing /" + "Users/someone/x.parquet",
                        "runtime_s": 12.5,
                        "figures": ["../puremacro/examples/output/kept.png"],
                        "last_run": "2026-01-01T00:00:00Z",
                    },
                    "deleted": {
                        "status": "PASS",
                        "reason": None,
                        "runtime_s": 1.0,
                        "figures": [],
                        "last_run": "2026-01-01T00:00:00Z",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    data = render_examples_gallery.refresh_docs(examples_dir=examples_dir, docs_dir=docs_dir)
    out = capsys.readouterr().out
    assert "brand_new has no entry" in out
    assert "deleted has an entry but no source file" in out

    kept = data["examples"]["kept"]
    assert kept["description"] == "A fresh description."
    assert kept["reason"] == "missing ~/x.parquet"
    assert kept["status"] == "FAIL"
    assert kept["runtime_s"] == 12.5
    assert kept["figures"] == ["../puremacro/examples/output/kept.png"]
    assert kept["last_run"] == "2026-01-01T00:00:00Z"
    # Statuses were not re-earned, so the generated_at stamp must not move.
    assert data["generated_at"] == "2026-01-01T00:00:00Z"
    assert data["refreshed_at"] != data["generated_at"]
    # An entry with no source file is kept, not silently dropped.
    assert "deleted" in data["examples"]


def test_emit_markdown_refreshed_line_only_when_refreshed(tmp_path):
    """The Refreshed banner appears only on files written by --refresh."""
    entry = {
        "description": "d",
        "status": "PASS",
        "reason": None,
        "runtime_s": 0.1,
        "figures": [],
        "last_run": "2026-01-01T00:00:00Z",
    }
    base = {
        "schema_version": 1,
        "generated_at": "2026-01-01T00:00:00Z",
        "examples": {"one": entry},
    }

    plain = tmp_path / "plain.md"
    render_examples_gallery._emit_markdown(base, plain)
    assert "Refreshed:" not in plain.read_text(encoding="utf-8")

    stamped = tmp_path / "stamped.md"
    render_examples_gallery._emit_markdown(
        {**base, "refreshed_at": "2026-02-02T00:00:00Z"}, stamped
    )
    text = stamped.read_text(encoding="utf-8")
    assert "Refreshed: 2026-02-02T00:00:00Z" in text
    assert "every status below is from the 2026-01-01T00:00:00Z run" in text
    assert "- **Description:** d" in text


def test_run_example_retains_failure_diagnostic_from_stdout(tmp_path, monkeypatch):
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    (examples_dir / "failed_benchmark.py").write_text("print('benchmark FAIL')\n")
    proc = type("Result", (), {"returncode": 1, "stdout": "published benchmark FAIL\n", "stderr": ""})()
    monkeypatch.setattr(render_examples_gallery.subprocess, "run", lambda *a, **kw: proc)
    result = render_examples_gallery.run_example(
        "failed_benchmark", examples_dir=examples_dir, output_dir=tmp_path / "output")
    assert result["status"] == "FAIL"
    assert result["reason"] == "published benchmark FAIL"


@pytest.mark.parametrize("name,flags", [
    ("first_brief_sovereign", ["--scenario", "baseline", "--grid", "61x11",
                               "--periods", "5000", "--n-seeds", "2"]),
    ("sovereign_own_data_brief", ["--demo"]),
    ("tariff_composite_lab", []),
    ("study_workflows", []),
    ("household_trade_policy", []),
    ("trade_adjustment_households", []),
    ("sovereign_adaptation", []),
    ("sovereign_banking", []),
])
def test_gallery_runs_report_commands_in_fresh_directories(tmp_path, monkeypatch, name, flags):
    from subprocess import CompletedProcess

    outputs = []

    def run(cmd, **kwargs):
        assert cmd[:-2] == [sys.executable, "-m", f"puremacro.examples.{name}", *flags]
        assert cmd[-2] == "--output"
        folder = Path(cmd[-1])
        assert not folder.exists()
        outputs.append(folder)
        if len(outputs) == 2:
            folder.mkdir()
            (folder / "result.csv").write_text("x\n1\n")
        return CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(render_examples_gallery.subprocess, "run", run)
    for expected in ("FAIL", "PASS"):
        result = render_examples_gallery.run_example(
            name, examples_dir=tmp_path, output_dir=tmp_path)
        assert result["status"] == expected
        assert not outputs[-1].exists()
    assert outputs[0] != outputs[1]


@pytest.mark.parametrize("defect", [
    None, "software", "missing", "trough", "control", "no-report", "tolerance", "software-tolerance",
])
def test_rr2010_gallery_recognizes_only_the_documented_miss(tmp_path, monkeypatch, defect):
    import json
    from subprocess import CompletedProcess

    from puremacro.validation import research_benchmarks, run_research_benchmarks

    report = run_research_benchmarks(
        [c for c in research_benchmarks() if c.id.startswith("rr2010_")])
    report.write(tmp_path)
    data = json.loads((tmp_path / "benchmark_report.json").read_text())
    cases = {case["id"]: case for case in data["cases"]}
    software = cases["rr2010_baseline_software"]
    published = cases["rr2010_published_peak"]
    if defect == "software":
        software["passed"] = software["metrics"]["coefficients"]["passed"] = False
    elif defect == "missing":
        del software["metrics"]["irf"]
    elif defect == "trough":
        published["metrics"]["trough_horizon"]["passed"] = False
    elif defect == "control":
        published["negative_control_rejected"] = False
    elif defect == "tolerance":
        published["provenance"]["atol"] = .004
    elif defect == "software-tolerance":
        software["provenance"]["rtol"] = .01

    def run(cmd, **kwargs):
        if "--output" in cmd and defect != "no-report":
            folder = Path(cmd[cmd.index("--output") + 1])
            folder.mkdir()
            (folder / "benchmark_report.json").write_text(json.dumps(data))
        line = "RR2010 baseline: FAIL; h10=-3.08081276, t=-3.52499608; output=example"
        return CompletedProcess(cmd, 1, line, "Building font cache" if defect is None else "")

    monkeypatch.setattr(render_examples_gallery.subprocess, "run", run)
    example = "romer_romer_2010_replication"
    entry = render_examples_gallery.run_example(
        example, examples_dir=tmp_path, output_dir=tmp_path)
    allowlist = json.loads((REPO_ROOT / "tests/known_example_failures.json").read_text())
    prefix = next(e["reason_prefix"] for e in allowlist["entries"] if e["example"] == example)
    assert entry["status"] == "FAIL"
    assert entry["reason"].startswith(prefix) == (defect is None)


def test_targeted_render_preserves_full_run_date(tmp_path, monkeypatch):
    for name in ("first", "second"):
        (tmp_path / f"{name}.py").write_text("# skip: unavailable data\n")
    options = dict(examples_dir=tmp_path, output_dir=tmp_path, docs_dir=tmp_path)
    monkeypatch.setattr(render_examples_gallery, "_now_iso", lambda: "2026-01-01T00:00:00Z")
    full = render_examples_gallery.render_all(**options)
    monkeypatch.setattr(render_examples_gallery, "_now_iso", lambda: "2026-02-01T00:00:00Z")
    new = render_examples_gallery.render_all(**options, only="second")
    assert new["generated_at"] == full["generated_at"]
    assert new["examples"]["first"] == full["examples"]["first"]
    assert new["examples"]["second"]["last_run"] == "2026-02-01T00:00:00Z"
