# Releasing puremacro

How to cut a release. Read §1 once; after that §3 is the whole procedure.

*Release preparation rechecked for **4.5.0**, 2026-10-03: full baseline gate
with an empty `tests/known_failures.json` (18,513 passed, 0 failed) and the
fast gates at the bumped version. 4.5.0 is the first release published through
the CI-gated `release.yml`: the full platform matrix runs on the tagged
commit and PyPI upload waits for it. Run the gate as
`python tools/release_check.py` from any environment: since 4.4.0, Gate 3
snapshots the repository's package even when another puremacro is installed.*

## 1. What the setup actually is

- **Repo:** [`github.com/jalonso1979/puremacro`](https://github.com/jalonso1979/puremacro),
  public, standalone (the monorepo split is done — there is no `puremacro/` subdirectory
  any more, the package root *is* the repo root). Default branch **`main`**.
- **PyPI:** [`pypi.org/project/puremacro`](https://pypi.org/project/puremacro/), published
  by **Trusted Publishing (OIDC)** — no API token exists and none is needed.
- **Docs / playground:** <https://jalonso1979.github.io/puremacro/>, deployed by
  `pages.yml` on every push to `main`.

### The four workflows

| file | trigger | what it does |
|---|---|---|
| `ci.yml` | push to `main` or `ci/release-*`, PR to `main`, merge group or call from `release.yml` | Full CI runs 11 pytest jobs on Ubuntu, macOS and Windows with Python 3.11–3.13 plus Ubuntu and Windows on 3.14. PRs without core infrastructure changes can use the affected tests on Ubuntu 3.11 and Windows 3.14. Set the `ci:full` label before a run to require the full matrix. |
| `release.yml` | push of a `v*` tag | job `ci` runs the whole `ci.yml` and job `opt-in` runs `opt-in-tests.yml` on the tagged commit; only if both pass (`needs: [ci, opt-in]`) does `build-and-publish` build → `twine check` → publish to PyPI (`environment: pypi`, `id-token: write`). A red suite blocks the upload, and the tag is left in place: fix forward with a new tag, or re-run the failed jobs if the failure was flaky |
| `pages.yml` | push to `main`, or manual | builds the JupyterLite playground + mkdocs site, deploys to Pages |
| `opt-in-tests.yml` | Mondays 05:17 UTC; manual; called by `release.yml` (`workflow_call`) | the `slow`, `reference`, `replication` and `benchmark` markers that the default `pytest` deselects, on ubuntu / Python 3.12 (job `opt-in`, about an hour on a shared runner; it gates the release). A second job explicitly selects the `showcase` suite (`notebooks/*.py` and `notebooks/course/*.py`) on the schedule and on demand only; frozen `curso/notebooks` editions use their separately validated environments. The notebook execution test accounted for 43 of the 74 local minutes in the measured 2026-10-03 run: 115 passed, 9 skipped. |

**There is exactly one publishing workflow.** A second one (`publish.yml`) used to exist on
the same `v*` trigger; only `release.yml` is registered with the PyPI trusted publisher, so
`publish.yml` failed on every single tag while publishing nothing. It was deleted in 1.3.1.
If you ever see two PyPI workflows again, one of them is wrong.

Both tiers also check native and Windows-target typing plus release gates
on Python 3.11, 3.12 and 3.14. Additional jobs check the minimum dependency
versions, a clean wheel installation, Pyodide, deterministic benchmarks
and a strict documentation build. See [the workflow](.github/workflows/ci.yml)
for the exact selections.

### Qualify a candidate without deploying it

A push to a new branch named `ci/release-<version>` runs the full CI matrix
on that commit. The branch is public. This event leaves Pages and PyPI alone.
For the slow tests, dispatch `opt-in-tests.yml` at the same ref and verify that
both workflows report the intended commit. A PR build can use a merge commit.

Regenerate the gallery in a disposable checkout with
`python tools/render_examples_gallery.py`. Some examples write into the tree.
Review the statuses, keep the English and Spanish summaries in sync and run
`python tools/release_check.py --examples --pyodide`. Gate 5 checks coverage
and statuses. The RR2010 exception requires a complete numerical report with
only the documented printed t statistic outside tolerance. The gallery
retains the failure. The online ShiftShareSE test uses
`PUREMACRO_SHIFTSHARESE_ADH` or CRAN and is outside the local baseline.

## 2. The gate

`tools/release_check.py` is the pre-tag check. Six gates run by default, two are opt-in:

| gate | what it proves | notes |
|---|---|---|
| 1 test baseline | pytest `FAILED` + `ERROR` node ids are a subset of `tests/known_failures.json` | Empty since 4.4.0, which resolved the eleven entries carried from 4.2.0. A new entry needs a reason, a workaround and CI evidence; prefer fixing the test or the code. CI runs plain pytest, so any entry keeps CI red on every platform. Recovered cases are reported for removal. Setup errors count. The wall-clock budget is 5400 s, overridable with `PUREMACRO_BASELINE_TIMEOUT_S`; complete runs take tens of minutes. |
| 2 Pyodide contract | `tests/test_pyodide_compat.py` green | static check of the import contract |
| 3 public API snapshot | regenerated API == `tests/fixtures/public_api_snapshot.json` | the fixture is the count (404 modules with `__all__`, 285 result classes at 3.4.0); the gate prints every symbol that moved |
| 4 version sync | `pyproject.toml` == `puremacro/__init__.py` == `CHANGELOG.md` == `CITATION.cff` == the wheel pin in `playground/jupyter_lite_config.json` | all five |
| 7 min-Python syntax | every `.py` under `puremacro/`, `tools/` and `tests/` parses on the `requires-python` floor (3.11) | `ast.parse(feature_version=(3, 11))` plus a PEP 701 f-string scan (quote reuse, backslashes and comments inside `{...}`), and a real `compile()` under `python3.11` when one is on PATH. Gates 1–6 run under whatever interpreter invokes the script, so a 3.11-only SyntaxError passed all of them while every 3.11 CI leg died at collection. `notebooks/` is not scanned: jupytext sources may carry bare `%magics`. Seconds |
| 8 floor mypy | `mypy puremacro --ignore-missing-imports` under a Python 3.11 interpreter with its own resolved dependencies, once natively and once with `--platform win32` | Default-on in the full gate; `--no-tests --mypy-floor` adds it to the fast run (a few minutes). The interpreter is found through `$PUREMACRO_FLOOR_PYTHON`, the running interpreter, `.venv311/` in the repo, or `python3.11` on PATH, and the gate fails with setup instructions when none exists. `v5.4.0` and `v6.0.0` both passed every local gate and then failed only the three Python 3.11 CI legs on typing (NumPy 2.4 stubs; one `np.sqrt(max(0.0, quad))` overload in 6.0.0), two hours after the tag was public. Gates 1 to 7 run under one interpreter and cannot see that |
| 5 examples gallery | `--examples` | reads `docs/examples_gallery.json`. A FAIL entry listed in `tests/known_example_failures.json` whose recorded reason starts with the entry's `reason_prefix` is reported as a known, documented FAIL and does not fail the gate; any other FAIL, including a listed example whose reason drifted, still fails it, and a listed example that now passes is reported for removal. The one entry is the RR2010 example, whose published t-statistic rounding miss is documented in `docs/research_benchmarks.md`; the example still exits nonzero and the gallery still records it as FAIL |
| 6 Pyodide smoke | `--pyodide` | builds the wheel and boots a real Pyodide kernel |

```bash
python tools/release_check.py                 # the six defaults
python tools/release_check.py --no-tests      # fast: gates 2, 3, 4 and 7, seconds
python tools/release_check.py --pyodide       # add the real-kernel smoke test
```

Gate 1 explicitly selects `not network and not slow`. This overrides pytest's
default selection, so the local release baseline also includes tests marked
`reference`, `replication` or `benchmark` unless they carry an excluded marker.
Ordinary CI pytest deselects all five opt-in groups; `opt-in-tests.yml` covers
the additional groups separately. The local gate can therefore take longer and
require more optional fixtures than ordinary pytest. A pytest failure whose
node IDs cannot be read from the summary fails the gate; it never counts as an
empty failure baseline.

Install `puremacro[dev]` for the full release suite. Its public upgrade checks
require mypy and fail on missing public features or tools. The optional
Colab teaching-copy check uses `PUREMACRO_TEACHING_ROOT`; that checkout is not
required by public CI. Downstream research tests live outside the public suite.
Mypy runs as a dedicated CI step on Ubuntu with Python 3.11, 3.12 and 3.14,
and inside the test suite on every leg. Type failures block publication.
When runtime NumPy is 2.6 or newer, `tools/ci_typing.py` gives mypy a
separate interpreter with NumPy 2.5.5. NumPy 2.6.0's type definitions
infer scalar draws for some array shapes in the existing state-space code.
The numerical suite still runs against the installed NumPy. To reproduce
the typing environment locally, install the development dependencies and
`numpy==2.5.5` in a separate Python 3.12+ environment and set
`PUREMACRO_MYPY_PYTHON` to its Python executable for the pytest checks.
Pass the same executable to `mypy puremacro --python-executable` for the
native and `--platform win32 --no-incremental` runs. Python 3.11 uses
its own resolved NumPy in both steps.
The author's manuscript attestation is checked only when
`PUREMACRO_JOSS_SUBMISSION=1`; publishing a package does not certify readiness
to submit the JOSS paper or authorize removing its outstanding author comments.

> Gate 4 reads **five** version-bearing files. `CITATION.cff` was added to it after it
> silently went stale at 1.3.0 while the package shipped 1.3.1 — three files were bumped
> and the fourth was not, and nothing in the release path noticed. The playground wheel
> pin followed at 3.4.0: `build_playground.sh` rewrites it from the wheel it builds, so
> the deployed site never lagged, but the tracked file read 1.9.0 while the package
> shipped 3.3.0. If you add a sixth place the version is written, add it to
> `gate_version_sync` at the same time.

**When Gate 3 fails** it prints the exact symbols added or removed. If the change is
intended, regenerate the fixture **from a clean copy of the commit**, not from the live
working tree (a synced tree can carry modules that are not in git, and they would be
baked into the fixture):

```bash
rm -rf /tmp/pm-clean && mkdir /tmp/pm-clean && git archive HEAD | tar -x -C /tmp/pm-clean
cd /tmp/pm-clean && PYTHONPATH=. python -c "import sys, json, pathlib; sys.path.insert(0, 'tests'); \
from test_public_api import collect_current_api; \
pathlib.Path('tests/fixtures/public_api_snapshot.json').write_text(json.dumps(collect_current_api(), indent=2) + '\n')"
cp /tmp/pm-clean/tests/fixtures/public_api_snapshot.json tests/fixtures/
```

Commit that as its own change and say in the message *why* the surface moved — a widened
API and a renamed one look identical in the diff otherwise.

**When Gate 7 fails** it names the file and line. The usual cause is an f-string that
only Python 3.12 accepts: a string inside `{...}` that reuses the f-string's own quote,
or a backslash inside `{...}` (`f"{s.replace('_', r'\_')}"` is the one that took the
3.11 CI legs down before 3.4.0). Hoist the expression into a local first.

## 3. Cutting a release

Everything here is local and reversible until step 7.

1. **Land the work on `main`.** Nothing else in this list matters if the fix you are
   releasing is not in the commit you are about to tag. See §4.
2. **Write the CHANGELOG section** — `## X.Y.Z (YYYY-MM-DD)`, a one-line summary in bold,
   then `### Added` / `### Fixed` / `### Internal` / `### Known issues`. Describe what a
   user can now do, or now no longer trips over.
3. **Bump the version in all five places:** `pyproject.toml`, `puremacro/__init__.py`,
   the CHANGELOG heading, **`CITATION.cff`**, and the wheel pin in
   `playground/jupyter_lite_config.json` (`./wheels/puremacro-X.Y.Z-py3-none-any.whl`).
   A pre-release is written `X.Y.ZaN`, `X.Y.ZbN` or `X.Y.ZrcN` in all five, and the
   gate's version check accepts those forms. Update `date-released` in
   `CITATION.cff` when bumping the version. Replace the previous release DOI
   with the DOI reserved for this version, or omit the field until registration.
4. **Run the gate:** `python tools/release_check.py`. All six must pass. Gate 8 runs
   mypy under a Python 3.11 environment with the package installed (one-time setup in
   §4, "The local gate runs on one Python and one platform"); while iterating,
   `python tools/release_check.py --no-tests --mypy-floor` gives the fast gates plus
   Gate 8 in minutes.
5. **Sanity-build and inspect the artifact**, because this is the last point at which a
   mistake is free. Build from a clean export, not from the live tree: setuptools seeds
   the sdist from a stale, gitignored `puremacro.egg-info/SOURCES.txt` when one is
   present, and a live-tree build here once produced a 110 MB sdist carrying
   `playground/dist/`, `tests/` and `notebooks/` (and `matlab/`, removed in 4.0.0),
   plus a 9 MB wheel with 63
   research PNGs — nothing like the 4 MB / 3.4 MB artifacts `release.yml` ships from a
   fresh checkout.
   ```bash
   rm -rf /tmp/pm-build && mkdir /tmp/pm-build && git archive HEAD | tar -x -C /tmp/pm-build
   (cd /tmp/pm-build && python -m build && python -m twine check dist/*)
   python - <<'EOF'
   import zipfile, glob
   z = zipfile.ZipFile(glob.glob("/tmp/pm-build/dist/*.whl")[0])
   names = z.namelist()
   print(len(names), "entries;", sum(n.endswith(".png") for n in names), "png (expect 0)")
   print(sorted(n for n in names if n.endswith("__init__.py"))[:5])
   EOF
   ```
   Confirm the wheel really contains the module you just wrote. A file that was never
   `git add`ed is in your working tree, in your tests, and **not** in the wheel — and
   `git archive` is exactly what makes that visible.
6. **Tag, annotated, on the exact commit you verified:**
   ```bash
   git log --oneline -1                      # is this really the commit?
   git tag -a vX.Y.Z -m "puremacro X.Y.Z ..."
   ```
7. **Push — this is the irreversible step.** Push `main` first, wait for its CI run to
   finish green, and only then push the tag. The `v6.0.0` commit and tag went up in one
   push: GitHub cancelled the superseded `main` run after 93 seconds, so the tag's own
   `release.yml` run was the first full matrix to execute, and it failed. A tag is
   public the moment it is pushed, whether or not it ever publishes.
   ```bash
   git push origin HEAD:main
   gh run watch                              # wait for CI on main to pass
   git push origin refs/tags/vX.Y.Z          # ← fires release.yml: full CI, then PyPI
   ```
8. **Watch it land.** Publishing waits for the full CI matrix and opt-in tests
   on the tag. Shared runners can take over an hour; wait for successful
   completion rather than assuming a fixed duration. PyPI shows the version
   only after the publishing job succeeds:
   ```bash
   gh run list --workflow=release.yml --limit 1
   ```
9. **Verify from PyPI, not from your checkout:**
   ```bash
   python -m venv /tmp/v && /tmp/v/bin/pip install --no-cache-dir puremacro==X.Y.Z
   /tmp/v/bin/python -c "import puremacro; print(puremacro.__version__)"
   ```
   Expect a few minutes' lag: the JSON API shows the new version before pip's index CDN
   does, so an immediate `pip install` can still fail with *"no matching distribution"*.
   That is propagation, not a failed release.
10. **Align the public documentation with the published artifact.** Only after
    step 9 succeeds, update the published-version notices in both READMEs,
    `docs/index.md` and `docs/es/index.md`, and the
    [public landing page](https://jorgealonsoortiz.work/puremacro/).
    Distinguish the PyPI release from unreleased source-tree work; a tag, changelog
    heading or successful local build does not establish publication. Check the
    installation links, trade/API migration guidance, citation version and any
    capability claims changed by this release. For a published prerelease, keep
    the default stable install and its version-specific citation. Add the exact
    candidate pin and its versioned PyPI URL to the existing candidate notice.
    Prefer links to the evidence
    inventories over manually maintained test/example counts.

    Keep the course edition separate. Do not update its package pins or claim
    that its browser labs match the current library until that migration has
    been executed and checked. See `curso/notebooks/README.md` for its base
    environment and optional development sections.

    Run `mkdocs build --strict` for the final documentation, then verify the
    deployed entry pages after the Pages workflow finishes. PyPI's rendered
    README comes from the uploaded distribution; changing GitHub's README
    alone does not update the existing PyPI release description.

## 4. The traps, all of which have actually bitten

**A tag is a commit, not a branch.** `v1.3.0` was created, then a fix landed, then the tag
was pushed — still pointing at the pre-fix commit. The release workflow published exactly
what the tag pointed at, and the shipped 1.3.0 lacked the fix it was cut for. **Before
pushing any tag:** `git merge-base --is-ancestor <fix-commit> vX.Y.Z && echo OK`.

**PyPI is append-only.** A version can be yanked but never replaced or re-uploaded. If a
release goes out wrong, the only remedy is another version number — which is why 1.3.0 was
followed within the hour by 1.3.1. Yanking hides a release from resolvers; it does not free
the version string.

**A green local suite is not a green CI.** Dependencies are floors, not pins
(`pandas>=2.0`), so CI resolves the newest release while your machine sits on whatever it
installed months ago. `runtime.store` was broken on pandas 3 for two releases while every
local run was green. Before a release, check CI on `main` — and when a subsystem is
version-sensitive, test against the resolved version deliberately:
```bash
python -m venv /tmp/pd3 && /tmp/pd3/bin/pip install "pandas==3.0.5" numpy scipy matplotlib pytest requests
PYTHONPATH=$PWD /tmp/pd3/bin/python -m pytest tests/ -q -k "<subsystem>"
```

**Shipping a known bug is a decision, not an accident.** If you release with something
broken, put it under `### Known issues` in that version's CHANGELOG section, name the
workaround, and name the version that will fix it. A user should find it in the changelog,
not in a traceback.

**The changelog must describe the artifact, not the branch.** When a fix slips to the next
version, move its entry too. 1.3.0's section was edited after the fact to stop claiming a
fix that only shipped in 1.3.1.

**The local gate runs on one Python and one platform; CI runs on three of each.** The
`v5.4.0` tag passed all five local gates on macOS/Python 3.13 and then failed five of the
nine CI legs. All three Python 3.11 legs failed the typing gate: NumPy 2.5 requires Python
3.12, so the 3.11 legs resolve NumPy 2.4, whose stubs type `np.linalg.qr(..., mode="r")`
as a `QRResult` tuple and `ndarray.any(axis=1)` as `numpy.bool | ndarray` (nine errors in
five files; zero on 3.12 and 3.13). All three Windows legs failed on Windows-only paths:
`curso/tools/construir_sitio.py` read UTF-8 lab pages with the cp1252 default encoding,
mypy on Windows flagged the POSIX-only `resource` and `os.sysconf` fallbacks, and one test
compared raw `os.readlink` output, which Windows returns in the `\\?\` extended-length
form. 5.4.1 followed within the day; the numerical results did not change. Before tagging,
run mypy under the oldest supported interpreter with its own resolved dependencies, and
once more as Windows:
```bash
python3.11 -m venv /tmp/py311 && /tmp/py311/bin/pip install -e ".[dev]"
/tmp/py311/bin/python -m mypy puremacro --ignore-missing-imports
/tmp/py311/bin/python -m mypy puremacro --ignore-missing-imports --platform win32
```
Gate 8 runs exactly these two mypy commands and is default-on in the full gate, so the
recipe above is now the one-time environment setup rather than a step to remember. The
gate looks for `$PUREMACRO_FLOOR_PYTHON`, then the running interpreter, then a repo-local
`.venv311/` (ignored by its own `.gitignore`), then `python3.11` on PATH:
```bash
uv python install 3.11 && uv venv .venv311 --python 3.11
uv pip install --python .venv311/bin/python -e ".[dev,notebooks]"
python tools/release_check.py --no-tests --mypy-floor
```
`uv python install 3.11` provides the interpreter when none is installed, and `uv venv` /
`uv pip install --python ...` are drop-in equivalents of `venv` and `pip`. For text files
that CI touches on Windows, pass `encoding="utf-8"` explicitly; `PYTHONIOENCODING` covers
only stdio.

## 5. What only you can do

- Authorize the push and the publish.
- PyPI account actions: the trusted publisher is registered for
  `jalonso1979/puremacro` + workflow `release.yml` + environment `pypi`. Changing the repo
  name, the workflow filename, or the environment name breaks publishing until the
  publisher entry is updated to match.
- GitHub settings: Pages source, branch protection, environment approvals.
- Yanking a bad release on PyPI.

## 6. JOSS submission

The manuscript (`paper/paper.md`) describes the **7.3.0** JOSS Reference Release
(`1,111` package modules, `893` shippable modules, `28,613` default-collected
tests, and `141` validation checks across `21` subsystems). Tag and publish
`v7.3.0` on PyPI, archive it on Zenodo, and confirm the public development
history, research-use evidence and final human disclosures before submitting on
or after **January 25, 2027**. A package release and a journal submission are
separate decisions. Requirements last checked on 2026-12-25.
[JOSS submission and screening criteria](https://joss.readthedocs.io/en/latest/submitting.html)

### 6.1 Manuscript and supporting files

The source is `paper/paper.md`, with bibliography `paper/paper.bib` and three
figure files. JOSS specifies 750–1,750 words and sections for summary, need,
state of the field, software design, research impact and AI use. The repository
checks these sections, metadata, word count, citations, figure files and links.
Read the rendered proof as well. [JOSS paper format](https://joss.readthedocs.io/en/latest/paper.html)

### 6.2 Author review

The author should confirm ORCID `0000-0002-5941-9928`, affiliation, author list,
financial support, sponsor involvement, potential conflicts and related papers.
Review the AI disclosure across the private development period and public history.
Commit trailers identify some tools and versions. Others can only be recovered
from the author's records. State how human review, editing and validation were
performed and who made the core design decisions. Resolve the `AUTHOR` comment
after confirming those facts. JOSS reserves conversational exchanges with
editors and reviewers to the authors, with an exception for translation.
[JOSS author policies](https://joss.readthedocs.io/en/latest/submitting.html#ai-usage-policy)

### 6.3 Public history and research use

JOSS screens for more than six months of active public development. GitHub records
repository creation on June 1, 2026, a first commit dated July 20, a first GitHub
Release on August 15 and a first pull request on August 31. Visibility on July 20
is unverified. The Sigstore certificate for the PyPI 0.93.0 wheel identifies the
PureMacro repository as public at `refs/tags/v0.93.0`. Its transparency log entry
is dated July 24, 2026 at 18:32:44 UTC. Using that documented point,
**January 25, 2027** is the first full calendar day beyond six months. Confirm
that active public development spans the period through submission. Private monorepo work
predates the public record.
[PyPI wheel provenance](https://pypi.org/integrity/puremacro/0.93.0/puremacro-0.93.0-py3-none-any.whl/provenance) ·
[Sigstore certificate field definitions](https://github.com/sigstore/fulcio/blob/main/docs/oid-info.md) ·
[Repository metadata](https://api.github.com/repos/jalonso1979/puremacro) ·
[Initial commit](https://github.com/jalonso1979/puremacro/commit/bb9a3bc13eddad2fa88b95b23fbdc920e587c02a) ·
[First GitHub Release](https://github.com/jalonso1979/puremacro/releases/tag/v1.0.0) ·
[First pull request](https://github.com/jalonso1979/puremacro/pull/1)

The author uses PureMacro in several research papers. For submission, record
which released version and methods produced a result in at least one of those
papers, and cite a public paper or replication archive where available. For
unpublished work the author can demonstrate the workflow privately to the
editors. The manuscript also documents a released SCF calibration example
and classroom use. [JOSS pre-review screening](https://joss.readthedocs.io/en/latest/submitting.html#pre-review-screening-criteria)

A search of the public review tracker for PureMacro returned no issue on
2026-12-03. An application awaiting editorial processing can precede a public
issue. Check the corresponding author's submission dashboard before filing.
[Public review tracker](https://github.com/openjournals/joss-reviews/issues?q=PureMacro)

### 6.4 Software archive

After successful review, follow the handling editor's instructions to tag the
reviewed version, archive that version with Zenodo or figshare, and supply its
version-specific DOI. The manuscript draft can be built before this step.
[JOSS review process](https://joss.readthedocs.io/en/latest/submitting.html#review-process)

After the first manual Zenodo deposit, select **New version** on that record
for each subsequent archive. To include the release DOI in the tagged
`CITATION.cff`, reserve it in that draft before tagging. Upload the source
from the published tag to the same draft and set the version to match.
Once the DOI resolves, verify the version and files on its landing page,
then update the English and Spanish release citations. For a tag that
predates its DOI, update the matching citation metadata on the development
branch and preserve the original tag. The concept
DOI links all releases in the same series. [Zenodo DOI versioning](https://support.zenodo.org/help/en-gb/1-upload-deposit/97-what-is-doi-versioning)

### 6.5 Refresh release evidence

Check out the revision the manuscript will describe, install its development
dependencies and record the commit hash. The manuscript counts were refreshed on
the `v7.3.0` release tree (`1,111` `puremacro/**/*.py` modules, `455,880` lines
of Python, `893` shippable modules, `28,613` default / `28,888` total collected
tests, `141` validation checks across `21` subsystems, `77` showcase notebook
pairs and `53` Dynamic Models tutorial pairs). Run the following commands on the
final tagged checkout to record the commit hash and refresh commit-trailer
counts. The first two pytest commands count collection, not passes.

```bash
git rev-parse HEAD
git ls-files 'puremacro/*.py' | wc -l
git ls-files -z 'puremacro/*.py' | xargs -0 cat | wc -l
python -m pytest --collect-only -q tests/ | tail -1
python -m pytest --collect-only -q -m "" tests/ | tail -1
python -c "import sys; sys.path.insert(0, 'tests'); from test_pyodide_compat import _shippable_modules; print(len(_shippable_modules()))"
python -c "from puremacro.validation import scorecard; s = scorecard(); print(len(s), s.subsystem.nunique(), s.mechanism.value_counts().to_dict()); assert s.passed.all()"
git ls-files 'notebooks/[0-9][0-9]_*.ipynb' | grep -v '_es\.ipynb$' | wc -l
git ls-files 'notebooks/course/*.ipynb' | wc -l
git rev-list --count HEAD
git log HEAD -i --grep='co-authored-by: claude' --oneline | wc -l
git log HEAD --format='%aN' | grep -Fxc 'google-labs-jules[bot]'
```

Check that each English showcase notebook has a Spanish counterpart before
updating the pair count. If the scorecard changes, regenerate
`paper/scorecard.png` using `PYTHONPATH=. python paper/make_scorecard_fig.py`
and refresh the other two figures and their labels with
`python paper/generate_joss_figures.py`. Rerun `python tools/pyodide_gallery.py`
to measure a development wheel. For the December 3 paper result, download
`puremacro==6.7.0` from PyPI with `pip download --no-deps --only-binary=:all:`,
then pass the downloaded wheel via `--wheel PATH --json result.json`.
The 8,421,688-byte wheel had SHA-256
`f1b24392c26a8a01e3dd62ef2d77cf812835b39c90988d201350d885ebb372f9`.
All 116 cases passed in Node-hosted Pyodide 0.28.3 without package preloads.
[Published release files](https://pypi.org/project/puremacro/6.7.0/#files)

The two bibliography entries previously marked for verification were checked
against the publisher and the versioned software release on 2026-12-03.
[Krusell and Smith (1998)](https://www.journals.uchicago.edu/doi/10.1086/250034) ·
[Dolo 0.4.9.20](https://pypi.org/project/dolo/0.4.9.20/)

### 6.6 Build the proof and submit

For pull requests that change the manuscript, the **JOSS manuscript** workflow
compiles a proof with the Open Journals draft action. Download `joss-draft`
from the workflow run to review the PDF for that revision.

From the repository root, run the local paper checks and compile a draft in a
scratch copy of the manuscript directory.

```bash
python -m pytest -q tests/test_paper.py tests/test_e2e_upgrade.py -k 'test_paper or f15'
paper_build=$(mktemp -d)
cp -R paper/. "$paper_build/"
docker run --rm --volume "$paper_build:/data" --user "$(id -u):$(id -g)" \
  --env JOURNAL=joss openjournals/inara
```

A local build without Docker can use the Inara source tree, Pandoc, TeX Live
with `latexmk` and LuaLaTeX, the upstream Hack TrueType fonts, and the Libre
Franklin fonts bundled with Inara. Set `inara_src` and `hack_ttf` to their
absolute paths. The December 3 proof used Inara revision `0769697` and Hack
v3.003. [Inara](https://github.com/openjournals/inara) ·
[Hack](https://github.com/source-foundry/Hack)

```bash
paper_build=$(mktemp -d)
cp -R paper "$paper_build/paper"
cp -R "$inara_src/resources" "$paper_build/oj"
cp -R "$inara_src/data" "$paper_build/oj/data"
cd "$paper_build/paper"
export OSFONTDIR="$hack_ttf:$inara_src/fonts/libre-franklin"
pandoc --data-dir=../oj/data --defaults=shared --defaults=pdf \
  --defaults=../oj/joss/defaults.yaml --resource-path=.:../oj \
  --variable=joss --variable=draft:true --metadata=draft:true paper.md
```

On the final submission revision, update the front-matter date and run
`PUREMACRO_JOSS_SUBMISSION=1 python -m pytest -q tests/test_e2e_upgrade.py -k f15`
from the repository root. This opt-in test detects unresolved author comments.
The author completes the journal form after reviewing the proof and confirming
the history, research evidence and disclosures. [JOSS submission form](https://joss.theoj.org/papers/new)

### 6.7 Bundled third-party data

Reviewers check the licences of bundled data. Version 5.2.0 restored the trade
library with a new OECD ICIO table (2023 edition, reference year 2019). Its source,
aggregation, attribution, terms and checksums are documented in
`puremacro/trade/_datafiles/SOURCES.md`; the old 4.x fixture remains removed.
Other packaged data include public-statistics extracts
(`puremacro/datasets/data/`, `puremacro/dsge/_sw07_data.csv`), replication inputs
with their published sources, and reference outputs computed by puremacro's own
tools.

Before bundling any third-party table, record its publisher, source page, terms, what was
changed and the SHA-256 in a `SOURCES.md` next to it, state that the MIT licence covers
puremacro's code and not the data, and carry any acknowledgment requirement of the
publisher's terms forward to redistributors.

## Representative examples from the installed wheel

Run `python tools/check_installed_examples.py dist/puremacro-*.whl` after
building. It creates a fresh environment with base dependencies only, runs
from outside the checkout with isolated Python imports, and verifies the
installed package path and version. The workflows cover exact-diffuse Kalman
filtering, GMM, compounded historical risk, and the bundled fiscal and tariff
briefs with Spanish output and artifact hashes. For the 7.0 candidate they
also verify a two-period VAR constraint and the variance of a yield spread
against the factor covariance from a point forecast. Network access
is blocked during the examples. CI runs this separately from the long test
matrix; publication repeats it on the exact wheel about to be uploaded.
This is a small packaging gate; full notebook execution and reference
validation remain separate requirements. Native and Windows-target mypy
now run before the long numerical tests, so portability failures surface early.
