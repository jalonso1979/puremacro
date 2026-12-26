"""tools/release_bump.py — stdlib-only atomic version & citation synchronizer.

Supports the two distinct phases of RELEASING.md §3 without third-party
dependencies:

1. Pre-tag preparation (`--prepare X.Y.Z [--date YYYY-MM-DD] [--doi DOI]`):
   Atomically updates all 5 Gate-4 version-bearing files:
     - pyproject.toml (`version = "X.Y.Z"`)
     - puremacro/__init__.py (`__version__ = "X.Y.Z"`)
     - CHANGELOG.md (`## Unreleased` -> `## X.Y.Z (YYYY-MM-DD)`, or updates /
       prepends the top `## X.Y.Z (YYYY-MM-DD)` heading)
     - CITATION.cff (`version: X.Y.Z`, `date-released: YYYY-MM-DD`, and sets
       or clears `doi:` so a prior release's Zenodo DOI never carries over)
     - playground/jupyter_lite_config.json (`./wheels/puremacro-X.Y.Z-py3-none-any.whl`)
   With `--check`, also runs `tools/release_check.py --no-tests`.

2. Post-PyPI publication (`--post-publish X.Y.Z [--date YYYY-MM-DD] [--doi DOI]`):
   Atomically updates published version notices and citation blocks across:
     - README.md
     - README.es.md
     - docs/index.md
     - docs/es/index.md
     - CITATION.cff (`doi:` field when `--doi` is supplied)

All target transformations are validated and computed in memory before any file
is touched on disk, and writes use same-directory tempfiles + `os.replace` so a
validation failure leaves zero partial edits.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent

_PEP440_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_CONCEPT_DOI = "10.5281/zenodo.24791177"


def validate_version(version: str) -> str:
    """Validate PEP 440 release or pre-release version string (`X.Y.Z` or `X.Y.Z{a,b,rc}N`)."""
    v = version.strip()
    if not _PEP440_VERSION_RE.match(v):
        raise ValueError(
            f"invalid version {version!r}; expected X.Y.Z or X.Y.Z{{a,b,rc}}N (e.g. 7.2.0, 7.3.0a1)"
        )
    return v


def validate_iso_date(raw: str | None) -> str:
    """Validate `YYYY-MM-DD` date string (defaulting to today in local/UTC ISO format)."""
    if raw is None:
        return date.today().isoformat()
    s = raw.strip()
    if not _ISO_DATE_RE.match(s):
        raise ValueError(f"invalid ISO date {raw!r}; expected YYYY-MM-DD")
    date.fromisoformat(s)
    return s


def validate_doi(raw: str | None) -> str | None:
    """Normalize and validate an optional Zenodo/DataCite DOI (`10.xxxx/...`)."""
    if raw is None:
        return None
    s = raw.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):].strip()
    if not _DOI_RE.match(s):
        raise ValueError(f"invalid DOI {raw!r}; expected 10.<registrant>/<suffix>")
    return s


def _transform_pyproject(text: str, version: str, path: Path) -> str:
    new_text, count = re.subn(
        r'^(version\s*=\s*")([^"]+)(")',
        rf"\g<1>{version}\3",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f'could not locate `version = "..."` in {path}')
    return new_text


def _transform_init(text: str, version: str, path: Path) -> str:
    new_text, count = re.subn(
        r'^(__version__\s*=\s*")([^"]+)(")',
        rf"\g<1>{version}\3",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f'could not locate `__version__ = "..."` in {path}')
    return new_text


def _transform_changelog(text: str, version: str, rel_date: str, path: Path) -> str:
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if text.endswith("\r\n") else "\n"
    target_heading = f"## {version} ({rel_date}){newline}"

    for idx, line in enumerate(lines):
        m_unrel = re.match(r"^##\s+\[?unreleased\]?(?:\s+.*)?$", line.strip(), flags=re.IGNORECASE)
        if m_unrel:
            lines[idx] = target_heading
            return "".join(lines)

        m_ver = re.match(r"^##\s+(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)\b(.*)$", line.strip())
        if m_ver:
            found_ver = m_ver.group(1)
            if found_ver == version:
                lines[idx] = target_heading
                return "".join(lines)
            # Top version heading is older: insert a fresh release heading above it.
            stub = (
                f"## {version} ({rel_date}){newline}{newline}"
                f"### Changed{newline}{newline}"
                f"- Release {version}.{newline}{newline}"
            )
            lines.insert(idx, stub)
            return "".join(lines)

    raise ValueError(f"no `## Unreleased` or `## X.Y.Z` heading found in {path}")


def _transform_citation_cff(
    text: str,
    *,
    version: str | None,
    rel_date: str | None,
    doi: str | None,
    clear_stale_doi: bool,
    path: Path,
) -> str:
    out = text
    if version is not None:
        out, v_count = re.subn(
            r'^(version:\s*)("?)([0-9][^"\s]*)\2(\s*)$',
            rf"\g<1>\g<2>{version}\g<2>\4",
            out,
            count=1,
            flags=re.MULTILINE,
        )
        if v_count != 1:
            raise ValueError(f"could not locate `version:` in {path}")

    if rel_date is not None:
        if re.search(r"^date-released:\s*\S+\s*$", out, flags=re.MULTILINE):
            out, _ = re.subn(
                r"^(date-released:\s*)(\S+)(\s*)$",
                rf"\g<1>{rel_date}\3",
                out,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            out, ins = re.subn(
                r"^(version:\s*[^\r\n]+\r?\n)",
                rf"\g<1>date-released: {rel_date}\n",
                out,
                count=1,
                flags=re.MULTILINE,
            )
            if ins != 1:
                raise ValueError(f"could not insert `date-released:` in {path}")

    if doi is not None:
        if re.search(r'^doi:\s*"?[^"\r\n]+"?\s*$', out, flags=re.MULTILINE):
            out, _ = re.subn(
                r'^(doi:\s*)("?)[^"\r\n]+\2(\s*)$',
                rf'\g<1>"{doi}"\3',
                out,
                count=1,
                flags=re.MULTILINE,
            )
        elif re.search(r"^date-released:\s*[^\r\n]+\r?\n", out, flags=re.MULTILINE):
            out, _ = re.subn(
                r"^(date-released:\s*[^\r\n]+\r?\n)",
                rf'\g<1>doi: "{doi}"\n',
                out,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            out, _ = re.subn(
                r"^(version:\s*[^\r\n]+\r?\n)",
                rf'\g<1>doi: "{doi}"\n',
                out,
                count=1,
                flags=re.MULTILINE,
            )
    elif clear_stale_doi:
        out = re.sub(r'^doi:\s*"?[^"\r\n]+"?\s*\r?\n', "", out, count=1, flags=re.MULTILINE)

    return out


def _transform_playground_config(text: str, version: str, path: Path) -> str:
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"expected top-level JSON object in {path}")
    wheel_url = f"./wheels/puremacro-{version}-py3-none-any.whl"
    addon = cfg.get("PipliteAddon")
    if not isinstance(addon, dict):
        addon = {}
        cfg["PipliteAddon"] = addon
    addon["piplite_urls"] = [wheel_url]
    return json.dumps(cfg, indent=2) + "\n"


def _transform_readme_en(text: str, *, version: str, rel_date: str, doi: str | None, path: Path) -> str:
    year = rel_date[:4]
    active_doi = doi or _CONCEPT_DOI
    status_line = (
        f"**Status checked {rel_date}:** **{version}** is published on "
        f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
        f"Install with `python -m pip install puremacro=={version}`."
    )
    out, n_status = re.subn(
        r"^\*\*(?:Status checked [^*]+|Version guide):\*\*.*$",
        status_line,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n_status != 1:
        raise ValueError(f"could not locate status/version banner in {path}")

    if doi is not None:
        citation_block = (
            "**Citing PureMacro**\n\n"
            f"For {version}, use the [citation metadata]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            "or cite this release directly:\n\n"
            f"> Alonso Ortiz, J. ({year}). *puremacro: Macroeconometrics and structural modeling in Python* "
            f"(Version {version}) [Computer software]. Zenodo. <https://doi.org/{active_doi}>\n\n"
            f"For a reference to the project across releases, use the "
            f"[DOI for all versions](https://doi.org/{_CONCEPT_DOI})."
        )
    else:
        citation_block = (
            "**Citing PureMacro**\n\n"
            f"For {version}, use the [citation metadata]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            "and name the exact version in your paper. For a reference to the project across releases, "
            f"use the [Zenodo concept DOI for all versions](https://doi.org/{_CONCEPT_DOI}):\n\n"
            f"> Alonso Ortiz, J. ({year}). *puremacro: Macroeconometrics and structural modeling in Python* "
            f"(Version {version}) [Computer software]. Zenodo. <https://doi.org/{_CONCEPT_DOI}>"
        )

    out, n_cite = re.subn(
        r"\*\*Citing PureMacro\*\*\n+.*?(?=\n\| Start with your task \|)",
        citation_block + "\n",
        out,
        count=1,
        flags=re.DOTALL,
    )
    if n_cite != 1:
        raise ValueError(f"could not locate `**Citing PureMacro**` section in {path}")

    out = re.sub(
        r"The \*\*\d+\.\d+\.\d+[0-9A-Za-z.]* source tree\*\*",
        f"The **{version} source tree**",
        out,
        count=1,
    )
    return out


def _transform_readme_es(text: str, *, version: str, rel_date: str, doi: str | None, path: Path) -> str:
    year = rel_date[:4]
    active_doi = doi or _CONCEPT_DOI
    status_line = (
        f"**Estado comprobado {rel_date}:** **{version}** está publicada en "
        f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
        f"Instálela con `python -m pip install puremacro=={version}`."
    )
    out, n_status = re.subn(
        r"^\*\*(?:Estado comprobado [^*]+|Guía de versiones):\*\*.*$",
        status_line,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n_status != 1:
        raise ValueError(f"could not locate status/version banner in {path}")

    if doi is not None:
        citation_block = (
            "**Cómo citar PureMacro**\n\n"
            f"Para {version} use los [datos de la cita]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            "o cite directamente esta versión:\n\n"
            f"> Alonso Ortiz, J. ({year}). *puremacro: Macroeconometrics and structural modeling in Python* "
            f"(versión {version}) [Software]. Zenodo. <https://doi.org/{active_doi}>\n\n"
            f"Para citar el proyecto en su conjunto, use el "
            f"[DOI de todas las versiones](https://doi.org/{_CONCEPT_DOI})."
        )
    else:
        citation_block = (
            "**Cómo citar PureMacro**\n\n"
            f"Para {version} use los [datos de la cita]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            "e indique la versión exacta utilizada. Para citar el proyecto en todas sus versiones, "
            f"use el [DOI conceptual de Zenodo para todas las versiones](https://doi.org/{_CONCEPT_DOI}):\n\n"
            f"> Alonso Ortiz, J. ({year}). *puremacro: Macroeconometrics and structural modeling in Python* "
            f"(versión {version}) [Software]. Zenodo. <https://doi.org/{_CONCEPT_DOI}>"
        )

    out, n_cite = re.subn(
        r"\*\*Cómo citar PureMacro\*\*\n+.*?(?=\n\| Comience por su tarea \|)",
        citation_block + "\n",
        out,
        count=1,
        flags=re.DOTALL,
    )
    if n_cite != 1:
        raise ValueError(f"could not locate `**Cómo citar PureMacro**` section in {path}")

    out = re.sub(
        r"El \*\*código fuente \d+\.\d+\.\d+[0-9A-Za-z.]*\*\*",
        f"El **código fuente {version}**",
        out,
        count=1,
    )
    return out


def _transform_docs_index_en(text: str, *, version: str, rel_date: str, doi: str | None, path: Path) -> str:
    status_line = (
        f"**Status checked {rel_date}:** **{version}** is published on "
        f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
        f"Install with `python -m pip install puremacro=={version}`."
    )
    out, n_status = re.subn(
        r"^\*\*(?:Status checked [^*]+|Version guide):\*\*.*$",
        status_line,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n_status != 1:
        raise ValueError(f"could not locate status/version banner in {path}")

    if doi is not None:
        cite_row = (
            f"| **Cite the software** | Use the [citation metadata]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            f"for {version}, or copy/export the [Zenodo citation for {version}]"
            f"(https://doi.org/{doi}). |"
        )
    else:
        cite_row = (
            f"| **Cite the software** | Use the [citation metadata]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            f"for {version}, or cite the [Zenodo concept DOI for all versions]"
            f"(https://doi.org/{_CONCEPT_DOI}). |"
        )

    out, n_cite = re.subn(
        r"^\|\s*\*\*Cite the software\*\*\s*\|.*$",
        cite_row,
        out,
        count=1,
        flags=re.MULTILINE,
    )
    if n_cite != 1:
        raise ValueError(f"could not locate `| **Cite the software** |` row in {path}")
    return out


def _transform_docs_index_es(text: str, *, version: str, rel_date: str, doi: str | None, path: Path) -> str:
    status_line = (
        f"**Estado comprobado {rel_date}:** **{version}** está publicada en "
        f"[PyPI](https://pypi.org/project/puremacro/{version}/). "
        f"Instálela con `python -m pip install puremacro=={version}`."
    )
    out, n_status = re.subn(
        r"^\*\*(?:Estado comprobado [^*]+|Guía de versiones):\*\*.*$",
        status_line,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n_status != 1:
        raise ValueError(f"could not locate status/version banner in {path}")

    if doi is not None:
        cite_row = (
            f"| **Citar el software** | Use los [datos de la cita]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            f"para {version}, o copie/exporte la [referencia en Zenodo de {version}]"
            f"(https://doi.org/{doi}). |"
        )
    else:
        cite_row = (
            f"| **Citar el software** | Use los [datos de la cita]"
            f"(https://github.com/jalonso1979/puremacro/blob/v{version}/CITATION.cff) "
            f"para {version}, o cite el [DOI conceptual de Zenodo para todas las versiones]"
            f"(https://doi.org/{_CONCEPT_DOI}). |"
        )

    out, n_cite = re.subn(
        r"^\|\s*\*\*Citar el software\*\*\s*\|.*$",
        cite_row,
        out,
        count=1,
        flags=re.MULTILINE,
    )
    if n_cite != 1:
        raise ValueError(f"could not locate `| **Citar el software** |` row in {path}")
    return out


def _atomic_write_all(staged: list[tuple[Path, str]]) -> None:
    """Write every `(path, content)` pair via same-dir temporary files + `os.replace`."""
    temp_pairs: list[tuple[Path, Path]] = []
    try:
        for target, content in staged:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=str(target.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                    fh.write(content)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            temp_pairs.append((tmp_path, target))

        for tmp_path, target in temp_pairs:
            os.replace(tmp_path, target)
    finally:
        for tmp_path, _ in temp_pairs:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def prepare_release(
    repo_root: Path,
    version: str,
    *,
    rel_date: str | None = None,
    doi: str | None = None,
) -> list[Path]:
    """Atomically bump all 5 Gate-4 files in `repo_root` to `version`."""
    repo_root = Path(repo_root).resolve()
    ver = validate_version(version)
    iso_date = validate_iso_date(rel_date)
    norm_doi = validate_doi(doi)

    pyproject = repo_root / "pyproject.toml"
    init_py = repo_root / "puremacro" / "__init__.py"
    changelog = repo_root / "CHANGELOG.md"
    citation = repo_root / "CITATION.cff"
    playground_cfg = repo_root / "playground" / "jupyter_lite_config.json"

    required = (pyproject, init_py, changelog, citation, playground_cfg)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing Gate-4 file(s): {', '.join(missing)}")

    staged: list[tuple[Path, str]] = [
        (pyproject, _transform_pyproject(pyproject.read_text(encoding="utf-8"), ver, pyproject)),
        (init_py, _transform_init(init_py.read_text(encoding="utf-8"), ver, init_py)),
        (changelog, _transform_changelog(changelog.read_text(encoding="utf-8"), ver, iso_date, changelog)),
        (
            citation,
            _transform_citation_cff(
                citation.read_text(encoding="utf-8"),
                version=ver,
                rel_date=iso_date,
                doi=norm_doi,
                clear_stale_doi=(norm_doi is None),
                path=citation,
            ),
        ),
        (
            playground_cfg,
            _transform_playground_config(
                playground_cfg.read_text(encoding="utf-8"),
                ver,
                playground_cfg,
            ),
        ),
    ]

    _atomic_write_all(staged)
    return [p for p, _ in staged]


def post_publish_release(
    repo_root: Path,
    version: str,
    *,
    rel_date: str | None = None,
    doi: str | None = None,
) -> list[Path]:
    """Atomically update landing-page version/citation banners and `CITATION.cff` `doi:`."""
    repo_root = Path(repo_root).resolve()
    ver = validate_version(version)
    iso_date = validate_iso_date(rel_date)
    norm_doi = validate_doi(doi)

    readme_en = repo_root / "README.md"
    readme_es = repo_root / "README.es.md"
    index_en = repo_root / "docs" / "index.md"
    index_es = repo_root / "docs" / "es" / "index.md"
    citation = repo_root / "CITATION.cff"

    required = (readme_en, readme_es, index_en, index_es, citation)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing post-publish file(s): {', '.join(missing)}")

    staged: list[tuple[Path, str]] = [
        (
            readme_en,
            _transform_readme_en(
                readme_en.read_text(encoding="utf-8"),
                version=ver,
                rel_date=iso_date,
                doi=norm_doi,
                path=readme_en,
            ),
        ),
        (
            readme_es,
            _transform_readme_es(
                readme_es.read_text(encoding="utf-8"),
                version=ver,
                rel_date=iso_date,
                doi=norm_doi,
                path=readme_es,
            ),
        ),
        (
            index_en,
            _transform_docs_index_en(
                index_en.read_text(encoding="utf-8"),
                version=ver,
                rel_date=iso_date,
                doi=norm_doi,
                path=index_en,
            ),
        ),
        (
            index_es,
            _transform_docs_index_es(
                index_es.read_text(encoding="utf-8"),
                version=ver,
                rel_date=iso_date,
                doi=norm_doi,
                path=index_es,
            ),
        ),
        (
            citation,
            _transform_citation_cff(
                citation.read_text(encoding="utf-8"),
                version=ver,
                rel_date=None,
                doi=norm_doi,
                clear_stale_doi=False,
                path=citation,
            ),
        ),
    ]

    _atomic_write_all(staged)
    return [p for p, _ in staged]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="release_bump",
        description="Atomically synchronize puremacro release versions and post-publish citation banners.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--prepare",
        metavar="X.Y.Z",
        help="Update all 5 Gate-4 files (pyproject.toml, puremacro/__init__.py, CHANGELOG.md, "
             "CITATION.cff, playground/jupyter_lite_config.json) for pre-tag preparation.",
    )
    mode.add_argument(
        "--post-publish",
        metavar="X.Y.Z",
        help="Update README.md, README.es.md, docs/index.md, docs/es/index.md, and CITATION.cff "
             "after verifying PyPI publication.",
    )
    parser.add_argument(
        "--date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Release or status-check date in ISO YYYY-MM-DD format (default: today).",
    )
    parser.add_argument(
        "--doi",
        default=None,
        metavar="10.5281/zenodo.XXXX",
        help="Version-specific Zenodo DOI to record in CITATION.cff and landing-page citation blocks.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO_ROOT,
        help="Target repository root (default: parent of tools/).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run `tools/release_check.py --no-tests` after updating files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = Path(args.repo).resolve()

    try:
        if args.prepare is not None:
            updated = prepare_release(
                repo_root,
                args.prepare,
                rel_date=args.date,
                doi=args.doi,
            )
            phase = f"prepare {args.prepare}"
        else:
            updated = post_publish_release(
                repo_root,
                args.post_publish,
                rel_date=args.date,
                doi=args.doi,
            )
            phase = f"post-publish {args.post_publish}"
    except (FileNotFoundError, ValueError) as exc:
        print(f"release_bump error: {exc}", file=sys.stderr)
        return 2

    print(f"release_bump ({phase}): updated {len(updated)} file(s) in {repo_root}")
    for path in updated:
        try:
            rel = path.relative_to(repo_root)
        except ValueError:
            rel = path
        print(f"  updated {rel}")

    if args.check:
        rc_script = repo_root / "tools" / "release_check.py"
        if not rc_script.is_file():
            print(f"release_bump error: --check requested but {rc_script} not found", file=sys.stderr)
            return 2
        proc = subprocess.run(
            [sys.executable, str(rc_script), "--no-tests"],
            cwd=str(repo_root),
        )
        return proc.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
