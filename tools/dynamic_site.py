"""MkDocs hooks for native MathML and standalone course downloads.

Install mkdocs-material and either Pandoc or pypandoc_binary for the site.
The Python package, example notebooks and offline course need neither build tool.
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
import shutil
import subprocess
from functools import cache
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

_FORMULA = re.compile(r'<(span|div) class="arithmatex">(.*?)</\1>', re.DOTALL)
_LINK = re.compile(r"\]\(([^()\s]+)\)")


@cache
def _pandoc() -> str:
    binary = shutil.which("pandoc")
    if binary:
        return binary
    try:
        from pypandoc import get_pandoc_path

        return get_pandoc_path()
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "Install Pandoc or run 'python -m pip install pypandoc_binary' to build the site."
        ) from error


def _formula(match: re.Match[str]) -> str:
    inline = match[1] == "span"
    opening, closing = (r"\(", r"\)") if inline else (r"\[", r"\]")
    if not (match[2].startswith(opening) and match[2].endswith(closing)):
        raise ValueError(f"Unexpected arithmatex delimiters in {match[0]}")
    tex = unescape(match[2][2:-2]).strip()
    # texmath expects the modern command for a roman subscript.
    tex = re.sub(r"\{\\rm\s+([^{}]+)\}", r"{\\mathrm{\1}}", tex)
    if tex == r"\LaTeX":
        tex = r"\text{LaTeX}"
    fence = "$" if inline else "$$"
    return fence + tex + fence


def on_page_content(html: str, *, page, **kwargs) -> str:
    """Render one page's equations in a batch, leaving prose and code alone."""
    matches = list(_FORMULA.finditer(html))
    if not matches:
        return html

    result = subprocess.run(
        [
            _pandoc(),
            "--sandbox",
            "-f",
            "markdown_strict+tex_math_dollars",
            "-t",
            "html",
            "--mathml",
            "--wrap=none",
        ],
        input="\n\n".join(map(_formula, matches)),
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=30,
    )
    formulas = re.findall(r"<p>(.*?)</p>", result.stdout, re.DOTALL)
    # A wrapper can contain consecutive display equations. Never accept
    # Pandoc's fallback to raw TeX or silently shift a later equation.
    if (
        result.returncode
        or len(formulas) != len(matches)
        or any(
            re.fullmatch(r"(?:<math\b.*?</math>\s*)+", equation, re.DOTALL) is None
            or '<span class="math' in equation
            for equation in formulas
        )
    ):
        raise ValueError(
            f"MathML conversion failed in {page.file.src_uri}\n{result.stderr}"
        )

    rendered = iter(formulas)

    def replace(match: re.Match[str]) -> str:
        equation = next(rendered)
        if match[1] == "div":
            return f'<div class="pm-display">{equation}</div>'
        return equation

    return _FORMULA.sub(replace, html)


def _publish_notebook(path: Path, *, site: Path, base: str, directories: bool) -> int:
    """Give downloaded notebooks usable links even outside the site tree."""
    book = json.loads(path.read_text(encoding="utf-8"))
    folder = path.parent.relative_to(site).as_posix()
    count = 0

    def resolve(match: re.Match[str]) -> str:
        nonlocal count
        url = urlsplit(match[1])
        if url.scheme or url.netloc or not url.path:
            return match[0]
        dest = posixpath.normpath(posixpath.join(folder, unquote(url.path)))
        if dest.startswith(("/", "../")) or "\\" in dest:
            raise ValueError(f"{path.name} links outside the site to {match[1]}")
        if dest.endswith(".md"):
            dest = dest[:-3]
            dest += (
                "/index.html"
                if directories and posixpath.basename(dest) != "index"
                else ".html"
            )
        if not (site / dest).is_file():
            raise ValueError(f"{path.name} links to missing {dest}")
        target = dest
        if directories and posixpath.basename(dest) == "index.html":
            target = dest.removesuffix("index.html")
        address = urljoin(base, url._replace(path=target).geturl())
        count += 1
        return f"]({address})"

    for cell in book["cells"]:
        if cell["cell_type"] == "markdown":
            text = _LINK.sub(resolve, "".join(cell["source"]))
            cell["source"] = text.splitlines(keepends=True)
    if count:
        path.write_text(
            json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return count


def on_post_build(*, config) -> None:
    """Check both languages on disk, after MkDocs has copied its assets."""
    site = Path(config.site_dir)
    base = config.site_url.rstrip("/") + "/"
    for locale in ("", "es"):
        links = equations = 0
        folder = Path(locale) / "tutorials"
        sources = list((Path(config.docs_dir) / folder).glob("*.ipynb"))
        if not sources:
            raise ValueError(f"No course notebooks in {folder}")
        for source in sources:
            links += _publish_notebook(
                site / folder / source.name,
                site=site,
                base=base,
                directories=config.use_directory_urls,
            )
            lesson = site / locale / source.stem
            page = (
                lesson / "index.html"
                if config.use_directory_urls
                else lesson.with_suffix(".html")
            )
            html = page.read_text(encoding="utf-8")
            if 'class="arithmatex"' in html or "<math " not in html:
                raise ValueError(f"Missing or unrendered math in {page}")
            equations += html.count("<math ")
        logging.getLogger("mkdocs").info(
            "%s: %d notebooks, %d local targets checked, %d equations rendered",
            folder,
            len(sources),
            links,
            equations,
        )
