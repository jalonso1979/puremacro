"""Exercise the output of the bilingual MkDocs hooks without requiring MkDocs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import dynamic_site as site


def _stage(tmp_path: Path, directories: bool = True):
    docs = tmp_path / "docs"
    build = tmp_path / "site"
    for locale in ("", "es"):
        data = {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": [
                        "[Lesson](../growth.md#saving) [Chart](../assets/chart.html#en)\n",
                        "[External](https://example.org/graph.md) [Anchor](#top)",
                    ],
                },
                {"cell_type": "code", "source": ["print('[link](../keep.md)')"]},
            ]
        }
        for base in (docs, build):
            folder = base / locale / "tutorials"
            folder.mkdir(parents=True)
            (folder / "growth.ipynb").write_text(json.dumps(data), encoding="utf-8")
        assets = build / locale / "assets"
        assets.mkdir()
        (assets / "chart.html").touch()
        path = build / locale / ("growth/index.html" if directories else "growth.html")
        path.parent.mkdir(exist_ok=True)
        path.write_text('<h2 id="saving"></h2><math display="inline"><mi>k</mi></math>')
    return SimpleNamespace(
        docs_dir=docs,
        site_dir=build,
        site_url="https://example.org/project/docs/",
        use_directory_urls=directories,
    )


@pytest.mark.parametrize("directories", [True, False])
def test_download_links_resolve_outside_the_checkout_and_keep_locale(
    tmp_path, directories
):
    config = _stage(tmp_path, directories)
    site.on_post_build(config=config)
    for locale in ("", "es/"):
        book = Path(locale) / "tutorials/growth.ipynb"
        published = (config.site_dir / book).read_text()
        original = (config.docs_dir / book).read_text()
        base = config.site_url + locale
        assert (
            base + ("growth/" if directories else "growth.html") + "#saving"
            in published
        )
        assert base + "assets/chart.html#en" in published
        assert "../growth.md#saving" in original
        assert "../growth.md" not in published
        for preserved in ("../keep.md", "(#top)", "https://example.org/graph.md"):
            assert preserved in published


def test_staged_site_rejects_missing_spanish_notebook_target(tmp_path):
    config = _stage(tmp_path)
    (config.site_dir / "es/assets/chart.html").unlink()
    with pytest.raises(ValueError, match="missing es/assets/chart.html"):
        site.on_post_build(config=config)


def test_staged_site_rejects_unrendered_math(tmp_path):
    config = _stage(tmp_path)
    (config.site_dir / "es/growth/index.html").write_text(
        r'<span class="arithmatex">\(x\)</span>'
    )
    with pytest.raises(ValueError, match="unrendered math"):
        site.on_post_build(config=config)


def test_math_fallback_to_raw_tex_fails_build(monkeypatch):
    monkeypatch.setattr(site, "_pandoc", lambda: "pandoc")
    invalid = SimpleNamespace(
        returncode=0,
        stdout='<p><span class="math inline">$x$</span></p>',
        stderr="TeX conversion failed",
    )
    monkeypatch.setattr(site.subprocess, "run", lambda *a, **kw: invalid)
    with pytest.raises(ValueError, match="growth.md"):
        site.on_page_content(
            r'<span class="arithmatex">\(x\)</span>',
            page=SimpleNamespace(file=SimpleNamespace(src_uri="growth.md")),
        )


@pytest.mark.skipif(not shutil.which("pandoc"), reason="Optional site builder")
def test_inline_display_and_adjacent_equations_render_without_scripts():
    source = r"""<code>$x$</code><span class="arithmatex">\(k &gt; 0\)</span>
<div class="arithmatex">\[\frac{a}{b}$$
$$x_{\rm retired}\]</div>"""
    html = site.on_page_content(
        source, page=SimpleNamespace(file=SimpleNamespace(src_uri="x.md"))
    )
    assert html.count("<math ") == 3
    assert "<mfrac>" in html and "retired" in html
    assert "<code>$x$</code>" in html and "arithmatex" not in html
