"""The course portal, README, and playground start page name only artifacts that exist."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CURSO = ROOT / "curso"
SHOWCASE = ROOT / "notebooks"
LESSONS = ROOT / "notebooks" / "course"
START_HERE = ROOT / "playground" / "00_start_here.py"

#: A notebook the start page names by stem, such as ``06_svar_identification_es``.
_NB_STEM = re.compile(r"`(\d\d[a-z]?_[a-z0-9_]+)`")


def test_curso_readme_and_index_reference_existing_slides_and_outputs():
    """Every Slides1..8 PDF and outputs/slides1..8 folder named in curso metadata exists."""
    readme = (CURSO / "README.md").read_text(encoding="utf-8")
    index_html = (CURSO / "site" / "diapositivas" / "index.html").read_text(encoding="utf-8")
    index_json = json.loads((CURSO / "site" / "diapositivas" / "index.json").read_text(encoding="utf-8"))

    mazos = index_json.get("mazos", [])
    assert len(mazos) == 8

    for m in mazos:
        n = m["numero"]
        pdf_name = m["archivo"]
        assert pdf_name == f"Slides{n}.pdf"
        assert (CURSO / "site" / "diapositivas" / pdf_name).is_file()
        assert (CURSO / "outputs" / f"slides{n}").is_dir()
        assert pdf_name in readme, f"{pdf_name} missing from curso/README.md"
        assert pdf_name in index_html, f"{pdf_name} missing from diapositivas/index.html"

    assert "puremacro" in readme
    assert "figuras_curso.py --verificar-datos" in readme


def test_start_here_names_shipped_notebooks():
    """Every notebook the browser start page names is one the build copies."""
    text = START_HERE.read_text(encoding="utf-8")
    stems = sorted(set(_NB_STEM.findall(text)))
    assert len(stems) >= 20, stems              # positive control: the page was read
    problems = []
    for stem in stems:
        if (LESSONS / f"{stem}.ipynb").exists():
            continue                            # companion lessons are Spanish-only
        if (START_HERE.parent / f"{stem}.py").exists():
            continue                            # jupytext-backed playground demos built by build_playground.sh
        if not (SHOWCASE / f"{stem}.ipynb").exists():
            problems.append(f"{stem}: neither notebooks/{stem}.ipynb, "
                            f"notebooks/course/{stem}.ipynb, nor playground/{stem}.py exists")
        elif not stem.endswith("_es") and not (SHOWCASE / f"{stem}_es.ipynb").exists():
            problems.append(f"{stem}: the page promises an _es twin and there is none")
    assert not problems, "\n".join(problems)
    assert "fully synthetic" not in text, (
        "several playground notebooks read frozen empirical data files; "
        "the start page may say offline, not fully synthetic")
