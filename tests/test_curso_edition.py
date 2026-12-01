"""The published Advanced Macroeconomics course ships Slides 1-8 and reproducible materials."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CURSO = ROOT / "curso"
DIAPOSITIVAS = CURSO / "site" / "diapositivas"
OUTPUTS = CURSO / "outputs"
SCRIPTS = CURSO / "scripts"
MODELOS = CURSO / "modelos"
DATA_CURSO = CURSO / "data_curso"

FORBIDDEN_PATTERNS = re.compile(
    r"(examen|solucion|solucionario|no_publicar|tareas|entregas_t0)",
    re.IGNORECASE,
)


def test_eight_clean_slide_decks_present_and_unannotated():
    """All eight slide decks Slides1.pdf..Slides8.pdf exist with zero iPad/markup annotations."""
    index_path = DIAPOSITIVAS / "index.json"
    assert index_path.exists(), f"Missing {index_path}"
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    mazos = meta.get("mazos", [])
    assert [m["numero"] for m in mazos] == list(range(1, 9))

    for m in mazos:
        n = m["numero"]
        pdf_path = DIAPOSITIVAS / f"Slides{n}.pdf"
        assert pdf_path.exists(), f"Missing {pdf_path}"
        blob = pdf_path.read_bytes()
        assert blob.startswith(b"%PDF-"), f"Invalid PDF header in {pdf_path.name}"
        assert len(blob) == m["bytes"], f"Byte mismatch in {pdf_path.name}"
        # Ensure no flattened iPad Pencil stamps or ink annotations leaked into public PDFs
        assert b"/Subtype /Ink" not in blob, f"Ink annotation found in {pdf_path.name}"
        assert b"/Subtype /Stamp" not in blob, f"Stamp annotation found in {pdf_path.name}"


def test_reproduction_materials_and_outputs_present():
    """Scripts, .mod models, frozen datasets, and outputs/slides1..slides8 are populated."""
    assert (CURSO / "figuras_curso.py").exists()
    assert (CURSO / "mav_plot_style.py").exists()
    assert (DATA_CURSO / "FUENTES.md").exists()

    py_scripts = sorted(p.name for p in SCRIPTS.glob("*.py") if p.is_file())
    assert len(py_scripts) >= 55, f"Expected >= 55 reproduction scripts, found {len(py_scripts)}"

    mod_files = sorted(p.name for p in MODELOS.glob("*.mod") if p.is_file())
    assert len(mod_files) >= 20, f"Expected >= 20 .mod files, found {len(mod_files)}"

    for n in range(1, 9):
        out_dir = OUTPUTS / f"slides{n}"
        assert out_dir.is_dir(), f"Missing outputs directory {out_dir}"
        artifacts = [p for p in out_dir.rglob("*") if p.is_file()]
        assert len(artifacts) >= 1, f"Empty outputs directory {out_dir}"


def test_no_legacy_labs_or_notebooks_and_no_private_course_files():
    """Legacy T00-T09 notebooks, JS browser labs, and private admin files are absent."""
    assert not (CURSO / "site" / "labs").exists()
    assert list((CURSO / "notebooks").glob("T*.ipynb")) == []
    assert list(DIAPOSITIVAS.glob("MAV_0*.pdf")) == []

    offenders = [
        str(p.relative_to(CURSO))
        for p in CURSO.rglob("*")
        if FORBIDDEN_PATTERNS.search(str(p.relative_to(CURSO)))
    ]
    assert not offenders, f"Private course artifacts leaked into curso/: {offenders}"
