"""Render English labels with a course figure script's data and layout.

From the course root, for example:
    python -m scripts.figuras_en figuras_curso --solo fig_a1_trabajo_anual
    python -m scripts.figuras_en scripts.nubes_margenes_a5

Figures under graphs/ go to graphs_en/ with the same relative name.
The underlying script retains its usual numerical inputs and outputs.
"""
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from matplotlib.figure import Figure
from matplotlib.text import Text


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    module, *args = sys.argv[1:]
    root = Path(__file__).resolve().parent.parent
    source = root / "graphs"
    translations = json.loads(Path(__file__).with_name("etiquetas_figuras_en.json").read_text())
    set_text = Text.set_text
    savefig = Figure.savefig

    def label(artist, text):
        if isinstance(text, str):
            text = translations.get(text, text)
        return set_text(artist, text)

    def save(figure, target, *pos, **options):
        if isinstance(target, (str, Path)):
            path = Path(target).resolve()
            if path.is_relative_to(source):
                target = root / "graphs_en" / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
        return savefig(figure, target, *pos, **options)

    with patch.object(Text, "set_text", label), patch.object(Figure, "savefig", save), \
         patch.object(sys, "argv", [module, *args]):
        runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
