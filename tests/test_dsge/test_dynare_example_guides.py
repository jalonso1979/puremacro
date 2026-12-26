"""Run the notebooks that require originals from the upstream Dynare 7.2 archive."""
import os
from pathlib import Path
import re

import pytest


@pytest.mark.reference
@pytest.mark.parametrize("guide", ["dynare_examples", "dynare_heterogeneity", "dynare_irf_studies", "dynare_pac"])
@pytest.mark.parametrize("lang", ["", "es"])
def test_original_guide(guide, lang, monkeypatch):
    folder = os.environ.get("DYNARE_72_EXAMPLES")
    if not folder:
        pytest.skip("Point DYNARE_72_EXAMPLES at dynare-7.2/examples")
    path = Path(folder).resolve()
    if not path.is_dir() or path.parts[-2:] != ("dynare-7.2", "examples"):
        pytest.fail("DYNARE_72_EXAMPLES must point at the original dynare-7.2/examples directory")
    guide_path = Path(__file__).resolve().parents[2] / "docs" / lang / f"{guide}.md"
    monkeypatch.chdir(path.parent.parent)
    session = {}
    blocks = re.findall(r"^```python\n(.*?)^```$", guide_path.read_text(encoding="utf-8"), re.M | re.S)
    assert blocks
    for number, source in enumerate(blocks):
        exec(compile(source, f"{guide_path}:{number}", "exec"), session)
