"""Keep the downloadable lessons synchronized with the executable docs."""

import json
import re

import pytest

from tools.build_dynamic_tutorials import DOCS, LESSONS, notebook


@pytest.mark.parametrize("name", LESSONS)
@pytest.mark.parametrize("directory", [DOCS, DOCS / "es"], ids=["english", "spanish"])
def test_tutorial_matches_tested_guide(name, directory):
    path = directory / "tutorials" / f"{name}.ipynb"
    doc = directory / f"{name}.md"
    actual = json.loads(path.read_text(encoding="utf-8"))
    assert actual == notebook(doc), "Run python tools/build_dynamic_tutorials.py"
    assert f"(tutorials/{path.name})" in (directory / "dynamic_models.md").read_text(encoding="utf-8")
    cells = actual["cells"]
    assert len(set(c["id"] for c in cells)) == len(cells)
    examples = re.findall(r"^```python\n(.*?)^```$", doc.read_text(encoding="utf-8"), re.M | re.S)
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert code == [s.strip() for s in examples]
    for i, block in enumerate(code):
        compile(block, f"{path.name}:{i}", "exec")
    for c in cells:
        if c["cell_type"] == "markdown":
            for link in re.findall(r"\]\(([^(): ]+\.md)(?:#[^)]*)?\)", "".join(c["source"])):
                assert (path.parent / link).is_file()
