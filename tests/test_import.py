import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_import_puremacro():
    import re

    import puremacro
    assert hasattr(puremacro, "__version__")
    assert isinstance(puremacro.__version__, str)
    assert re.match(r"^\d+\.\d+\.\d+", puremacro.__version__), puremacro.__version__


@pytest.mark.parametrize("package, other", [("trade", "dsge"), ("regress", "lp")])
def test_a_package_does_not_load_another_one_for_a_helper(package, other):
    """Loading ``dsge`` takes a third of a second, and longer in a browser."""
    code = (f"import sys, puremacro.{package}; "
            f"print(*sorted(m for m in sys.modules if m.startswith('puremacro.{other}.'))[:3])")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == []


def test_no_module_has_the_name_of_a_standard_one():
    """A script started inside the package folder would load ours in its place."""
    import puremacro

    names = {p.name.removesuffix(".py") for p in Path(puremacro.__file__).parent.iterdir()}
    # ``_warnings`` is compiled into Python, which never searches the path for it.
    assert names & set(sys.stdlib_module_names) <= {"_warnings"}


def test_the_import_path_does_not_change():
    """Worker processes inherit the path, and the package folder on it hides other modules."""
    code = """
import sys
before = list(sys.path)
import numpy as np
import puremacro.teaching.svar_panel, puremacro.uncertainty.diagnostics
from puremacro.teaching.var_sm import fevd_cholesky
fevd_cholesky({"A_endog": [0.5 * np.eye(2)], "Sigma": np.eye(2)}, horizon=2)
print(*[p for p in sys.path if p not in before])
"""
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        p for p in sys.path if Path(p or ".").resolve() != root / "puremacro")}
    out = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == []
