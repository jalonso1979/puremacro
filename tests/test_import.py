import os
import subprocess
import sys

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
