"""Select the dependency environment for mypy without changing runtime tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import venv

import numpy as np


def typing_python() -> Path:
    """Reuse the runner on older NumPy or overlay the tested NumPy typing release."""
    if np.lib.NumpyVersion(np.__version__) < "2.6.0":
        return Path(sys.executable)

    # NumPy 2.6 stubs can infer a scalar for rng.standard_normal(n) where n
    # comes from an ndarray shape. Keep the 2.5.5 typing baseline until both
    # full mypy passes work with 2.6. Runtime Python keeps its installed NumPy.
    root = Path(tempfile.mkdtemp(prefix="puremacro-typing-", dir=os.getenv("RUNNER_TEMP")))
    venv.create(root, with_pip=False)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [sys.executable, "-m", "pip", "--python", str(python), "install", "--no-deps",
         "numpy==2.5.5"],
        check=True,
    )
    # Put the runner's other installed packages after the pinned NumPy.
    # This also works when the runner itself uses a virtual environment.
    overlay = Path(sysconfig.get_path("purelib", scheme="venv", vars={"base": str(root)}))
    inherited = dict.fromkeys(sysconfig.get_path(key) for key in ("purelib", "platlib"))
    (overlay / "runner.pth").write_text("".join(f"{path}\n" for path in inherited), encoding="utf-8")
    subprocess.run(
        [str(python), "-c", "import numpy, mypy.version, matplotlib; "
         "assert numpy.__version__ == '2.5.5', numpy.__version__"],
        check=True,
    )
    return python


if __name__ == "__main__":
    env_file = Path(os.environ["GITHUB_ENV"])
    executable = typing_python()
    print(f"Runtime NumPy {np.__version__}. Mypy dependency interpreter {executable}")
    with env_file.open("a", encoding="utf-8") as env:
        print(f"PUREMACRO_MYPY_PYTHON={executable}", file=env)
