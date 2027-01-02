"""Run an unchanged Dynare file locally. Requires Python 3.11+ and puremacro 7.4.0.

Run python run_policy.py or python run_policy.py --phi 2.5
Cite the version you use. Project DOI https://doi.org/10.5281/zenodo.24791177
"""
import argparse
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import puremacro as pm


def run(phi=1.5):
    model = files("puremacro.dsge").joinpath("_references", "nk_policy.mod")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "nk_policy.mod"
        original = model.read_bytes()
        if phi != 1.5:
            if original.count(b"phi = 1.5;") != 1:
                raise ValueError("Check the Taylor rule in this version of nk_policy.mod.")
            original = original.replace(b"phi = 1.5;", f"phi = {phi};".encode())
        path.write_bytes(original)
        result = pm.dynare(path)
        return {name: 100 * result.stoch_simul.irfs[name + "_eps"].iloc[:8]
                for name in ("gap", "inflation", "rate", "demand")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phi", type=float, default=1.5, choices=[1.2, 1.5, 2, 2.5, 3])
    args = parser.parse_args()
    print(f"PureMacro {pm.__version__}    Taylor coefficient {args.phi:g}")
    results = run(args.phi)
    print("Quarter  " + "".join(f"{name:>12s}" for name in results))
    for h in range(8):
        print(f"{h:5d}    " + "".join(f"{v.iloc[h]:12.6f}" for v in results.values()))
    print("Quarter 0 is impact. All responses are 100 times the model deviations.")
    print("PureMacro · https://doi.org/10.5281/zenodo.24791177")
