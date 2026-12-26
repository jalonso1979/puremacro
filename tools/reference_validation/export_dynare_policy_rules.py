"""Export first-order optimal simple rule and Ramsey references for policy_rules.mod.

Run this only with trusted local Octave and Dynare installations. The source
hash pins a reviewed model and both macro branches use theoretical moments.
No observations are generated. The installed PureMacro library never imports
this utility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from scipy.io import loadmat


MODEL = Path(__file__).resolve().parents[2] / "puremacro/dsge/_references/policy_rules.mod"
PIN = "94bcfe3e44b262a03e5612266858e35a61659b4e3fb4dd389f2f313176a77295"


def export(directory: Path, dynare: Path, octave: str) -> None:
    code = MODEL.read_bytes()
    if hashlib.sha256(code).hexdigest() != PIN:
        raise ValueError("Review changed model and macro branches before updating the hash.")
    directory.mkdir(parents=True, exist_ok=False)
    versions = set()
    cases = {}
    for switch in (0, 1):
        case = "ramsey" if switch else "osr"
        out = directory / case
        out.mkdir()
        (out / MODEL.name).write_bytes(code)
        path = str(dynare.resolve()).replace("'", "''")
        commands = (
            f"addpath('{path}'); dynare policy_rules.mod -DRAMSEY={switch} nolog noclearall nograph nointeractive; "
            "assert(options_.periods==0 && options_.order==1 && options_.irf==8); "
            "release=dynare_version; engine=version; irfs=oo_.irfs; "
            + ("save('-v7','export.mat','release','engine','irfs');" if switch else
               "feedback=oo_.osr.optim_params.feedback; loss=oo_.osr.objective_function; "
               "save('-v7','export.mat','release','engine','irfs','feedback','loss');")
        )
        with (out / "engine.log").open("wb") as log:
            subprocess.run([octave, "-qf", "--no-history", "--eval", commands],
                           cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=True)
        ref = loadmat(out / "export.mat", simplify_cells=True)
        versions.add((ref["release"], ref["engine"]))
        cases[case] = {key: ref["irfs"][key].tolist() for key in ("pi_e", "x_e")}
        if not switch:
            cases[case].update(feedback=ref["feedback"], loss=ref["loss"])
    (release, engine), = versions
    payload = {"model": MODEL.name, "sha256": PIN, "dynare": release, "octave": engine,
               "order": 1, "periods": 0, "irf": 8, "cases": cases}
    (directory / "policy_rules.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--trusted", action="store_true", required=True)
    args = parser.parse_args()
    export(args.directory, args.dynare, args.octave)
