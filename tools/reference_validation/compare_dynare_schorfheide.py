"""Compare the Schorfheide (2000) mode on 192 observed U.S. quarters.

Use the estimation folder in the Dynare 7.2 source. PureMacro reads the
original .mod unchanged by default. It receives observed data as a DataFrame
extracted from a known numeric table. Only the independent, explicitly
authorized Octave comparison executes the reviewed data script. Disable
the reference engine's chains and graphics since we compare local modes.
--quick uses 10 proposals per chain on the Python side for a smoke check.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat

import puremacro as pm
from puremacro.dsge import inspect_mod

SOURCE = "schorfheide_2000.mod"
DATA = "schorfheide_2000_data.m"
HASHES = {
    SOURCE: "6dea00098028518c40dd4ba97bc7a5a40bd85c01989cb01acf792a9bfe94a345",
    DATA: "fd3cb0013c62a9b7a219a59f2e97efab0af3f1e874e05652fc3f91fa0739ed11",
}


def observed_panel(raw: bytes) -> pd.DataFrame:
    """Read Schorfheide's 1949Q4–1997Q4 historical table without running code."""
    if sha256(raw).hexdigest() != HASHES[DATA]:
        raise ValueError("Unexpected replication data")
    table = raw.decode().split("data_q=[", 1)[1].split("];", 1)[0]
    quarterly = np.loadtxt(StringIO(table))
    if quarterly.shape != (193, 3) or not np.all(quarterly > 0):
        raise ValueError("Unexpected quarterly levels")
    deflator, gdp, population = quarterly.T
    return pd.DataFrame(
        dict(gp_obs=np.diff(np.log(deflator)),
             gy_obs=np.diff(np.log(1000*gdp/population))),
        index=pd.period_range("1950Q1", "1997Q4", freq="Q"),
    )


def reference(folder: Path, dynare: Path, output: Path):
    source = folder / SOURCE
    old = "mh_replic=20000, nodiagnostic, mh_nblocks=2, mh_jscale=0.8, mode_check"
    change = "mh_replic=0, mode_check, nograph, nodisplay"
    original = source.read_text()
    if original.count(old) != 1:
        raise ValueError("Unexpected estimator options")
    source.write_text(original.replace(old, change))
    path = str(dynare.resolve()).replace("'", "''")
    command = (
        f"addpath('{path}'); dynare schorfheide_2000.mod nolog noclearall nograph nointeractive; "
        "dynare_release=dynare_version; octave_release=version; "
        "modes=oo_.posterior_mode; joint=oo_.posterior.optimization.log_density; "
        "schorfheide_2000_data; "
        "save('-v7','reference.mat','dynare_release','octave_release','modes','joint','gp_obs','gy_obs');"
    )
    with (output / "engine.log").open("wb") as log:
        subprocess.run(["octave-cli", "-qf", "--no-history", "--eval", command],
                       cwd=folder, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    ref = loadmat(folder / "reference.mat", simplify_cells=True)
    if ref["dynare_release"] != "7.2":
        raise ValueError("Need Dynare 7.2 to reproduce this comparison")
    return ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="Authorize the reviewed reference model, data script and installed Octave.")
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    output = args.outdir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for name, expected in HASHES.items():
            content = (args.folder / name).read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"{name} differs from Dynare 7.2")
            (folder / name).write_bytes(content)
        data = observed_panel((folder / DATA).read_bytes())
        path = folder / SOURCE
        report = inspect_mod(path, ordered=True, data=data)
        if report.exit_code:
            raise ValueError(report.summary())
        original = path.read_bytes()
        if args.quick:
            path.write_bytes(original.replace(b"mh_replic=20000", b"mh_replic=10"))
        fit = pm.dynare(path, data=data).estimation
        if args.quick:
            path.write_bytes(original)
        if sha256(path.read_bytes()).hexdigest() != HASHES[SOURCE]:
            raise ValueError("Reference requires the original model")
        ref = reference(folder, args.dynare, output)
    for key in data:
        np.testing.assert_allclose(data[key], ref[key], atol=2e-14, rtol=0)
    native = dict(ref["modes"]["parameters"])
    native.update({"SE_" + k: v for k, v in ref["modes"]["shocks_std"].items()})
    if (len(fit.log_scores) != 192 or len(native) != 9 or set(native) != set(fit.estimates.index)
            or fit.laplace_log_marginal_likelihood is not None
            or len(fit.posterior_draws) != (10 if args.quick else 20000)):
        raise ValueError("Unexpected estimation coverage")
    modes = pd.DataFrame({"puremacro": fit.estimates, "dynare": pd.Series(native)})
    modes["absolute_error"] = abs(modes.puremacro - modes.dynare)
    modes.to_csv(output / "mode.csv")
    fit.mode_check.to_csv(output / "mode_sections.csv")
    fit.chain_diagnostics.to_csv(output / "chains.csv")
    result = dict(
        dynare=ref["dynare_release"], octave=ref["octave_release"], puremacro=pm.__version__,
        hashes=HASHES, sample=["1950Q1", "1997Q4"], observations=len(fit.log_scores),
        parameters=9, puremacro_original_file=not args.quick, dynare_mh_replic=0,
        retained_draws=len(fit.posterior_draws), puremacro_log_joint=fit.log_joint,
        dynare_log_joint=float(ref["joint"]), joint_error=abs(fit.log_joint-ref["joint"]),
        mode_error=float(modes.absolute_error.max()),
        scope="Local modes only. No comparison of draws or evidence. Beta prior has a boundary pole.",
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    (output/"comparison.json").write_text(text + "\n")
    print(text)
    if result["mode_error"] > 5e-5 or result["joint_error"] > 5e-5:
        raise SystemExit("Nonmatching modes. See mode.csv.")


if __name__ == "__main__":
    main()
