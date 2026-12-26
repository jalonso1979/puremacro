"""Compare the two unchanged NK baseline sources with installed Dynare 7.2.

After reviewing both sources, Octave and the local Dynare installation, run
    PYTHONPATH=. python -B tools/reference_validation/compare_dynare_nk_baseline.py \
        /path/to/dynare-7.2/examples/stochastic_simulations \
        --dynare /path/to/dynare/matlab --trusted --outdir nk-review

Only those two files are staged. The first-order model requests theoretical
moments and IRFs. It neither needs nor generates an estimation sample.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import puremacro as pm
from puremacro.dsge import run_dynare


HASHES = {
    "nk_baseline.mod": "6502af1984de8562b295107e4a934f0a042f0fed5b70bd957c0f9198be538c7d",
    "nk_baseline_steadystate.m": "505a3fc34a25ee1ce88571edd54cce8b3cabed1441303e736956b4e94babfc69",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="Authorize the reviewed reference model and installed host software.")
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        folder = Path(scratch).resolve()
        for name, expected in HASHES.items():
            content = (args.folder / name).read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"{name} differs from the reviewed Dynare 7.2 source")
            (folder / name).write_bytes(content)
        source = folder / "nk_baseline.mod"
        model = pm.load(source)
        if model.spec.source_hashes != {str(folder / n): h for n, h in HASHES.items()}:
            raise ValueError("The native Python reader must account for both files")
        native = run_dynare(source, project_root=folder, dynare_path=args.dynare,
                            outdir=args.outdir, trusted=args.trusted)
        if native.source_hashes != HASHES or native.dynare_version != "7.2":
            raise ValueError("The reference run requires the two original inputs and Dynare 7.2")
        # The comparison checks labels and aligns horizons 0 through 19.
        report = native.compare(model)
        report.to_csv(args.outdir / "comparison.csv")
        print(f"PureMacro {pm.__version__}, Dynare {native.dynare_version}, {native.engine} {native.version}")
        print(report.to_string())
        if report["count"].to_dict() != {"steady": 28, "irfs": 400}:
            raise ValueError("Expected 28 levels and 4 variables × 5 shocks × 20 horizons")
        if report.max_abs_error.max() > 1e-10:
            raise SystemExit("Absolute error above 1e-10. See comparison.csv.")


if __name__ == "__main__":
    main()
