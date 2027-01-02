"""Reconcile household wealth, the treasury and goods for the fixed-debt example.

Run from the source root with python -m tools.reference_validation.implicit_markets
--output /tmp/implicit_markets.json. This is a numerical refinement exercise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

import puremacro as pm


BONDS = .15
EXAMPLE = Path(pm.__file__).resolve().parent / "dp" / "_examples" / "implicit_tax.mod"


def run(nodes: int, periods: int) -> dict:
    model = pm.load(EXAMPLE, params={"B": BONDS, "nodes": nodes, "T": periods})
    result = model.solve()
    p = result.path
    # Independently integrate beginning and end-of-period wealth from the
    # entire population. The model file instead integrates the savings policy.
    wealth = result.distributions.sum(axis=2) @ model.spec.assets
    errors = {
        "assets": wealth[:-1] - BONDS - p.K,
        "treasury": p.tau * p.w * p.L - p.rebate - p.r * BONDS,
        "goods": p.Y + .92 * p.K - p.C - (wealth[1:] - BONDS),
        "tax_path": p.tau - (.12 - .07 * .5 ** np.arange(1, periods + 1)),
    }
    for name, error in errors.items():
        np.testing.assert_allclose(error, 0., atol=1e-8, rtol=0, err_msg=name)
    row = {
        "nodes": nodes, "periods": periods,
        "initial_capital": float(result.initial.levels.K),
        "terminal_capital": float(result.terminal.levels.K),
        "welfare_percent": result.welfare_percent,
        "terminal_asset_gap": result.terminal_asset_gap,
        "terminal_total_variation": result.terminal_total_variation,
        "maximum_market_error": float(p.market_residual.max()),
        "maximum_discrepancies": {k: float(abs(v).max()) for k, v in errors.items()},
    }
    if periods == 160:  # The stationary derivative is independent of horizon.
        local = model.jacobian(
            parameters=["B"], outputs=["K", "assets", "r", "rebate", "revenue", "C"],
            verify=True,
        ).require()
        d = local.jacobian["B"]
        np.testing.assert_allclose(d.assets - d.K, 1., atol=1e-7, rtol=0)
        np.testing.assert_allclose(d.revenue - d.rebate, result.initial.levels.r + BONDS * d.r,
                                   atol=1e-7, rtol=0)
        row["stationary_derivative"] = d.to_dict()
        row["maximum_scaled_resolve_error"] = local.verified_error
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../implicit_markets.json"))
    args = parser.parse_args()
    files = [EXAMPLE, Path(__file__).resolve()]
    files.extend(EXAMPLE.parents[1] / name for name in (
        "_economy_spec.py", "_economy_markets.py", "economy.py", "economy_jacobian.py",
    ))
    root = EXAMPLE.parents[3]
    report = {
        "case": "Fixed debt stock rolled over, tax revenue net of interest rebated",
        "B": BONDS,
        "versions": {"python": platform.python_version(), "puremacro": pm.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "file_sha256": {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in files},
        "results": [run(n, t) for n in (240, 480) for t in (160, 240)],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
