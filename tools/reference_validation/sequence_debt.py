"""Compare stationary news derivatives with dated columns and nonlinear paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro as pm


ROOT = Path(pm.__file__).resolve().parents[1]
EXAMPLE = ROOT / "puremacro/dp/_examples/dynamic_debt.mod"
OUTPUTS = ["K", "B", "C", "r", "primary_surplus"]


def timings(call, repetitions):
    seconds = []
    for _ in range(repetitions):
        start = perf_counter()
        last = call()
        seconds.append(perf_counter() - start)
    return last, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../sequence_debt.json"))
    args = parser.parse_args()
    # Both methods must linearize exactly the same stationary path.
    T, size = 40, 1e-4
    opts = dict(inputs=["stimulus"], outputs=OUTPUTS)
    model = pm.load(EXAMPLE, params={"T": T, "shock": 0})
    model.steady_state()  # import and solve once outside both clocks
    seq, quick = timings(lambda: model.sequence_jacobian(cache=False, **opts), 3)
    dense, slow = timings(lambda: model.jacobian(dates=list(range(T)), **opts), 3)
    model.sequence_jacobian(**opts)
    cached, reuse = timings(lambda: model.sequence_jacobian(**opts), 3)
    pd.testing.assert_frame_equal(seq.jacobian, cached.jacobian, check_exact=True)
    errors = {}
    for field in ("market_jacobian", "market_forcing", "direct", "feedback",
                  "jacobian", "check_jacobian"):
        x, y = getattr(seq, field), getattr(dense, field)
        pd.testing.assert_frame_equal(x, y, rtol=0., atol=1e-7)
        errors[field] = float(np.max(abs(x.to_numpy() - y.to_numpy())))

    # Also test a nonzero policy experiment against independent nonlinear solves.
    response = seq.response(pd.DataFrame({"stimulus": [size]}, index=[1]))
    up, down = [model.transition(periods=T, paths={"stimulus": [0, sign * size]})
                for sign in (1, -1)]
    level_error = response - (up.path[OUTPUTS] - up.initial.levels[OUTPUTS])
    central_error = response - (up.path[OUTPUTS] - down.path[OUTPUTS]) / 2
    np.testing.assert_allclose(level_error, 0, atol=3e-9)
    np.testing.assert_allclose(central_error, 0, atol=3e-9)
    expected = np.r_[0., (1 + up.initial.levels.r - .4) ** np.arange(T-1)]
    np.testing.assert_allclose(response.B / size, expected, rtol=0, atol=1e-8)
    first, longer = [pm.load(EXAMPLE, params={"T": n}).solve() for n in (120, 180)]
    overlap = first.path[OUTPUTS].iloc[:40] - longer.path[OUTPUTS].iloc[:40]
    np.testing.assert_allclose(overlap, 0, atol=1e-8)
    paths = [EXAMPLE, Path(__file__).resolve(), ROOT / "puremacro/dynamic.py"]
    paths += [EXAMPLE.parents[1] / name for name in (
        "_economy_spec.py", "_economy_markets.py", "economy.py",
        "economy_jacobian.py", "_economy_sequence.py",
    )]
    report = {
        "case": "All 40 stimulus dates at a stationary baseline. Full announced reform at 120 and 180 dates.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "puremacro": pm.__version__},
        "file_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in paths},
        "outputs": OUTPUTS,
        "timing": {"machine": platform.machine(), "system": platform.system(),
                   "protocol": "Seconds for three calls after one warmup steady state, same loaded model, one BLAS thread requested. Wall time varies.",
                   "sequence_uncached": quick, "dated_columns": slow, "sequence_cached": reuse,
                   "median_ratio": float(np.median(slow) / np.median(quick))},
        "maximum_matrix_discrepancies": errors,
        "small_date_one_transfer": size,
        "max_error_vs_nonlinear_change": float(level_error.abs().max().max()),
        "max_error_vs_symmetric_change": float(central_error.abs().max().max()),
        "max_error_vs_analytic_debt_derivative": float(np.max(abs(response.B / size - expected))),
        "announced_transfer": .025,
        "initial_debt": float(first.initial.levels.B),
        "first_three_closing_stocks": first.path.B.iloc[:3].tolist(),
        "first_40_max_horizon_difference": float(overlap.abs().max().max()),
        "max_market_error": float(first.markets.abs().max().max()),
        "max_check_error": float(first.checks.abs().max().max()),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
