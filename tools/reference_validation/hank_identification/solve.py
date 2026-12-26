"""Generate independent, pickle-free numerical snapshots. See README.md."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy

from puremacro.models import one_asset_hank as model

SIGMAS = (.35, .40, .45, .50, .55, .60, .65)
RHOS = (.94, .966, .98)
CENTER = (.50, .966)
MAIN = (240, 11, 600., 120)
REFERENCE = (500, 21, 600., 240)
EXTENDED = (240, 21, 600., 120)
ALTERNATIVE = (500, 31, 600., 240)
DATES = (0, 1, 4, 8)
SHOCK = -.0025
DECAY = .61
ARRAYS = ("asset_grid", "e_grid", "transition", "policy_a", "policy_c",
          "policy_n", "marginal_value", "distribution")


def design():
    """Group transitions sharing one calibration, keeping each path independent."""
    jobs = {(*CENTER, *REFERENCE[:3]): [REFERENCE[-1]]}
    for sigma, rho, na, ne in itertools.product(SIGMAS, RHOS, (240, 120), (11, 7)):
        jobs[sigma, rho, na, ne, 600.] = [120, 40, 12]
    jobs[(*CENTER, *MAIN[:3])].append(240)
    for size in ((480, 11, 600.), (240, 11, 300.), (240, 15, 600.), (240, 21, 600.)):
        jobs[(*CENTER, *size)] = [120]
    return jobs


def extension():
    """Post-design comparison. Reuse the center already solved in design()."""
    return {(*CENTER, *ALTERNATIVE[:3]): [ALTERNATIVE[-1]],
            **{(*point, *EXTENDED[:3]): [EXTENDED[-1]]
               for point in itertools.product(SIGMAS, RHOS) if point != CENTER}}


def wider_caps():
    """Separate stress check after the 31-state upper-bound violation."""
    return {(*CENTER, 500, 31, cap): [240] for cap in (900., 1200.)}


def numeric(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def snapshot(folder, key, horizon, result):
    """Store inputs, stationary distributions, policies and all equation paths."""
    sigma, rho, na, ne, cap = key
    ss = result.steady_state
    file = folder / f"s{sigma:.2f}_r{rho:.3f}_a{na}_e{ne}_b{cap:g}_t{horizon}.npz"
    metadata = dict(key=[*key, horizon], calibration=ss.calibration, aggregates=ss.aggregates,
                    steady_diagnostics=ss.diagnostics, diagnostics=result.diagnostics,
                    steady_converged=ss.converged, converged=result.converged,
                    nonlinear=result.nonlinear, shock=SHOCK, decay=DECAY)
    np.savez_compressed(file, paths=result.paths.to_numpy(), names=np.array(list(result.paths)),
                        metadata=json.dumps(metadata, default=numeric, allow_nan=False),
                        **{field: getattr(ss, field) for field in ARRAYS})
    return dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                converged=result.converged, market=result.diagnostics["market_residual_max_abs"],
                euler=result.diagnostics.get("euler_kkt_max"), top_mass=result.diagnostics["upper_grid_mass"])


def solve_job(folder, key, horizons):
    """Retry a failed preference search from a more patient starting point."""

    sigma, rho, na, ne, cap = key
    failures = []
    for start in (None, (.9875, .8)):
        try:
            steady = model.calibrate_one_asset_hank(
                sigma_e=sigma, rho_e=rho, n_a=na, n_e=ne, a_max=cap, initial_preferences=start)
            break
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            failures.append(f"calibration {type(exc).__name__}: {exc}")
    else:
        return [dict(key=[*key, t], failure=failures[-1], attempts=failures) for t in horizons]
    rows = []
    for t in horizons:
        try:
            run = model.solve_one_asset_hank(steady, horizon=t, magnitude=SHOCK, rho=DECAY, nonlinear=True)
            row = snapshot(folder, key, t, run)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            row = dict(failure=f"transition {type(exc).__name__}: {exc}")
        rows.append(dict(key=[*key, t], attempts=failures, initial_preferences=start, **row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wider-caps", action="store_true")
    group.add_argument("--extension", action="store_true", help="run the exploratory income refinement")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=False)
    jobs = wider_caps() if args.wider_caps else extension() if args.extension else design()
    source = Path(model.__file__)
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, solver_hash=hashlib.sha256(source.read_bytes()).hexdigest(),
                workers=args.workers, calibrations=len(jobs), paths=sum(map(len, jobs.values())))
    (directory / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)
    started = time.perf_counter()
    with (directory / "runs.jsonl").open("w") as f, ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(solve_job, directory, key, ts) for key, ts in jobs.items()]
        for i, future in enumerate(as_completed(pending), 1):
            rows = future.result()
            for row in rows:
                print(json.dumps(row, default=numeric, allow_nan=False), file=f, flush=True)
            print(i, len(jobs), round(time.perf_counter()-started, 1), rows[0]["key"],
                  [r.get("failure", r.get("converged")) for r in rows], flush=True)


if __name__ == "__main__":
    main()
