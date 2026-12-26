"""Check the experiment ledger and recover economic moments from saved policies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro.models import hank_consumption_gradient, hank_consumption_moments

from .solve import ARRAYS, CENTER, DATES, DECAY, MAIN, SHOCK, design, model

KEY = ["sigma_e", "rho_e", "n_a", "n_e", "a_max", "horizon"]
LABELS = [f"C_{t}" for t in DATES] + ["sd_log_c"]


def expected_keys(plan=design):
    return [(*key, t) for key, horizons in plan().items() for t in horizons]


def load_run(folder, entry):
    """Refuse corrupt or misallocated results before statistical processing."""
    key = tuple(entry["key"])
    sigma, rho, na, ne, cap, t = key
    filename = f"s{sigma:.2f}_r{rho:.3f}_a{na}_e{ne}_b{cap:g}_t{t}.npz"
    path = folder / filename
    if entry["file"] != filename or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"snapshot identity mismatch for {key}")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        ss = model.OneAssetHANKSteadyState(
            calibration=meta["calibration"], aggregates=meta["aggregates"],
            diagnostics=meta["steady_diagnostics"], converged=meta["steady_converged"],
            **{k: data[k] for k in ARRAYS},
        )
        paths = pd.DataFrame(data["paths"], columns=data["names"], index=pd.RangeIndex(t, name="period"))
    p = ss.calibration
    fixed = {"sigma_e": sigma, "rho_e": rho, "r": .005, "B": 5.6,
             "eis": .5, "frisch": .5, "mu": 1.2, "phi": 1.5, "kappa": .1}
    for k, field in (("market", "market_residual_max_abs"), ("euler", "euler_kkt_max"),
                     ("top_mass", "upper_grid_mass")):
        if field not in meta["diagnostics"] or entry[k] != meta["diagnostics"][field]:
            raise ValueError(f"inconsistent diagnostic {field} for {key}")
    if (tuple(meta["key"]) != key or not meta["nonlinear"] or meta["shock"] != SHOCK
            or meta["decay"] != DECAY or any(p[k] != v for k, v in fixed.items())
            or ss.distribution.shape != (na, ne) or ss.asset_grid[-1] != cap
            or meta["converged"] != entry["converged"]):
        raise ValueError(f"experiment mismatch for {key}")
    return model.OneAssetHANKResult(paths, ss, True, meta["converged"], meta["diagnostics"])


def cross_check(run, moments):
    """Recover the shock from returns and the moments from alternative identities."""
    h = run.paths
    ss = run.steady_state
    p = ss.calibration
    pi = h.pi.to_numpy()
    lagged = np.r_[0., SHOCK * DECAY**np.arange(len(h)-1) + p["phi"]*pi[:-1]]
    np.testing.assert_allclose((1+p["r"]+h.r)*(1+pi), 1+p["r"]+lagged, atol=1e-14, rtol=0)
    # Dividends already deduct adjustment costs. Total wage income plus
    # dividends is available for consumption, up to the goods residual.
    c = (p["w"]+h.w)*(1+h.Y) + ss.aggregates["Div"] + h.Div - h.goods_mkt - ss.aggregates["C"]
    x = np.log(ss.policy_c)

    def avg(a):
        return np.average(a, weights=ss.distribution)

    sd = np.sqrt(avg(x**2)-avg(x)**2)
    np.testing.assert_allclose(moments, [*c.loc[list(DATES)], sd], atol=2e-14, rtol=0)


def projections(run):
    """Compare the monetary adjoint with full linear and nonlinear solutions."""
    t = len(run.paths)
    ss = run.steady_state
    linear = model.solve_one_asset_hank(ss, horizon=t, magnitude=SHOCK, rho=DECAY)
    if not linear.converged:
        raise RuntimeError("linear comparison failed")
    impulse = SHOCK * DECAY**np.arange(t)
    for periods in (1, 4):
        w = (np.arange(t) < periods).astype(float)
        result = hank_consumption_gradient(ss, w)
        direct = float(w @ linear.paths.C)
        projection = float(result.gradient @ impulse)
        np.testing.assert_allclose(projection, direct, atol=2e-12, rtol=0)
        np.testing.assert_allclose(result.gradient[-1], 0., atol=1e-14)
        yield dict(horizon=t, periods=periods, linear=direct, projection=projection,
                   nonlinear=float(w @ run.paths.C), terminal=result.gradient[-1],
                   impact=result.gradient[0], residual=result.residual_norm,
                   backward_error=result.backward_error, rcond=result.reciprocal_condition)


def audit(folder, plan=design):
    """Keep failures visible. Never silently omit, overwrite, or impute a trial."""
    environment = json.loads((folder / "environment.json").read_text())
    if environment["solver_hash"] != hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest():
        raise ValueError("solver source differs from the snapshot generator")
    trials = [json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()]
    by_key = {tuple(x["key"]): x for x in trials}
    if len(trials) != len(by_key) or set(by_key) != set(expected_keys(plan)):
        raise ValueError("missing, duplicate or unexpected experiment keys")
    rows, gradients = [], []
    for key in expected_keys(plan):
        entry = by_key[key]
        row = dict(zip(KEY, key), status="failed", reason=entry.get("failure", ""),
                   retries=" | ".join(entry["attempts"]), snapshot=entry.get("sha256", ""))
        rows.append(row)
        if "failure" in entry:
            continue
        run = load_run(folder, entry)
        ss = run.steady_state
        info = run.diagnostics
        row.update(beta=ss.calibration["beta"], vphi=ss.calibration["vphi"],
                   stationary_max_saving=ss.policy_a.max(),
                   stationary_exit_mass=ss.distribution[ss.policy_a > ss.asset_grid[-1]].sum(),
                   stationary_market=ss.diagnostics["market_residual_max_abs"],
                   market=info["market_residual_max_abs"], budget=info["household_budget_error"],
                   euler=info.get("euler_kkt_max"), top_mass=info["upper_grid_mass"],
                   mass_error=info["mass_error"])
        try:
            moments = hank_consumption_moments(run, periods=DATES)
        except (ValueError, ArithmeticError) as exc:
            row.update(status="screened", reason=str(exc))
            continue
        cross_check(run, moments)
        row.update(status="ok", path_max_saving=moments.attrs["diagnostics"]["path_max_saving"],
                   **moments.to_dict())
        if key[:-1] == (*CENTER, *MAIN[:-1]):
            gradients.extend(projections(run))
    return pd.DataFrame(rows), pd.DataFrame(gradients)
