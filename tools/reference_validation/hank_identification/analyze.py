"""Invert the HANK candidate tests and run paired Gaussian experiments."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, ncx2

from puremacro.structural import MomentTargets, test_moment_candidates

from .audit import KEY, LABELS, audit, expected_keys
from .explorer import write_explorer
from .solve import CENTER, DATES, MAIN, REFERENCE, RHOS, SIGMAS, design, extension, wider_caps

POINTS = pd.MultiIndex.from_product([SIGMAS, RHOS], names=KEY[:2])
GRIDS = tuple(itertools.product((120, 240), (7, 11), (600.,), (12, 40, 120)))
COARSER = ((120, 11, 600., 120), (240, 7, 600., 120), (240, 11, 600., 40))
SEED, DRAWS = 13122026, 5000
SD = np.array([4e-5, 3.5e-5, 2e-5, 1e-5, .015])
CORR = np.eye(5)
CORR[:4, :4] = .65**np.abs(np.subtract.outer(DATES, DATES))
COV = CORR * np.outer(SD, SD)


def checked(rows, plan):
    """Check a rectangular experiment, including unavailable predictions."""
    frame = rows.set_index(KEY)
    if not frame.index.is_unique or set(frame.index) != set(expected_keys(plan)):
        raise ValueError("unexpected or missing trial")
    ok = frame["status"] == "ok"
    moments = frame[LABELS].astype(float)
    if not np.isfinite(moments[ok]).all().all() or moments[~ok].notna().any().any():
        raise ValueError("moment availability and trial status disagree")
    return moments


def panels(rows):
    moments = checked(rows, design)
    target = moments.loc[(*CENTER, *REFERENCE)].to_numpy()
    if not np.isfinite(target).all():
        raise ValueError("the generating target is unavailable")
    return target, {g: moments.xs(g, level=KEY[2:]).reindex(POINTS) for g in GRIDS}


def whiten(diff, cov):
    """Return rows in units of joint measurement uncertainty."""
    return np.linalg.solve(np.linalg.cholesky(cov), np.asarray(diff).T).T


def check_order(frame):
    if not frame.index.equals(POINTS) or list(frame.columns) != LABELS:
        raise ValueError("unexpected candidate or moment order")


def evaluate(target, cov, predictions, radii=None):
    check_order(predictions)
    q = len(target)
    targets = MomentTargets(target, cov, tuple(LABELS[:q]),
                            units=(("level deviation",)*4 + ("log SD",))[:q])
    # A missing coarsening leaves the sensitivity decision unresolved. Keep
    # its ordinary point calculation in the separate zero-radius panel.
    valid = pd.Series(True, index=POINTS) if radii is None else radii.notna()
    test = test_moment_candidates(
        targets, predictions.iloc[:, :q].where(valid), calibration="gaussian_known",
        radius=0. if radii is None else radii.fillna(0.),
        source="fixed predictions" if radii is None else "largest paired one-axis coarsening",
    )
    frame = test.to_frame()
    frame.loc[~valid, "radius"] = np.nan
    frame.loc[~valid, "status"] = "unavailable_comparison"
    frame["decision"] = "unresolved"
    frame.loc[test.inner, "decision"] = "retain"
    frame.loc[POINTS.difference(test.outer), "decision"] = "reject"
    return frame


def decisions(target, grids):
    tables = []
    for q in (4, 5):
        for grid, predictions in grids.items():
            settings = dict(zip(KEY[2:], grid))
            for scale in ((.5, 1., 2.) if grid == MAIN else (1.,)):
                cov = COV[:q, :q] * scale**2
                point = evaluate(target[:q], cov, predictions)
                tables.append(point.assign(**settings, scale=scale, scenario="point"))
                if grid == MAIN:
                    gaps = [whiten((predictions-grids[g]).iloc[:, :q], cov) for g in COARSER]
                    radius = pd.Series(np.linalg.norm(gaps, axis=2).max(axis=0), index=POINTS)
                    sensitivity = evaluate(target[:q], cov, predictions, radius)
                    tables.append(sensitivity.assign(**settings, scale=scale, scenario="sensitivity"))
    return pd.concat(tables).reset_index()


def comparisons(tests):
    """Pair decisions differing in exactly one adjacent resolution."""
    points = tests[(tests.scale == 1) & (tests.scenario == "point")]
    rows = []
    for axis, start, end in (("n_a", 120, 240), ("n_e", 7, 11), ("horizon", 12, 40),
                             ("horizon", 40, 120)):
        cols = [k for k in KEY if k != axis] + ["df"]
        paired = points[points[axis] == start].merge(
            points[points[axis] == end], on=cols, validate="one_to_one", suffixes=("_a", "_b"))
        for q, part in paired.groupby("df"):
            a, b = part.decision_a, part.decision_b
            valid = (a != "unresolved") & (b != "unresolved")
            rows.append(dict(axis=axis, coarse=start, fine=end, df=q, pairs=len(part),
                             unresolved=(~valid).sum(), changes=((a != b) & valid).sum(),
                             lost=((a == "retain") & (b == "reject")).sum(),
                             gained=((a == "reject") & (b == "retain")).sum()))
    return pd.DataFrame(rows)


def center_checks(rows):
    """Changes at the generating pair relative to the finer, joint target."""
    center = rows[(rows.sigma_e == CENTER[0]) & (rows.rho_e == CENTER[1])].copy()
    values = center.set_index(KEY[2:])[LABELS]
    for q in (4, 5):
        for ref, name in ((MAIN, "main"), (REFERENCE, "target")):
            delta = values - values.loc[ref]
            gap = whiten(delta.iloc[:, :q], COV[:q, :q])
            center[f"distance_{name}_{q}"] = np.linalg.norm(gap, axis=1)
    return center


def simulation(target, main, *, draws=DRAWS):
    """Common Gaussian shocks for both moment choices and both generating grids."""
    check_order(main)
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal((draws, 5)) @ np.linalg.cholesky(COV).T
    m = POINTS.get_loc(CENTER)
    summaries, individual = [], []
    for name, truth in (("main", main.loc[CENTER].to_numpy()), ("reference", target)):
        for q in (4, 5):
            cov, y = COV[:q, :q], truth[:q]
            offsets = whiten(main.to_numpy()[:, :q] - y, cov)
            eps = whiten(noise[:, :q], cov)
            statistic = np.sum((offsets[None, :, :] - eps[:, None, :])**2, axis=2)
            cutoff = chi2.isf(.05, q)
            keep = statistic <= cutoff
            missing = ~np.isfinite(offsets).all(axis=1)
            if missing[m]:
                raise ValueError("unavailable generating candidate")
            # Recalculate selected draws through the public API, which uses
            # a Cholesky factor of the correlation matrix after rescaling.
            for i in (0, draws//2, draws-1):
                check = evaluate(y+noise[i, :q], cov, main)
                np.testing.assert_allclose(check.statistic, statistic[i], atol=2e-10, rtol=1e-11)
                np.testing.assert_array_equal(check.decision == "retain", keep[i])
                np.testing.assert_array_equal(check.decision == "unresolved", missing)
            # The squared norms of shifted standard normals give a second
            # check for every marginal probability and the expected count.
            ncp = np.sum(offsets**2, axis=1)
            exact = ncx2.cdf(cutoff, q, ncp)
            frequencies = np.where(missing, np.nan, keep.mean(axis=0))
            individual.append(POINTS.to_frame(index=False).assign(
                generator=name, df=q, ncp=ncp, frequency=frequencies, probability=exact,
                mcse=np.sqrt(exact*(1-exact)/draws)))
            size = keep.sum(axis=1)
            true = keep[:, m]
            # With unknown predictions report partial counts, withholding
            # functionals that require the full set.
            summaries.append(dict(
                generator=name, df=q, draws=draws, seed=SEED, unresolved=missing.sum(),
                retention=true.mean(), retention_exact=exact[m],
                retention_mcse=np.sqrt(exact[m]*(1-exact[m])/draws),
                mean_size_lower=size.mean(), mean_size_upper=size.mean()+missing.sum(),
                mean_size_exact=exact.sum(), mean_size_mcse=size.std(ddof=1)/np.sqrt(draws),
                empty=np.nan if missing.any() else (size == 0).mean(),
                singleton=np.nan if missing.any() else (size == 1).mean(),
                unique_true=np.nan if missing.any() else ((size == 1) & true).mean(),
                any_rival=np.nan if missing.any() else (size > true.astype(int)).mean(),
            ))
    return pd.DataFrame(summaries), pd.concat(individual, ignore_index=True)


def frozen_rows(folder=Path(__file__).with_name("evidence")):
    """Replay audited moments without invoking the nonlinear solver."""
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "moments.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["moments_sha256"]:
        raise ValueError("frozen moment checksum mismatch")
    return pd.read_csv(path, float_precision="round_trip")


def run(rows, output, extra=None, caps=None):
    target, grids = panels(rows)
    table = decisions(target, grids)
    summary, individual = simulation(target, grids[MAIN])
    outputs = {"decisions": table, "refinements": comparisons(table),
               "center": center_checks(rows), "simulation": summary, "probabilities": individual}
    for name, data in outputs.items():
        data.to_csv(output / f"{name}.csv", index=False)
    if extra is not None:
        from .follow_up import compare

        checked(extra, extension)
        checked(caps, wider_caps)
        extra_table, stats, probabilities = compare(rows, extra, caps)
        extra_table.to_csv(output / "extension-decisions.csv", index=False)
        stats.to_csv(output / "extension-simulation.csv", index=False)
        probabilities.to_csv(output / "extension-probabilities.csv", index=False)
        print(stats.to_string(index=False))
        table = pd.concat([table, extra_table[extra_table.scenario != "compare_11_21"]])
    write_explorer(table, output / "identification.html")
    print(rows.status.value_counts().to_string())
    print(outputs["refinements"].to_string(index=False))
    print(summary.to_string(index=False))


def materialize(folder, output, plan):
    rows, projections = audit(folder, plan)
    output.mkdir(parents=True, exist_ok=True)
    if len(projections):
        projections.to_csv(output / "projections.csv", index=False)
    csv = output / "moments.csv"
    rows.to_csv(csv, index=False)
    meta = json.loads((folder / "environment.json").read_text())
    meta.update(moments_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                ledger_sha256=hashlib.sha256((folder / "runs.jsonl").read_bytes()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solutions", type=Path, help="audit fresh NPZ runs instead of replaying moments")
    parser.add_argument("--extension", type=Path, help="also audit a fresh exploratory experiment")
    parser.add_argument("--wider-caps", type=Path, help="wider 31-state runs for the follow-up")
    args = parser.parse_args()
    if bool(args.extension) != bool(args.wider_caps):
        parser.error("supply both --extension and --wider-caps for the exploratory analysis")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.solutions:
        rows = materialize(args.solutions, args.output, design)
        extra = materialize(args.extension, args.output / "extension", extension) if args.extension else None
        caps = materialize(args.wider_caps, args.output / "caps", wider_caps) if args.wider_caps else None
    else:
        if args.extension:
            parser.error("--extension requires --solutions")
        rows = frozen_rows()
        extra = frozen_rows(Path(__file__).with_name("evidence") / "extension")
        caps = frozen_rows(Path(__file__).with_name("evidence") / "caps")
    run(rows, args.output, extra, caps)


if __name__ == "__main__":
    main()
