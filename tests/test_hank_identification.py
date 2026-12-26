"""Independent checks of the discrete HANK experiment and failure handling."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.models import calibrate_one_asset_hank, hank_consumption_moments, solve_one_asset_hank
from tools.reference_validation.hank_identification import analyze, audit, solve
from tools.reference_validation.hank_identification.follow_up import compare

EVIDENCE = Path(analyze.__file__).with_name("evidence")


@pytest.mark.parametrize("initial", [(0., .8), (.999, .8), (.98, -1.), (True, .8), (.98,),
                                      (.98, np.nan), (.98, 1j), [0.98, .8]])
def test_initial_preferences_require_admissible_pair(initial):
    with pytest.raises(ValueError, match="initial_preferences"):
        calibrate_one_asset_hank(initial_preferences=initial)


def test_warm_start_and_nonlinear_snapshot(tmp_path):
    params = dict(n_a=60, n_e=3, a_max=150.)
    cold = calibrate_one_asset_hank(**params)
    warm = calibrate_one_asset_hank(**params, initial_preferences=(.982, .79))
    for k in ("beta", "vphi"):
        assert warm.calibration[k] == pytest.approx(cold.calibration[k], abs=1e-9)
    np.testing.assert_allclose(warm.policy_c, cold.policy_c, atol=1e-8)
    key = (*solve.CENTER, 60, 3, 150.)
    run = solve_one_asset_hank(warm, nonlinear=True, horizon=12)
    entry = dict(key=[*key, 12], **solve.snapshot(tmp_path, key, 12, run))
    with pytest.raises(ValueError, match="diagnostic"):
        audit.load_run(tmp_path, dict(entry, market=1.))
    read = audit.load_run(tmp_path, entry)
    measured = hank_consumption_moments(read)
    audit.cross_check(read, measured)
    np.testing.assert_array_equal(measured, hank_consumption_moments(run))
    read.paths.loc[1, "r"] += .0001
    with pytest.raises(AssertionError):
        audit.cross_check(read, measured)
    with pytest.raises(ValueError, match="identity"):
        audit.load_run(tmp_path, dict(entry, sha256="0"*64))


def test_design_complete_and_hash_checked(tmp_path):
    rows = analyze.frozen_rows()
    assert len(solve.design()) == 89 and len(rows) == 258
    assert rows.status.eq("ok").all()
    assert rows.loc[rows.retries.notna(), audit.KEY[:-1]].drop_duplicates().shape[0] == 18
    assert rows.market.max() < 1e-9 and rows.budget.max() < 1e-9
    assert (rows.stationary_max_saving <= rows.a_max).all()
    assert (rows.path_max_saving <= rows.a_max).all()
    assert rows.top_mass.max() < 1e-8 and rows.euler.max() < .01
    assert rows.snapshot.str.fullmatch("[0-9a-f]{64}").all()
    for broken in [rows.iloc[1:], pd.concat([rows, rows.iloc[:1]])]:
        with pytest.raises(ValueError, match="trial"):
            analyze.panels(broken)
    (tmp_path / "manifest.json").write_bytes((EVIDENCE / "manifest.json").read_bytes())
    (tmp_path / "moments.csv").write_text("wrong")
    with pytest.raises(ValueError, match="checksum"):
        analyze.frozen_rows(tmp_path)


@pytest.fixture(scope="module")
def study():
    return analyze.panels(analyze.frozen_rows())


def test_point_tests_against_covariance_solve_and_numerical_radius(study):
    target, grids = study
    table = analyze.decisions(target, grids)
    assert len(table) == 714
    main = table.query("n_a == 240 and n_e == 11 and horizon == 120 and scale == 1")
    for q, count, inner, undecided in [(4, 8, 4, 8), (5, 2, 1, 4)]:
        point = main[(main.df == q) & (main.scenario == "point")]
        robust = main[(main.df == q) & (main.scenario == "sensitivity")]
        assert (point.decision == "retain").sum() == count
        assert (robust.decision == "retain").sum() == inner
        assert (robust.decision == "unresolved").sum() == undecided
        cov = analyze.COV[:q, :q]
        base = grids[solve.MAIN].to_numpy()[:, :q]

        def distance(x):
            return np.sqrt(np.sum(x * np.linalg.solve(cov, x.T).T, axis=1))

        np.testing.assert_allclose(point.statistic, distance(base-target[:q])**2)
        expected = np.maximum.reduce([distance(base-grids[g].to_numpy()[:, :q])
                                      for g in analyze.COARSER])
        np.testing.assert_allclose(robust.radius, expected)
    paired = analyze.comparisons(table)
    assert paired.changes.tolist() == [0, 0, 16, 8, 40, 12, 0, 0]
    assert paired.unresolved.sum() == 0


def test_missing_neighbor_does_not_turn_into_zero_radius(study):
    target, panels = study
    grids = {g: data.copy() for g, data in panels.items()}
    grids[analyze.COARSER[1]].loc[solve.CENTER] = np.nan
    table = analyze.decisions(target, grids)
    center = table.query("sigma_e == 0.5 and rho_e == 0.966 and n_e == 11 and "
                         "n_a == 240 and horizon == 120 and scale == 1")
    robust = center[center.scenario == "sensitivity"]
    assert len(robust) == 2 and robust.radius.isna().all()
    assert robust.decision.eq("unresolved").all()
    assert center[center.scenario == "point"].decision.eq("retain").all()


def test_simulation_checks_gaussian_marginals(study):
    target, grids = study
    with pytest.raises(ValueError, match="order"):
        analyze.simulation(target, grids[solve.MAIN].iloc[::-1])
    results, individual = analyze.simulation(target, grids[solve.MAIN])
    assert len(individual) == 84
    np.testing.assert_allclose(results.retention_exact, [.95, .95, .641214, .672213], atol=1e-6)
    assert ((results.retention-results.retention_exact).abs() < 4*results.retention_mcse).all()
    assert ((results.mean_size_lower-results.mean_size_exact).abs() < 4*results.mean_size_mcse).all()
    np.testing.assert_allclose(results.any_rival + results["empty"] + results.unique_true, 1.)
    broken = grids[solve.MAIN].copy()
    broken.iloc[0] = np.nan
    partial, _ = analyze.simulation(target, broken, draws=10)
    assert partial.unresolved.eq(1).all() and partial["empty"].isna().all()
    assert partial.mean_size_exact.isna().all()


def test_exploratory_grid_keeps_original_target_and_center():
    rows = analyze.frozen_rows()
    extra = analyze.frozen_rows(EVIDENCE / "extension")
    caps = analyze.frozen_rows(EVIDENCE / "caps")
    for folder in (EVIDENCE, EVIDENCE / "extension", EVIDENCE / "caps"):
        meta = json.loads((folder / "manifest.json").read_text())
        assert meta["solver_hash"] == hashlib.sha256(Path(solve.model.__file__).read_bytes()).hexdigest()
    analyze.checked(extra, solve.extension)
    assert len(extra) == 21
    screened = extra[extra.n_e == 31]
    assert screened.status.eq("screened").all()
    assert screened.stationary_max_saving.iloc[0] > 600.
    assert screened[audit.LABELS].isna().all().all()
    analyze.checked(caps, solve.wider_caps)
    table, sims, _ = compare(rows, extra, caps)
    assert (table[table.target_n_e == 31].target_cap > 600).all()
    assert len(table) == 4*2*21
    assert sims.unresolved.eq(0).all()
    original = sims.query("n_e == 11 and target_n_e == 21")
    np.testing.assert_allclose(original.retention_exact, [.641214, .672213], atol=1e-6)
    refined = sims.query("n_e == 21 and target_n_e == 21")
    assert refined.retention_exact.between(.949, .951).all()
    wider = sims.query("n_e == 21 and target_n_e == 31")
    np.testing.assert_allclose(wider.retention_exact, [.94057, .94175], atol=1e-5)
    keep = table.query("scenario == 'compare_21_31' and decision == 'retain'")
    assert keep.groupby("df").size().tolist() == [9, 3]
    assert keep[keep.df == 5].sigma_e.tolist() == [.45, .50, .55]


def test_adjoint_projections_match_ordinary_solve_and_nonlinear_samples():
    rows = analyze.frozen_rows()
    projections = pd.read_csv(EVIDENCE / "projections.csv", float_precision="round_trip")
    assert len(projections) == 8
    np.testing.assert_allclose(projections.projection, projections.linear, rtol=0, atol=2e-12)
    assert (projections.terminal == 0).all()
    assert (projections.backward_error < 1e-10).all()
    assert (projections.rcond > 0).all()
    center = rows.query("sigma_e == .50 and rho_e == .966 and n_a == 240 and n_e == 11 and a_max == 600")
    impact = projections[projections.periods == 1].set_index("horizon")
    assert set(impact.index) == {12, 40, 120, 240}
    pd.testing.assert_series_equal(impact.nonlinear.sort_index(), center.set_index("horizon").C_0.sort_index(),
                                   check_names=False, check_exact=True)
