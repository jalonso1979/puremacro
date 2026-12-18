"""Economic identities for interpolated portfolio choices."""

from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

from puremacro import dp

src = files("puremacro.dp").joinpath("_examples/portfolio.mod").read_text()
pairs = np.array([[0.1, 0.05], [3.1, 2.1], [4.0, 0.5], [28.0, 8.5]])


@pytest.fixture(scope="module")
def base():
    return dp.solve_mod(src)


def test_offgrid_uses_budget_and_not_interpolated_consumption(base):
    frame = dp.audit_portfolio(base, pairs)
    assert len(frame) == len(pairs) * 2 and frame.violation.ge(0).all()
    d = frame.next_illiquid - 1.0125 * frame.illiquid
    cost = 0.5 * d**2 / (frame.illiquid + 0.25)
    np.testing.assert_allclose(
        frame.consumption, 1.005 * frame.liquid + frame.productivity - d - frame.next_liquid - cost
    )
    assert not frame.upper_grid.any()


def test_no_income_risk_asset_euler_and_binding_inequality():
    deterministic = src.replace("markov([.5,1.5],[[.95,.05],[.10,.90]])", "markov([1],[[1]])")
    s = dp.solve_mod(deterministic)
    row = dp.audit_portfolio(s, [[0, 0]]).iloc[0]
    assert row.consumption == pytest.approx(1.0) and row.next_liquid == row.next_illiquid == 0
    assert row.gap_illiquid == pytest.approx(1 - 0.98 * 1.0125)
    assert row.gap_liquid == pytest.approx(1 - 0.98 * 1.005)
    assert row.violation == 0


def test_reversed_asset_order():
    original = "state a=40*linspace(0,1,na)^2;\nstate b=10*linspace(0,1,nb)^1.5;"
    reverse = src.replace(original, "\n".join(reversed(original.splitlines())))
    assert reverse != src
    s = dp.solve_mod(reverse)
    pd.testing.assert_frame_equal(
        dp.audit_portfolio(s, pairs), dp.audit_portfolio(dp.solve_mod(src), pairs)
    )


def test_refinement_respects_budget_and_original_model():
    model = dp.load_mod(src)
    old = model._states.copy()
    r = dp.refine_portfolio(model, pairs, max_cells=394, max_rounds=4, audit_tol=0.001)
    assert not r.accepted and r.history.cells.iloc[-1] <= 394
    assert len(r.history) == 2 and r.history.worst.iloc[1] < r.history.worst.iloc[0]
    for (_, g1), (_, g2) in zip(old, model._states):
        np.testing.assert_array_equal(g1, g2)
    s = dp.refine_portfolio(src, [[5, 1]], max_rounds=2, audit_tol=0.001)
    pd.testing.assert_frame_equal(r.history, s.history)
    assert s.solution.raw.aprime.shape == (14, 14, 2)
    with pytest.raises(RuntimeError, match="Euler"):
        dp.refine_portfolio(src, pairs, max_rounds=1, strict=True, audit_tol=0.001)


@pytest.mark.parametrize(
    "points", [[[-1, 0]], [[np.nan, 0]], [[0, 0, 0]], [], pd.DataFrame({"b": [1.0], "a": [2.0]})]
)
def test_pairs_rejected(base, points):
    with pytest.raises(ValueError):
        dp.audit_portfolio(base, points)


def test_grid_limits():
    with pytest.raises(ValueError, match="max_cells"):
        dp.refine_portfolio(src, pairs, max_cells=280)
    with pytest.raises(ValueError, match="max_rounds"):
        dp.refine_portfolio(src, pairs, max_rounds=0)
    with pytest.raises(ValueError, match="two-asset"):
        dp.audit_portfolio(
            dp.solve_mod(files("puremacro.dp").joinpath("_examples/household.mod")), pairs
        )


@pytest.mark.parametrize("gamma,chi1", [(1.0, 1.0), (1.5, 1.2)])
def test_euler_gaps_against_two_date_utility_gradient(gamma, chi1):
    """Differentiate the budgets directly, holding the second saving choices fixed."""
    from scipy.interpolate import RegularGridInterpolator

    sol = dp.solve_mod(src, params={"gamma": gamma, "chi_1": chi1})
    frame = dp.audit_portfolio(sol, [[0.5, 0.6], [5.0, 3.0], [15.0, 4.0]])
    policy = RegularGridInterpolator(
        (sol.grids["a"], sol.grids["b"]),
        np.stack([sol.raw.aprime, sol.raw.bprime], axis=-1),
    )

    def utility(a, b, z, ap, bp):
        d = ap - 1.0125 * a
        adjustment = abs(d) ** (1 + chi1) / ((1 + chi1) * (a + 0.25) ** chi1)
        c = 1.005 * b + z - d - bp - adjustment
        return np.log(c) if gamma == 1.0 else (c ** (1 - gamma) - 1) / (1 - gamma)

    for row in frame.itertuples():
        choice = np.array([row.next_illiquid, row.next_liquid])
        app, bpp = policy([choice])[0].T
        probabilities = sol.P[int(row.productivity > 1)]

        def value(v):
            current = utility(row.illiquid, row.liquid, row.productivity, *v)
            future = utility(*v, sol.grids["z"], app, bpp)
            return current + 0.98 * (probabilities @ future)

        # Marginal cost minus discounted benefit is minus the utility
        # gradient, divided by current marginal utility.
        h = 1.0e-5
        gap = [
            (value(choice - h * e) - value(choice + h * e)) * row.consumption**gamma / (2 * h)
            for e in np.eye(2)
        ]
        np.testing.assert_allclose(gap, [row.gap_illiquid, row.gap_liquid], atol=1.0e-8, rtol=0)


def test_audit_rejects_infeasible_second_date_only(base):
    from copy import copy
    from dataclasses import replace

    corrupt = copy(base)
    ap, bp = base.raw.aprime.copy(), base.raw.bprime.copy()
    # Today's decisions are feasible and land exactly on liquid node 1.
    # Tomorrow's decision violates the borrowing limit but still gives c > 0.
    ap[0, 0, :], bp[0, 0, :] = 0.0, base.grids["b"][1]
    bp[0, 1, :] = -0.1
    corrupt.raw = replace(base.raw, aprime=ap, bprime=bp)
    with pytest.raises(RuntimeError, match="asset policy exits"):
        dp.audit_portfolio(corrupt, [[0.0, 0.0]])


def test_audit_preserves_original_calibration_and_compilation():
    model = dp.load_mod(src)
    sol = model.solve(method="egm")
    hook = sol._c.policy_values
    frame = dp.audit_portfolio(sol, pairs)
    model.parameters(w=-1.0)
    model.state("extra", [0, 1])
    pd.testing.assert_frame_equal(frame, dp.audit_portfolio(sol, pairs))
    assert sol._c.policy_values is hook


def test_refinement_reports_caller_overlap(base):
    midpoint = [base.grids[name][1] / 2 for name in ("a", "b")]
    result = dp.refine_portfolio(src, [[0, 0], midpoint, [3.1, 2.1]], max_rounds=1)
    assert result.audit.on_grid.tolist() == [True, False, False] * 2
    assert result.audit.tested_midpoint.tolist() == [False, True, False] * 2


def test_adaptive_portfolio_original_holdout_and_fresh_stress_states():
    audit_pairs = np.stack(
        np.meshgrid(np.linspace(0.1, 38, 19), np.linspace(0.05, 9.95, 17)), axis=-1
    ).reshape(-1, 2)
    initial = dp.solve_mod(src)
    # The coarse grid is inaccurate at its artificial upper bound.
    boundary = dp.audit_portfolio(initial, [[0, 10]])
    assert boundary.violation.max() > 0.01
    old = dp.refine_portfolio(src, audit_pairs, strategy="midpoint", max_rounds=4)
    assert not old.accepted
    assert old.history.worst.iloc[-1] > 0.02 and old.audit.violation.max() > 0.02
    r = dp.refine_portfolio(src, audit_pairs, guard_nodes=2, strict=True)
    assert r.accepted and r.history.cells.max() <= 5000
    assert not r.audit[["on_grid", "tested_probe", "upper_grid"]].any().any()
    assert r.audit.violation.max() <= 0.01
    assert r.history.worst.iloc[-1] <= 0.01
    assert dp.audit_portfolio(r.solution, [[0, 10]]).next_liquid.max() > 10
    a, b = [r.solution.grids[name] for name in ("a", "b")]
    for name, grid in (("a", a), ("b", b)):
        original = initial.grids[name]
        assert np.isin(original, grid).all()
        assert grid[-1] == pytest.approx(original[-1] + 2 * np.diff(original)[-1])
    centers = np.stack(np.meshgrid((a[1:] + a[:-1]) / 2, (b[1:] + b[:-1]) / 2), axis=-1).reshape(-1, 2)
    worst = dp.audit_portfolio(r.solution, centers).violation.max()
    assert worst == pytest.approx(r.history.midpoint_worst.iloc[-1])
    assert worst <= 0.01
    # These states have never been supplied to the refiner.
    x = np.random.default_rng(117).uniform([0, 0], [40, 10], (12000, 2))
    fresh = np.vstack([x, x / [1, 100], x / [100, 1]])
    stress = dp.audit_portfolio(r.solution, fresh)
    assert stress.violation.max() <= 0.01
    assert not stress.upper_grid.any()
    assert abs(r.solution.raw.hh_block.budget_residual) < 1e-8


def test_refinement_strategy_and_guard_validation():
    for bad in [-1, True, 1.5, "2"]:
        with pytest.raises(ValueError, match="guard_nodes"):
            dp.refine_portfolio(src, pairs, guard_nodes=bad)
    with pytest.raises(ValueError, match="max_cells"):
        dp.refine_portfolio(src, pairs, guard_nodes=2, max_cells=390)
    with pytest.raises(ValueError, match="strategy"):
        dp.refine_portfolio(src, pairs, strategy="anything")
    # Guards cannot silently widen the caller's declared test domain.
    with pytest.raises(ValueError, match="outside"):
        dp.refine_portfolio(src, [[41, 0]], guard_nodes=2)
