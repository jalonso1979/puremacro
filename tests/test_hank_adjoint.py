"""Monetary sensitivities of weighted one-asset HANK consumption responses."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from puremacro.models import (
    HANKConsumptionGradientResult,
    HANKEquilibriumWorkspace,
    calibrate_one_asset_hank,
    hank_adjoint,
    hank_consumption_gradient,
    monetary_scenario_tree,
    solve_one_asset_hank,
)
from puremacro.models.one_asset_hank import _linear_system


@pytest.fixture(scope="module")
def steady():
    return calibrate_one_asset_hank(n_a=100, n_e=3)


def test_all_direct_columns_and_transpose_equation(steady, monkeypatch):
    t = 12
    w = np.random.default_rng(23).normal(size=t)
    A, B, outcomes, external, *_ = _linear_system(steady, t)
    C, D = outcomes["C"], external["C"]
    dx = np.linalg.solve(A, -B)
    calls = []
    solve = hank_adjoint.lu_solve

    def traced_solve(factors, rhs, trans):
        calls.append((rhs.shape, trans))
        return solve(factors, rhs, trans=trans)

    monkeypatch.setattr(hank_adjoint, "lu_solve", traced_solve)
    result = hank_consumption_gradient(steady, w)
    assert calls == [((3*t,), 1)]
    assert isinstance(result, HANKConsumptionGradientResult)
    np.testing.assert_allclose(result.gradient, w @ (C @ dx + D), atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.direct, w @ D, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.equilibrium, w @ C @ dx, atol=1e-12, rtol=0)
    assert result.direct[-1] == result.equilibrium[-1] == result.gradient[-1] == 0
    np.testing.assert_array_equal(result.gradient, result.direct + result.equilibrium)
    rhs = C.T @ w
    residual = np.linalg.norm(A.T @ result.adjoint - rhs, np.inf)
    scale = np.linalg.norm(A, 1) * max(abs(result.adjoint)) + max(abs(rhs))
    assert result.residual_norm == pytest.approx(residual, abs=1e-14)
    assert result.backward_error == pytest.approx(residual / scale, abs=1e-15)
    assert result.backward_error < 1e-13
    assert 0 < result.reciprocal_condition < 1


def test_author_projection_and_opposite_sign(steady):
    w = np.r_[np.full(4, .25), np.zeros(36)]
    gradient = hank_consumption_gradient(steady, w).gradient
    assert gradient[0] < 0
    cut = -.0025 * .61 ** np.arange(40)
    path = Path(__file__).parent / "fixtures/hank_equilibrium/hank_equilibrium_100_3_40.npz"
    with np.load(path) as published:
        expected = w @ published["linear_C"]
    assert gradient @ cut == pytest.approx(expected, rel=0, abs=2.5e-9)
    assert gradient @ cut > 0
    hike = solve_one_asset_hank(steady, horizon=40, magnitude=.0025)
    assert hike.converged
    assert w @ hike.paths.C.to_numpy() == pytest.approx(gradient @ -cut, abs=1e-13)


def test_mixed_shocks_vs_independent_nonlinear_equilibrium(steady):
    t = 10
    weights = np.array([.5, .1, 0., -.2, 0., 0., .2, 0., 0., .1])
    direction = np.random.default_rng(123).normal(size=t)
    tree = monetary_scenario_tree(horizon=t, innovations=(0.,), probabilities=(1.,), branch_date=0)
    workspace = HANKEquilibriumWorkspace(steady, tree)
    step = 1e-5
    solutions = [workspace.solve(monetary_shocks=sign * step * direction, tolerance=1e-9)
                 for sign in (1., -1.)]
    assert all(s.converged and s.diagnostics["market_residual_max_abs"] <= 1e-9 for s in solutions)
    up, down = (s.paths.C.to_numpy() for s in solutions)
    measured = weights @ (up - down) / (2 * step)
    predicted = hank_consumption_gradient(steady, weights).gradient @ direction
    assert predicted == pytest.approx(measured, rel=0, abs=5e-6)


def test_zero_weights_minimum_horizon_and_linearity(steady):
    zero = hank_consumption_gradient(steady, [0, 0])
    assert zero.backward_error == zero.residual_norm == 0
    np.testing.assert_array_equal(zero.gradient, [0., 0.])
    first = hank_consumption_gradient(steady, [1, 0])
    last = hank_consumption_gradient(steady, [0, 1])
    contrast = hank_consumption_gradient(steady, [-1, 3])
    np.testing.assert_allclose(contrast.gradient, 3 * last.gradient - first.gradient, atol=1e-13)
    assert abs(last.gradient[0]) > 1e-4


def test_ownership_reporting_and_fresh_cache(steady):
    import matplotlib.pyplot as plt

    weights = np.arange(5.)
    dirty = replace(steady, _jacobians={5: {}})
    result = hank_consumption_gradient(dirty, weights)
    weights[:] = 0.
    assert dirty._jacobians == {5: {}}
    assert result.horizon == 5
    assert result.weights[1] == 1
    for x in (result.weights, result.direct, result.equilibrium, result.gradient, result.adjoint):
        with pytest.raises(ValueError):
            x.setflags(write=True)
    frame = result.to_frame()
    assert list(frame.columns) == ["weight", "direct", "equilibrium", "gradient"]
    assert list(frame.index) == list(range(5))
    frame.loc[0, "gradient"] = 999
    assert result.gradient[0] != 999
    assert "backward error" in result.summary()
    assert result.to_markdown() and result.to_latex() and result.to_typst()
    fig = result.plot()
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), result.gradient * 1e-4)
    plt.close(fig)


@pytest.mark.parametrize("weights", [[], [1], 0., [[1, 0]], [True, False], [1j, 0], [0, np.inf],
                                     [np.nan, 0], ["0", "1"]])
def test_invalid_weights(steady, weights):
    with pytest.raises(ValueError, match="weights"):
        hank_consumption_gradient(steady, weights)


def test_invalid_or_stale_steady_state(steady):
    for bad in (None, replace(steady, converged=False),
                replace(steady, marginal_value=steady.marginal_value * 2),
                replace(steady, calibration=dict(steady.calibration, kappa=np.nan)),
                replace(steady, policy_c=steady.policy_c[:-1]),
                replace(steady, distribution=steady.distribution[::-1])):
        with pytest.raises(ValueError):
            hank_consumption_gradient(bad, [1., 0.])


@pytest.mark.parametrize("small,reason", [(0., "singular"), (1e-22, "singular"), (np.nan, "nonfinite")])
def test_bad_aggregate_system(steady, monkeypatch, small, reason):
    A, *other = _linear_system(steady, 2)
    A = np.eye(len(A))
    A[-1, -1] = small
    monkeypatch.setattr(hank_adjoint, "_linear_system", lambda *_: (A, *other))
    with pytest.raises(RuntimeError, match=reason):
        hank_consumption_gradient(steady, [1., 0.])


@pytest.mark.parametrize("value,reason", [(0., "backward error"), (np.nan, "nonfinite")])
def test_bad_transpose_solve(steady, monkeypatch, value, reason):
    monkeypatch.setattr(hank_adjoint, "lu_solve", lambda _, rhs, trans: np.full_like(rhs, value))
    with pytest.raises(RuntimeError, match=reason):
        hank_consumption_gradient(steady, [1., 0.])
