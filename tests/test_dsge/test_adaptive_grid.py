"""Independent benchmarks for sparse and locally triangulated time iteration."""

from dataclasses import replace
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import EquilibriumProblem, solve_adaptive_grid, solve_local_global


def simple(d=1, f=lambda x: x[0] ** 2):
    return EquilibriumProblem(
        tuple(f"s{i}" for i in range(d)),
        ("x",),
        [(0, 1)] * d,
        lambda s, x, e: s,
        lambda s, x, n, y, e: [x[0] - f(s)],
    )


@pytest.mark.parametrize("method", ["sparse", "simplicial"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_affine_exactness_and_gradients(method, d):
    slopes = np.arange(1, d + 1)
    p = simple(d, lambda s: 3 + s @ slopes)
    p = replace(p, domain=[(i - 2, 2 * i + 3) for i in range(d)])
    states = np.array([[0.16] * d, [0.28] * d])
    r = solve_adaptive_grid(p, [0.0], states, method=method, strict=True, audit_tol=1e-8)
    assert r.accepted and len(r.history) == 1
    np.testing.assert_allclose(r(states)[:, 0], 3 + states @ slopes, atol=1e-9)
    np.testing.assert_allclose(r.result.jacobian(states)[:, 0], np.tile(slopes, (2, 1)), atol=1e-8)
    assert not r.result.policy.collocation_matrix_allocated
    with pytest.raises(ValueError, match="outside"):
        r(np.full(d, 5.0))


@pytest.mark.parametrize("method", ["sparse", "simplicial"])
def test_exact_complementarity_reveals_kink(method):
    p = replace(simple(f=lambda s: s[0] - 0.375), control_bounds=[(0.0, 1.0)], complementarity={0: 0})
    x = np.linspace(0.0001, 0.9999, 101)[:, None]
    r = solve_adaptive_grid(p, [0.1], x, method=method, level=2, audit_tol=1e-8, strict=True)
    assert r.accepted and r.history.nodes.tolist() == [5, 6]
    np.testing.assert_allclose(r(x), np.maximum(0, x - 0.375), atol=1e-9)
    assert r.history.failed_probes.iloc[0] == 1
    assert r.result.to_frame().s0.isin([0.375]).sum() == 1


def test_holdouts_are_checked_only_after_stopping():
    # At this isolated point the test function is invisible to probes.
    p = simple(f=lambda s: float(0.101 < s[0] < 0.103))
    a = solve_adaptive_grid(p, [0.0], [[0.15]])
    b = solve_adaptive_grid(p, [0.0], [[0.102]])
    assert a.accepted and not b.accepted and b.probes.passed
    pd.testing.assert_frame_equal(a.history, b.history)
    pd.testing.assert_frame_equal(a.result.to_frame(), b.result.to_frame())
    with pytest.raises(RuntimeError, match="accepted=False"):
        solve_adaptive_grid(p, [0.0], [[0.102]], strict=True)


def test_integration_changes_checked_after_grid_selection():
    p = replace(
        simple(), shock_nodes=np.array([[0.0]]), residual=lambda s, x, n, y, e: [x[0] - s[0] - e[0] ** 2]
    )
    q = replace(p, shock_nodes=np.array([[-0.2], [0.2]]), shock_weights=np.array([0.5, 0.5]))
    r = solve_adaptive_grid(p, [0.0], [[0.12], [0.87]], audit_problem=q)
    assert r.probes.passed and not r.accepted
    assert r.audit.max_kkt_residual == pytest.approx(0.04)


def test_sparse_budget_level_and_automatic_selection():
    p = simple(4, lambda s: s[0] ** 2)
    x = np.random.default_rng(47).random((38, 4))
    r = solve_adaptive_grid(
        p, [0.0], x, level=2, max_nodes=160, max_rounds=7, batch_size=28, audit_tol=0.005
    )
    assert r.method == "sparse" and r.history.nodes.iloc[0] < 5**4
    assert r.history.nodes.iloc[-1] <= 160
    assert len(r.history) > 1
    np.testing.assert_allclose(
        r(r.result.to_frame().iloc[:, :4].to_numpy()), r.result.policy.values, atol=1e-10
    )
    assert r.audit.max_kkt_residual < 0.02


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_nodes=4),
        dict(method="bad"),
        dict(level=0),
        dict(level=25),
        dict(audit_tol=0.0),
        dict(batch_size=-1),
        dict(max_rounds=True),
    ],
)
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        solve_adaptive_grid(simple(), [0.0], [[0.77]], **kwargs)


def test_holdout_order_domains_and_caps():
    p = simple()
    with pytest.raises(ValueError, match="columns"):
        solve_adaptive_grid(p, [0.0], pd.DataFrame({"other": [0.5]}))
    with pytest.raises(ValueError, match="audit problem"):
        solve_adaptive_grid(p, [0.0], [[0.5]], audit_problem=replace(p, domain=[(0.0, 0.5)]))
    for controls in (dict(max_nodes=5), dict(max_rounds=1)):
        r = solve_adaptive_grid(p, [0.0], [[0.24]], audit_tol=1e-8, **controls)
        assert not r.accepted and r.stop_reason.endswith("budget")
    r = solve_adaptive_grid(p, [0.0], [[1.2]], audit_tol=0.1)
    assert not r.accepted and not r.audit.diagnostics.state_inside.any()


def test_capacity_against_published_holdout_design():
    source = files("puremacro.dsge").joinpath("_references/recursive_capacity.pm")
    k, a = np.meshgrid(np.linspace(0.0001, 0.299, 41), np.linspace(-0.149, 0.148, 51))
    points = np.column_stack((k.ravel(), a.ravel()))
    r = solve_local_global(
        source,
        points=points,
        adaptive=True,
        project_bounds=True,
        audit_tol=0.003,
        audit_quadrature_order=5,
        tol=1e-7,
        strict=True,
    )
    assert r.passed and r.refinement.accepted and r.refinement.history.nodes.iloc[-1] < 100
    assert len(r.global_audit.points) == 2091 and not r.local_audit.passed
    assert r.global_solution([0, -0.15])[0] == pytest.approx(0, abs=1e-7)
    assert r.global_audit.max_kkt_residual < 0.003


@pytest.mark.parametrize(
    "lo, hi, knot",
    [
        (0.2, 0.9, 0.55),
        (0.1, 0.7, (0.1 + 0.7) / 2),
        (0.2, 0.9, 0.375),
        (2000.1, 2000.8, (2000.1 + 2000.8) / 2),
    ],
)
def test_sparse_knot_jacobian_averages_slopes_after_domain_scaling(lo, hi, knot):
    # The inverse map from physical levels can land one ulp to either
    # side of a dyadic knot. Both the hat center and its edges matter.
    p = replace(simple(f=lambda s: 2 * (s[0] - knot) + 3 * abs(s[0] - knot)), domain=[(lo, hi)])
    points = np.array([[lo], [knot - 1e-8], [knot], [knot + 1e-8], [hi]])
    r = solve_adaptive_grid(p, [0.0], points, method="sparse", strict=True, audit_tol=1e-9)
    slopes = r.result.jacobian(points)[:, 0, 0]
    # At a kink average -1 and +5. At a boundary use the interior slope.
    np.testing.assert_allclose(slopes, [-1.0, -1.0, 2.0, 5.0, 5.0], atol=1e-9, rtol=0)
