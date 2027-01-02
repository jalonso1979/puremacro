"""Independent numerical and failure contracts for shared equilibrium derivatives."""
from dataclasses import replace

import numpy as np
import pytest

from puremacro.core.equilibrium import EquilibriumSystem, linearize_equilibrium


def test_coupled_linear_solution_products_and_adjoint():
    a = np.array([[3.0, 1.0], [-1.0, 2.0]])
    b = np.array([[2.0, -0.5], [0.0, 3.0]])
    theta = np.array([0.4, 0.2])
    state = np.linalg.solve(a, b @ theta)
    system = EquilibriumSystem(
        lambda x, p: a @ x - b @ p, ("capital", "price"), ("productivity", "tax"),
        state_jacobian=lambda x, p: a, parameter_jacobian=lambda x, p: -b,
    )
    lin = linearize_equilibrium(system, state, theta)
    result = lin.sensitivity()
    assert result.valid and result.status == "regular"
    np.testing.assert_allclose(result.jacobian, np.linalg.solve(a, b), atol=1e-13)
    v, w = np.array([0.2, -0.7]), np.array([0.4, 1.1])
    np.testing.assert_allclose(lin.jvp(v), a @ v)
    np.testing.assert_allclose(lin.vjp(w), a.T @ w)
    np.testing.assert_allclose(w @ lin.jvp(v), v @ lin.vjp(w))
    np.testing.assert_allclose(lin.solve(w), np.linalg.solve(a, w))
    np.testing.assert_allclose(lin.solve(w, transpose=True), np.linalg.solve(a.T, w))
    assert lin.state_derivative_source == "supplied"
    assert result.linearized_residual < 1e-12


def test_unit_changes_preserve_physical_sensitivities():
    a = np.array([[3.0, 1.0], [0.5, 2.0]])
    b = np.array([[2.0], [1.0]])
    theta = np.array([0.3])
    state = np.linalg.solve(a, b @ theta)
    xunits, punits, runits = np.array([1000.0, 0.01]), np.array([100.0]), np.array([0.001, 100.0])
    system = EquilibriumSystem(
        lambda x, p: (a @ (x / xunits) - b @ (p / punits)) * runits,
        ("k", "r"), ("theta",), state_scale=xunits, parameter_scale=punits, residual_scale=runits,
    )
    result = linearize_equilibrium(system, state * xunits, theta * punits).sensitivity()
    assert result.valid
    np.testing.assert_allclose(result.jacobian / xunits[:, None] * punits, np.linalg.solve(a, b), rtol=1e-8)


@pytest.mark.parametrize("slope", [0.0, 1e-13])
def test_singular_scalar_never_uses_regularized_sensitivity(slope):
    system = EquilibriumSystem(lambda x, p: slope * x - p, ("x",), ("p",))
    lin = linearize_equilibrium(system, [0.0], [0.0])
    result = lin.sensitivity()
    assert not result.valid and "singular" in result.reasons
    assert np.isnan(result.jacobian).all()
    with pytest.raises(ValueError, match="singular"):
        lin.solve([1.0])


def test_equilibrium_error_and_nonsmoothness_are_explicit():
    system = EquilibriumSystem(lambda x, p: x - p, ("x",), ("p",))
    result = linearize_equilibrium(system, [2.0], [1.0]).sensitivity()
    assert not result.valid and "not_equilibrium" in result.reasons
    kink = EquilibriumSystem(lambda x, p: x - np.abs(p), ("x",), ("p",))
    result = linearize_equilibrium(kink, [0.0], [0.0]).sensitivity()
    assert not result.valid and "inconsistent_stencil" in result.reasons


def test_declared_regime_change_withholds_ordinary_derivative():
    system = EquilibriumSystem(lambda x, p: x - p, ("x",), ("p",),
                               regime=lambda x, p: tuple(p >= 0))
    result = linearize_equilibrium(system, [0.0], [0.0]).sensitivity()
    assert not result.valid and "regime_change" in result.reasons


def test_owned_arrays_and_snapshot_reporting():
    a = np.array([[2.0]])
    point = np.array([1.0])
    system = EquilibriumSystem(lambda x, p: 2 * x - p, ("x",), ("p",),
                               state_jacobian=lambda x, p: a)
    lin = linearize_equilibrium(system, point, [2.0], branch_id="benchmark")
    point[0] = 9.0
    a[0, 0] = 99.0
    assert lin.state[0] == 1.0 and lin.state_jacobian[0, 0] == 2.0
    with pytest.raises(ValueError):
        lin.state[0] = 3.0
    result = lin.sensitivity()
    assert result.branch_id == "benchmark"
    assert list(result.to_frame().columns) == ["p"]
    assert "x" in result.to_markdown()
    assert "tabular" in result.to_latex()
    assert "table" in result.to_typst()


def test_supplied_wrong_derivative_and_callback_errors_are_visible():
    system = EquilibriumSystem(lambda x, p: x - 2 * p, ("x",), ("p",),
                               parameter_jacobian=lambda x, p: np.zeros((1, 1)))
    assert "derivative_mismatch" in linearize_equilibrium(system, [2.0], [1.0]).reasons
    def broken(x, p):
        raise TypeError("inside user equation")
    with pytest.raises(TypeError, match="inside user equation"):
        linearize_equilibrium(replace(system, residual=broken), [2.0], [1.0])


@pytest.mark.parametrize("kwargs", [
    {"state_names": ("x", "x")}, {"state_scale": [0.0]},
    {"parameter_names": ()}, {"residual_scale": [float("nan")]},
])
def test_invalid_system_contract(kwargs):
    args = {"residual": lambda x, p: x - p, "state_names": ("x",), "parameter_names": ("p",)}
    with pytest.raises((ValueError, TypeError)):
        EquilibriumSystem(**(args | kwargs))


def test_dense_budget_checked_before_equations_run():
    def forbidden(x, p):
        raise AssertionError("must reject before residual evaluation")
    system = EquilibriumSystem(forbidden, ("x", "y"), ("p",))
    with pytest.raises(ValueError, match="max_states"):
        linearize_equilibrium(system, [0.0, 0.0], [1.0], max_states=1)


def test_ill_conditioning_threshold_and_scaled_transpose_solve():
    a = np.diag([1., 1e-6])
    system = EquilibriumSystem(lambda x, p: a @ x - p[0], ("x", "y"), ("p",))
    lin = linearize_equilibrium(system, [0., 0.], [0.], condition_limit=1e5)
    assert lin.reasons == ("ill_conditioned",)
    with pytest.raises(ValueError, match="ill_conditioned"):
        lin.solve([1., 1.])
    system = EquilibriumSystem(lambda x, p: a @ x - p[0], ("x", "y"), ("p",),
                               state_scale=[2., 3.], residual_scale=[4., 1e-5])
    lin = linearize_equilibrium(system, [0., 0.], [0.])
    rhs = np.array([[2., 3.], [4., 5.]])
    np.testing.assert_allclose(lin.solve(rhs, transpose=True), np.linalg.solve(a.T, rhs), rtol=1e-12)


@pytest.mark.parametrize("saving", [0.25, 0.36, 0.45])
def test_autodiff_solow_golden_rule_and_all_steady_state_derivatives(saving):
    def growth(x, p):
        k, c = x
        s, a, alpha = p
        y = a * k**alpha
        return np.stack((k - s*y, c - (1-s)*y))

    s, a, alpha = saving, 1., .36
    k = (s*a)**(1/(1-alpha))
    c = (1-s)*a*k**alpha
    system = EquilibriumSystem(growth, ("capital", "consumption"),
                               ("saving", "technology", "alpha"))
    lin = linearize_equilibrium(system, [k, c], [s, a, alpha], autodiff=True)
    assert lin.state_derivative_source == lin.parameter_derivative_source == "forward_autodiff"
    # Closed form with full depreciation: c = k (1-s)/s.
    dk = k/(1-alpha) * np.array([1/s, 1/a, np.log(k)])
    dc = (1-s)/s * dk - np.array([k/s**2, 0., 0.])
    expected = np.stack((dk, dc))
    assert lin.sensitivity().valid
    np.testing.assert_allclose(lin.sensitivity().jacobian, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(lin.sensitivity_jvp([.01, 0., 0.]), .01*expected[:, 0],
                               atol=1e-15, rtol=0)
    np.testing.assert_allclose(lin.sensitivity_vjp([0., 1.]), dc, atol=1e-13, rtol=0)


def test_directional_products_reuse_scaled_lu_without_forming_full_sensitivity(monkeypatch):
    a = np.array([[3., 1.], [-1., 2.]])
    b = np.array([[2., -0.5, 1.], [0., 3., 4.]])
    theta = np.array([.4, .2, -.1])
    xs, ps, rs = np.array([1e3, .01]), np.array([.1, 1., 2.]), np.array([4., 1e-5])
    system = EquilibriumSystem(lambda x, p: (a @ (x/xs) - b @ (p/ps))*rs,
                               ("k", "r"), ("a", "b", "c"),
                               state_scale=xs, parameter_scale=ps, residual_scale=rs)
    lin = linearize_equilibrium(system, np.linalg.solve(a, b @ theta)*xs, theta*ps, autodiff=True)
    expected = np.linalg.solve(a, b)
    v, w = np.array([1., 2., -2.]), np.array([2., -1.])
    original = type(lin).solve
    calls = []

    def record(self, rhs, *, transpose=False):
        calls.append((rhs.shape, transpose))
        return original(self, rhs, transpose=transpose)

    monkeypatch.setattr(type(lin), "solve", record)
    assert lin._factor is None
    jv = lin.sensitivity_jvp(v*ps)
    factor = lin._factor
    jtw = lin.sensitivity_vjp(w/xs)
    assert calls == [((2,), False), ((2,), True)]
    assert factor is not None and lin._factor is factor
    np.testing.assert_allclose(jv/xs, expected @ v, atol=1e-13, rtol=0)
    np.testing.assert_allclose(jtw*ps, expected.T @ w, atol=1e-13, rtol=0)
    np.testing.assert_allclose((w/xs) @ jv, (v*ps) @ jtw, atol=1e-13, rtol=0)


def test_autodiff_multiple_seed_blocks_and_numerical_default():
    theta = np.linspace(.01, .10, 74)
    system = EquilibriumSystem(lambda x, p: x - np.sum(np.sin(p)), ("x",),
                               tuple(f"p{i}" for i in range(len(theta))))
    state = [np.sum(np.sin(theta))]
    ad = linearize_equilibrium(system, state, theta, autodiff=True)
    np.testing.assert_allclose(ad.sensitivity_vjp([1.]), np.cos(theta), atol=1e-13, rtol=0)
    fd = linearize_equilibrium(system, state, theta)
    assert fd.state_derivative_source == fd.parameter_derivative_source == "central_residual_differences"
    np.testing.assert_allclose(fd.sensitivity_jvp(theta), theta @ np.cos(theta), rtol=1e-8)


@pytest.mark.parametrize(("system", "state", "reason"), [
    (EquilibriumSystem(lambda x, p: x - p, ("x",), ("p",)), 1., "not_equilibrium"),
    (EquilibriumSystem(lambda x, p: x*x - p, ("x",), ("p",)), 0., "singular"),
    (EquilibriumSystem(lambda x, p: x - np.abs(p), ("x",), ("p",)), 0., "inconsistent_stencil"),
    (EquilibriumSystem(lambda x, p: x - p, ("x",), ("p",),
                       regime=lambda x, p: p[0] >= 0), 0., "regime_change"),
    (EquilibriumSystem(lambda x, p: x - getattr(p, "val", p), ("x",), ("p",)),
     0., "derivative_mismatch"),
])
def test_autodiff_does_not_bypass_independent_checks(system, state, reason):
    lin = linearize_equilibrium(system, [state], [0.], autodiff=True)
    assert reason in lin.reasons and not lin.sensitivity().valid
    with pytest.raises(ValueError, match=reason):
        lin.sensitivity_jvp([1.])
    with pytest.raises(ValueError, match=reason):
        lin.sensitivity_vjp([1.])


def test_autodiff_contract_and_product_validation(monkeypatch):
    system = EquilibriumSystem(lambda x, p: x - p, ("x",), ("p",))
    with pytest.raises(ValueError, match="boolean"):
        linearize_equilibrium(system, [0.], [0.], autodiff="False")
    with pytest.raises(ValueError, match="callbacks"):
        linearize_equilibrium(replace(system, state_jacobian=lambda x, p: np.eye(1)),
                              [0.], [0.], autodiff=True)
    stripped = replace(system, residual=lambda x, p: getattr(x, "val", x) - getattr(p, "val", p))
    with pytest.raises(ValueError, match="preserves dual"):
        linearize_equilibrium(stripped, [0.], [0.], autodiff=True)
    changed = replace(system, residual=lambda x, p: x - p + float(hasattr(x, "val")))
    with pytest.raises(ValueError, match="disagrees"):
        linearize_equilibrium(changed, [0.], [0.], autodiff=True)
    lin = linearize_equilibrium(system, [0.], [0.], autodiff=True)
    for product in (lin.sensitivity_jvp, lin.sensitivity_vjp):
        for invalid in ([], [[1.]], [np.nan], [np.inf], [1j]):
            with pytest.raises(ValueError):
                product(invalid)
    monkeypatch.setattr(type(lin), "solve", lambda self, rhs, **kw: np.zeros_like(rhs))
    for product in (lin.sensitivity_jvp, lin.sensitivity_vjp):
        with pytest.raises(ValueError, match="linear_solve_failed"):
            product([1.])
