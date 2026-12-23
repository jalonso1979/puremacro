"""What the pruned simulators accept, and what they say when a request cannot be met."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge.klein import klein_solve
from puremacro.dsge.pruning import Order3PrunedSolution, PrunedDSGESolution

ONE = np.ones((1, 1))


def _walk(root: float, order: int):
    """``k = root k(-1) + e``, ``c = k`` in deviations, as an order-2 or order-3 solution."""
    cls = PrunedDSGESolution if order == 2 else Order3PrunedSolution
    return cls(
        G=root * ONE, N=ONE, F=root * ONE, L=ONE, H_xx=0 * ONE, H_sigmasigma=np.zeros(1),
        G_xx=0 * ONE, G_sigmasigma=np.zeros(1),
        state_names=("k",), control_names=("c",), shock_names=("e",),
    )


@pytest.mark.parametrize("order", [2, 3])
def test_a_unit_root_is_simulated_with_a_warning_and_an_explosive_root_is_refused(order):
    """A random walk is a valid path at both orders: the cumulative sum of its shocks."""
    shocks = np.random.default_rng(0).standard_normal((50, 1))
    with pytest.warns(RuntimeWarning, match="unit root"):
        path = _walk(1.0, order).simulate(periods=50, shocks=shocks, burn=0)
    np.testing.assert_allclose(path.controls["c"], np.cumsum(shocks), atol=1e-12)
    with pytest.raises(ValueError, match="explosive"):
        _walk(1.01, order).simulate(periods=50, shocks=shocks, burn=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _walk(0.99, order).simulate(periods=50, shocks=shocks, burn=0)


@pytest.fixture(scope="module")
def cubic():
    """``y = E y(+1) / 2 + x^2``: ghs2 is not zero, so the risk scale is visible."""
    return load_mod("""
        var x y; varexo e;
        model; x = 0.5*x(-1) + e; y = 0.5*y(+1) + x^2; end;
        initval; x = 0; y = 0; end;
        shocks; var e; stderr 0.1; end;
    """).solve(order=3)


def test_order_three_says_when_the_shock_array_is_too_short(cubic):
    shocks = np.random.default_rng(1).normal(0.0, 0.1, (40, 1))
    with pytest.warns(RuntimeWarning, match=r"40 rows, fewer than periods \+ burn = 100 \+ 100"):
        short = cubic.simulate(periods=100, shocks=shocks)
    assert len(short) == 40                            # the path the shocks allow, from period 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asked = cubic.simulate(periods=40, shocks=shocks, burn=0)
        # One row per period requested is a scenario, and the default burn-in is for random draws.
        scenario = cubic.simulate(periods=40, shocks=shocks)
    np.testing.assert_array_equal(short.controls["y"], asked.controls["y"])
    np.testing.assert_array_equal(scenario.controls["y"], asked.controls["y"])
    with pytest.warns(RuntimeWarning, match="No burn-in is dropped"):
        cubic.simulate(periods=40, shocks=shocks, burn=20)
    with pytest.raises(ValueError, match="n_shocks=1"):
        cubic.simulate(periods=40, shocks=np.zeros((40, 2)), burn=0)


def test_order_three_says_that_sigma_does_not_rescale_given_shocks(cubic):
    """With zero shocks y settles at its risk term, which is proportional to sigma^2.

    y = A x^2 + sigma^2 B with A = 1 / (1 - 0.5 * 0.5^2) and B = 0.5 A s^2 / (1 - 0.5) = A s^2.
    """
    zero = np.zeros((80, 1))
    level = 0.1**2 / (1.0 - 0.125)
    base = cubic.simulate(periods=80, shocks=zero, burn=0).controls["y"].iloc[-1]
    assert base == pytest.approx(level, rel=1e-12)
    with pytest.warns(RuntimeWarning, match="only scales the risk terms"):
        scaled = cubic.simulate(periods=80, shocks=zero, burn=0, sigma=2.0).controls["y"].iloc[-1]
    assert scaled == pytest.approx(4.0 * level, rel=1e-12)


def test_solution_residual_of_a_dynare_model_is_the_residual_of_its_system():
    """``model.solution.residual`` is a measured quantity, not a placeholder zero."""
    model = load_mod("""
        var y pi r a u; varexo ea eu;
        model;
          y = y(+1) - (r - pi(+1)) + a;
          pi = 0.99*pi(+1) + 0.13*y + u;
          r = 1.5*pi + 0.17*y;
          a = 0.83*a(-1) + ea;
          u = 0.47*u(-1) + eu;
        end;
        initval; y = 0; pi = 0; r = 0; a = 0; u = 0; end;
        shocks; var ea; stderr 1; var eu; stderr 1; end;
    """)
    # Substitute the decision rules in A E z(+1) = B z + C u with z = [lagged states; y].
    order = list(model.states) + list(model.controls)
    rows = [order.index(v) for v in model.variables]
    f = np.vstack([model.solution.G, model.solution.F])[rows]
    n = len(model.states)
    a1, a2 = model.A[:, :n], model.A[:, n:]
    b1, b2 = model.B[:, :n], model.B[:, n:]
    violation = np.abs((a1 + a2 @ f) @ model.solution.G - b1 - b2 @ f)
    scale = np.abs(model.A).max(axis=1) + np.abs(model.B).max(axis=1)
    size = float((violation / scale[:, None]).max())
    assert model.solution.residual > 0.0
    assert model.solution.residual < 1e-13 and size < 1e-13
    again = klein_solve(model.A, model.B, n, model.C)
    assert model.solution.residual == again.residual
    assert model.solve(order=1, qz_criterium=1.0 + 1e-6).solution.residual == again.residual
