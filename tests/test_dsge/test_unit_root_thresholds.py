"""One solver threshold, one moment threshold, and diagnostics that agree with both."""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from puremacro.dsge import BlanchardKahnError, build, load_mod
from puremacro.dsge.klein import klein_solve


def _pencil(rng: np.random.Generator, block: np.ndarray):
    """``x(+1) = Gx x`` with ``Gx`` similar to ``block``, and ``y = 0.9 E y(+1) + phi x``."""
    n = block.shape[0]
    basis = np.eye(n) + 0.4 * rng.standard_normal((n, n))
    g_x = basis @ block @ np.linalg.inv(basis)
    a, b = np.eye(n + 1), np.zeros((n + 1, n + 1))
    a[n, n], b[n, n] = 0.9, 1.0
    b[:n, :n] = g_x
    b[n, :n] = -rng.standard_normal(n)
    return a, b, g_x


def test_the_warning_does_not_depend_on_which_side_of_one_rounding_falls():
    """200 pencils with an exact unit root in a random basis: about half compute below one."""
    rng = np.random.default_rng(4)
    below = 0
    for _ in range(200):
        a, b, g_x = _pencil(rng, np.diag([1.0, 0.6, -0.3]))
        with pytest.warns(RuntimeWarning, match="NOT stationary"):
            sol = klein_solve(a, b, 3, strict=True)
        np.testing.assert_allclose(sol.G, g_x, atol=1e-8)
        below += np.max(np.abs(np.linalg.eigvals(sol.G))) < 1.0
    assert 20 < below < 180


def _ar1(rho: float, **kwargs):
    """``z = rho z(-1) + e`` with a forward-looking claim ``p = 0.5 E p(+1) + z``."""
    return build(
        lambda xp, x, e, p: [xp.z - p.rho * x.z - e.eps, x.p - 0.5 * xp.p - x.z],
        variables=["p", "z"], states=["z"], shocks=["eps"], params={"rho": rho},
        steady_state={"p": 0.0, "z": 0.0}, **kwargs,
    )


@pytest.mark.parametrize("gap, stationary", [(1e-5, True), (1e-6, True), (1e-8, False), (0.0, False)])
def test_the_solver_warns_exactly_when_the_moments_are_refused(gap, stationary):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _ar1(1.0 - gap)
    warned = any("NOT stationary" in str(w.message) for w in caught)
    assert warned is not stationary
    if stationary:
        variance = model.theoretical_moments().moments.loc["z", "Variance"]
        assert variance == pytest.approx(1.0 / (1.0 - (1.0 - gap) ** 2), rel=1e-6)
    else:
        with pytest.raises(ValueError, match="non-stationary"):
            model.theoretical_moments()


def test_check_counts_with_the_threshold_the_model_was_solved_with():
    """A root at 1.0000005 is unstable for the default solver and stable for Dynare's 1.000001."""
    with pytest.raises(BlanchardKahnError, match="qz_criterium=1.000001"):
        _ar1(1.0000005, strict=True)
    refused = _ar1(1.0000005, strict=False)
    assert refused.solution.eu == (0, 0)
    table = refused.check()
    assert not table.is_determinate
    assert table.qz_criterium == 1.0 + 1e-8
    assert "qz_criterium=1.00000001" in table.summary()

    with pytest.warns(RuntimeWarning, match="NOT stationary"):
        accepted = _ar1(1.0000005, strict=True, qz_criterium=1.000001)
    assert accepted.solution.eu == (1, 1)
    assert accepted.check().is_determinate
    # An explicit threshold still overrides the solver's.
    assert refused.check(qz_criterium=1.000001).is_determinate
    assert not accepted.check(qz_criterium=1.0 + 1e-8).is_determinate


def test_repeated_unit_roots_solve_at_dynares_threshold_and_the_refusal_says_so():
    """A trend with a random-walk growth rate: the double root is computed to about 1e-8.

    One random transition in a thousand, always a nearly singular one, passes 1e-6.
    """
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(100):
        a, b, g_x = _pencil(rng, np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.6]]))
        if np.linalg.cond(g_x) > 1e3:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = klein_solve(a, b, 3, strict=True, qz_criterium=1.000001)
            np.testing.assert_allclose(sol.G, g_x, atol=1e-6)
            try:
                klein_solve(a, b, 3, strict=True)
            except (BlanchardKahnError, np.linalg.LinAlgError) as exc:
                refused += 1
                assert "qz_criterium=1.000001" in str(exc)
    assert refused > 0


ROOT, DISCOUNT = 1.0000005, 0.5
CLAIM = f"""
    var z p; varexo e; parameters b; b = {DISCOUNT};
    model;
      z = {ROOT}*z(-1) + e;
      p = b*p(+1) + z + 0.1*z^2 + 0.05*z^3;
    end;
    initval; z = 0; p = 0; end;
    shocks; var e; stderr 0.01; end;
"""


def _claim(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return load_mod(CLAIM, qz_criterium=1.000001, **kwargs)


def _check_claim(sol, order: int, discount: float = DISCOUNT) -> None:
    """``p`` is a cubic in ``z``; matching powers in its equation gives a_k / (1 - b r^k)."""
    row = list(sol.variable_names).index("p")
    assert sol.ghx[row, 0] == pytest.approx(ROOT / (1 - discount * ROOT), rel=1e-9)
    assert sol.ghxx[row, 0] == pytest.approx(2 * 0.1 * ROOT**2 / (1 - discount * ROOT**2), rel=1e-9)
    if order == 3:
        assert sol.ghxxx[row, 0] == pytest.approx(6 * 0.05 * ROOT**3 / (1 - discount * ROOT**3), rel=1e-9)


@pytest.mark.parametrize("order", [2, 3])
def test_the_threshold_reaches_second_and_third_order_solutions(order):
    """A model accepted with qz_criterium=1.000001 solves at every order with that threshold."""
    model = _claim()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _check_claim(model.solve(order=order), order)
        _check_claim(model.solve(order=order, qz_criterium=1.000001), order)
        _check_claim(model.solve(order=order, params={"b": 0.6}), order, discount=0.6)
        _check_claim(_claim(order=order), order)
        assert model.solve(order=order).first_order.check().is_determinate
    # A threshold given in the call replaces the one of the model.
    with pytest.raises(BlanchardKahnError, match="qz_criterium=1.000001"):
        model.solve(order=order, qz_criterium=1.0 + 1e-8)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_a_trend_with_random_walk_growth_solves_at_every_order(order):
    """``tr = tr(-1) + g`` with ``g = g(-1) + eg``, mixed into two observed variables.

    The double root is computed as 1 +- 1e-8, so the default threshold may refuse it. The
    price ``p = 0.9 E p(+1) + x^2`` has ghxx = 2 rho^2 / (1 - 0.9 rho^2) and no loading on
    the trend; ``v = tr + x`` and ``w = 3 g - 0.7 tr`` carry it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod("""
            var v w x p; varexo eg ex;
            model;
              # tr = v - x;  # trl = v(-1) - x(-1);
              # g = (w + 0.7*tr)/3;  # gl = (w(-1) + 0.7*trl)/3;
              g = gl + eg;
              tr = trl + g;
              x = 0.6*x(-1) + ex;
              p = 0.9*p(+1) + x^2;
            end;
            initval; v = 0; w = 0; x = 0; p = 0; end;
            shocks; var eg; stderr 0.01; var ex; stderr 0.1; end;
        """, qz_criterium=1.000001, allow_singular=True)
        sol = model.solve(order=order)
    names = list(model.states)
    if order == 1:
        # The states move as (v, w, x) = M (tr, g, x), so the transition is M T M^{-1}.
        mix = np.array([[1.0, 0.0, 1.0], [-0.7, 3.0, 0.0], [0.0, 0.0, 1.0]])
        block = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.6]])
        at = [["v", "w", "x"].index(name) for name in names]
        np.testing.assert_allclose(
            sol.solution.G, (mix @ block @ np.linalg.inv(mix))[np.ix_(at, at)], atol=1e-7)
        return
    rho2 = 0.36
    want = np.zeros((3, 3))
    want[names.index("x"), names.index("x")] = 2 * rho2 / (1 - 0.9 * rho2)
    row = list(sol.variable_names).index("p")
    np.testing.assert_allclose(sol.ghxx[row].reshape(3, 3), want, atol=1e-6)


def test_stoch_simul_uses_the_threshold_it_is_given():
    """The argument was accepted and ignored: this call used to say there is no solution."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refused = load_mod(CLAIM, strict=False)
        assert refused.solution.eu == (0, 0)
        with pytest.raises(ValueError, match="non-stationary"):
            refused.stoch_simul(order=1, irf=3, qz_criterium=1.000001)


def test_re_solves_keep_the_threshold_of_the_model():
    """Posterior responses and sliders re-solve the model, at its threshold unless told otherwise."""
    from puremacro.dsge.widgets import _fast_resolve

    model = _claim()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bands = model.bayesian_irf(np.array([[0.4], [0.6]]), param_names=["b"], horizon=3)
        assert _fast_resolve(model, {"b": 0.6}).is_determinate
    assert bands is not None


def test_a_copied_model_remembers_its_threshold():
    model = _claim()
    copy = dataclasses.replace(model, _shock_cov=np.eye(1))
    assert model.solution.div == copy.solution.div == 1.000001
    assert copy.check().is_determinate
    assert copy.check().qz_criterium == 1.000001
