"""Moments of variables that do not move.

A variable is constant when no shock with a positive variance reaches it, or when the terms of
its equation cancel, like the labor share with Cobb-Douglas technology. Its solved rule holds
rounding error where the exact coefficients are zero, so its computed variance is of order
1e-34 and a correlation built from it is any number between -1 and 1. Such a variable has a
standard deviation of zero and no correlations, autocorrelations or variance shares, and the
variables that do move keep theirs.
"""
from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pytest

from puremacro.dsge import load_mod

# Every (order, options of theoretical_moments) that reports second moments.
CASES = [
    (1, {}), (1, {"hp_filter": 1600}), (1, {"bandpass_filter": (6, 32)}),
    (2, {}), (2, {"pruning": True}), (3, {}),
]
CASE_IDS = ["order 1", "order 1, HP", "order 1, band-pass", "order 2", "order 2, pruned", "order 3"]

NEW_KEYNESIAN = """
var x pi i a u v y; varexo e_a e_u e_v;
parameters sig bet kap phip phix ra ru rv;
sig = 1; bet = 0.99; kap = 0.1275; phip = 1.5; phix = 0.125; ra = 0.9; ru = 0.5; rv = 0.5;
model(linear);
  x = x(+1) - (1/sig)*(i - pi(+1)) + (1 - ra)*a;
  pi = bet*pi(+1) + kap*x + u;
  i = phip*pi + phix*x + v;
  a = ra*a(-1) + e_a;
  u = ru*u(-1) + e_u;
  v = rv*v(-1) + e_v;
  y = x + a;
end;
shocks; var e_a; stderr {e_a}; var e_u; stderr {e_u}; var e_v; stderr {e_v}; end;
"""
# The same economy written without the cost-push process.
WITHOUT_COST_PUSH = (
    NEW_KEYNESIAN.replace(" u v y;", " v y;").replace(" e_u e_v;", " e_v;").replace(" + u;", ";")
    .replace("  u = ru*u(-1) + e_u;\n", "").replace(" var e_u; stderr {e_u};", "")
)


def _moments(text: str, order: int, options: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # undefined variance shares are announced
        model = load_mod(text, order=order) if order > 1 else load_mod(text)
        return model.theoretical_moments(**options)


def _assert_constant(result, names: list[str], cancels: tuple[str, ...] = ()) -> None:
    """No shock reaches ``names``. The terms of ``cancels`` offset each other, up to rounding."""
    others = [v for v in result.moments.index if v not in names]
    assert (result.moments.loc[[v for v in names if v not in cancels], "Std.Dev."] == 0.0).all()
    assert (result.moments.loc[list(cancels), "Std.Dev."] < 1e-15).all()
    assert result.correlation.loc[names, others].isna().all(axis=None)
    assert result.correlation.loc[others, names].isna().all(axis=None)
    assert result.autocorr.loc[names].isna().all(axis=None)
    assert result.fevd.loc[names].isna().all(axis=None)


@pytest.mark.parametrize("order, options", CASES, ids=CASE_IDS)
def test_a_process_whose_shock_is_switched_off_has_no_correlations(order, options):
    # With e_u at stderr 0 the cost-push process never moves. Its correlation with the output gap
    # was printed as -0.42, and as -0.97 with only the policy shock switched on.
    sizes = {"e_a": 0.007, "e_u": 0, "e_v": 0.0025}
    result = _moments(NEW_KEYNESIAN.format(**sizes), order, options)
    _assert_constant(result, ["u"])

    # The variables that move have the moments of the model written without the process.
    moving = [v for v in result.moments.index if v != "u"]
    expected = _moments(WITHOUT_COST_PUSH.format(**sizes), order, options)
    np.testing.assert_allclose(result.moments.loc[moving], expected.moments.loc[moving], rtol=1e-9)
    np.testing.assert_allclose(
        result.correlation.loc[moving, moving], expected.correlation.loc[moving, moving], atol=1e-9)
    np.testing.assert_allclose(result.autocorr.loc[moving], expected.autocorr.loc[moving], atol=1e-9)
    shares = result.fevd.loc[moving].drop(columns="e_u").to_numpy()
    np.testing.assert_allclose(shares, expected.fevd.loc[moving].to_numpy(), atol=1e-7)


@pytest.mark.parametrize("order, options", CASES, ids=CASE_IDS)
def test_two_switched_off_processes_leave_one_source_of_movement(order, options):
    result = _moments(NEW_KEYNESIAN.format(e_a=0, e_u=0, e_v=0.0025), order, options)
    _assert_constant(result, ["a", "u"])
    # Everything else is a multiple of the policy process, an AR(1) with root 0.5.
    moving = ["x", "pi", "i", "v", "y"]
    np.testing.assert_allclose(np.abs(result.correlation.loc[moving, moving]), 1.0, rtol=1e-9)
    assert result.correlation.loc["x", "y"] == pytest.approx(1.0, rel=1e-9)        # y = x + a
    np.testing.assert_allclose(result.fevd.loc[moving, "e_v"], 100.0, rtol=1e-9)
    if not options or "pruning" in options:
        np.testing.assert_allclose(
            result.autocorr.loc[moving, ["Lag 1", "Lag 2", "Lag 3"]],
            np.tile([0.5, 0.25, 0.125], (5, 1)), rtol=1e-9)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_stoch_simul_reports_the_same_tables(order):
    text = NEW_KEYNESIAN.format(e_a=0.007, e_u=0, e_v=0.0025)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod(text, order=order) if order > 1 else load_mod(text)
        table = model.stoch_simul(irf=0).theoretical_moments
    _assert_constant(table, ["u"])
    assert not table.correlation.drop(index="u", columns="u").isna().any(axis=None)


# z moves; w = z^2 moves from the second order on and p, through z^3, from the third; u and
# q = u*z never move, because the shock of u is switched off.
CURVATURE = """
var z w y u q p; varexo ez eu;
model;
  z = 0.8*z(-1) + ez; w = z^2; y = z + w; u = 0.6*u(-1) + eu; q = u*z; p = 0.3*p(-1) + z^3 + u;
end;
initval; z = 0; w = 0; y = 0; u = 0; q = 0; p = 0; end;
shocks; var ez; stderr 0.1; var eu; stderr 0; end;
"""


def test_curvature_decides_what_moves_at_each_order():
    s = 0.1**2 / (1 - 0.8**2)                       # variance of z

    first = _moments(CURVATURE, 1, {})
    _assert_constant(first, ["w", "u", "q", "p"])
    assert first.correlation.loc["z", "y"] == pytest.approx(1.0, rel=1e-12)

    second = _moments(CURVATURE, 2, {"pruning": True})
    _assert_constant(second, ["u", "q", "p"])
    # Var(z^2) = 2 s^2 and cov(z, z^2) = 0 for a normal z.
    assert second.moments.loc["w", "Variance"] == pytest.approx(2 * s**2, rel=1e-10)
    assert second.correlation.loc["w", "y"] == pytest.approx(np.sqrt(2 * s**2 / (s + 2 * s**2)), rel=1e-10)
    assert second.correlation.loc["w", "z"] == pytest.approx(0.0, abs=1e-10)

    third = _moments(CURVATURE, 3, {})
    _assert_constant(third, ["u", "q"])
    assert third.correlation.loc["w", "y"] == pytest.approx(np.sqrt(2 * s**2 / (s + 2 * s**2)), rel=1e-10)
    # p = sum_j 0.3^j z(-j)^3. For normal variables with correlation r,
    # E[z z'^3] = 3 r s^2 and E[z^3 z'^3] = (9 r + 6 r^3) s^3.
    lags = np.arange(400)
    gap = np.abs(lags[:, None] - lags)
    weight = 0.3 ** (lags[:, None] + lags)
    variance_p = s**3 * np.sum(weight * (9 * 0.8**gap + 6 * 0.8 ** (3 * gap)))
    covariance = 3 * s**2 / (1 - 0.3 * 0.8)
    assert third.moments.loc["p", "Variance"] == pytest.approx(variance_p, rel=1e-9)
    assert third.correlation.loc["p", "z"] == pytest.approx(covariance / np.sqrt(s * variance_p), rel=1e-9)


# Fiscal theory of the price level: the rule of the interest rate is passive and debt is
# explosive unless inflation offsets the fiscal shock. Neither debt nor that shock enters the
# equations of inflation and the interest rate.
FISCAL_THEORY = """
var pi i b z x; varexo e_f e_z;
model(linear);
  i = 0.7*pi; i = pi(+1) + 0.2*z; b = 1.02*(b(-1) + i(-1) - pi) + e_f;
  z = 0.5*z(-1) + e_z; x = 0.6*x(-1) + 0.3*b(-1);
end;
shocks; var e_f; stderr 0.02; var e_z; stderr {e_z}; end;
"""


@pytest.mark.parametrize("options", [{}, {"hp_filter": 1600}], ids=["unfiltered", "HP"])
def test_inflation_moves_with_the_fiscal_shock_that_its_equations_do_not_contain(options):
    model = load_mod(FISCAL_THEORY.format(e_z=0))
    # Unexpected inflation absorbs the shock, pi = 0.7 pi(-1) + e_f/1.02, and debt stays put.
    assert model.decision_rules().ghu.loc["pi", "e_f"] == pytest.approx(1 / 1.02, rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.theoretical_moments(**options)
    _assert_constant(result, ["b", "z", "x"], cancels=("b", "x"))
    assert result.correlation.loc["pi", "i"] == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(result.fevd.loc[["pi", "i"], "e_f"], 100.0, rtol=1e-12)
    if not options:
        sd = 0.02 / 1.02 / np.sqrt(1 - 0.7**2)
        np.testing.assert_allclose(result.moments.loc[["pi", "i"], "Std.Dev."], [sd, 0.7 * sd], rtol=1e-10)
        assert result.autocorr.loc["pi", "Lag 1"] == pytest.approx(0.7, rel=1e-10)


def test_equations_that_leave_their_variables_open_do_not_make_them_constant():
    from puremacro.dsge._moments import _moving

    model = load_mod(FISCAL_THEORY.format(e_z=0))
    # pi, i and z are alone in three equations, which have a stable solution for every pi.
    assert list(_moving(model, np.diag([0.02**2, 0.0]))) == [True, True, True, False, True]
    # With the fiscal shock off as well, nothing moves: the whole model has one solution.
    assert not _moving(model, np.zeros((2, 2))).any()


def _growth_model(sd_g: float, products: bool = False) -> str:
    """Growth model with a constant labor share ``ls`` and a variable ``p`` that nothing moves.

    ``products`` adds the squared gap between the labor share and its value, and that gap times
    output. Both are zero in every period.
    """
    alpha, beta, delta = 0.33, 0.99, 0.025
    k = ((1 / beta - 1 + delta) / alpha) ** (1 / (alpha - 1))
    y = k**alpha
    more = ("loss wedge", f"loss = (ls - {1 - alpha!r})^2; wedge = (ls - {1 - alpha!r})*y;",
            "loss = 0; wedge = 0;") if products else ("", "", "")
    return f"""
        var k y z c w ls g p i {more[0]}; varexo e eg;
        model;
          1/c = {beta}/c(+1)*({alpha}*exp(z(+1))*k^({alpha} - 1) + 1 - {delta});
          y = exp(z)*k(-1)^{alpha}; i = k - (1 - {delta})*k(-1); c + i + g*y = y;
          z = 0.9*z(-1) + e; g = 0.8*g(-1) + eg;
          w = (1 - {alpha})*y; ls = w/y; p = 0.7*p(-1); {more[1]}
        end;
        initval; k = {k!r}; y = {y!r}; c = {y - delta * k!r}; i = {delta * k!r}; z = 0; g = 0;
          w = {(1 - alpha) * y!r}; ls = {1 - alpha!r}; p = 0; {more[2]} end;
        shocks; var e; stderr 0.01; var eg; stderr {sd_g}; end;"""


@pytest.mark.parametrize("order, options", CASES, ids=CASE_IDS)
def test_a_constant_ratio_has_neither_correlations_nor_variance_shares(order, options):
    # The labor share w/y is constant although both shocks move wages and output, and p never
    # leaves zero. The variance decomposition gave the labor share 99.9 and 0.1 percent.
    result = _moments(_growth_model(0.02), order, options)
    others = ["k", "y", "z", "c", "w", "g", "i"]
    for name in ("ls", "p"):
        assert result.moments.loc[name, "Std.Dev."] < 1e-15
        assert result.correlation.loc[name, others].isna().all()
        assert result.autocorr.loc[name].isna().all()
        assert result.fevd.loc[name].isna().all(axis=None)
    assert result.moments.loc["p", "Std.Dev."] == 0.0
    assert not result.correlation.loc[others, others].isna().any(axis=None)
    assert not result.autocorr.loc[others].isna().any(axis=None)
    assert not result.fevd.loc[others].xs("Infinity", level="Horizon").isna().any(axis=None)
    np.testing.assert_allclose(result.fevd.loc[others].sum(axis=1), 100.0, rtol=1e-9)


def test_every_variance_decomposition_leaves_out_a_constant_ratio():
    from puremacro.dsge import compute_fevd

    model = load_mod(_growth_model(0.02))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = [model.fevd(), model.fevd_result().table, compute_fevd(model).table]
    for table in tables:
        assert table.loc[["ls", "p"]].isna().all(axis=None)
        assert not table.loc[["y", "c", "k"]].xs("Infinity", level="Horizon").isna().any(axis=None)


@pytest.mark.parametrize("options", [{}, {"hp_filter": 1600}, {"simul_replic": 3}],
                         ids=["one sample", "HP", "replications"])
def test_simulated_moments_of_a_constant_ratio(options):
    # In a sample the labor share is rounding error too: its correlation with output was 1.0.
    model = load_mod(_growth_model(0.02))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.stoch_simul(irf=0, periods=300, seed=3, burn=50, **options)
    moments, correlation = result.simulated_moments, result.contemporaneous_correlation
    others = ["k", "y", "z", "c", "w", "g", "i"]
    for name in ("ls", "p"):
        assert correlation.loc[name, others].isna().all()
        assert correlation.loc[others, name].isna().all()
        assert moments.loc[name, ["Skewness", "Kurtosis"]].isna().all()
    assert not correlation.loc[others, others].isna().any(axis=None)
    assert not moments.loc[others].isna().any(axis=None)
    if not options:
        sample = model.simulate(periods=300, seed=3, burn=50)[others]
        np.testing.assert_allclose(correlation.loc[others, others], sample.corr(), rtol=1e-12)
        np.testing.assert_allclose(moments.loc[others, "Std.Dev."], sample.std(), rtol=1e-12)


@pytest.mark.parametrize("order, options", [(2, {}), (3, {}), (2, {"hp_filter": 1600})],
                         ids=["order 2", "order 3", "order 2, HP"])
def test_simulated_moments_of_a_constant_ratio_at_higher_orders(order, options):
    solution = load_mod(_growth_model(0.02), order=order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = solution.stoch_simul(irf=0, periods=300, seed=3, burn=50, **options)
    moments = result.simulated_moments
    others = ["k", "y", "z", "c", "w", "g", "i"]
    assert moments.loc[["ls", "p"], ["Skewness", "Kurtosis"]].isna().all(axis=None)
    assert not moments.loc[others].isna().any(axis=None)
    if options:                 # no theoretical table: the correlations are those of the sample
        correlation = result.contemporaneous_correlation
        assert correlation.loc[["ls", "p"], others].isna().all(axis=None)
        assert not correlation.loc[others, others].isna().any(axis=None)


# Only z1 moves: the shocks of z0 and z2 are switched off. In the rules of the constant states
# the solver leaves 1e-48 to 1e-67 where the exact coefficient is zero, and the products of
# three such states at third order are denormal numbers.
SWITCHED_OFF = """
var z0 z1 z2 x i h big; varexo e0 e1 e2;
model;
  z0 = 0.7*z0(-1) + 0.2394 + 0.6408*e0;
  z1 = 0.7*z1(-1) + 0.5127 + 0.5088*e1;
  z2 = 1.868 + 1.4717*e2;
  x = -0.2094*(1.868 - 1.868);
  i = 0;
  h = 0.643*h(-1) + 0.4179*z2(-1) - 1.3719*x;
  big/0.001 = 1000000*z0;
end;
steady_state_model;
  z0 = 0.798; z1 = 1.709; z2 = 1.868; x = 0; i = 0; h = 2.1866588235294118; big = 798.0;
end;
shocks; var e0; stderr 0; var e1; stderr 2.6251156276448087; var e2; stderr 0; end;
"""


@pytest.mark.parametrize("order, options", [CASES[0], *CASES[3:]], ids=[CASE_IDS[0], *CASE_IDS[3:]])
def test_constant_states_do_not_stop_the_moments(order, options):
    # At order 3 the call stopped with "the covariance equation of the states has no accurate
    # solution" and asked for the model to be written again.
    result = _moments(SWITCHED_OFF, order, options)
    _assert_constant(result, ["z0", "z2", "x", "i", "h", "big"])
    sd = 0.5088 * 2.6251156276448087 / np.sqrt(1 - 0.7**2)
    assert result.moments.loc["z1", "Std.Dev."] == pytest.approx(sd, rel=1e-12)
    np.testing.assert_allclose(result.autocorr.loc["z1", ["Lag 1", "Lag 2"]], [0.7, 0.49], rtol=1e-12)
    np.testing.assert_allclose(result.fevd.loc["z1"], [[0.0, 100.0, 0.0]] * 6, atol=1e-12)


def test_constant_states_do_not_stop_stoch_simul_at_third_order():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = load_mod(SWITCHED_OFF, order=3).stoch_simul(irf=0).theoretical_moments
    _assert_constant(table, ["z0", "z2", "x", "i", "h", "big"])
    sd = 0.5088 * 2.6251156276448087 / np.sqrt(1 - 0.7**2)
    assert table.moments.loc["z1", "Std.Dev."] == pytest.approx(sd, rel=1e-12)


def _assert_no_comovement(result, names: list[str]) -> None:
    """``names`` are constant, by cancellation or because nothing reaches them."""
    others = [v for v in result.moments.index if v not in names]
    assert result.correlation.loc[names, others].isna().all(axis=None)
    assert result.correlation.loc[others, names].isna().all(axis=None)
    assert result.autocorr.loc[names].isna().all(axis=None)
    assert not result.correlation.loc[others, others].isna().any(axis=None)
    assert not result.autocorr.loc[others].isna().any(axis=None)


@pytest.mark.parametrize("order, options", CASES, ids=CASE_IDS)
def test_products_with_a_constant_ratio_are_constant(order, options):
    # The gap between the labor share and its value is rounding error, of 4e-17. Its square
    # and its product with output are zero in every period, but the pruned second-order and
    # the third-order tables gave the square correlations of 0.02 with output and
    # autocorrelations of 0.89, 0.79 and 0.70.
    result = _moments(_growth_model(0.02, products=True), order, options)
    _assert_no_comovement(result, ["ls", "p", "loss", "wedge"])
    assert (result.moments.loc[["ls", "p", "loss", "wedge"], "Std.Dev."] < 1e-15).all()
    assert result.fevd.loc[["ls", "p", "loss", "wedge"]].isna().all(axis=None)


@pytest.mark.parametrize("order", [2, 3])
def test_simulated_moments_of_products_with_a_constant_ratio(order):
    solution = load_mod(_growth_model(0.02, products=True), order=order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = solution.stoch_simul(irf=0, periods=300, seed=3, burn=50, hp_filter=1600)
    constants, others = ["ls", "p", "loss", "wedge"], ["k", "y", "z", "c", "w", "g", "i"]
    assert result.simulated_moments.loc[constants, ["Skewness", "Kurtosis"]].isna().all(axis=None)
    assert result.contemporaneous_correlation.loc[constants, others].isna().all(axis=None)
    assert not result.contemporaneous_correlation.loc[others, others].isna().any(axis=None)
    assert not result.simulated_moments.loc[others].isna().any(axis=None)


# Every steady state is zero. gap repeats the equation of y, so it is zero in every period, and
# so are its product with y and its square, which have no first-order terms at all.
ZERO_GAP = """
var z1 z2 k y gap mix loss; varexo e1 e2;
model;
  z1 = 0.3*z1(-1) + e1; z2 = 0.95*z2(-1) + e2;
  k = 0.311*k(-1) - 1.3141*z1 - 0.6956*z2 + 0.5*z2^2;
  y = -0.6916*z1 - 0.6262*z2 + 0.37*k;
  gap = y + 0.6916*z1 + 0.6262*z2 - 0.37*k;
  mix = gap*y; loss = gap^2;
end;
initval; z1 = 0; z2 = 0; k = 0; y = 0; gap = 0; mix = 0; loss = 0; end;
shocks; var e1; stderr 0.003; var e2; stderr 0.04; end;
"""
# k1 and k2 are equal in every period. The rule of their gap v is exact, 0.5 k1(-1) - 0.5 k2(-1),
# and its variance is what the rounding of two equal variances leaves.
EQUAL_STATES = """
var z k1 k2 v y w u; varexo e;
model;
  z = 0.9*z(-1) + e; k1 = 0.5*k1(-1) + z; k2 = 0.5*k2(-1) + z;
  v = k1 - k2; y = k1 + 0.3*z; w = v*y; u = v^2;
end;
initval; z = 0; k1 = 0; k2 = 0; v = 0; y = 0; w = 0; u = 0; end;
shocks; var e; stderr 0.1; end;
"""
# a and b are equal and move from the second order on; d is their gap times z.
SECOND_ORDER_GAP = """
var z a b c d y; varexo e;
model;
  z = 0.8*z(-1) + e; a = 0.3*a(-1) + z^2; b = 0.3*b(-1) + z^2; c = a - b; d = c*z; y = z + a;
end;
initval; z = 0; a = 0; b = 0; c = 0; d = 0; y = 0; end;
shocks; var e; stderr 0.1; end;
"""


@pytest.mark.parametrize("text, constants", [
    (ZERO_GAP, ["gap", "mix", "loss"]), (EQUAL_STATES, ["v", "w", "u"]), (SECOND_ORDER_GAP, ["c", "d"]),
], ids=["gap of an identity", "gap of equal states", "gap of second-order terms"])
@pytest.mark.parametrize("order, options", CASES[4:], ids=CASE_IDS[4:])
def test_products_with_a_gap_that_is_zero_are_constant(text, constants, order, options):
    # mix had correlations of -0.13 and -0.20 with k, w autocorrelations of 0.11 and d of 0.04.
    result = _moments(text, order, options)
    _assert_no_comovement(result, constants)
    assert (result.moments.loc[constants, "Std.Dev."] < 1e-8).all()


def test_simulated_moments_of_products_with_a_gap_that_is_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = load_mod(EQUAL_STATES, order=3).stoch_simul(irf=0, periods=300, seed=3, burn=50)
    constants, others = ["v", "w", "u"], ["z", "k1", "k2", "y"]
    assert result.simulated_moments.loc[constants, ["Skewness", "Kurtosis"]].isna().all(axis=None)
    assert result.contemporaneous_correlation.loc[constants, others].isna().all(axis=None)
    assert not result.contemporaneous_correlation.loc[others, others].isna().any(axis=None)


# The premium rp = E exp(z(+1)) - exp(0.9 z) is exp(0.9 z) (exp(s2/2) - 1) with s2 the variance
# of the shock: zero at first order, the constant s2/2 at second order, and s2/2 (1 + 0.9 z) at
# third order. Its product with z is zero up to second order and s2/2 z at third order.
PREMIUM = """
var z rp v y; varexo e;
model;
  z = 0.9*z(-1) + e; rp = exp(z(+1)) - exp(0.9*z); v = rp*z; y = z + z^2;
end;
initval; z = 0; rp = 0; v = 0; y = 0; end;
shocks; var e; stderr 0.1; end;
"""


def test_a_product_with_a_constant_moves_when_the_constant_is_not_zero():
    s2 = 0.1**2
    sd_z = np.sqrt(s2 / (1 - 0.9**2))

    second = _moments(PREMIUM, 2, {"pruning": True})
    _assert_no_comovement(second, ["rp", "v"])          # v had -0.29 with y and 0.90 with its lag
    assert second.moments.loc["rp", "Mean"] == pytest.approx(s2 / 2, rel=1e-10)
    assert abs(second.moments.loc["v", "Mean"]) < 1e-15

    third = _moments(PREMIUM, 3, {})
    np.testing.assert_allclose(
        third.moments.loc[["rp", "v"], "Std.Dev."], [0.45 * s2 * sd_z, 0.5 * s2 * sd_z], rtol=1e-10)
    np.testing.assert_allclose(third.correlation.loc[["rp", "v"], "z"], 1.0, rtol=1e-10)
    np.testing.assert_allclose(third.autocorr.loc[["rp", "v"], "Lag 1"], 0.9, rtol=1e-10)


# Technology a is a random walk, so a and y have no unconditional moments. Their growth rates
# have, and gap, the difference between two ways of writing the growth of y, is zero.
RANDOM_WALK = """
var a da z y dy gap loss mix sq; varexo e ez;
model;
  a = a(-1) + e; da = a - a(-1); z = 0.8*z(-1) + ez; y = a + z; dy = y - y(-1);
  gap = dy - da - z + z(-1); loss = gap^2; mix = gap*z; sq = z^2;
end;
initval; a = 0; da = 0; z = 0; y = 0; dy = 0; gap = 0; loss = 0; mix = 0; sq = 0; end;
shocks; var e; stderr 0.01; var ez; stderr 0.02; end;
"""


@pytest.mark.parametrize("order, options", CASES[4:], ids=CASE_IDS[4:])
def test_products_with_a_constant_next_to_a_unit_root(order, options):
    result = _moments(RANDOM_WALK, order, {**options, "fevd_horizons": (1, 4)})
    moving, s = ["da", "z", "dy", "sq"], 0.02**2 / (1 - 0.8**2)
    assert result.moments.loc[["a", "y"], "Std.Dev."].isna().all()
    assert result.correlation.loc[["gap", "loss", "mix"]].drop(columns=["gap", "loss", "mix"]).isna().all(axis=None)
    assert result.autocorr.loc[["gap", "loss", "mix"]].isna().all(axis=None)
    assert not result.correlation.loc[moving, moving].isna().any(axis=None)
    # dy = e + z - z(-1), and the variance of z^2 is twice the squared variance of z.
    np.testing.assert_allclose(
        result.moments.loc[moving, "Std.Dev."],
        [0.01, np.sqrt(s), np.sqrt(0.01**2 + 2 * (1 - 0.8) * s), np.sqrt(2) * s], rtol=1e-9)
    np.testing.assert_allclose(result.autocorr.loc[["z", "sq"], "Lag 1"], [0.8, 0.64], rtol=1e-9)


def _solow(sd: float | None) -> str:
    """Capital per worker with shocks of ``sd`` to the growth of labor and of technology."""
    k = (0.1 / 0.2) ** (1 / (0.3 - 1))
    shocks = "" if sd is None else f"shocks; var n; stderr {sd}; var g; stderr {sd}; end;"
    growth, declared = ("1", "") if sd is None else ("(1 + n)*(1 + g)", "varexo n g;")
    return f"""
        var k y lk gk c; {declared}
        model;
          {growth}*k = 0.9*k(-1) + 0.2*k(-1)^0.3; y = k(-1)^0.3; lk = log(k); gk = lk - lk(-1); c = 1/y^2;
        end;
        initval; k = {k!r}; y = {k**0.3!r}; lk = {np.log(k)!r}; gk = 0; c = {k**-0.6!r}; end;
        {shocks}"""


@pytest.mark.parametrize("order, options", CASES[4:], ids=CASE_IDS[4:])
def test_large_terms_of_higher_order_do_not_make_a_variable_constant(order, options):
    # Shocks of 500 percent put the standard deviation of capital at 900 and 51,000 next to a steady
    # state of 2.7, and the terms of second and third order far above those of first order. The
    # approximation is of no use there, but every variable moves and keeps its correlations.
    result = _moments(_solow(5), order, options)
    assert result.moments.loc["k", "Std.Dev."] > 500.0
    assert not result.correlation.isna().any(axis=None)
    assert not result.autocorr.isna().any(axis=None)
    sd = result.moments["Std.Dev."].to_numpy()
    np.testing.assert_allclose(
        result.correlation, result.covariance / sd / sd[:, None], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order, options", CASES[3:], ids=CASE_IDS[3:])
def test_a_model_without_shocks_has_moments_at_higher_orders(order, options):
    result = _moments(_solow(None), order, options)
    assert (result.moments["Std.Dev."] == 0.0).all()
    assert result.moments.loc["k", "Mean"] == pytest.approx(0.5 ** (1 / (0.3 - 1)), rel=1e-12)


def _random_model(seed: int, gap: bool, units: int = 0):
    """A model with a known law y = T y(-1) + R e, written with leads, and what is true of it.

    Some variables have a process of their own, some have no shock, and one is the gap between
    two variables that are equal by construction. Shocks are switched off at random. Whether a
    variable moves is decided in rational arithmetic, and the moments are a long sum.
    """
    r = np.random.default_rng(seed)
    n, ne, p = int(r.integers(5 if gap else 3, 9)), int(r.integers(2, 5)), r.uniform(.15, .6)

    def sparse(rows: int, cols: int, share: float) -> np.ndarray:
        return np.where(r.random((rows, cols)) < share, np.round(r.uniform(-.9, .9, (rows, cols)), 1), 0.)

    T, R = sparse(n, n, p), sparse(n, ne, p)
    F = sparse(n, n, p if gap else p * r.integers(0, 2))
    if r.random() < .6:
        T[0], R[0] = 0, 0
        T[0, 0], R[0, 0] = round(r.uniform(.1, .95), 2), 1
    if r.random() < .3:
        T[1], R[1] = 0, 0
        T[1, 1] = .7
    if (gap or r.random() < .4) and n > 4:
        T[2], R[2], T[4], R[4] = T[3], R[3], 0, 0
        T[4, 2], T[4, 3] = .5, -.5
    if max(abs(np.linalg.eigvals(T))) > .97 or max(abs(np.linalg.eigvals(F))) > .95:
        return None
    M = np.eye(n) + (sparse(n, n, .3) if r.random() < .4 else 0)
    if np.linalg.cond(M) > 1e3:
        return None
    U = 10. ** r.integers(-units, units + 1, n)
    on = r.random(ne) < .6
    if not on.any():
        on[int(r.integers(ne))] = True
    sd = np.where(on, 10. ** r.uniform(-3, 1, ne), 0.)

    law = [[Fraction(str(x)) for x in row] for row in T]
    response = [[Fraction(str(R[i, j])) if on[j] else Fraction(0) for j in range(ne)] for i in range(n)]
    moves = [False] * n
    for _ in range(n + 1):
        moves = [m or any(x) for m, x in zip(moves, response)]
        response = [[sum(law[i][k] * response[k][j] for k in range(n)) for j in range(ne)] for i in range(n)]
    moves = np.array(moves)

    P, S, parts = R * sd, np.zeros((n, n)), np.zeros((n, ne))
    for _ in range(4000):
        S += P @ P.T
        parts += P**2
        P = T @ P
        if abs(P).max() < 1e-18:
            break
    d = np.where(moves, np.sqrt(np.diag(S)), np.nan)
    truth = {
        "moves": moves, "correlation": S / d / d[:, None], "autocorrelation": np.diag(T @ S) / d**2,
        "shares": 100 * parts / np.where(moves, parts.sum(axis=1), np.nan)[:, None],
    }
    names = [f"v{i}" for i in range(n)]
    blocks = {"(+1)": -M @ F / U, "": (M + M @ F @ T) / U, "(-1)": -M @ T / U}
    impact = -M @ R
    equations = []
    for i in range(n):
        terms = "".join(f"+({block[i, j]:.17g})*{names[j]}{date}"
                        for date, block in blocks.items() for j in range(n) if block[i, j])
        equations.append(terms + "".join(f"+({impact[i, j]:.17g})*e{j}" for j in range(ne) if impact[i, j]) + "=0;")
    text = (
        f"var {' '.join(names)}; varexo {' '.join(f'e{j}' for j in range(ne))}; "
        f"model{'(linear)' if seed % 2 else ''}; {' '.join(equations)} end; "
        f"initval; {' '.join(f'{v}=0;' for v in names)} end; "
        f"shocks; {' '.join(f'var e{j}; stderr {sd[j]:.17g};' for j in range(ne))} end;"
    )
    return text, names, truth


# Seeds in which rounding error passed for movement, or a model with a constant was refused.
RANDOM_MODELS = [
    (2, False, 0), (6, False, 0), (17, False, 0), (25, False, 0), (61, False, 0), (327, False, 0),
    (354, False, 0), (2, False, 3), (16, False, 3), (386, False, 3), (42, True, 0), (46, True, 0),
    (451, True, 0), (454, True, 0),
]


@pytest.mark.parametrize("seed, gap, units", RANDOM_MODELS)
@pytest.mark.parametrize("options", [{}, {"hp_filter": 1600}, {"bandpass_filter": (6, 32)}],
                         ids=["unfiltered", "HP", "band-pass"])
def test_random_models_with_constants(seed, gap, units, options):
    text, names, truth = _random_model(seed, gap, units)
    result = _moments(text, 1, options)
    moves = truth["moves"]
    both, off = moves[:, None] & moves, ~np.eye(len(names), dtype=bool)
    correlation = result.correlation.loc[names, names].to_numpy()
    autocorrelation = result.autocorr.loc[names, "Lag 1"].to_numpy()
    shares = result.fevd.xs("Infinity", level="Horizon").loc[names].to_numpy()

    assert np.isnan(correlation[~both & off]).all()
    assert not np.isnan(correlation[both]).any()
    assert np.isnan(autocorrelation[~moves]).all() and not np.isnan(autocorrelation[moves]).any()
    assert np.isnan(shares[~moves]).all() and not np.isnan(shares[moves]).any()
    if not options:
        np.testing.assert_allclose(correlation[both & off], truth["correlation"][both & off], atol=1e-6)
        np.testing.assert_allclose(autocorrelation[moves], truth["autocorrelation"][moves], atol=1e-6)
        np.testing.assert_allclose(shares[moves], truth["shares"][moves], atol=1e-4)
