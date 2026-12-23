"""Moment filters: every order, and every moment in the table."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.integrate

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge._mod_execution import ModExecutionError
from puremacro.dsge._moments import ZeroVarianceWarning

# A model with curvature: q = x + x^2 adds a second-order term to a linear AR(1).
CURVED = """
var x q; varexo e;
model; x = 0.5*x(-1) + e; q = x + x^2; end;
shocks; var e; stderr 0.1; end;
"""

TWO_SHOCKS = """
var y1 y2; varexo e1 e2;
model; y1 = .95*y1(-1) + e1; y2 = .3*y2(-1) + y1 + e2; end;
shocks; var e1; stderr 1; var e2; stderr 2; {corr} end;
"""


def _hp_cycle_matrix(n: int, lamb: float) -> np.ndarray:
    """I - (I + lambda K'K)^-1 with K the second-difference matrix (Hodrick-Prescott)."""
    second_difference = np.diff(np.eye(n), n=2, axis=0)
    return np.eye(n) - np.linalg.inv(np.eye(n) + lamb * second_difference.T @ second_difference)


def _baxter_king_weights(low: float, high: float, k: int = 12) -> np.ndarray:
    """Baxter and King (1999), eq. 10: ideal band-pass weights shifted to sum to zero."""
    w1, w2 = 2 * np.pi / high, 2 * np.pi / low
    lags = np.arange(-k, k + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ideal = np.where(lags == 0, (w2 - w1) / np.pi,
                         (np.sin(w2 * lags) - np.sin(w1 * lags)) / (np.pi * lags))
    return ideal - ideal.sum() / (2 * k + 1)


def _filtered_shares(mod: str, impacts: np.ndarray, lamb: float, half: int = 600) -> np.ndarray:
    """Variance shares of the HP-filtered series, in the time domain.

    The middle row of the HP cycle matrix is the two-sided filter; filtering
    the moving-average weights of one shock and summing squares gives that
    shock's variance, with no spectral formula involved.
    """
    weights = _hp_cycle_matrix(2 * half + 1, lamb)[half]
    model = load_mod(mod)
    ghx, ghu = model.dynare_dr.ghx.to_numpy(), model.dynare_dr.ghu.to_numpy()
    variance = np.zeros((2, impacts.shape[1]))
    for j in range(impacts.shape[1]):
        path = [ghu @ impacts[:, j]]
        for _ in range(500):
            path.append(ghx @ path[-1])
        for i in range(2):
            variance[i, j] = np.sum(np.convolve(weights, np.array(path)[:, i]) ** 2)
    return 100 * variance / variance.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("option", [{"hp_filter": 1600.0}, {"bandpass_filter": (6, 32)}])
def test_filtered_theoretical_moments_above_first_order_are_refused(order, option):
    # Dynare 7.2 on the same file: "Theoretical filtered moments not
    # implemented above 1st order" (order 2), and "theoretical moments
    # incompatible with filtering" for the pruned state space (order 3).
    model = load_mod(CURVED, order=1)
    with pytest.raises(NotImplementedError, match="only defined at first order"):
        model.stoch_simul(order=order, irf=0, **option)


def test_default_order_command_with_a_filter_stops_instead_of_dropping_it():
    # An omitted order is 2 in Dynare, so this command requests filtered
    # second-order theoretical moments.
    model = read_mod(CURVED + "stoch_simul(hp_filter=1600, irf=0);")
    with pytest.raises(ModExecutionError, match="periods > 0"):
        model.execute_mod_commands()


@pytest.mark.parametrize("order", [2, 3])
def test_simulated_moments_are_filtered_at_every_order(order):
    model = load_mod(CURVED, order=1)
    periods, lamb = 240, 1600.0
    solution = model.solve(order=order)
    sample = solution.simulate(periods=periods, seed=7, burn=50).to_frame()[["x", "q"]].to_numpy()

    hp = model.stoch_simul(order=order, irf=0, periods=periods, seed=7, burn=50, hp_filter=lamb)
    cycle = _hp_cycle_matrix(periods, lamb) @ sample
    assert hp.theoretical_moments is None
    np.testing.assert_allclose(hp.simulated_moments["Std.Dev."], cycle.std(axis=0, ddof=1), rtol=1e-9)
    np.testing.assert_allclose(hp.simulated_moments["Mean"], 0.0, atol=1e-12)
    np.testing.assert_allclose(hp.contemporaneous_correlation, np.corrcoef(cycle.T), rtol=1e-9)
    assert "HP filter, lambda = 1600" in hp.summary()

    bp = model.stoch_simul(order=order, irf=0, periods=periods, seed=7, burn=50, bandpass_filter=(6, 32))
    weights = _baxter_king_weights(6, 32)
    band = np.column_stack([np.convolve(c, weights, mode="valid") for c in sample.T])
    np.testing.assert_allclose(bp.simulated_moments["Std.Dev."], band.std(axis=0, ddof=1), rtol=1e-9)

    one = model.stoch_simul(order=order, irf=0, periods=periods, seed=7, burn=50, one_sided_hp_filter=True)
    # The one-sided trend at t is the last value of the two-sided trend of
    # the sample up to t (same state-space model, diffuse start).
    causal = np.array([(_hp_cycle_matrix(t, lamb) @ sample[:t])[-1] for t in range(40, periods + 1)])
    direct = np.std(causal, axis=0, ddof=1)
    np.testing.assert_allclose(one.simulated_moments["Std.Dev."], direct, rtol=0.1)
    assert not np.allclose(one.simulated_moments["Std.Dev."], sample.std(axis=0, ddof=1), rtol=0.05)


def test_replications_are_averaged_above_first_order():
    model = load_mod(CURVED, order=1)
    result = model.stoch_simul(order=2, irf=0, periods=50, burn=10, seed=3, simul_replic=4)
    # The same draws by hand, from one generator, through the closed-form
    # recursion x = .5 x(-1) + e, q = x + x^2.
    rng = np.random.default_rng(3)
    variances = []
    for _ in range(4):
        e = 0.1 * rng.standard_normal(60)
        x = np.zeros(61)
        for t in range(60):
            x[t + 1] = 0.5 * x[t] + e[t]
        variances.append(np.var(x[11:], ddof=1))
    table = result.simulated_moments
    np.testing.assert_allclose(table.loc["x", "Variance"], np.mean(variances), rtol=1e-10)
    np.testing.assert_allclose(table.attrs["mc_se_var"]["x"], np.std(variances, ddof=1) / 2, rtol=1e-10)
    assert "MC Std.Err." in table


@pytest.mark.parametrize("order", [2, 3])
def test_linear_model_keeps_its_filtered_moments_at_any_order(order):
    # Dynare 7.2, order 2, hp_filter=1600, x=.5*x(-1)+e, q=2*x, stderr .1:
    # Var(x) = 1.066635891556849e-02, Var(q) = 4.266543566227397e-02 (its
    # hessian_eq_zero branch reports the first-order moments).
    model = load_mod(CURVED.replace("x + x^2", "2*x"), order=1)
    moments = model.stoch_simul(order=order, irf=0, hp_filter=1600).theoretical_moments
    np.testing.assert_allclose(
        moments.moments["Variance"], [1.066635891556849e-02, 4.266543566227397e-02], rtol=1e-10)


@pytest.mark.parametrize("corr,expected", [
    # Dynare 7.2 oo_.variance_decomposition, y2 row, stoch_simul(order=1, hp_filter=1600).
    ("", [42.68195274175071, 57.31804725824928]),
    ("corr e1, e2 = 0.4;", [58.05733551544262, 41.94266448455737]),
])
def test_filtered_moments_come_with_the_filtered_variance_decomposition(corr, expected):
    mod = TWO_SHOCKS.format(corr=corr)
    result = load_mod(mod).theoretical_moments(hp_filter=1600)
    infinity = result.fevd.xs("Infinity", level="Horizon")
    np.testing.assert_allclose(infinity.loc["y2"], expected, rtol=1e-9)
    np.testing.assert_allclose(infinity.loc["y1"], [100, 0], atol=1e-9)

    cov = np.array([[1.0, 0.8 if corr else 0.0], [0.8 if corr else 0.0, 4.0]])
    time_domain = _filtered_shares(mod, np.linalg.cholesky(cov), 1600.0)
    np.testing.assert_allclose(infinity.to_numpy(), time_domain, atol=1e-6)

    # Finite horizons stay the forecast-error decomposition of the unfiltered
    # variable, as Dynare's conditional_variance_decomposition under a filter:
    # 0.490909090909091 at step 1 and 0.706198438774422 at step 4 when correlated.
    if corr:
        np.testing.assert_allclose(result.fevd.loc[("y2", 1), "e1"], 49.0909090909091, rtol=1e-12)
        np.testing.assert_allclose(result.fevd.loc[("y2", 4), "e1"], 70.6198438774422, rtol=1e-12)
    assert result.summary().count("HP filter, lambda = 1600") >= 3


def test_unit_root_model_has_a_filtered_decomposition():
    # A random walk plus noise: the filter removes the unit root, so the
    # filtered shares exist although the unconditional variance does not.
    mod = """
    var w y; varexo e u;
    model; w = w(-1) + e; y = w + u; end;
    shocks; var e; stderr 1; var u; stderr 1; end;
    """
    result = load_mod(mod).theoretical_moments(hp_filter=1600, fevd_horizons=(1, None))
    weights = _hp_cycle_matrix(1201, 1600.0)[600]
    permanent = np.sum(np.cumsum(weights) ** 2)   # filter applied to a unit step
    transitory = np.sum(weights ** 2)
    np.testing.assert_allclose(
        result.fevd.loc[("y", "Infinity")],
        100 * np.array([permanent, transitory]) / (permanent + transitory), rtol=1e-6)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_variable_without_variance_has_no_variance_shares(order):
    # a loads only on u, which has variance zero. Dynare 7.2 prints NaN NaN
    # for its row; roundoff in the solved transition used to give v 100%.
    mod = """
    var a b; varexo u v;
    model; a = .6*a(-1) + u; b = .4*b(-1) + .5*a + v; end;
    shocks; var v; stderr 1; end;
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod(mod)
    with pytest.warns(ZeroVarianceWarning, match="a@h=1"):
        shares = model.stoch_simul(order=order, irf=0).theoretical_moments.fevd
    assert shares.loc["a"].isna().all().all()
    np.testing.assert_allclose(shares.loc["b", "v"], 100.0)
    with pytest.warns(ZeroVarianceWarning):
        assert model.fevd_result().table.loc["a"].isna().all().all()


def test_small_but_real_variance_keeps_its_shares():
    # The active shock is 1e-9 in size and moves a one for one: not roundoff.
    mod = """
    var a b; varexo u v;
    model; a = .6*a(-1) + v; b = .4*b(-1) + u; end;
    shocks; var v; stderr 1e-9; end;
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shares = load_mod(mod).fevd()
    np.testing.assert_allclose(shares.loc["a", "v"], 100.0)


@pytest.mark.filterwarnings("ignore:parse_mod. the shocks; block declares no variance")
@pytest.mark.parametrize("unit", [1.0, 1e9, 1e11, 1e13])
@pytest.mark.parametrize("active,rate,level", [("eg", [100, 0], [100, 0]), ("er", [0, 100], [np.nan] * 2)])
def test_zero_variance_does_not_depend_on_the_units_of_the_shocks(unit, active, rate, level):
    # G is a level in currency and r a rate. r responds to both shocks, G only
    # to eg, so with one active shock the shares of r are 100 and 0 and those
    # of G are 100 and 0, or undefined when eg is the inactive one.
    size = {"eg": .01 * unit, "er": .01}[active]
    model = load_mod(f"""
    var G r; varexo eg er; parameters s; s = {unit!r};
    model; G = .5*G(-1) + eg; r = .5*r(-1) + .01*G/s + er; end;
    initval; G = 0; r = 0; end;
    shocks; var {active}; stderr {size!r}; end;
    """)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ZeroVarianceWarning)
        tables = [model.fevd([1, 8, None]), 100 * model.fevd_result([1, 8, None]).table,
                  *(model.stoch_simul(order=order, irf=0).theoretical_moments.fevd for order in (1, 2, 3))]
    for table in tables:
        for name, expected in (("r", rate), ("G", level)):
            np.testing.assert_allclose(
                table.loc[name], np.tile(expected, (len(table.loc[name]), 1)), atol=1e-9)


@pytest.mark.filterwarnings("ignore:parse_mod. the shocks; block declares no variance")
def test_a_response_that_cancels_is_not_a_variance():
    # b/.3 - a = u/.3: the active shock drops out of y and leaves rounding.
    model = load_mod("""
    var a b y; varexo u v;
    model; a = .6*a(-1) + v; b = .3*a + u; y = b/.3 - a + .7*y(-1); end;
    shocks; var v; stderr 1; end;
    """)
    with pytest.warns(ZeroVarianceWarning, match="y@h=1"):
        shares = model.fevd([1, 4, None])
    assert shares.loc["y"].isna().all().all()
    np.testing.assert_allclose(shares.loc["b", "v"], 100.0)


def test_legacy_command_runner_applies_every_filter_option():
    base = CURVED.replace("x + x^2", "2*x")
    band = load_mod(base + "stoch_simul(order=1, irf=0, bandpass_filter=[6,32]);").execute_mod_commands()
    # Var of a band-passed AR(1): integral of the spectrum over the band.
    omega = np.linspace(2 * np.pi / 32, 2 * np.pi / 6, 200001)
    density = 0.01 / (1 + 0.25 - np.cos(omega)) / np.pi
    np.testing.assert_allclose(
        band.stoch_simul.theoretical_moments.moments.loc["x", "Variance"],
        scipy.integrate.trapezoid(density, omega), rtol=1e-8)
    flag = load_mod(base + "stoch_simul(order=1, irf=0, bandpass_filter);").execute_mod_commands()
    np.testing.assert_allclose(flag.stoch_simul.theoretical_moments.moments,
                               band.stoch_simul.theoretical_moments.moments)
    with pytest.raises(NotImplementedError, match="only defined at first order"):
        load_mod(CURVED + "stoch_simul(order=2, irf=0, hp_filter=1600);", order=1).execute_mod_commands()
