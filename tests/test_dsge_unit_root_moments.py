"""Unconditional means and moments of order-2 and order-3 solutions with unit roots.

A level that follows a random walk has no unconditional mean or variance, but its growth
rate does. The expected values are closed forms, moments of the same model written
without the level, or results for the stationary block of a synthetic solution.
"""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import build_dynare, load_mod
from puremacro.dsge._moments import ZeroVarianceWarning
from puremacro.dsge._pruned_moments import pruned_order2_moments, pruned_order3_moments
from puremacro.dsge._unit_roots import stationary_part

RHO, BETA, KAPPA, SD_T = 0.6, 0.9, 0.4, 0.3
FINITE = (1, 4)


def _model(units: float = 1.0, extra_vars: str = "", extra_eqs: str = ""):
    """Random walk with drift that depends on ``x``: ``tau = tau(-1) + kappa x(-1)^2 + et``."""
    names = ["tau", "x", "dy", "v", *extra_vars.split()]
    text = f"""
    var {' '.join(names)};
    varexo et ex;
    parameters S; S = {units!r};
    model;
      tau/S = tau(-1)/S + {KAPPA}*x(-1)^2 + et;
      x = {RHO}*x(-1) + ex;
      dy = (tau - tau(-1))/S;
      v = {BETA}*v(+1) + x^2;
      {extra_eqs}
    end;
    initval; {' '.join(f'{n} = 0;' for n in names)} end;
    shocks; var et; stderr {SD_T}; var ex; stderr 1; end;
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # structural singularity of a unit-root level
        return load_mod(text, allow_singular=True)


@pytest.fixture(scope="module")
def solutions():
    model = _model()
    return {2: model.solve(order=2), 3: model.solve(order=3)}


V_X = 1.0 / (1.0 - RHO**2)
# dy = kappa x(-1)^2 + et, and v = A x^2 + B with A = 1/(1 - beta rho^2), B = beta A / (1 - beta).
MEAN_DY = KAPPA * V_X
VAR_DY = SD_T**2 + KAPPA**2 * 2.0 * V_X**2          # Var(x^2) = 2 Var(x)^2 for a normal x
A_V = 1.0 / (1.0 - BETA * RHO**2)
MEAN_V = V_X / (1.0 - BETA)
VAR_V = A_V**2 * 2.0 * V_X**2


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("method", ["ergodic_mean", "stochastic_steady_state"])
def test_ergodic_mean_of_growth_rates_is_exact_and_levels_are_nan(solutions, order, method):
    with pytest.warns(RuntimeWarning, match="tau is not stationary"):
        mean = getattr(solutions[order], method)()
    assert np.isnan(mean["states"]["tau"])
    assert mean["states"]["x"] == pytest.approx(0.0, abs=1e-12)
    assert mean["controls"]["dy"] == pytest.approx(MEAN_DY, rel=1e-12)
    assert mean["controls"]["v"] == pytest.approx(MEAN_V, rel=1e-12)


@pytest.mark.parametrize("order", [2, 3])
def test_risk_decomposition_with_a_unit_root(solutions, order):
    with pytest.warns(RuntimeWarning, match="tau is not stationary"):
        table = solutions[order].risk_decomposition()
    assert table.loc["tau"].isna().all()
    np.testing.assert_allclose(table.loc["dy"], [0.0, MEAN_DY, 0.0, MEAN_DY], atol=1e-12)
    # Anticipated risk moves v by B = beta A / (1 - beta) only.
    assert table.loc["v", "risk"] == pytest.approx(BETA * A_V / (1 - BETA), rel=1e-12)
    assert table.loc["v", "ergodic_mean"] == pytest.approx(MEAN_V, rel=1e-12)


@pytest.mark.parametrize("order", [2, 3])
def test_exact_pruned_moments_with_a_unit_root(solutions, order):
    kwargs = {"pruning": True} if order == 2 else {}
    with pytest.warns(RuntimeWarning, match="tau is not stationary"):
        res = solutions[order].theoretical_moments(fevd_horizons=FINITE, lags=2, **kwargs)
    table = res.moments
    assert table.loc["tau", ["Mean", "Std.Dev.", "Variance"]].isna().all()
    assert table.loc["dy", "Mean"] == pytest.approx(MEAN_DY, rel=1e-12)
    assert table.loc["dy", "Variance"] == pytest.approx(VAR_DY, rel=1e-12)
    assert table.loc["v", "Variance"] == pytest.approx(VAR_V, rel=1e-12)
    # cov(x_t^2, x_{t-k}^2) = 2 rho^{2k} Var(x)^2
    want = [KAPPA**2 * 2.0 * V_X**2 * RHO ** (2 * k) / VAR_DY for k in (1, 2)]
    np.testing.assert_allclose(res.autocorr.loc["dy"], want, rtol=1e-11)
    assert res.autocorr.loc["tau"].isna().all()
    assert res.correlation.loc["tau"].isna().all() and res.correlation["tau"].isna().all()
    assert res.correlation.loc["dy", "dy"] == 1.0
    assert res.covariance.loc["dy", "v"] == pytest.approx(KAPPA * A_V * 2 * RHO**2 * V_X**2, rel=1e-11)
    assert res.covariance.loc["tau"].isna().all()


def test_default_order_two_convention_with_a_unit_root(solutions):
    """First-order second moments next to second-order means, as in the stationary case."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = solutions[2].theoretical_moments(fevd_horizons=FINITE).moments
    assert table.loc["tau"].isna().all()
    assert table.loc["dy", "Mean"] == pytest.approx(MEAN_DY, rel=1e-12)
    assert table.loc["dy", "Variance"] == pytest.approx(SD_T**2, rel=1e-12)
    assert table.loc["x", "Variance"] == pytest.approx(V_X, rel=1e-12)


@pytest.mark.parametrize("order", [2, 3])
def test_asymptotic_decomposition_is_refused_with_a_way_out(solutions, order):
    with pytest.raises(ValueError, match=r"fevd_horizons=\(1, 4, 8, 16, 32\)"):
        solutions[order].theoretical_moments()


@pytest.mark.parametrize("order", [2, 3])
def test_stoch_simul_with_a_unit_root(solutions, order):
    """The report leaves out the asymptotic decomposition, which does not exist.

    After a unit innovation x_h = rho^h, so dy_h = kappa rho^(2(h-1)) for h >= 1. Later shocks
    add the same variance to both conditional means and cancel at third order too.
    """
    with pytest.warns(RuntimeWarning, match="tau is not stationary"):
        res = solutions[order].stoch_simul(irf=4, periods=300, seed=1)
    assert res.theoretical_moments.moments.loc["dy", "Mean"] == pytest.approx(MEAN_DY, rel=1e-12)
    assert list(res.theoretical_moments.fevd.loc["dy"].index) == [1, 4, 8, 16, 32]
    np.testing.assert_allclose(res.irfs["dy_ex"][:4], [0, KAPPA, KAPPA * RHO**2, KAPPA * RHO**4], atol=1e-12)
    assert np.isfinite(res.simulated_moments.loc["dy", "Mean"])


def test_ergodic_moments_keep_the_stationary_rows(solutions):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = solutions[3].ergodic_moments(periods=20_000, seed=1)
    assert table.loc["tau"].isna().all()
    assert table.loc["dy", "Variance"] == pytest.approx(VAR_DY, rel=1e-12)
    # Kurtosis of a normal variable is 3; the standard error at this length is about 0.05.
    assert table.loc["x", "Kurtosis"] == pytest.approx(3.0, abs=0.25)


@pytest.mark.parametrize("units", [1e-4, 1e4])
def test_units_of_the_level_do_not_matter(units):
    sol = _model(units).solve(order=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = sol.theoretical_moments(fevd_horizons=FINITE).moments
    assert table.loc["tau"].isna().to_numpy()[:3].all()
    assert table.loc["dy", "Mean"] == pytest.approx(MEAN_DY, rel=1e-9)
    assert table.loc["dy", "Variance"] == pytest.approx(VAR_DY, rel=1e-9)


def test_variables_driven_by_the_level_at_higher_order_are_nan():
    """Stationarity is judged term by term, at the order of the approximation.

    ``s`` accumulates tau^2 and ``r`` reads ``s``: both are stationary at first order only.
    ``m`` multiplies tau and x at second order. ``h`` does so at third order, so it is
    identically zero in the second-order solution and nonstationary in the third-order one.
    ``gap`` cancels the common trend of tau and tau2.
    """
    model = _model(
        extra_vars="s r m h tau2 gap",
        extra_eqs="""
          s = 0.5*s(-1) + 0.01*tau(-1)^2;
          r = s(-1) + x;
          m = tau(-1)*x;
          h = tau(-1)*x^2;
          tau2 = tau + x;
          gap = tau2 - tau;
        """,
    )
    sol2, sol3 = model.solve(order=2), model.solve(order=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = sol2.theoretical_moments(fevd_horizons=FINITE).moments
        exact2 = sol2.theoretical_moments(fevd_horizons=FINITE, pruning=True).moments
        exact3 = sol3.theoretical_moments(fevd_horizons=FINITE).moments
        mean3 = pd.concat(list(sol3.ergodic_mean().values()))
    level = {"tau", "tau2"}
    assert set(default.index[default["Variance"].isna()]) == level
    assert set(default.index[default["Mean"].isna()]) == level | {"s", "r", "m"}
    assert set(exact2.index[exact2["Variance"].isna()]) == level | {"s", "r", "m"}
    assert set(exact2.index[exact2["Mean"].isna()]) == level | {"s", "r", "m"}
    assert set(exact3.index[exact3["Variance"].isna()]) == level | {"s", "r", "m", "h"}
    assert set(mean3.index[mean3.isna()]) == level | {"s", "r", "m", "h"}
    assert exact2.loc["h", "Variance"] == pytest.approx(0.0, abs=1e-20)
    for table in (exact2, exact3):
        assert table.loc["gap", "Variance"] == pytest.approx(V_X, rel=1e-12)
        assert table.loc["dy", "Variance"] == pytest.approx(VAR_DY, rel=1e-12)


def _synthetic(rng, n_rows: int, n: int, e: int, transition: np.ndarray) -> dict[str, np.ndarray]:
    """Random third-order coefficients with the symmetries of partial derivatives."""
    def sym(tensor, axes):
        out = np.zeros_like(tensor)
        for perm in axes:
            out += tensor.transpose(perm)
        return out / len(axes)

    from itertools import permutations
    full3 = [(0, *(1 + p for p in perm)) for perm in permutations(range(3))]
    gx = 0.5 * rng.standard_normal((n_rows, n))
    gx[:n] = transition
    draw = lambda *shape: 0.3 * rng.standard_normal((n_rows, *shape))  # noqa: E731
    flat = lambda t: t.reshape(n_rows, -1)                             # noqa: E731
    return {
        "gx": gx, "gu": draw(e), "gss": draw(),
        "gxx": flat(sym(draw(n, n), [(0, 1, 2), (0, 2, 1)])), "gxu": flat(draw(n, e)),
        "guu": flat(sym(draw(e, e), [(0, 1, 2), (0, 2, 1)])),
        "gxxx": flat(sym(draw(n, n, n), full3)),
        "gxxu": flat(sym(draw(n, n, e), [(0, 1, 2, 3), (0, 2, 1, 3)])),
        "gxuu": flat(sym(draw(n, e, e), [(0, 1, 2, 3), (0, 1, 3, 2)])),
        "guuu": flat(sym(draw(e, e, e), full3)), "gxss": draw(n), "guss": draw(e),
    }


@pytest.mark.parametrize("moved_by", ["shocks", "squared states", "squared shocks", "nothing"])
@pytest.mark.parametrize("order", [2, 3])
def test_split_recovers_the_stationary_block_hidden_by_a_change_of_basis(order, moved_by):
    """Mix a stable block with a random walk and a rotation on the unit circle.

    The first outputs load on the stable block only. Their moments must equal those of the
    stable block alone, whatever basis the five states are written in. The last output adds
    0.05 times the random walk, so it is not stationary, whether first-order shocks move the
    random walk, only a second-order term does, or nothing does.
    """
    rng = np.random.default_rng(20)
    n, n_q, e, n_out = 2, 3, 2, 4
    stable = np.array([[0.8, 0.3], [-0.3, 0.6]])
    sigma = np.array([[1.0, 0.3], [0.3, 0.5]])
    base = _synthetic(rng, n + n_out, n, e, stable)
    turn = np.array([[np.cos(1.0), -np.sin(1.0)], [np.sin(1.0), np.cos(1.0)]])
    unit = np.zeros((n_q, n_q))
    unit[0, 0], unit[1:, 1:] = 1.0, turn

    total = n + n_q
    mix = rng.standard_normal((total, total)) + 2.0 * np.eye(total)
    back = np.linalg.inv(mix)
    pick = back[:n]                                    # stable coordinates of the mixed state
    lift = np.vstack([np.hstack([mix[:, :n], np.zeros((total, n_out))]),
                      np.hstack([np.zeros((n_out, n)), np.eye(n_out)])])
    slots = {"gx": "x", "gu": "u", "gss": "", "gxx": "xx", "gxu": "xu", "guu": "uu", "gxxx": "xxx",
             "gxxu": "xxu", "gxuu": "xuu", "guuu": "uuu", "gxss": "x", "guss": "u"}
    mixed = {}
    for name, slot in slots.items():
        right = np.eye(1)
        for c in slot:
            right = np.kron(right, pick if c == "x" else np.eye(e))
        mixed[name] = lift @ base[name].reshape(n + n_out, -1) @ right
    mixed["gss"] = mixed["gss"].ravel()
    # The unit-root block: its own dynamics and what moves it.
    mixed["gx"][:total] += mix[:, n:] @ unit @ back[n:]
    mixed["gx"][-1] += 0.05 * back[n]
    if moved_by == "shocks":
        mixed["gu"][:total] += mix[:, n:] @ rng.standard_normal((n_q, e))
    if moved_by in ("shocks", "squared states"):
        mixed["gxx"][:total] += mix[:, n:] @ rng.standard_normal((n_q, n * n)) @ np.kron(pick, pick)
    if moved_by == "squared shocks":
        mixed["guu"][:total] += mix[:, n:] @ rng.standard_normal((n_q, e * e))

    part = stationary_part(mixed, total, sigma, order)
    assert part is not None and part.n_states == n
    np.testing.assert_allclose(part.unit_moduli, 1.0, atol=1e-12)
    want = [False] * total + [True] * (n_out - 1) + [False]
    np.testing.assert_array_equal(part.pruned, want)
    np.testing.assert_array_equal(part.first_order, want)

    n_out = n_out - 1                                  # compare the stationary outputs
    keep = [*range(n + n_out)]
    base = {name: value[keep] for name, value in base.items()}
    part = replace(part, coef={name: value[:-1] for name, value in part.coef.items()})
    solve = pruned_order2_moments if order == 2 else pruned_order3_moments
    mean, gamma_0, gammas = solve(part.coef, n, sigma, 2)
    want_mean, want_0, want_k = solve(base, n, sigma, 2)
    np.testing.assert_allclose(mean[-n_out:], want_mean[-n_out:], rtol=1e-9)
    np.testing.assert_allclose(gamma_0[-n_out:, -n_out:], want_0[-n_out:, -n_out:], rtol=1e-9)
    for got, want in zip(gammas, want_k):
        np.testing.assert_allclose(got[-n_out:, -n_out:], want[-n_out:, -n_out:], rtol=1e-8)


def test_stable_transition_is_not_split():
    coef = _synthetic(np.random.default_rng(1), 3, 2, 1, np.diag([0.9999, -0.5]))
    assert stationary_part(coef, 2, np.eye(1), 2) is None


def test_all_states_nonstationary():
    """Permanent productivity in a growth model: only growth rates keep their moments."""
    alpha, beta, delta = 0.33, 0.99, 0.025
    k = ((1 / beta - 1 + delta) / alpha) ** (1 / (alpha - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = load_mod(f"""
            var k c z dz; varexo e;
            model;
              1/c = {beta}/c(+1)*({alpha}*exp(z(+1))*k^({alpha}-1) + 1 - {delta});
              c + k = exp(z)*k(-1)^{alpha} + (1 - {delta})*k(-1);
              z = z(-1) + e;
              dz = z - z(-1);
            end;
            initval; k = {k!r}; c = {k**alpha - delta * k!r}; z = 0; dz = 0; end;
            shocks; var e; stderr 0.01; end;
        """, allow_singular=True).solve(order=2)
        warnings.simplefilter("ignore", ZeroVarianceWarning)
        mean = pd.concat(list(sol.ergodic_mean().values()))
        table = sol.theoretical_moments(fevd_horizons=(1,), pruning=True).moments
    assert mean[["k", "c", "z"]].isna().all() and mean["dz"] == pytest.approx(0.0, abs=1e-12)
    assert table.loc[["k", "c", "z"], "Variance"].isna().all()
    assert table.loc["dz", "Variance"] == pytest.approx(1e-4, rel=1e-9)


def _all_moments(model, order: int) -> tuple[pd.DataFrame, list[str]]:
    """Ergodic means and exact pruned moments, with the text of the warnings on stationarity."""
    kwargs = {"pruning": True} if order == 2 else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = model.solve(order=order)
        table = sol.theoretical_moments(fevd_horizons=(1,), **kwargs).moments
        table["Ergodic"] = pd.concat(list(sol.ergodic_mean().values()))
    return table, [str(w.message) for w in caught if "not stationary and" in str(w.message)]


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("report_level", [False, True])
def test_a_level_that_only_a_squared_term_moves(order, report_level):
    """``tau = tau(-1) + 0.4 x(-1)^2``: no shock reaches the unit root at first order.

    E[dy] = 0.4 Var(x) = 0.625 and Var(dy) = 0.16 * 2 Var(x)^2 = 0.78125 with
    Var(x) = 1 / (1 - 0.36). The level grows by 0.625 a period on average, so neither it
    nor a variable that contains it has a mean. Reporting ``lev = tau + x`` next to it must
    not change the answer.
    """
    names = ["tau", "x", "dy"] + ["lev", "small"] * report_level
    model = load_mod(f"""
        var {' '.join(names)}; varexo ex;
        model;
          tau = tau(-1) + 0.4*x(-1)^2;
          x = 0.6*x(-1) + ex;
          dy = tau - tau(-1);
          {"lev = tau + x; small = 0.001*tau + x;" * report_level}
        end;
        initval; {' '.join(f'{n} = 0;' for n in names)} end;
        shocks; var ex; stderr 1; end;
    """, allow_singular=True)
    table, messages = _all_moments(model, order)
    level = ["tau"] + ["lev", "small"] * report_level
    assert table.loc[level, ["Mean", "Variance", "Ergodic"]].isna().all(axis=None)
    assert all(name in text for name in level for text in messages) and len(messages) == 2
    np.testing.assert_allclose(table.loc["dy", ["Mean", "Variance", "Ergodic"]],
                               [0.625, 0.78125, 0.625], rtol=1e-12)
    assert table.loc["x", "Variance"] == pytest.approx(1.5625, rel=1e-12)


@pytest.mark.parametrize("order", [2, 3])
def test_a_constant_target_leaves_what_depends_on_it_without_a_mean(order):
    """``pistar = pistar(-1)`` never moves, and its level is whatever it started from.

    Inflation and the interest rate inherit that; the real rate does not depend on the
    target. Dynare 7.2 (stoch_simul(order=2)) prints NaN for pistar, pi and i, and the
    variance 0.0625 for rr.
    """
    model = load_mod("""
        var pistar pi i rr x; varexo ex;
        model;
          pistar = pistar(-1);
          pi = pistar + 0.5*x;
          i = pi(+1) + 0.2*x;
          rr = i - pi(+1);
          x = 0.6*x(-1) + ex;
        end;
        initval; pistar = 0; pi = 0; i = 0; rr = 0; x = 0; end;
        shocks; var ex; stderr 1; end;
    """, allow_singular=True)
    table, _ = _all_moments(model, order)
    assert table.loc[["pistar", "pi", "i"], ["Mean", "Variance", "Ergodic"]].isna().all(axis=None)
    # rr = 0.2 x, so its variance is 0.04 / (1 - 0.36).
    assert table.loc["rr", "Variance"] == pytest.approx(0.0625, rel=1e-12)


ALPHA, DISCOUNT, DELTA = 0.33, 0.99, 0.025
K_SS = ((1 / DISCOUNT - 1 + DELTA) / ALPHA) ** (1 / (ALPHA - 1))
Y_SS = K_SS**ALPHA


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("units", [1.0, 1e6])
def test_a_constant_labour_share_in_levels_is_stationary(order, units):
    """Cobb-Douglas output with permanent productivity: ``w = (1 - alpha) y``, so ``w/y`` is constant.

    Its rule consists of terms that cancel, which leaves rounding noise. The share has mean
    1 - alpha and variance zero, and so does everything that is computed from its lag. Output
    growth is not stationary here: the second-order term of a log difference of levels,
    -(dy_t^2 - dy_{t-1}^2) / (2 y^2), is a product of the growth rate and the level.
    """
    s = units
    model = load_mod(f"""
        var k y z c w ls past growth inline; varexo e;
        model;
          1/(c/{s!r}) = {DISCOUNT}/(c(+1)/{s!r})*({ALPHA}*exp(z(+1))*(k/{s!r})^({ALPHA}-1) + 1 - {DELTA});
          y/{s!r} = exp(z)*(k(-1)/{s!r})^{ALPHA};
          c + k = y + (1 - {DELTA})*k(-1);
          z = z(-1) + e;
          w = (1 - {ALPHA})*y;
          ls = w/y;
          past = 100*ls(-1);
          growth = log(y) - log(y(-1));
          inline = (1 - {ALPHA})*exp(z)*(k(-1)/{s!r})^{ALPHA} / (exp(z)*(k(-1)/{s!r})^{ALPHA});
        end;
        initval; k = {s * K_SS!r}; y = {s * Y_SS!r}; c = {s * (Y_SS - DELTA * K_SS)!r}; z = 0;
          w = {s * (1 - ALPHA) * Y_SS!r}; ls = {1 - ALPHA!r}; past = {100 * (1 - ALPHA)!r};
          growth = 0; inline = {1 - ALPHA!r}; end;
        shocks; var e; stderr 0.01; end;
    """, allow_singular=True)
    table, messages = _all_moments(model, order)
    for share in ("ls", "inline"):
        np.testing.assert_allclose(table.loc[share, ["Mean", "Std.Dev.", "Ergodic"]], [1 - ALPHA, 0, 0], atol=1e-9)
    np.testing.assert_allclose(table.loc["past", ["Mean", "Std.Dev.", "Ergodic"]],
                               [100 * (1 - ALPHA), 0, 0], atol=1e-7)
    assert table.loc[["k", "y", "z", "c", "w", "growth"], ["Mean", "Variance", "Ergodic"]].isna().all(axis=None)
    assert messages and not any(name in text for name in (" ls", "past", "inline") for text in messages)


@pytest.mark.parametrize("order", [2, 3])
def test_constant_ratios_in_logs_are_stationary(order):
    """Brock and Mirman (1972) with random-walk productivity: the saving rate is alpha beta.

    With log utility and full depreciation k = alpha beta y exactly, so the log saving rate is
    log(alpha beta) in every period and log consumption minus output is log(1 - alpha beta).
    Output growth is dy = alpha dk(-1) + e with dk = dy, hence Var(dy) = sd^2 / (1 - alpha^2).
    """
    ab = ALPHA * DISCOUNT
    k = np.log(ab) / (1 - ALPHA)
    y = k - np.log(ab)
    model = load_mod(f"""
        var k y z c w sr cy ls dy; varexo e;
        model;
          exp(-c) = {ab!r}*exp(y(+1) - c(+1) - k);
          y = z + {ALPHA}*k(-1);
          exp(c) + exp(k) = exp(y);
          z = z(-1) + e;
          w = log(1 - {ALPHA}) + y;
          sr = k - y;  cy = c - y;  ls = w - y;  dy = y - y(-1);
        end;
        initval; k = {k!r}; y = {y!r}; c = {np.log(1 - ab) + y!r}; z = 0; w = {np.log(1 - ALPHA) + y!r};
          sr = {np.log(ab)!r}; cy = {np.log(1 - ab)!r}; ls = {np.log(1 - ALPHA)!r}; dy = 0; end;
        shocks; var e; stderr 0.01; end;
    """, allow_singular=True)
    table, messages = _all_moments(model, order)
    ratios = {"sr": np.log(ab), "cy": np.log(1 - ab), "ls": np.log(1 - ALPHA)}
    for name, value in ratios.items():
        np.testing.assert_allclose(table.loc[name, ["Mean", "Std.Dev.", "Ergodic"]], [value, 0, 0], atol=1e-12)
        assert not any(f" {name}" in text for text in messages)
    assert table.loc["dy", "Variance"] == pytest.approx(1e-4 / (1 - ALPHA**2), rel=1e-9)
    assert table.loc[["k", "y", "z", "c", "w"], "Variance"].isna().all()


@pytest.mark.parametrize("order", [2, 3])
def test_a_constant_ratio_in_a_model_written_as_a_function(order):
    """The same with numerical derivatives, whose noise is larger than rounding.

    Second and third derivatives of a Python function are differences of complex steps, exact
    to about 1e-10 and 1e-7. The saving rate k/y is alpha beta, the growth rate of z is e.
    """
    ab = ALPHA * DISCOUNT
    k = ab ** (1 / (1 - ALPHA))

    def equations(lead, curr, lag, shocks, p):
        return [
            1 / curr.c - ab * lead.y / (lead.c * curr.k),
            curr.y - np.exp(curr.z) * lag.k**ALPHA,
            curr.c + curr.k - curr.y,
            curr.z - lag.z - shocks.e,
            curr.sr - curr.k / curr.y,
            curr.dz - (curr.z - lag.z),
        ]

    model = build_dynare(
        equations, variables=["k", "y", "c", "z", "sr", "dz"], shocks=["e"], shock_cov=np.array([[1e-4]]),
        steady_state={"k": k, "y": k / ab, "c": k / ab - k, "z": 0.0, "sr": ab, "dz": 0.0},
    )
    table, _ = _all_moments(model, order)
    np.testing.assert_allclose(table.loc["sr", ["Mean", "Std.Dev.", "Ergodic"]], [ab, 0, 0], atol=1e-10)
    assert table.loc["dz", "Variance"] == pytest.approx(1e-4, rel=1e-9)
    assert table.loc[["k", "y", "c", "z"], ["Mean", "Variance", "Ergodic"]].isna().all(axis=None)
