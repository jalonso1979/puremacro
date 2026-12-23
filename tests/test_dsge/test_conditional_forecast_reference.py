"""Conditional forecasts: units, timing and bands against independent answers.

* The log-utility, full-depreciation growth model is exactly log-linear, so a
  target for consumption has a pencil-and-paper shock.
* The band is checked against a forward recursion that solves the controlled
  shock period by period, for every unit draw of the other shocks, and against
  Dynare 7.2 (``tests/fixtures/dynare_smoother/nk_conditional_forecast``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from puremacro.dsge import build, load_mod

from ._smoother_reference import FIXTURES, growth_model, model_text

_Z = norm.ppf(0.95)


# ---------------------------------------------------------------------------
# Units and timing of build() models
# ---------------------------------------------------------------------------

def test_target_for_a_log_linear_model_is_a_value_of_the_variable():
    """c_t = (1 - ab) z_t k_t^a and log z_{t+1} = rho log z_t + eps_t.

    Consumption 10% above its steady state at h = 2, with k_2 = k_ss (k_2 is
    set by z_1 = 1), needs log z_2 = log 1.1, so eps_1 = log 1.1 = 0.0953.
    """
    m = growth_model()
    css, kss = m.steady_state["c"], m.steady_state["k"]
    cf = m.conditional_forecast({"c": [None, 1.10 * css]}, horizon=4)
    np.testing.assert_allclose(cf.shocks["eps"], [np.log(1.1), 0, 0, 0], rtol=0, atol=1e-9)
    f = cf.forecast
    assert f["c"].iloc[1] == pytest.approx(1.10 * css, rel=1e-10)
    # States are dated as irf() dates them: z moves at h = 2, k at h = 3.
    np.testing.assert_allclose(f["z"], np.r_[1.0, 1.1 ** (0.9 ** np.arange(3))], rtol=1e-8)
    np.testing.assert_allclose(
        f["k"], kss * np.r_[1.0, 1.0, 1.1, 1.1 ** (0.9 + 0.33)], rtol=1e-8)
    np.testing.assert_allclose(cf.baseline, np.tile(m.steady_state[f.columns], (4, 1)), rtol=1e-12)


@pytest.mark.parametrize("linearize", ["log", "level"])
def test_returned_shocks_reproduce_the_path_in_irf_and_simulate(linearize):
    m = _growth(linearize)
    x0 = {"k": 0.02, "z": -0.01}
    css = float(m.steady_state["c"])
    H = 6
    cf = m.conditional_forecast({"c": [None, 1.02 * css, None, 0.99 * css]}, horizon=H, x0=x0)
    ss = m.steady_state[list(m.variables)]
    dev = np.log(cf.forecast / ss) if linearize == "log" else cf.forecast - ss
    sim = m.simulate(periods=H, shocks=cf.shocks.to_numpy(), burn=0,
                     initial_state=np.array([x0[s] for s in m.states]))
    np.testing.assert_allclose(dev, sim[list(m.variables)], rtol=0, atol=1e-10)
    # By superposition of impulse responses, from a zero initial state.
    cf0 = m.conditional_forecast({"c": [None, 1.02 * css, None, 0.99 * css]}, horizon=H)
    dev0 = np.log(cf0.forecast / ss) if linearize == "log" else cf0.forecast - ss
    irf = m.irf("eps", horizon=H)[list(m.variables)].to_numpy()
    total = np.zeros((H, len(m.variables)))
    for s, size in enumerate(cf0.shocks["eps"]):
        total[s:] += size * irf[: H - s]
    np.testing.assert_allclose(dev0, total, rtol=0, atol=1e-10)
    assert cf0.forecast["c"].iloc[3] == pytest.approx(0.99 * css, rel=1e-10)


def _growth(linearize):
    def eqs(xp, x, e, p):
        return [
            1 / x.c - p.beta * (p.alpha * xp.z * xp.k ** (p.alpha - 1)) / xp.c,
            x.c + xp.k - x.z * x.k ** p.alpha,
            xp.z - x.z ** p.rho * np.exp(e.eps),
        ]
    return build(eqs, variables=["c", "k", "z"], states=["k", "z"], shocks=["eps"],
                 params=dict(alpha=0.33, beta=0.98, rho=0.9), guess=dict(c=0.5, k=0.1, z=1.0),
                 linearize=linearize)


def test_band_of_a_log_linear_model_is_lognormal():
    """log c_2 = log c_ss + eps_1 without conditions, so its quantiles are
    those of a lognormal; k_1 and z_1 are known at the origin."""
    m = growth_model()
    cf = m.conditional_forecast(horizon=2, shock_cov=np.array([[0.04]]), ci=0.90)
    css = m.steady_state["c"]
    assert cf.bands["upper"]["c"].iloc[1] == pytest.approx(css * np.exp(0.2 * _Z), rel=1e-8)
    assert cf.bands["lower"]["c"].iloc[1] == pytest.approx(css * np.exp(-0.2 * _Z), rel=1e-8)
    np.testing.assert_allclose(cf.bands["upper"].iloc[0], cf.forecast.iloc[0], rtol=1e-12)


def test_unusable_targets_and_origins_are_named():
    m = growth_model()
    with pytest.raises(ValueError, match="not positive"):
        m.conditional_forecast({"c": [None, np.log(m.steady_state["c"])]})
    with pytest.raises(ValueError, match="predetermined state"):
        m.conditional_forecast({"k": [1.1 * m.steady_state["k"]]})
    with pytest.warns(UserWarning, match=r"x0 names \['c'\]"):
        m.conditional_forecast(horizon=2, x0={"c": 0.1})
    with pytest.raises(ValueError, match="one entry per model state"):
        m.conditional_forecast(horizon=2, x0=np.zeros(3))


# ---------------------------------------------------------------------------
# Bands with a strict subset of controlled shocks
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def nk():
    return load_mod(model_text("nk_conditional_forecast"))


def _period_by_period(m, targets, controls, H, window, *, after="random"):
    """Mean and standard deviation when, in each period of the window, the
    controlled shocks are solved from that period's targets after the other
    shocks are drawn. Exact: the path is affine in the draws, so running the
    recursion on each unit draw gives every loading."""
    dr = m.decision_rules()
    S, V, E = list(dr.state_variables), list(dr.variable_names), list(dr.shock_names)
    ghx, ghu = dr.ghx.loc[V, S].to_numpy(), dr.ghu.loc[V, E].to_numpy()
    rows = [V.index(s) for s in S]
    ti, ci = [V.index(v) for v in targets], [E.index(s) for s in controls]
    goal = np.array([targets[v] - m.steady_state[v] for v in targets])

    def run(draws):
        x, out = np.zeros(len(S)), []
        for h in range(H):
            u = draws[h].copy()
            if h < window:
                u[ci] = 0.0
                u[ci] = np.linalg.solve(ghu[np.ix_(ti, ci)], goal - ghx[ti] @ x - ghu[ti] @ u)
            elif after == "zero":
                u[ci] = 0.0
            v = ghx @ x + ghu @ u
            out.append(v)
            x = v[rows]
        return np.array(out)

    mean = run(np.zeros((H, len(E))))
    sd = np.sqrt(np.diag(np.asarray(m._shock_cov)))
    var = np.zeros_like(mean)
    for h in range(H):
        for j in range(len(E)):
            draws = np.zeros((H, len(E)))
            draws[h, j] = sd[j]
            var += (run(draws) - mean) ** 2
    ss = np.array([m.steady_state[v] for v in V])
    return (pd.DataFrame(ss + mean, columns=V), pd.DataFrame(np.sqrt(var), columns=V))


@pytest.mark.parametrize("targets, controls", [
    ({"piobs": 1.5}, ["eu"]),
    ({"piobs": 1.5, "iobs": 2.0}, ["eu", "em"]),
    ({"piobs": 1.5, "iobs": 2.0}, ["em", "eu"]),
])
def test_band_belongs_to_the_experiment_of_the_mean_path(nk, targets, controls):
    H = 8
    mean, sd = _period_by_period(nk, targets, controls, H, 4)
    cf = nk.conditional_forecast({v: [x] * 4 for v, x in targets.items()}, horizon=H,
                                 controlled_shocks=controls, ci=0.90)
    for v in nk.variables:
        np.testing.assert_allclose(cf.forecast[v], mean[v], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            cf.bands["upper"][v] - cf.forecast[v], _Z * sd[v], rtol=0, atol=1e-7)
    # The conditioned variable is fixed, output is not: conditioning every
    # shock on the target gave 1.685 for dy at h = 1.
    if controls == ["eu"]:
        assert cf.bands["upper"]["dy"].iloc[0] - cf.forecast["dy"].iloc[0] > 2.9


def test_mean_and_band_match_dynare(nk):
    """40000 replications: Monte Carlo errors are sd/200 for the mean and about
    1% of the half-width. Dynare sets the controlled shock to zero after the
    window; puremacro leaves it random there."""
    ref = json.loads((FIXTURES / "nk_conditional_forecast.json").read_text())["conditional_forecast"]
    cf = nk.conditional_forecast({"piobs": [1.5] * 4}, horizon=8, controlled_shocks=["eu"], ci=0.90)
    _, sd0 = _period_by_period(nk, {"piobs": 1.5}, ["eu"], 8, 4, after="zero")
    for v in ("dy", "y", "iobs", "piobs"):
        mean, lo, hi = (np.asarray(ref[v][k])[1:] for k in ("mean", "lower", "upper"))
        half = (hi - lo) / 2
        ours = ((cf.bands["upper"][v] - cf.bands["lower"][v]) / 2).to_numpy()
        np.testing.assert_allclose(cf.forecast[v], mean, rtol=0, atol=5 * half.max() / _Z / 200 + 1e-8)
        np.testing.assert_allclose(ours[:4], half[:4], rtol=0.02, atol=1e-8)
        np.testing.assert_allclose(_Z * sd0[v], half, rtol=0.02, atol=1e-8)
        assert (ours >= half * 0.98 - 1e-8).all()


def test_simulated_paths_have_the_moments_of_the_band(nk):
    cf = nk.conditional_forecast({"piobs": [1.5] * 4}, horizon=6, controlled_shocks=["eu"],
                                 ci=0.90, n_sims=20000, seed=3)
    _, sd = _period_by_period(nk, {"piobs": 1.5}, ["eu"], 6, 4)
    got = cf.simulations.std(axis=0)
    np.testing.assert_allclose(got[:, list(nk.variables).index("dy")], sd["dy"], rtol=0.03)
    k = list(nk.variables).index("piobs")
    np.testing.assert_allclose(cf.simulations[:, :4, k], 1.5, rtol=0, atol=1e-12)
    # The scale of the shocks does not decide whether there is any dispersion.
    tiny = nk.conditional_forecast(horizon=2, shock_cov=1e-14 * np.eye(3), n_sims=200)
    assert tiny.simulations.std(axis=0)[0, 0] > 1e-8


def test_controlling_every_shock_is_waggoner_zha(nk):
    """Var(u | A u = b) by dense conditioning on the stacked restrictions."""
    H, V = 5, list(nk.variables)
    dr = nk.decision_rules()
    S, E = list(dr.state_variables), list(dr.shock_names)
    A, B = dr.ghx.loc[S, S].to_numpy(), dr.ghu.loc[S, E].to_numpy()
    C, D = dr.ghx.loc[V, S].to_numpy(), dr.ghu.loc[V, E].to_numpy()
    R = np.zeros((H, len(V), H, 3))
    for h in range(H):
        for s in range(h + 1):
            R[h, :, s] = D if s == h else C @ np.linalg.matrix_power(A, h - s - 1) @ B
    R = R.reshape(H * len(V), H * 3)
    Sig = np.kron(np.eye(H), nk._shock_cov)
    L = R[[h * len(V) + V.index("piobs") for h in range(3)]]
    post = Sig - Sig @ L.T @ np.linalg.solve(L @ Sig @ L.T, L @ Sig)
    sd = np.sqrt(np.maximum(np.diag(R @ post @ R.T), 0.0)).reshape(H, -1)
    cf = nk.conditional_forecast({"piobs": [1.5] * 3}, horizon=H, ci=0.90)
    np.testing.assert_allclose(cf.bands["upper"] - cf.forecast, _Z * sd, rtol=0, atol=1e-7)


def test_target_the_controlled_shock_cannot_keep_is_reported():
    """x and w are the same series up to a shock n that is not controlled."""
    m = load_mod("""
    var x w; varexo e n; model(linear); x = 0.5*x(-1) + e; w = x + n; end;
    shocks; var e; stderr 1; var n; stderr 0.3; end;
    """)
    with pytest.warns(UserWarning, match="cannot keep them"):
        cf = m.conditional_forecast({"x": [1.0], "w": [1.0]}, horizon=2,
                                    controlled_shocks=["e"], ci=0.90)
    width = cf.bands["upper"].iloc[0] - cf.forecast.iloc[0]
    # e moves by the minimum-norm share n/2 of the conflict: both keep n/2.
    np.testing.assert_allclose(width[["x", "w"]], _Z * 0.15, rtol=1e-9)
